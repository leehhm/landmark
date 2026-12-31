"""Checkpoint-compatible FGTBT CelebAMask-HQ 19-class inference model.

Only bundled FGTBT modules are loaded. Dataset preparation, DIME, training
code, and source-workspace paths are not dependencies of this module.
"""
from collections.abc import Mapping
import importlib
from pathlib import Path
import sys
import threading
import types

import torch
from torch import nn
from torch.nn import functional as F

from .labels import NAMES

ARCHITECTURE = 'fgtbt_celeb19_random_480_v1'
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = PACKAGE_ROOT / 'vendor' / 'FGTBT'
_ENCODER_DECODER = None
_IMPORT_LOCK = threading.RLock()


def _package(name, path):
    """Create a lazy package instead of importing unrelated MMCV operators."""
    existing = sys.modules.get(name)
    if existing is not None:
        paths = {Path(p).resolve() for p in getattr(existing, '__path__', [])}
        if path.resolve() not in paths:
            raise ImportError(
                f'{name!r} is already imported from a different installation. '
                'Run FaceSegmentation in a fresh Python process.'
            )
        return existing
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    parent, _, child = name.rpartition('.')
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)
    return module


def _alias(name, module):
    existing = sys.modules.get(name)
    if existing is not None and existing is not module:
        raise ImportError(f'Conflicting module {name!r}; use a fresh Python process.')
    sys.modules[name] = module
    parent, _, child = name.rpartition('.')
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)


def encoder_decoder_class():
    """Load the local inference modules once, preserving their shared registry."""
    global _ENCODER_DECODER
    with _IMPORT_LOCK:
        if _ENCODER_DECODER is not None:
            return _ENCODER_DECODER
        models_path = VENDOR_ROOT / 'models'
        mmseg_path = models_path / 'mmseg'
        if not (mmseg_path / '__init__.py').is_file():
            raise FileNotFoundError(f'Bundled FGTBT source is missing: {mmseg_path}')
        imported = sys.modules.get('mmseg')
        if imported is not None:
            locations = {Path(p).resolve() for p in getattr(imported, '__path__', [])}
            if mmseg_path.resolve() not in locations:
                raise ImportError('A different mmseg is already imported; use a fresh Python process.')
        _package('models', models_path)
        models_str = str(models_path)
        if models_str not in sys.path:
            sys.path.insert(0, models_str)
        mmseg = importlib.import_module('mmseg')
        _alias('models.mmseg', mmseg)
        _package('mmseg.models', mmseg_path / 'models')
        for part in ['backbones', 'decode_heads', 'segmentors']:
            _package(f'mmseg.models.{part}', mmseg_path / 'models' / part)
        for part in ['core', 'ops']:
            _alias(f'models.mmseg.{part}', importlib.import_module(f'mmseg.{part}'))
        importlib.import_module('mmseg.models.backbones.mix_transformer_evp')
        importlib.import_module('mmseg.models.decode_heads.segformer_head')
        module = importlib.import_module('mmseg.models.segmentors.encoder_decoder')
        _ENCODER_DECODER = module.EncoderDecoder
        return _ENCODER_DECODER


class FGTBTCeleb19(nn.Module):
    """Original mit_b4_evp + 19-class parsing decoder, with unchanged tensors."""
    def __init__(self):
        super().__init__()
        EncoderDecoder = encoder_decoder_class()
        self.encoder = EncoderDecoder(
            backbone=dict(type='mit_b4_evp',img_size=480,scale_factor=4,input_type='hpf',
                          freq_nums=.25,prompt_type='highpass',tuning_stage=1234,
                          handcrafted_tune=True,embedding_tune=True,adaptor='adaptor',batch_size=1),
            decode_head=dict(type='SegFormerHead',in_channels=[64,128,320,512],in_index=[0,1,2,3],
                             feature_strides=[4,8,16,32],channels=128,dropout_ratio=.1,
                             num_classes=19,batch_size=1,image_size=480,
                             norm_cfg=dict(type='BN',requires_grad=True),align_corners=False,
                             decoder_params=dict(embed_dim=768),
                             loss_decode=dict(type='CrossEntropyLoss',use_sigmoid=False,loss_weight=1.)),
            train_cfg=dict(),test_cfg=dict(mode='whole'),pretrained=None)
        self.encoder.decode_head.conv2 = nn.Conv2d(128,19,1)
        self.encoder.decode_head.conv_seg = nn.Identity()
        self.encoder.num_classes = self.encoder.decode_head.num_classes = 19
        self.requires_grad_(True)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (3,480,480):
            raise ValueError('Expected ImageNet-normalized Bx3x480x480')
        return F.interpolate(self.encoder.forward_dummy(x),size=(480,480),mode='bilinear',align_corners=False)


def load_checkpoint(checkpoint, device='cpu'):
    """Return (evaluation model, checkpoint metadata), requiring an exact match.

    weights_only=True prevents arbitrary checkpoint object deserialization.
    Shape/key mismatches and different class orders fail explicitly.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(state, Mapping) or not isinstance(state.get('config'), Mapping):
        raise ValueError('Expected an FGTBT Celeb19 checkpoint containing config and model.')
    config = state['config']
    if config.get('architecture') != ARCHITECTURE or config.get('classes') != NAMES:
        raise ValueError('Wrong checkpoint architecture or 19-class label order.')
    if config.get('input_size', 480) != 480:
        raise ValueError('Expected a checkpoint trained with input_size=480.')
    if not isinstance(state.get('model'), Mapping):
        raise ValueError('Checkpoint model state_dict is missing.')
    model = FGTBTCeleb19()
    model.load_state_dict(state['model'], strict=True)
    model.to(device).eval()
    metadata = {key: value for key, value in state.items() if key != 'model'}
    metadata['checkpoint'] = str(checkpoint)
    return model, metadata
