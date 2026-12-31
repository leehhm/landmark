"""Inference architecture for best.pt, verified against fld468_v2.onnx.

The original training class was not supplied. Parameter names/shapes come from
the checkpoint and evaluation operations from its ONNX graph. Identity slots
preserve head indices for weightless layers absent from the exported eval graph;
this module is not a reconstruction of the original training/dropout setup.
"""
from pathlib import Path

import torch
from torch import nn
from torchvision.models import mobilenet_v3_large


class Landmark468(nn.Module):
    def __init__(self, reduce_bn_eps=1e-5):
        super().__init__()
        self.backbone = mobilenet_v3_large(weights=None).features
        self.reduce = nn.Sequential(
            nn.Conv2d(960, 128, 1, bias=False),
            nn.BatchNorm2d(128, eps=reduce_bn_eps),
            nn.Hardswish(),
        )
        self.head = nn.Sequential(
            nn.Flatten(1), nn.Identity(), nn.Linear(8192, 1024),
            nn.Hardswish(), nn.Identity(), nn.Linear(1024, 468 * 3),
        )

    def forward(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 256, 256):
            raise ValueError('Expected NCHW input [N, 3, 256, 256]')
        return self.head(self.reduce(self.backbone(images))).reshape(-1, 468, 3)


def load_best_pt(path: Path, reduce_bn_eps=1e-5):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = Landmark468(reduce_bn_eps=reduce_bn_eps)
    loaded = model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    info = dict(
        inference_backend='pytorch', checkpoint=str(Path(path).resolve()),
        checkpoint_epoch=checkpoint.get('epoch'),
        checkpoint_best_value=checkpoint.get('best'),
        checkpoint_best_metric_definition='Not supplied',
        strict_state_dict_loading=True,
        state_dict_key_count=len(checkpoint['model']),
        missing_keys=list(loaded.missing_keys), unexpected_keys=list(loaded.unexpected_keys),
        parameter_count=sum(p.numel() for p in model.parameters()),
        architecture='MobileNetV3-Large features + Conv1x1/BN/Hardswish + MLP -> 468x3',
        backbone_bn_eps=model.backbone[0][1].eps, reduce_bn_eps=reduce_bn_eps,
        eval_mode=True, device='cpu', precision='float32',
        architecture_provenance='Checkpoint keys/shapes and ONNX evaluation graph; inference-only reconstruction',
        torch_version=str(torch.__version__),
    )
    return model, info
