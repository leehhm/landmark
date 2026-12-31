"""Run the packaged FGTBT face parser on already-cropped face images."""
from pathlib import Path
import argparse
from datetime import datetime
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='One face crop or a directory of face crops. No face detector is run.')
    parser.add_argument('--output', type=Path,
                        help='New result directory; default: outputs/<timestamp>')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/best.pt')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--show-all', action='store_true',
                        help='Show all 19 classes instead of hiding non-face accessories/neck/clothes.')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}
    if args.input.is_dir():
        files = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    elif args.input.is_file() and args.input.suffix.lower() in extensions:
        files = [args.input]
    else:
        parser.error('Input must be an image or directory of face crops')
    if not files or len({p.stem.casefold() for p in files}) != len(files):
        parser.error('No images found, or multiple inputs have the same output filename stem')
    output = args.output or ROOT / 'outputs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if output.exists():
        parser.error('Output already exists; choose a new --output')
    sys.path.insert(0, str(ROOT.parent))
    from prepare_weights import prepare
    args.checkpoint = prepare(args.checkpoint)
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint missing: {args.checkpoint}')

    # Keep --help usable before dependencies are installed.
    import numpy as np
    import torch
    from torch.nn import functional as F
    from PIL import Image, ImageOps
    from faceseg import load_checkpoint, letterbox
    from faceseg.labels import NAMES, COLORS, DISPLAY_BACKGROUND

    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu or a CUDA-enabled PyTorch environment')
    print(f'Loading {args.checkpoint.name} on {device}', flush=True)
    model, checkpoint_info = load_checkpoint(args.checkpoint, device=device)
    with args.checkpoint.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    hidden = [] if args.show_all else list(DISPLAY_BACKGROUND)
    metadata = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest,
                    checkpoint_info=checkpoint_info, device=device, classes=NAMES,
                    colors_rgb=np.asarray(COLORS).tolist(), display_background_ids=hidden,
                    input_policy='Already-cropped face images; EXIF orientation applied; no detector',
                    model_input='RGB 480x480; aspect-preserving letterbox; ImageNet normalization',
                    mask_policy='Original 19-class IDs retained; display hiding does not change raw labels',
                    training_performed=False, images=[])
    output.mkdir(parents=True)
    from visualization import make_overview
    with torch.inference_mode():
        for index, file in enumerate(files, start=1):
            with Image.open(file) as opened:
                rgb = ImageOps.exif_transpose(opened).convert('RGB')
            x, _, (left, top, nw, nh) = letterbox(rgb)
            logits = model(x[None].to(device))[:, :, top:top+nh, left:left+nw]
            logits = F.interpolate(logits, size=(rgb.height, rgb.width), mode='bilinear', align_corners=False)
            if not torch.isfinite(logits).all():
                raise ValueError(f'Nonfinite model output: {file.name}')
            labels = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
            display = labels.copy()
            display[np.isin(display, hidden)] = 0
            color = np.asarray(COLORS, dtype=np.uint8)[display]
            base = np.asarray(rgb)
            overlay = base.copy()
            foreground = display != 0
            overlay[foreground] = (.55 * base[foreground] + .45 * color[foreground]).astype(np.uint8)
            rgb.save(output / f'{file.stem}_input.png')
            Image.fromarray(labels).save(output / f'{file.stem}_labels19.png')
            Image.fromarray(color).save(output / f'{file.stem}_regions.png')
            Image.fromarray(overlay).save(output / f'{file.stem}_overlay.jpg', quality=95)
            metadata['images'].append(dict(source=str(file.resolve()), stem=file.stem,
                size_wh=list(rgb.size), letterbox_xywh=[left, top, nw, nh],
                class_pixel_counts=np.bincount(labels.ravel(), minlength=19).tolist()))
            del logits
            print(f'[{index}/{len(files)}] {file.name}', flush=True)
    (output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    make_overview(output, metadata['images'], NAMES, np.asarray(COLORS), hidden)
    print(f'Results: {output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
