"""Predict 468 landmarks on one pre-cropped face, in the crop's pixel frame."""
import argparse
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Square RGB face crop')
    parser.add_argument('--output', required=True, type=Path, help='New directory')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'best.pt')
    parser.add_argument('--view', choices=['front', 'left_half', 'left_profile',
                                            'right_half', 'right_profile', 'up'],
                        help='Also render an estimated visible-only preview')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageOps
    from prepare_weights import prepare
    from model_best_pt import load_best_pt
    torch.set_num_threads(4)
    with Image.open(args.input) as src:
        image = ImageOps.exif_transpose(src).convert('RGB')
    if image.width != image.height:
        parser.error('Supply a square crop to preserve the face aspect ratio.')
    crop = cv2.resize(np.asarray(image), (256, 256), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(crop).permute(2, 0, 1).float().div_(255).unsqueeze(0).contiguous()
    model, _ = load_best_pt(prepare(args.checkpoint))
    with torch.inference_mode():
        points = model(x)[0].numpy()
    if points.shape != (468, 3) or not np.isfinite(points).all():
        raise ValueError('Invalid model output')
    if args.view:
        from visibility import visible_mask
        keep = visible_mask(points[:, :2], args.view)
        visible = image.copy()
        visible_draw = ImageDraw.Draw(visible)
    args.output.mkdir(parents=True, mode=0o700)
    draw = ImageDraw.Draw(image)
    radius = max(1, round(image.width / 350))
    with (args.output / 'points.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'x_px', 'y_px', 'z_model'])
        for i, (u, v, z) in enumerate(points):
            x, y = float(u) * image.width, float(v) * image.height
            writer.writerow([i, x, y, float(z)])
            box = (x-radius, y-radius, x+radius, y+radius)
            draw.ellipse(box, fill='#00FFE2')
            if args.view and keep[i]:
                visible_draw.ellipse(box, fill='#00FFE2')
    if args.view:
        visible.save(args.output / 'visible.png')
        with (args.output / 'visibility.csv').open('x', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['index', 'estimated_visible'])
            writer.writerows((i, int(flag)) for i, flag in enumerate(keep))
    image.save(args.output / 'landmarks.png')
    print('Wrote 468 points and preview to', args.output)


if __name__ == '__main__':
    main()
