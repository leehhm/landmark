"""Draw validation predictions and targets using the same candidates as evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from geometry import read_rgb, preprocess, decode
from model import load_model


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=here/'checkpoints/mixed29_gpu/best.pt')
    p.add_argument('--manifest', type=Path, default=here/'data/mixed29_reviewed_subset.json')
    p.add_argument('--output', type=Path, default=here.parents[1]/'RESULT/MediaPipe/blazeface29/mixed29_gpu/landmark_preview')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = p.parse_args()
    if args.output.exists():
        p.error('Output exists; use a different folder')
    torch.set_num_threads(2)
    model, checkpoint = load_model(args.checkpoint, args.device)
    manifest = json.loads(args.manifest.read_text())
    if checkpoint['manifest_sha256'] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
        p.error('Manifest differs from the checkpoint training/validation manifest')
    if checkpoint['schema'] != manifest['schema']:
        p.error('Point definitions differ')
    rows = [r for r in manifest['samples'] if r['split'] == 'val']
    if not rows:
        p.error('No validation samples')
    model.eval()
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path, 16)
    small = ImageFont.truetype(font_path, 13)
    args.output.mkdir(parents=True)
    summaries, tiles = [], []
    for row in rows:
        if hashlib.sha256(Path(row['image']).read_bytes()).hexdigest() != row['image_sha256']:
            raise ValueError(f"Source changed: {row['image']}")
        rgb = read_rgb(row['image'])
        tensor, side, offset = preprocess(rgb)
        with torch.inference_mode():
            reg, _ = model(tensor[None].to(args.device))
            _, decoded = decode(reg)
            ids = row['teacher_candidates']
            weights = torch.tensor(row['teacher_weights'], device=args.device)
            prediction = (decoded[0, ids]*weights[:, None, None]).sum(0).cpu().numpy()*side-offset
        target = np.asarray(row['points_xy'], np.float32)
        mask = np.asarray(row['supervised'], bool)
        errors = np.linalg.norm(prediction-target, axis=1)
        gt_error = float(errors[:26][mask[:26]].mean())
        bbox = np.asarray(row['gt_bbox_xyxy'])
        nme = gt_error/np.sqrt(np.prod(bbox[2:]-bbox[:2]))*100
        # Shared display crop includes targets and predictions. It is only used
        # AFTER inference; model input remains the full original letterbox.
        bounds = np.concatenate((prediction, target, bbox.reshape(2, 2)))
        lo, hi = bounds.min(0), bounds.max(0)
        center = (lo+hi)/2
        extent = max(float((hi-lo).max())*1.35, 32)
        cropbox = tuple(int(v) for v in (*np.floor(center-extent/2), *np.ceil(center+extent/2)))
        crop = Image.fromarray(rgb).crop(cropbox).resize((560, 560), Image.Resampling.LANCZOS)
        scale = np.array([560/(cropbox[2]-cropbox[0]), 560/(cropbox[3]-cropbox[1])])
        pred_xy = (prediction-np.array(cropbox[:2]))*scale + [0, 85]
        target_xy = (target-np.array(cropbox[:2]))*scale + [0, 85]
        panels = []
        teacher_centers = any(row['pseudo_mask'][26:])
        center_text = 'Yellow: teacher pseudo centers' if teacher_centers else 'Yellow: native/derived centers'
        for mode, title in [('target', 'Targets'), ('pred', 'Predicted 29 points'), ('overlay', 'Target / prediction comparison')]:
            canvas = Image.new('RGB', (560, 690), (23, 27, 33))
            canvas.paste(crop, (0, 85))
            pen = ImageDraw.Draw(canvas)
            pen.text((10, 8), f"{row['dataset']} | best step {checkpoint['trained_steps']}", font=font, fill='white')
            pen.text((10, 33), title, font=font, fill='white')
            pen.text((10, 58), f'GT26: {gt_error:.2f}px | bbox NME: {nme:.2f}%', font=font, fill='white')
            if mode == 'overlay':
                for j in range(29):
                    if mask[j]:
                        pen.line((*target_xy[j], *pred_xy[j]), fill=(170, 170, 170), width=1)
            if mode != 'pred':
                for j, (x, y) in enumerate(target_xy):
                    if mask[j]:
                        pen.ellipse((x-3, y-3, x+3, y+3), fill=(60, 245, 110) if j < 26 else (255, 215, 60))
            if mode != 'target':
                for x, y in pred_xy:
                    if mode == 'pred':
                        pen.ellipse((x-3, y-3, x+3, y+3), fill=(255, 75, 80))
                    else:
                        pen.ellipse((x-5, y-5, x+5, y+5), outline=(255, 75, 80), width=2)
            pen.text((10, 650), 'Red: model predictions | Green: dataset26 targets', font=small, fill='white')
            pen.text((10, 670), center_text, font=small, fill=(255, 215, 60))
            panels.append(canvas)
        folder = args.output/row['dataset']; folder.mkdir(exist_ok=True)
        stem = Path(row['image']).stem + '_' + row['id'][:6]
        comparison = Image.new('RGB', (1680, 690))
        for i, panel in enumerate(panels):
            comparison.paste(panel, (560*i, 0))
        comparison.save(folder/(stem+'_comparison.jpg'), quality=95)
        panels[1].save(folder/(stem+'_prediction.jpg'), quality=95)
        panels[2].save(folder/(stem+'_overlay.jpg'), quality=95)
        tile = panels[2].resize((336, 414), Image.Resampling.LANCZOS)
        tiles.append(tile)
        record = {'id': row['id'], 'dataset': row['dataset'], 'source': row['image'],
                  'checkpoint': str(args.checkpoint.resolve()), 'step': checkpoint['trained_steps'],
                  'prediction_xy': prediction.tolist(), 'target_xy': target.tolist(),
                  'pseudo_mask': row['pseudo_mask'], 'target_kinds': row['target_kinds'],
                  'gt26_pixel_error': gt_error, 'gt26_bbox_nme_percent': float(nme),
                  'point_error_px': errors.tolist(), 'units': 'original image pixels',
                  'display_crop_xyxy': cropbox, 'visibility_filtered': False,
                  'prediction_method': 'frozen detector candidates and NMS weights from validation manifest; full-image model input'}
        (folder/(stem+'.json')).write_text(json.dumps(record, indent=2))
        summaries.append({'dataset': row['dataset'], 'image': row['image'],
                          'gt26_pixel_error': gt_error, 'gt26_bbox_nme_percent': float(nme),
                          'comparison': str(folder/(stem+'_comparison.jpg'))})
    sheet = Image.new('RGB', (336*5, 414*((len(tiles)+4)//5)), (23, 27, 33))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (336*(i%5), 414*(i//5)))
    sheet.save(args.output/'overview.jpg', quality=95)
    with (args.output/'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
        writer.writeheader(); writer.writerows(summaries)
    (args.output/'README.txt').write_text(
        f'검증 이미지 {len(rows)}장, best checkpoint step {checkpoint["trained_steps"]}.\n'
        'overview.jpg: 전체 비교 모음. 데이터셋 폴더마다 prediction / overlay / comparison 이미지.\n'
        '빨간색: 모델 예측 29점. 초록색: 데이터셋 기반 26점 정답(일부 WFLW 눈썹은 파생 좌표).\n'
        '노란색: 추가 3점 목표. 300W-LP/AFLW2000은 교사 의사 정답, WFLW는 원래 눈동자 2점+계산한 입 중심.\n'
        '숫자 오차는 확대된 그림이 아닌 원본 이미지 px입니다. 학습 당시 검증 후보와 가중치를 사용했습니다.\n'
        '이미지 추론은 원본 전체에 수행하고, 보기 쉽게 추론 후 얼굴 영역을 확대했습니다.\n'
        '가려진 점은 제외하지 않았습니다. 300W는 이 검증 분할에 없습니다.\n', encoding='utf-8')
    print(f'Saved {len(rows)} comparisons: {args.output}')
    print(f'Mean GT26 error: {np.mean([r["gt26_pixel_error"] for r in summaries]):.4f}px')


if __name__ == '__main__':
    main()
