"""Render a reviewed, held-out five-direction selection with the trained detector."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from geometry import read_rgb, preprocess, detections, iou
from model import load_model

DIRECTIONS = ['front', 'left_half', 'left_profile', 'right_half', 'right_profile']


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', type=Path, default=here/'data/direction_preview_selection.json')
    p.add_argument('--manifest', type=Path, default=here/'data/lp_aflw2000_wflw29.json')
    p.add_argument('--checkpoint', type=Path, default=here/'checkpoints/lp_aflw2000_wflw29_1000epochs/best.pt')
    p.add_argument('--output', type=Path, default=here.parents[1]/'RESULT/MediaPipe/blazeface29/lp_aflw2000_wflw29_1000epochs/direction_preview')
    args = p.parse_args()
    if args.output.exists():
        p.error('Output already exists; choose a new folder')
    selected = json.loads(args.selection.read_text())
    raw_manifest = args.manifest.read_bytes()
    manifest = json.loads(raw_manifest)
    indexed = {r['id']: r for r in manifest['samples']}
    torch.set_num_threads(2)
    model, checkpoint = load_model(args.checkpoint, 'cpu')
    model.eval()
    if checkpoint['manifest_sha256'] != hashlib.sha256(raw_manifest).hexdigest():
        raise ValueError('Checkpoint manifest mismatch')
    if checkpoint['schema'] != manifest['schema'] or model.num_points != 29:
        raise ValueError('Point definition mismatch')
    if len({r['id'] for r in selected['samples']}) != len(selected['samples']):
        raise ValueError('Duplicate selection')
    counts = Counter((r['dataset'], r['direction']) for r in selected['samples'])
    if len(counts) != 15 or set(counts.values()) != {5}:
        raise ValueError('Expected 3 datasets x 5 directions x 5 images')
    args.output.mkdir(parents=True)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
    records, tiles = [], {}
    for selection in selected['samples']:
        row = indexed[selection['id']]
        assert row['split'] in ('val', 'test')
        assert row['image'] == selection['image'] and row['split'] == selection['split']
        if row['dataset'] == 'WFLW':
            assert row['native_occlusion'] == 0
        if hashlib.sha256(Path(row['image']).read_bytes()).hexdigest() != row['image_sha256']:
            raise ValueError('Source image changed')
        rgb = read_rgb(row['image'])
        tensor, side, offset = preprocess(rgb)
        with torch.inference_mode():
            regression, scores = model(tensor[None])
        found = detections(regression[0], scores[0], threshold=.7)
        bbox = np.array(row['gt_bbox_xyxy'])
        # A multi-person photograph can have several detections. Match the
        # annotated target by box IoU, never by landmark prediction error.
        matches = [(float(iou(bbox, np.array(face['box'])*side-np.tile(offset, 2))), face) for face in found]
        overlap, face = max(matches, key=lambda pair: pair[0]) if matches else (0., None)
        if overlap < .3:
            raise ValueError(f'Target detection failed (not silently replaced): {row["id"]}')
        prediction = np.array(face['points'])*side-offset
        target = np.array(row['points_xy'])
        error = np.linalg.norm(prediction[:26]-target[:26], axis=1)
        active = np.array(row['supervised'][:26], dtype=bool)
        px = float(error[active].mean())
        nme = float(px/np.sqrt(np.prod(bbox[2:]-bbox[:2]))*100)
        # Display-only crop, made after full-image inference. Include outliers.
        bounds = np.concatenate((prediction, bbox.reshape(2, 2)))
        lo, hi = bounds.min(0), bounds.max(0)
        extent = max(float((hi-lo).max())*1.3, 32.)
        center = (lo+hi)/2
        cropbox = tuple(int(v) for v in (*np.floor(center-extent/2), *np.ceil(center+extent/2)))
        crop = Image.fromarray(rgb).crop(cropbox).resize((560, 560), Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (560, 650), '#17202c')
        canvas.paste(crop, (0, 60)); pen = ImageDraw.Draw(canvas)
        pen.text((10, 7), f"{row['dataset']} | {selection['direction']} | {row['split']}", font=font, fill='white')
        pen.text((10, 32), f'GT26 error {px:.2f}px | bbox NME {nme:.2f}%', font=font, fill='white')
        scale = 560/np.array([cropbox[2]-cropbox[0], cropbox[3]-cropbox[1]])
        display_points = (prediction-np.array(cropbox[:2]))*scale + [0, 60]
        for j,(x,y) in enumerate(display_points):
            color = (40, 240, 100) if j<26 else (255, 145, 40)
            pen.ellipse((x-3,y-3,x+3,y+3), fill=color)
        pen.text((10, 625), 'Predictions: green 26 + orange eye/mouth centers 3', font=font, fill='white')
        folder = args.output/row['dataset']/selection['direction']; folder.mkdir(parents=True, exist_ok=True)
        stem = Path(row['image']).stem+'_'+row['id'][:6]
        canvas.save(folder/(stem+'.jpg'), quality=95)
        record = {**selection, 'source_group':row['source_group'], 'source_sha256':row['image_sha256'],
                  'checkpoint':str(args.checkpoint), 'trained_steps':checkpoint['trained_steps'],
                  'completed_epochs':checkpoint['completed_epochs'], 'points_xy':prediction.tolist(),
                  'target_xy':target.tolist(), 'pseudo_mask':row['pseudo_mask'],
                  'detection_score':face['score'], 'target_box_iou':overlap,
                  'gt26_pixel_error':px, 'gt26_bbox_nme_percent':nme,
                  'coordinate_space':'original image pixels', 'display_crop_xyxy':cropbox,
                  'visibility_filtered':False, 'point_count':29,
                  'input':'full-image 128x128 letterbox; GT box used only to match target detection and display'}
        (folder/(stem+'.json')).write_text(json.dumps(record, ensure_ascii=False, indent=2))
        records.append(record)
        tiles.setdefault((row['dataset'],selection['direction']),[]).append(canvas)
    summary=[]
    for dataset in ['300W-LP','AFLW2000','WFLW']:
        sheet=Image.new('RGB',(1400,1625),'#17202c')
        for column,direction in enumerate(DIRECTIONS):
            for i,canvas in enumerate(tiles[(dataset,direction)]):
                sheet.paste(canvas.resize((280,325)),(column*280,i*325))
            rows=[r for r in records if r['dataset']==dataset and r['direction']==direction]
            summary.append({'dataset':dataset,'direction':direction,'count':len(rows),
                            'test_count':sum(r['split']=='test' for r in rows),
                            'val_count':sum(r['split']=='val' for r in rows),
                            'mean_gt26_pixel_error':float(np.mean([r['gt26_pixel_error'] for r in rows])),
                            'mean_gt26_bbox_nme_percent':float(np.mean([r['gt26_bbox_nme_percent'] for r in rows]))})
        sheet.save(args.output/dataset/'overview.jpg', quality=95)
        print(f'{dataset}: 25 images saved',flush=True)
    for name, rows in [('summary.csv',summary), ('results.csv',[{k:r[k] for k in ['dataset','direction','split','image','id','gt26_pixel_error','gt26_bbox_nme_percent']} for r in records])]:
        with (args.output/name).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (args.output/'selection.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
    (args.output/'README.txt').write_text(
        f'BlazeFace29 best.pt: {checkpoint["completed_epochs"]} epoch / {checkpoint["trained_steps"]} step\n'
        '300W-LP / AFLW2000 / WFLW 각 5방향 x 5장 = 총 75장.\n'
        '방향은 사진에서 코가 향하는 방향. front 정면 / left_half 좌측 반측면 / left_profile 좌측 측면 / right_half 우측 반측면 / right_profile 우측 측면.\n'
        'LP/AFLW2000: Pose_Para yaw로 후보 선정(정면 <=15도, 반측면 25~55도, 측면 65~95도) 후 육안 확인.\n'
        'WFLW: 정답 코/눈 좌표 비대칭으로 후보를 찾고 육안 분류. 실제 각도 주석이 아니며 정확한 90도 측면을 뜻하지 않음.\n'
        '300W-LP 25장 test / AFLW2000 25장 val / WFLW 23장 test + 2장 val. 학습 분할 사용 안 함.\n'
        'WFLW occlusion=1 제외. 다른 안경/수염 필터는 적용하지 않음. 비가시점도 포함한 29점 출력.\n'
        '초록색: 예측 26점 / 주황색: 예측 눈 중심 2점 + 입 중심 1점. 그림에 정답 점은 표시하지 않음.\n'
        'LP/AFLW2000의 추가 3점 목표는 teacher 의사 정답. WFLW는 원래 주석/계산 좌표.\n'
        '모델은 원본 전체를 128x128 letterbox로 입력. 여러 얼굴 중 주석 박스 IoU로 대상 선택. 추론 후 표시용으로만 얼굴 확대.\n'
        'JSON 좌표와 px 오차는 원본 이미지 기준. NME는 GT26 평균거리 / sqrt(정답박스 너비*높이)*100.\n'
        '방향별 모음은 각 dataset/overview.jpg. 방향 폴더에 개별 JPG와 좌표 JSON.\n'
        '모델 오차를 보기 전에 방향 예시를 선택함. 임의 표본 5장의 평균은 전체 방향별 성능을 대표하지 않음.\n',encoding='utf-8')


if __name__ == '__main__':
    main()
