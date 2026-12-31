#!/usr/bin/env bash
# Fresh training from initialized29.pt; reuse prepared labels.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -f checkpoints/pretrained/initialized29.pt ]]; then
  CUDA_VISIBLE_DEVICES='' python convert.py
fi
if [[ ! -f data/lp_aflw2000_wflw29.json ]]; then
  if [[ ! -f data/mixed29_all.json ]]; then
    python prepare_multi.py build --review-policy all --device cuda --output data/mixed29_all.json
  fi
  python select_training_data.py
fi
python - <<'PY'
import json
with open('data/lp_aflw2000_wflw29.json') as f:
    manifest = json.load(f)
if manifest.get('review_policy') != 'all':
    raise SystemExit('Expected cached targets prepared with review-policy=all')
if (set(manifest.get('included_datasets', [])) != {'300W-LP','AFLW2000','WFLW'}
        or not manifest.get('selection_policy', {}).get('exclude_wflw_occlusion_1')):
    raise SystemExit('Expected 300W excluded and WFLW occlusion=1 excluded')
PY
exec python train.py \
  --manifest data/lp_aflw2000_wflw29.json \
  --init checkpoints/pretrained/initialized29.pt \
  --run-name lp_aflw2000_wflw29_1000epochs \
  --device cuda \
  --epochs 1000 \
  --sampling uniform \
  --batch-size 512 \
  --val-batch-size 64 \
  --workers 8 \
  --prefetch-factor 2 \
  --log-every 100 \
  "$@"
