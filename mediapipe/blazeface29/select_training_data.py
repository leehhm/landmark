"""Reuse prepared targets, exclude 300W and WFLW occlusion=1, preserve held-out groups."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = ['300W-LP', 'AFLW2000', 'WFLW']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HERE/'data/mixed29_all.json')
    parser.add_argument('--catalog', type=Path, default=HERE/'data/mixed_catalog.json')
    parser.add_argument('--reviews', type=Path, default=HERE/'data/mixed_reviews.csv')
    parser.add_argument('--output', type=Path, default=HERE/'data/lp_aflw2000_wflw29.json')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; preserve it or select a new --output')
    source_bytes = args.source.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    manifest = json.loads(source_bytes)
    del source_bytes
    catalog = json.loads(args.catalog.read_text())['samples']
    if manifest.get('review_policy') != 'all':
        parser.error('Expected the fully prepared review-policy=all source manifest')
    cat = {r['id']: r for r in catalog}
    prepared_ids = {r['id'] for r in manifest['samples']}
    failed_ids = {r['id'] for r in manifest['rejected']}
    if (len(cat) != len(catalog) or prepared_ids & failed_ids
            or prepared_ids | failed_ids != set(cat)):
        parser.error('Catalog and prepared source do not cover the same candidates')
    def accepted(row):
        if row['dataset'] not in DATASETS:
            return False
        if row['dataset'] == 'WFLW':
            if row.get('native_occlusion') not in (0, 1):
                raise ValueError('Missing WFLW native occlusion flag')
            return row['native_occlusion'] == 0
        return True
    eligible = {r['id'] for r in catalog if accepted(r)}
    manifest['samples'] = [r for r in manifest['samples'] if r['id'] in eligible]
    manifest['rejected'] = [r for r in manifest['rejected'] if r['id'] in eligible]
    for row in manifest['samples']:
        if row['dataset'] == 'WFLW':
            row['native_occlusion'] = cat[row['id']]['native_occlusion']
    with args.reviews.open() as f:
        reviews = [r for r in csv.DictReader(f) if r['id'] in eligible]
    manifest.update(
        included_datasets=DATASETS,
        source_manifest=str(args.source.resolve()), source_manifest_sha256=source_hash,
        candidate_count=len(eligible), selected_before_detection=len(eligible),
        approved_before_detection=sum(r['decision']=='approved' for r in reviews),
        pending_review=sum(r['decision']=='pending' for r in reviews),
        counts=dict(Counter(r['split'] for r in manifest['samples'])),
        counts_by_dataset=dict(Counter(r['dataset']+'/'+r['split'] for r in manifest['samples'])),
        selection_policy={
            'excluded_datasets': ['300W'], 'exclude_wflw_occlusion_1': True,
            'original_candidate_count': len(catalog),
            'excluded_dataset_samples': sum(r['dataset']=='300W' for r in catalog),
            'excluded_wflw_occlusion_samples': sum(r['dataset']=='WFLW' and r['native_occlusion']==1 for r in catalog),
            'splits': 'Preserve established source-group splits; no held-out images moved into training.',
            'teacher_results': 'Reuse cached independent detections; filter before final training selection.'})
    groups = {s: {r['source_group'] for r in manifest['samples'] if r['split']==s}
              for s in ('train','val','test')}
    if any(groups[a]&groups[b] for a,b in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('Source-group leakage')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects existing annotations; the source is read-only.
    with args.output.open('x') as f:
        json.dump(manifest, f, ensure_ascii=False)
    print(json.dumps({'counts':manifest['counts'], 'by_dataset':manifest['counts_by_dataset'],
                      'detection_failures':len(manifest['rejected'])}, indent=2))
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
