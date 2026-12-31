"""Portable CBCT-to-GNM registration. See README.md for data requirements."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
sys.dont_write_bytecode = True
os.umask(0o077)
os.environ.update(CUDA_VISIBLE_DEVICES='',
                  OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',
                  HF_HUB_OFFLINE='1',
                  HF_HUB_DISABLE_TELEMETRY='1')
os.environ.setdefault('OMP_NUM_THREADS', '4')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',
                        action='store_true',
                        help='Load models and test native code without case data')
    parser.add_argument('--case',
                        type=Path,
                        help='Folder with a DICOM/ subdirectory, or the DICOM folder itself')
    parser.add_argument('--out', type=Path, help='New results directory outside the input and package')
    parser.add_argument('--photos', action='store_true', help='Fit cameras and texture using 6 or 7 photos')
    parser.add_argument('--photo-dir', type=Path, help='Override the default photos/ folder')
    parser.add_argument('--landmark-dir', type=Path, default=ROOT / 'landmark_468')
    parser.add_argument('--seg-dir', type=Path, default=ROOT / 'FaceSegmentation')
    a = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O. Geometry checks require assertions.')
    if not shutil.which('g++'):
        parser.error('g++ with C++17 and OpenMP support is required.')
    if a.photo_dir and not a.photos:
        parser.error('Add --photos to use --photo-dir.')
    if not a.check and (not a.case or not a.out):
        parser.error('Supply --case and --out, or use --check.')
    case = (a.case or ROOT).expanduser().resolve()
    dicom = case / 'DICOM' if (case / 'DICOM').is_dir() else case
    photos = (a.photo_dir
              or ((case.parent if case.name == 'DICOM' else case) / 'photos')).expanduser().resolve()
    out = (a.out or ROOT).expanduser().resolve()
    landmark = a.landmark_dir.expanduser().resolve()
    seg = a.seg_dir.expanduser().resolve()
    if not a.check:
        if not dicom.is_dir():
            parser.error('DICOM folder not found')
        if a.photos and not photos.is_dir():
            parser.error('Photo folder not found')
        if out.exists() or any(out.is_relative_to(p) for p in [ROOT, case, photos, landmark, seg]):
            parser.error('Choose a NEW output folder outside the input, model and program folders.')
    os.environ.update(GNM_OUTPUT=str(out), GNM_PHOTOS=str(photos))
    import numpy as np
    import headlib as h
    import fit
    import evaluate as ev
    import volume
    ev.library()
    assert h.T.shape == (17821, 3) and h.landmarks(h.T).shape == (68, 3)
    print(f'GNM ready. {len(h.T)} vertices, {len(h.F)} triangles.', flush=True)
    if a.photos:
        from prepare_weights import prepare
        prepare(landmark / 'best.pt')
        prepare(seg / 'checkpoints/best.pt')
        for f in [
                landmark / 'model_best_pt.py', landmark / 'best.pt', seg / 'src/faceseg',
                seg / 'vendor/FGTBT', seg / 'checkpoints/best.pt'
        ]:
            if not f.exists():
                parser.error(f'Photo model component missing: {f}')
        import photo_inputs
    if a.check:
        if a.photos:
            photo_inputs.run(landmark, seg, check=True)
        import unittest
        import eval_tests
        result = unittest.TextTestRunner(verbosity=1).run(
            unittest.defaultTestLoader.loadTestsFromModule(eval_tests))
        if not result.wasSuccessful():
            raise SystemExit(1)
        print('Check passed. No case data used.')
        return
    start = time.monotonic()
    out.mkdir(mode=0o700, parents=True)
    print('1. Reading DICOM and extracting six surface grids', flush=True)
    y, g, step = volume.read_series(dicom, out)
    print('2. Initial registration and shape estimation', flush=True)
    fit.fit(out / 'depth.npz', out / 'initial.npz')
    with np.load(out / 'initial.npz') as data:
        x = data['result']
    r = ev.gnm_mask(x, step)
    if not r[h.F].all(axis=1).any():
        raise ValueError('No valid GNM surface within the field of view.')
    print('3. Refining CT surface fit', flush=True)
    v, metrics = ev.refine(x, h.F, y, g, r)
    if not np.array_equal(r, ev.gnm_mask(v, step)):
        raise ValueError('FOV membership changed')
    np.savez_compressed(out / 'refined.npz', vertices_mm=v, gnm_roi=r)
    h.savejson(out / 'refine_checks.json', metrics)
    if a.photos:
        print('4. Estimating cameras, upper silhouette and texture', flush=True)
        photo_inputs.run(landmark, seg)
    else:
        print('4. CT only. Unobserved regions retain the fitted prior.', flush=True)
        np.savez_compressed(out / 'model.npz',
                            vertices_mm=v,
                            faces=h.F,
                            render_faces=h.faces,
                            uv=h.uv,
                            gnm_roi=r,
                            landmarks68_mm=h.landmarks(v))
    with np.load(out / 'model.npz') as data:
        model = data['vertices_mm']
        marks = data['landmarks68_mm']
        assert np.array_equal(v[r], model[r]) and np.isfinite(model).all()
        assert np.allclose(h.landmarks(model), marks)
    with (out / 'head_mm.obj').open('w', encoding='ascii') as stream:
        stream.write('# millimetres, centered CT, left / superior / anterior\n')
        np.savetxt(stream, model, fmt='v %.9f %.9f %.9f')
        np.savetxt(stream, h.F + 1, fmt='f %d %d %d')
    h.writecsv(out / 'landmarks68_mm.csv',
               [dict(index_1based=i, x_mm=p[0], y_mm=p[1], z_mm=p[2]) for i, p in enumerate(marks, 1)])
    print('5. Evaluating both directions on the fixed CT overlap', flush=True)
    report = ev.evaluate(model, x, h.F, y, g, r, out / 'evaluation', spacing=step)
    print('Sampled result:', report['strict_measured_status'])
    print(f'Completed in {time.monotonic()-start:.1f}s. Results: {out}')


if __name__ == '__main__':
    main()
