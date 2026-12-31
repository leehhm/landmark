"""Build per-photo observations for single-subject GNM full-head registration.

The input order is the case-sensitive filename sort after filtering JPEGs.
NPZ arrays have only numeric content. No filenames or raw EXIF are exported.

Full-image coordinates use a width of 1120 and height of 1680, with (0,0)
at the top left, positive x to the right and positive y below. The "box"
array is [xmin,ymin,xmax,ymax]. The two xywh arrays are crop windows.
"lm" is the set of 468 predicted 2D pixel positions, including occluded
landmarks. "focal_px" is nominal EXIF-derived focal length on this grid.
The label order is in FaceSegmentation/src/faceseg/labels.py. "confidence"
is the selected crop's maximum softmax, interpolated to full resolution.
"head" is a single connected head mask (0/1), refined by photo_matte.py.

quality_flags is a bitmask, least significant bit first:
  1 detector score below .7, 2 multiple candidates, 4 fewer than 80% of
  predicted points on the face parse, 8 landmark beyond image, 16 face near
  crop limit, 32 connected head mask touches a frame edge (edge_touch is
  top/right/bottom/left), 64 possible crown truncation by large crop, 128
  fewer than 3000 hair pixels. These flags support visual review.
"""
from pathlib import Path
import os
import sys
import io
import hashlib

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.ndimage import binary_fill_holes

from headlib import ROOT, OUT, PHOTOS
from box_geometry import preprocess as box_input, detections
from blaze import load_model
import photo_matte

cv2.setNumThreads(1)


def load_models(landmark_dir, seg_dir):
    """Load the local detector and the two recipient-supplied model packages."""
    points = Path(landmark_dir).expanduser().resolve()
    seg = Path(seg_dir).expanduser().resolve()
    detector = ROOT / 'models' / 'blazeface29.pt'
    for path in (detector, points / 'model_best_pt.py', points / 'best.pt', seg / 'src/faceseg/__init__.py',
                 seg / 'checkpoints/best.pt', seg / 'vendor/FGTBT/models/mmseg/__init__.py'):
        if not path.is_file():
            raise FileNotFoundError(f'Missing photo model file: {path}')
    before = sys.path.copy()
    try:
        sys.path[:0] = [str(seg / 'src'), str(points)]
        import model_best_pt
        import faceseg
        if (Path(model_best_pt.__file__).resolve() != (points / 'model_best_pt.py').resolve()
                or Path(faceseg.__file__).resolve() != (seg / 'src/faceseg/__init__.py').resolve()):
            raise ImportError('A different photo model package is loaded. Start a new process.')
        parser, _ = faceseg.load_checkpoint(seg / 'checkpoints/best.pt', device='cpu')
        det, _ = load_model(detector, device='cpu')
        lm, _ = model_best_pt.load_best_pt(points / 'best.pt')
    finally:
        sys.path[:] = before
    return det.eval(), parser.eval(), lm.eval(), faceseg.letterbox


def source(p):
    # Decode the first JPEG, including for MPO containers, at quarter resolution.
    with Image.open(p) as im:
        ex = im.getexif().get_ifd(0x8769)
        focal_mm = float(ex.get(37386, 0))
        px_per_mm = float(ex.get(41486, 0)) / 25.4 if ex.get(41488) == 2 else 0.
        if im.size != (6720, 4480):
            raise ValueError('Expected original JPEG dimensions of 6720 x 4480 before EXIF orientation')
        if not (0 < focal_mm < np.inf and 0 < px_per_mm < np.inf):
            raise ValueError('Missing or invalid EXIF focal length and focal-plane X resolution (inches)')
        im.draft('RGB', (1680, 1120))
        oriented = ImageOps.exif_transpose(im).convert('RGB')
        if oriented.height * 2 != oriented.width * 3:
            raise ValueError('EXIF rotation must give a portrait image with 2:3 aspect ratio')
        im0 = oriented.resize((1120, 1680), Image.Resampling.LANCZOS)
        rgb = np.asarray(im0).copy()
        # Detector and landmark inputs use a JPEG 98 4:4:4 round trip. Keep RGB before it.
        b = io.BytesIO()
        im0.save(b, format='JPEG', quality=98, subsampling=0)
        b.seek(0)
        with Image.open(b) as t:
            x = np.asarray(t.convert('RGB')).copy()
    return rgb, x, float(focal_mm * px_per_mm / 4)


def locate(rgb, det):
    x, side, offset = box_input(rgb)
    reg, logits = det(x[None])
    for cut in (.7, .5, .35):
        found = detections(reg[0], logits[0], cut)
        if found: break
    if not found: raise ValueError('No face candidate')
    top = found[0]
    box = np.array(top['box']) * side - np.tile(offset, 2)
    return box, float(top['score']), len(found)


def window(box, scale, shift):
    extent = max(box[2:] - box[:2])
    center = .5 * (box[:2] + box[2:]) - [0, shift * extent]
    side = scale * extent
    # If the crop is wider than the camera, include all pixels with symmetric padding.
    diff = np.array([1120., 1680.]) - side
    top = np.where(diff >= 0, np.clip(center - .5 * side, 0, diff), .5 * diff)
    return np.r_[top, side, side]


def parse(rgb, w, parser, letterbox):
    s = 480. / w[2]
    aff = np.c_[np.eye(2) * s, -w[:2] * s]
    patch = cv2.warpAffine(rgb, aff, (480, 480), flags=cv2.INTER_LINEAR, borderValue=(124, 116, 104))
    tensor, _, _ = letterbox(Image.fromarray(patch))
    logits = parser(tensor[None])[0]
    labels = logits.argmax(0).numpy().astype('u1')
    conf = logits.softmax(0).amax(0).numpy().astype('f4')
    return patch, labels, conf, cv2.invertAffineTransform(aff)


def face_region(labels):
    return (labels == 2) | ((labels >= 4) & (labels <= 13))


def near_edge(labels):
    face = face_region(labels)
    return max([face[:4, :].sum(), face[-4:, :].sum(), face[:, :4].sum(), face[:, -4:].sum()]) > 12


def compose_fov(small, wide):
    # Favor the detailed face parse. The wider parse supplies hair behind temples
    # and the crown. Avoid treating the edge of a square crop as the silhouette.
    width, height = 1120, 1680

    def lift(a, m, nearest=True):
        return cv2.warpAffine(a, m, (width, height), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)

    _, fine, q, mat = small
    _, coarse, r, matw = wide
    lab = lift(coarse, matw)
    score = lift(r, matw, False)
    y, x = np.indices(fine.shape)
    margin = np.clip(np.minimum.reduce((x, y, 479 - x, 479 - y)) / 26., 0., 1.).astype('f4')
    preferred = lift(margin, mat, False)
    part = lift(fine, mat)
    weight = lift(q, mat, False)
    take = (preferred > .18) & (preferred * weight + .24 > score * .88)
    take |= (preferred > .20) & face_region(part) & (weight > .48)
    take &= ~((part == 0) & (lab == 14) & (score > .52))
    lab[take] = part[take]
    score[take] = weight[take]
    # Restrict to the component containing the largest area of skin.
    head = (face_region(lab) | (lab == 14) | (lab == 15)).astype('u1')
    head = cv2.morphologyEx(head, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    count, ids = cv2.connectedComponents(head)
    votes = np.bincount(ids[lab == 2], minlength=count)
    votes[0] = 0
    if votes.max() == 0: raise ValueError('Empty face parse')
    head = binary_fill_holes(ids == votes.argmax()).astype('u1')
    return lab, score, head


def predict(f, det, parser, lmmodel, letterbox):
    rgb, x, fp = source(f)
    box, score, num = locate(x, det)
    xywh = window(box, 1.65, .08)
    small = parse(x, xywh, parser, letterbox)
    if near_edge(small[1]):
        xywh = window(box, 1.95, .08)
        small = parse(x, xywh, parser, letterbox)
    # The landmark model expects a 256 x 256 RGB patch with channels in [0,1].
    crop = cv2.resize(small[0], (256, 256), interpolation=cv2.INTER_LINEAR)
    arr = np.ascontiguousarray((crop.astype(np.float32) / 255).transpose(2, 0, 1)[None])
    pred = lmmodel(torch.from_numpy(arr))[0].numpy()
    lm = (pred[:, :2].astype(float) * xywh[2] + xywh[:2]).astype('f4')
    if lm.shape != (468, 2) or not np.isfinite(lm).all():
        raise ValueError('Invalid 468-point model prediction')
    # The second field includes the entire upper head. Upsample labels to image pixels.
    bb = window(box, 2.85, .24)
    wide = parse(x, bb, parser, letterbox)
    labels, conf, head = compose_fov(small, wide)
    pix = np.rint(lm).astype(int)
    inside = ((pix >= 0) & (pix < [1120, 1680])).all(axis=1)
    on = face_region(labels)[pix[inside, 1], pix[inside, 0]].sum() / len(lm)
    edge = np.array([head[:3, :].any(), head[:, -3:].any(), head[-3:, :].any(), head[:, :3].any()])
    high = bool(np.where(head)[0].min() <= bb[1] + 3 and bb[1] > 3)
    flags = 0
    for bit, val in enumerate([
            score < .7, num > 1, on < .80, not inside.all(),
            near_edge(small[1]),
            edge.any(), high, (labels == 14).sum() < 3000
    ]):
        flags |= int(val) << bit
    return dict(rgb=rgb,
                labels=labels,
                confidence=conf,
                head=head,
                lm=lm,
                xywh=xywh,
                wide_xywh=bb,
                box=box,
                focal_px=fp,
                detector_score=score,
                on_face=on,
                quality_flags=flags,
                edge_touch=edge,
                source_sha256=np.frombuffer(hashlib.sha256(f.read_bytes()).digest(), dtype='u1'))


def run(landmark_dir, seg_dir, check=False):
    """Optionally check model loading only. For a fit, write observations and mattes."""
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if not check:
        if PHOTOS is None or not PHOTOS.is_dir():
            raise ValueError('A directory with 6 or 7 JPEG photos is required')
        files = sorted(p for p in PHOTOS.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg'))
        if len(files) not in (6, 7):
            raise ValueError(f'Expected 6 or 7 JPEG photos, found {len(files)}')
        dst = OUT / 'photos'
        targets = [dst / f'{i:02d}.npz' for i in range(len(files))]
        if set(dst.glob('[0-9][0-9].npz')).difference(targets):
            raise ValueError('Existing observations from another photo set. Choose a new output directory.')
    models = load_models(landmark_dir, seg_dir)
    if check:
        return
    dst.mkdir(parents=True, exist_ok=True, mode=0o700)
    with torch.inference_mode():
        for j, (photo, target) in enumerate(zip(files, targets)):
            print(f'Photo {j+1} of {len(files)}', flush=True)
            obs = predict(photo, *models)
            tmp = dst / f'.stage_{j:02d}.npz'
            np.savez(tmp, **obs)
            tmp.replace(target)
            extra, rise = photo_matte.process(target)
            print(
                f"  score={obs['detector_score']:.3f} on_face={obs['on_face']:.3f} "
                f"quality_flags={obs['quality_flags']} matte_extra={extra:.3f} "
                f"crown_rise={rise:.3f}",
                flush=True)
    import camera_fit
    import complete
    import texture
    print('Estimating cameras', flush=True)
    camera_fit.run('.')
    print('Fitting upper silhouette', flush=True)
    complete.fit_shape('.')
    print('Baking and checking GLB texture', flush=True)
    texture.atlas()
    texture.bake('.')
    texture.verify('.')
