"""Complement the parser head mask with connected crown silhouette observations.

Read photo_inputs.py NPZs in place. Output the visible envelope (hair, headwear,
ears and facial components). This is not a measurement of the hidden scalp.
"""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter1d
from PIL import Image

cv2.setNumThreads(1)


def color_distance(rgb):
    """Estimate the studio backdrop using both vertical margins and the top corners."""
    h, w = rgb.shape[:2]
    corner = np.concatenate((rgb[:100, :72], rgb[:100, -72:]), axis=1).reshape(-1, 3)
    anchor = np.median(corner, axis=0).astype('f4')
    edges = []
    for band in [rgb[:, :45], rgb[:, -45:]]:
        sample = np.median(band, axis=1).astype('f4')
        ok = np.linalg.norm(sample - anchor, axis=1) < 37.
        rows = np.flatnonzero(ok)
        if len(rows) < 20:
            sample[:] = anchor
        else:
            sample[~ok] = np.stack([np.interp(np.flatnonzero(~ok), rows, ch[ok]) for ch in sample.T], axis=1)
        edges.append(gaussian_filter1d(sample, 20, axis=0))
    t = np.linspace(0, 1, w, dtype='f4')[None, :, None]
    bg = edges[0][:, None, :] * (1 - t) + edges[1][:, None, :] * t
    return np.linalg.norm(rgb - bg, axis=2)


def matte(obs):
    color = obs['rgb']
    coarse = obs['head'].astype(bool)
    lab = obs['labels']
    x1, y1, x2, y2 = obs['box']
    side = max(x2 - x1, y2 - y1)
    # Ignore clothing and hair trailing under the chin when extending above the ears.
    upper = np.arange(coarse.shape[0])[:, None] < (.5 * (y1 + y2) + side * .10)
    dist = cv2.distanceTransform((~coarse).astype('u1'), cv2.DIST_L2, 3)
    delta = color_distance(color)
    # A headband/cap can be classified either as hair or hat. Retain it only
    # where the photograph separates it from the background.
    fg = (delta > 47) | ((delta > 30) & np.isin(lab, [14, 16]))
    candidate = (fg & upper & (dist < .44 * side)).astype('u1')
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    opened = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    new = cv2.morphologyEx((coarse | opened.astype(bool)).astype('u1'), cv2.MORPH_CLOSE, close)
    n, groups = cv2.connectedComponents(new)
    votes = np.bincount(groups[coarse], minlength=n)
    votes[0] = 0
    result = binary_fill_holes(groups == votes.argmax())
    assert result[coarse].all()
    return result


def process(path):
    out = path.parent / 'matte'
    out.mkdir(exist_ok=True, mode=0o700)
    with np.load(path) as z:
        result = matte(z)
        original = z['head'].astype(bool)
    extra = float(result.sum() / original.sum() - 1)
    rise = (np.where(original)[0].min() - np.where(result)[0].min()) / result.shape[0]
    img = Image.fromarray(result.astype('u1') * 255)
    tmp = out / ('.' + path.stem + '.png')
    img.save(tmp)
    tmp.replace(out / (path.stem + '.png'))
    return extra, float(rise)
