"""Shared GNM topology, DICOM real-world coordinates, and perspective rasterizer."""
from pathlib import Path
import os, json, csv, ctypes as ct

os.umask(0o077)
import numpy as np
from gnm_weights import open_head
import cv2

cv2.setNumThreads(1)
from scipy.spatial.transform import Rotation
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(os.environ.get('GNM_OUTPUT', ROOT))
PHOTOS = Path(os.environ.get('GNM_PHOTOS', ROOT))
gnm = open_head()
T = gnm['template_vertex_positions'].astype(float) * 1000
F = gnm['triangles'].astype('i4')
G = {str(k): v > 0 for k, v in zip(gnm['vertex_group_names'], gnm['vertex_groups'])}
skin = G['skin_exterior']
eye = G['eye_exteriors']
ear = G['ears']
extract = (skin | eye) & (T[:, 1] > 131)
surface = extract[F].all(1)
faces = F[surface]
uv = gnm['triangle_uvs'][surface].astype(float)
uv[:, :, 1] = 1 - uv[:, :, 1]
# Scaled UV atlas with separate eye patches.
for i, name in enumerate(['right', 'left']):
    use = (eye & G[name])[faces[:, 0]]
    uv[use] = uv[use] * .48 + [1.012, .01 + .5 * i]
uv[:, :, 0] /= 1.5
idx = np.loadtxt(ROOT / 'models/head_sparse_68.txt')
ids = idx[:, ::2].astype('i4')
wt = idx[:, 1::2] / idx[:, 1::2].sum(1, keepdims=True)


def landmarks(V):
    return np.sum(V[ids] * wt[:, :, None], axis=1)


M = np.array([
    127, 234, 93, 58, 172, 136, 150, 148, 152, 377, 379, 365, 397, 288, 323, 454, 356, 70, 63, 105, 66, 107,
    336, 296, 334, 293, 300, 168, 6, 197, 4, 98, 97, 2, 326, 327, 33, 160, 158, 133, 153, 144, 362, 385, 387,
    263, 373, 380, 61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 78, 82, 13, 312, 308, 317, 14, 87
])


def unit(a):
    return a / np.maximum(1e-10, np.linalg.norm(a, axis=-1, keepdims=True))


def normals(v, t=faces):
    a, b, c = v[t].transpose(1, 0, 2)
    g = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    for i in t.T:
        np.add.at(n, i, g)
    return unit(n)


def rot(p):
    return Rotation.from_euler('yxz', p[:3], degrees=True).as_matrix()


def pose_angle(p, R):
    return Rotation.from_matrix(rot(p) @ R).as_euler('yxz', degrees=True)


def proj(v, p):
    a = v @ rot(p).T
    z = p[5] - a[..., 2]
    return (a[..., :2] + p[3:5]) * [p[6], -p[6]] / z[..., None] + [559.5, 839.5], z


def center(p):
    return np.array([-p[3], -p[4], p[5]]) @ rot(p)


def sample(a, xy, interp=cv2.INTER_LINEAR, border=0):
    if not len(xy): return np.empty((0, ) + a.shape[2:], a.dtype)
    q = np.pad(xy.astype('f4'), ((0, (-len(xy)) % 512), (0, 0))).reshape(-1, 512, 2)
    return cv2.remap(a, q, None, interp, borderValue=border).reshape(-1, *a.shape[2:])[:len(xy)]


import subprocess, tempfile
with tempfile.TemporaryDirectory(prefix='gnm_raster_') as temp:
    binary = Path(temp) / 'photo_raster.so'
    subprocess.run(
        ['g++', '-O3', '-std=c++17', '-fPIC', '-shared',
         str(HERE / 'photo_raster.cpp'), '-o',
         str(binary)],
        check=True)
    fn = ct.CDLL(str(binary)).draw
fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 5
fn.restype = None


def raster(xy, d, w, h):
    ix = np.full((h, w), -1, 'i4')
    b = np.zeros((h, w, 3), 'f4')
    z = np.full((h, w), 1e5, 'f4')
    x = np.ascontiguousarray(xy, 'f8')
    depth = np.ascontiguousarray(d, 'f8')
    assert x.shape == (len(x), 3, 2) and depth.shape == x.shape[:2]
    fn(w, h, len(x), *[a.ctypes.data for a in (x, depth, ix, b, z)])
    return ix, b, z


def zbuf(v, p, scale=1):
    xy, d = proj(v, p)
    return raster(((xy[faces] + .5) * scale - .5), d[faces], int(1120 * scale), int(1680 * scale))


def stable(m):
    return np.clip(m, 0., 1.)**2 * (3. - 2 * np.clip(m, 0., 1.))


def savejson(p, obj):

    def to_json(a):
        if isinstance(a, (np.floating, np.integer, np.bool_)): return a.item()
        if isinstance(a, np.ndarray): return a.tolist()
        raise TypeError(type(a).__name__)

    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=to_json),
                 encoding='utf-8')


def writecsv(p, rows):
    with p.open('w', encoding='utf-8-sig', newline='') as h:
        dest = csv.DictWriter(h, fieldnames=list(rows[0]))
        dest.writeheader()
        dest.writerows(rows)


def records(path):
    files = sorted((path / 'photos').glob('[0-9][0-9].npz'))
    if len(files) not in (6, 7):
        raise ValueError("Expected observations from 6 or 7 photos")
    return [dict(np.load(s)) for s in files]
