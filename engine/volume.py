"""Read one axial CBCT series. No subject names or UIDs in generated files."""
from concurrent.futures import ThreadPoolExecutor
import io, json
import numpy as np
import pydicom
import cv2
import evaluate as ev

cv2.setNumThreads(1)


def edge(im):
    good = im > -400
    loc = np.argmax(good, axis=1)
    ix = np.arange(len(loc))
    a = im[ix, loc - 1]
    b = im[ix, loc]
    frac = (-400. - a) / np.maximum(b - a, 1e-6)
    return np.where(loc > 0, loc - 1. + frac, np.nan)


def get(p):
    ds = pydicom.dcmread(io.BytesIO(p.read_bytes()))
    if not (ds.BitsAllocated == ds.BitsStored == 16 and ds.PixelRepresentation == 1
            and ds.SamplesPerPixel == 1 and ds.file_meta.TransferSyntaxUID.is_little_endian
            and not ds.file_meta.TransferSyntaxUID.is_compressed):
        raise ValueError("Unsupported DICOM geometry or pixel format. See README.md")
    n = int(ds.Rows)
    if not (n == int(ds.Columns) and n in [600, 900]):
        raise ValueError("Unsupported DICOM geometry or pixel format. See README.md")
    raw = np.frombuffer(ds.PixelData, dtype='<i2').reshape(n, n)
    sp = float(ds.PixelSpacing[0])
    if not (abs(float(ds.PixelSpacing[1]) - sp) < 1e-6 and abs(n * sp - 180) < 1e-4):
        raise ValueError("Unsupported DICOM geometry or pixel format. See README.md")
    if not (np.allclose(ds.ImageOrientationPatient, [1, 0, 0, 0, 1, 0])):
        raise ValueError("Unsupported DICOM geometry or pixel format. See README.md")
    im = cv2.GaussianBlur(raw.astype(np.float32), (7, 7), .22 / sp)
    im *= float(ds.get('RescaleSlope', 1))
    im += float(ds.get('RescaleIntercept', 0))
    # Remove isolated tiny islands of thresholded voxels before surface extraction.
    num, cc, stats, _ = cv2.connectedComponentsWithStats((im > -400).astype('uint8'), connectivity=8)
    if num > 2:
        drop = stats[:, 4] < int(15 / sp**2)
        drop[0] = False
        if drop.any(): im[drop[cc]] = -1000
    return str(ds.SeriesInstanceUID), str(ds.SOPInstanceUID), np.array(ds.ImagePositionPatient,
                                                                       dtype=float), sp, im


def vertical(vol, step, top):
    """Top has positive y normals. For the bottom, invert the face order."""
    nz, h, w = vol.shape
    assert h == w
    ok = vol > -400.
    hit = np.argmax(ok[::-1] if top else ok, axis=0)
    row, col = np.where(hit > 0)
    first = hit[row, col]
    inside = nz - 1 - first if top else first
    air = inside + (1 if top else -1)
    a = vol[inside, row, col]
    b = vol[air, row, col]
    assert np.all(a > -400) and np.all(b <= -400)
    height_voxel = inside + ((-400. - a) / (b - a)) * (air - inside)
    depth = np.full((h, w), np.nan)
    depth[row, col] = (height_voxel - (nz - 1) * .5) * step
    axis = (np.arange(w) - (w - 1) * .5) * step
    valid = (np.hypot(axis[:, None], axis[None, :]) <= 86.) & (np.abs(depth) <= (nz - 1) * step * .5 - 4)
    a = depth[:-1, :-1]
    c = depth[1:, 1:]
    shared = valid[:-1, :-1] & valid[1:, 1:]
    triangles = []
    for b, present, mid in ((depth[:-1, 1:], valid[:-1, 1:], 1), (depth[1:, :-1], valid[1:, :-1], w)):
        span = np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c)
        iy, ix = np.nonzero(shared & present & (span <= 1.))
        i = iy * w + ix
        tri = np.column_stack([i, i + mid, i + w + 1])
        if mid == w: tri = tri[:, [0, 2, 1]]
        if not top: tri = tri[:, ::-1]
        triangles.append(tri)
    tri = np.concatenate(triangles)
    ii = np.unique(tri)
    remap = np.full(w * h, -1, 'i4')
    remap[ii] = np.arange(len(ii))
    F = remap[tri]
    y, x = np.divmod(ii, w)
    V = np.column_stack([axis[x], depth[y, x], -axis[y]])
    nn = ev.cross(V, F)
    assert np.all(np.isfinite(V)) and np.allclose(nn[:, 1], (1 if top else -1) * step**2)
    return V, F


def read_series(folder, out):
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == '.dcm')
    if len(files) not in (500, 750):
        raise ValueError(f"Expected one complete 500 or 750 slice .dcm series, got {len(files)} files")
    n = {500: 600, 750: 900}[len(files)]

    def position(p):
        return np.asarray(pydicom.dcmread(p, stop_before_pixels=True,
                                          specific_tags=['ImagePositionPatient']).ImagePositionPatient,
                          dtype=float)

    with ThreadPoolExecutor(4) as pool:
        positions = np.asarray(list(pool.map(position, files)))
        indices = np.argsort(positions[:, 2])
        pos = positions[indices]
        step = 150. / len(files)
        if not np.allclose(np.diff(pos, axis=0), [0, 0, step], atol=.001, rtol=0):
            raise ValueError('Invalid positions. Check for missing, duplicate or oblique slices.')
        files = [files[i] for i in indices]
        vol = np.empty((len(files), n, n), dtype='f4')
        maps = np.empty((len(files), 4, n), dtype='f4')
        series = set()
        ids = set()
        for start in range(0, len(files), 8):
            for i, (uid, sop, xyz, sp, im) in enumerate(pool.map(get, files[start:start + 8]), start):
                series.add(uid)
                if len(series) != 1 or sop in ids or not uid or not sop:
                    raise ValueError('Multiple series or duplicate or empty SOP/series UID')
                ids.add(sop)
                if im.shape != (n, n) or not np.isclose(sp, step) or not np.allclose(xyz, pos[i]):
                    raise ValueError('Inconsistent series geometry')
                vol[i] = im
                maps[i] = np.stack(
                    (edge(im.T), edge(im), n - 1 - edge(im[:, ::-1]), n - 1 - edge(im[::-1, :].T)))
    meta = dict(id='input', n=len(files), width=n, spacing=step, uniform=True)
    np.savez_compressed(out / 'depth.npz',
                        depth=maps,
                        spacing=step,
                        origin=pos[0],
                        k=np.arange(len(files)),
                        meta=json.dumps(meta))
    v, f = ev.ct_from_depth(maps, step)
    vertices, faces = [v], [f]
    start = len(v)
    for top in (False, True):
        p, t = vertical(vol, step, top)
        vertices.append(p)
        faces.append(t + start)
        start += len(p)
    if not len(v) or not len(f):
        raise ValueError('No usable surface. Check the DICOM intensity scale and field of view.')
    V = np.concatenate(vertices)
    F = np.concatenate(faces).astype('i4')
    np.savez_compressed(out / 'surface6.npz',
                        vertices_mm=V,
                        faces=F,
                        spacing=step,
                        counts_vertices=[len(a) for a in vertices],
                        counts_faces=[len(a) for a in faces])
    return V, F, step
