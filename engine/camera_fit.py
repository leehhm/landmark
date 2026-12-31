"""Solve a common object's cameras. Image-space residuals are not physical validation."""
from headlib import (OUT, T, M, np, ndi, cv2, Rotation, landmarks, records, faces, zbuf, proj, center, sample,
                     unit, normals, pose_angle, stable, savejson)
from scipy.optimize import least_squares
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree


def visible(points, n, p, v):
    _, _, buf = zbuf(v, p, .5)
    pix, z = proj(points, p)
    diff = sample(buf, (pix + .5) * .5 - .5, 0, border=1e6) - z
    incidence = (unit(center(p) - points) * n).sum(1)
    return (diff > -2.2) & (incidence > -.12) & (diff < 100)


def pose(v, R, rec):
    marks = landmarks(v)
    n = unit(landmarks(normals(v)))
    f = float(rec['focal_px'])
    obs = rec['lm'][M].astype(float)
    side = float(rec['xywh'][2])
    scale = 480 / side
    distance = f * 224 / side + 25.
    weights = np.ones(68)
    weights[17:27] = .45
    weights[:17] = .18
    weights[8] = .6
    weights[60:] = .28
    weights[[27, 30, 33, 36, 39, 42, 45, 48, 54]] = 1.8
    anchors = np.arange(17, 60)

    def est(yaw, pitch):
        r = Rotation.from_euler('yxz', [yaw, pitch, 0], degrees=True).as_matrix() @ R.T
        p = np.r_[Rotation.from_matrix(r).as_euler('yxz', degrees=True), 0., 0., distance, f]
        p[3:5] = np.mean(obs[anchors] - proj(marks[anchors], p)[0], 0) * distance / f * [1, -1]
        return p

    def fit(init, use, reg, s0):

        def fn(x):
            d = proj(marks[use], np.r_[x, f])[0] - obs[use]
            return np.r_[(d * scale * np.sqrt(weights[use, None])).ravel(), (x - init[:6]) * reg]

        return least_squares(fn, init[:6], x_scale='jac', max_nfev=72, loss='soft_l1', f_scale=s0)

    sols = [
        fit(est(y, p), anchors, [.02, .06, .085, .005, .005, .011], 8)
        for y, p in ((-70, 0), (0, 0), (70, 0), (0, -45))
    ]
    q = np.r_[min(sols, key=lambda a: a.cost).x, f]
    init = q.copy()
    for it in range(3):
        use = visible(marks, n, q, v)
        ang = pose_angle(q, R)
        if abs(ang[0]) > 48:
            use[:8] = False
            use[9:17] = False
        if abs(ang[1]) > 28: weights[36:48] = .18
        if use.sum() < 9: break
        q[:6] = fit(q, use, [.28, .27, .22, .05, .05, .023], 4 - it * .7).x
    return q, init


def silhouette(v, p):
    ix, w, z = zbuf(v, p, .5)
    area = (ix >= 0)
    edge = area & ~ndi.binary_erosion(area)
    y, x = np.where(edge)
    tri = faces[ix[y, x]]
    points = (v[tri] * w[y, x, :, None]).sum(1)
    templ = (T[tri] * w[y, x, :, None]).sum(1)
    return points, templ


def refine_pose(v, R, rec, init):
    # Only the facial band participates in the camera fit, not hair, shoulders or neck.
    marks = landmarks(v)
    n = unit(landmarks(normals(v)))
    scale = 480. / float(rec['xywh'][2])
    lab = rec['labels']
    mask = np.isin(lab, [2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15])
    mask = cv2.morphologyEx(mask.astype('u1'), cv2.MORPH_CLOSE, np.ones((9, 9), 'u1'))
    ys, xs = np.where((mask != 0) & ~ndi.binary_erosion(mask))
    if len(xs) < 100: return init
    tree = cKDTree(np.c_[xs, ys])
    q = init.copy()
    obs = rec['lm'][M]
    weights = np.ones(68)
    weights[17:27] = .38
    weights[:17] = 0
    weights[8] = .48
    weights[60:] = .25
    weights[[27, 30, 33, 36, 39, 42, 45, 48, 54]] = 2.
    for i in range(5):
        use = visible(marks, n, q, v) & (weights > 0)
        if use.sum() < 7: break
        p, t = silhouette(v, q)
        di, j = tree.query(proj(p, q)[0])
        keep = (di * scale < 18) & (t[:, 1] > 184) & (t[:, 1] < 325) & (t[:, 2] > 55)
        if keep.sum() < 15: break
        target = tree.data[j[keep]]
        factor = np.sqrt(24 / len(target))

        def fn(x):
            par = np.r_[x, init[6]]
            diff = (proj(marks[use], par)[0] - obs[use]) * scale
            delta = (proj(p[keep], par)[0] - target) * scale
            return np.r_[(diff * np.sqrt(weights[use, None])).ravel(), (delta * factor).ravel(),
                         (x - init[:6]) * [.48, .48, .45, .1, .1, .04]]

        q[:6] = least_squares(fn, q[:6], x_scale='jac', loss='soft_l1', f_scale=3, max_nfev=25).x
    return q


def warp(v, p, rec):
    # The local 2D field is used only for texture sampling, never to modify 3D.
    lm = landmarks(v)
    keys = np.r_[8, 17, 19, 21, 22, 24, 26, 27, 30, 31, 33, 35, 36, 39, 42, 45, 48, 51, 54, 57]
    pixel, d = proj(lm, p)
    obs = rec['lm'][M]
    use = visible(lm, unit(landmarks(normals(v))), p, v)[keys]
    side = float(rec['xywh'][2])
    use &= np.linalg.norm(obs - pixel, axis=1)[keys] < side * .065
    keys = keys[use]
    src = pixel[keys]
    delta = obs[keys] - src
    if len(src) < 5: return np.zeros((420, 280, 2), 'f4'), len(src), 0.
    boundary = np.array([[x, y] for x in np.linspace(0, 1120, 10) for y in np.linspace(0, 1680, 14)
                         if x in (0, 1120) or y in (0, 1680)])
    xy = (np.moveaxis(np.indices((420, 280))[::-1], 0, 2) + .5) * 4 - .5
    rbf = RBFInterpolator(np.r_[src, boundary] / side,
                          np.r_[delta, boundary * 0],
                          kernel='thin_plate_spline',
                          smoothing=.0008)
    off = rbf(xy.reshape(-1, 2) / side).reshape(xy.shape)
    dist = cKDTree(src).query(xy.reshape(-1, 2))[0].reshape(xy.shape[:2])
    off *= stable((.37 - dist / side) / .31)[:, :, None]
    for step in range(16):
        dy, dx = np.gradient(off / 4, axis=(0, 1))
        jac = (1 + dx[:, :, 0]) * (1 + dy[:, :, 1]) - dx[:, :, 1] * dy[:, :, 0]
        if jac.min() > .25: break
        off *= .8
    return off.astype('f4'), len(src), float(np.linalg.norm(off, axis=2).max())


def run(k, preview=False):
    path = OUT / k
    data = np.load(path / 'initial.npz')
    v = data['result'] if preview else np.load(path / 'refined.npz')['vertices_mm']
    R = data['R']
    recs = records(path)
    params = []
    warps = []
    stats = []
    marks = landmarks(v)
    for j, rec in enumerate(recs):
        guess, raw = pose(v, R, rec)
        p = refine_pose(v, R, rec, guess)
        a = pose_angle(p, R)
        off, num, amount = warp(v, p, rec)
        params.append(p)
        warps.append(off)
        delta = np.linalg.norm(proj(marks, p)[0] - rec['lm'][M], axis=1)
        vis = visible(marks, unit(landmarks(normals(v))), p, v)
        vis[:17] = False
        st = dict(view=j,
                  yaw=float(a[0]),
                  pitch=float(a[1]),
                  roll=float(a[2]),
                  visible=int(vis.sum()),
                  texture_anchors=num,
                  texture_max_px=amount,
                  median_px=float(np.median(delta[vis])) if vis.any() else None,
                  flags=int(rec['quality_flags']))
        stats.append(st)
    if not preview:
        np.savez_compressed(path / 'cameras.npz', params=np.stack(params), warps=warps)
        savejson(path / 'camera_checks.json', stats)
    return k, [(round(s['yaw']), round(s['pitch']), s['visible'], round(s['median_px'] or 0)) for s in stats]
