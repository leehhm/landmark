"""Fit a regularized visual hull to the silhouette outside the immutable CT region."""
from headlib import (OUT, T, F, np, cv2, landmarks, faces, uv, skin, ear, zbuf, proj, center, sample, unit,
                     pose_angle, stable, savejson)
import evaluate as ev
from scipy.spatial import cKDTree


def fit_shape(name):
    folder = OUT / name
    params = np.load(folder / 'cameras.npz')['params']
    R = np.load(folder / 'initial.npz')['R']
    data = np.load(folder / 'refined.npz')
    v = data['vertices_mm']
    locked = data['gnm_roi']
    # Upper scalp and temporal hair only. No ear stretching, no displacement at the CT seam.
    x, y, z = T.T
    onset = stable((y - 232) / 80) * stable((y - 320 + (110 - z) * .68) / 47)
    dist = cKDTree(v[locked]).query(v)[0]
    weight = onset * stable(dist / 20) * skin * (~ear) * (~locked)
    idx = np.flatnonzero(weight > 0)
    direction = unit((T[idx] - [0, 300, 11]) / np.square([80, 108, 100])) @ R.T
    steps = np.arange(0., 37., 1.)
    samples = (v[idx, None, :] + direction[:, None, :] * steps[None, :, None]).reshape(-1, 3)
    bounds = []
    target = []
    used = []
    for j, p in enumerate(params):
        mask = (cv2.imread(str(folder / 'photos/matte' / f'{j:02}.png'), 0) > 127).astype('uint8')
        pitch = pose_angle(p, R)[1]
        if pitch < -27: continue
        xy, _ = proj(samples, p)
        signed = cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        sdf = sample(signed, xy, border=np.nan).reshape(len(idx), -1)
        # First exit of the radial ray from the observed silhouette.
        outside = sdf < -1.5
        edge = np.where(outside.any(1), np.argmax(outside, 1) - .5, steps[-1])
        inc = (unit(center(p) - v[idx]) * direction).sum(1)
        ok = np.isfinite(sdf).all(1) & (inc > -.55) & (inc < .75)
        bounds.append(np.where(ok, np.maximum(0, edge), np.nan))
        small = cv2.resize(mask, (280, 420), interpolation=cv2.INTER_NEAREST).astype(bool)
        rows = np.where(small.any(1))[0]
        end = round(rows.min() + .38 * (rows.max() - rows.min()))
        target.append((p, small[:end]))
        used.append(j)
    if len(bounds) < 2:
        raise ValueError('At least two non-upward photos are required to fit the crown')
    bounds = np.array(bounds)
    # First limiting view with a small allowance for between-photo inconsistency.
    ordered = np.sort(np.nan_to_num(bounds, nan=100.), 0)
    support = np.sum(bounds < steps[-1], axis=0)
    raw = np.where(support > 0, ordered[0] + .18 * np.minimum(9, ordered[1] - ordered[0]), 0.)
    # Smooth in rest coordinates, with a low-weight 0 offset prior in unconstrained areas.
    j = cKDTree(T[idx])
    d, near = j.query(T[idx], k=min(55, len(idx)))
    kernel = np.exp(-.5 * (d / 10.)**2)
    confidence = np.where(support > 0, 1., .21)
    sm = (kernel * (raw * confidence)[near]).sum(1) / (kernel * confidence[near]).sum(1)
    sm = (kernel * sm[near]).sum(1) / kernel.sum(1)
    displacement = np.zeros_like(v)
    displacement[idx] = direction * (weight[idx] * np.clip(sm, 0, 31))[:, None]
    contact = ev.contacts(v, F)
    n0 = ev.cross(v, F)

    def measure(test):
        scores = []
        for p, m in target:
            pred = zbuf(test, p, .25)[0][:len(m)] >= 0
            scores.append(np.sum(pred & m) / max(1, np.sum(pred | m)))
        return np.asarray(scores)

    orig = measure(v)
    best = orig
    factor = 0.
    result = v.copy()
    sp = float(np.load(folder / 'depth.npz')['spacing'])
    # Locally taper near a potential overlap (typically where hair approaches an ear).
    # Avoid a single overlap scaling down the whole crown.
    for _ in range(8):
        test = v + 1.05 * displacement
        n1 = ev.cross(test, F)
        pair = ev.contacts(test, F) - contact
        badrows = list(np.flatnonzero(ev.dot(n1, n0) < .18 * ev.dot(n0, n0))) + [i for ab in pair for i in ab]
        bad_idx = np.unique(np.r_[F[badrows].ravel(), np.flatnonzero(ev.gnm_mask(test, sp) != locked)])
        if not len(bad_idx): break
        near = cKDTree(T[bad_idx]).query(T[idx])[0]
        displacement[idx] *= (.67 + .33 * stable(near / 22))[:, None]
    for k in (1.05, .9, .7, .5, .3, .15):
        test = v + k * displacement
        # Membership must stay fixed for fair comparisons, even at the posterior margin.
        if not np.array_equal(ev.gnm_mask(test, sp), locked): continue
        n1 = ev.cross(test, F)
        if np.any(ev.dot(n1, n0) < .18 * ev.dot(n0, n0)) or (ev.contacts(test, F) - contact): continue
        scores = measure(test)
        if np.mean(scores) > np.mean(best):
            result, best, factor = test, scores, k
    assert np.array_equal(result[locked], v[locked])
    offset = np.linalg.norm(result - v, axis=1)
    support_all = np.zeros(len(v), int)
    support_all[idx] = support
    np.savez_compressed(folder / 'model.npz',
                        vertices_mm=result,
                        faces=F,
                        render_faces=faces,
                        uv=uv,
                        gnm_roi=locked,
                        scalp_offset_mm=offset,
                        limiting_views=support_all,
                        landmarks68_mm=landmarks(result))
    report = dict(
        views=used,
        upper_silhouette_iou_before=orig,
        upper_silhouette_iou_after=best,
        mean_before=orig.mean(),
        mean_after=best.mean(),
        scale=factor,
        displaced=int((offset > .01).sum()),
        max_offset_mm=offset.max(),
        ct_vertices_unchanged=True,
        new_intersections=0,
        existing_contact_pairs=len(contact),
        validation=
        'Fitting silhouettes only, includes hair and accessories. Unobserved scalp or occiput uses a GNM prior.'
    )
    savejson(folder / 'shape_checks.json', report)
    return name, len(used), factor, report['displaced'], round(orig.mean(), 3), round(best.mean(), 3)
