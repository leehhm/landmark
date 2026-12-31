"""GNM Head 4.0 regularized point-to-plane surface alignment. No point labels enter the fit."""
import time, json
import numpy as np
from gnm_weights import open_head
from scipy.ndimage import gaussian_filter, median_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

D = open_head()
T = D['template_vertex_positions'].astype('f8') * 1000
B = D['vertex_identity_basis'][:170].astype('f8') * 1000
assert D['identity_names'][:170].tolist() == ['head_%03d' % i for i in range(170)]
TRI = D['triangles']
G = {k: v > 0 for k, v in zip(D['vertex_group_names'].tolist(), D['vertex_groups'])}
face = G['hockey_mask']
skin = G['skin_exterior']
regions = [k for k in G if k.endswith('_region')]
assert np.array_equal(np.any([G[k] for k in regions], axis=0), face)
ext_id = np.flatnonzero(skin)
fit_id = np.flatnonzero(face | (skin & ~G['ears'] & (T[:, 2] > 54) & (T[:, 1] >= 183) & (T[:, 1] <= 350)))
# Canonical anterior apex as origin only, never a patient correspondence.
center = np.array([0., 268., 146.5])
neutral = T[fit_id] - center
basis = np.ascontiguousarray(B[:, fit_id].transpose(1, 2, 0))
N0 = np.zeros_like(T)
a, b, c = T[TRI].transpose(1, 0, 2)
normals = np.cross(b - a, c - a)
for t in TRI.T:
    np.add.at(N0, t, normals)
N0 /= np.maximum(1e-12, np.linalg.norm(N0, axis=1))[:, None]
# Reduce influence of very densely tessellated eyes and lips
area = np.zeros(len(T))
for t in TRI.T:
    np.add.at(area, t, np.linalg.norm(normals, axis=1) / 6)
w0 = np.clip((area[fit_id] / 3)**.5, .55, 2.5)
w0[G['nose_region'][fit_id]] *= 1.35
w0[~face[fit_id]] *= .45
w0[(G['upper_lip_region'] | G['lower_lip_region'])[fit_id]] *= .75


def get_maps(path):
    with np.load(path) as data:
        m = data['depth']
        sp = float(data['spacing'])
        meta = json.loads(str(data['meta']))
        origin = data['origin']
        k = data['k'] if 'k' in data else np.arange(len(m))
    # Center coordinates on reconstructed bounds, +X left, +Y superior, +Z anterior.
    xy0 = (m.shape[-1] - 1) * sp / 2
    y0 = k[-1] * sp / 2
    x = np.arange(m.shape[-1]) * sp - xy0
    y = k * sp - y0
    fov = (-y0 + 4, y0 - 4, 86.)
    meta.update(fov=fov, center_lps=(origin + np.array([xy0, xy0, y0])).tolist())

    def view(d):
        return ((xy0 - sp * m[:, d]) if d in (0, 3) else (sp * m[:, d] - xy0)).astype(float)

    return x, y, sp, view, meta


def xyz(u, v, w, di):
    return np.stack((u, v, w) if di in (0, 3) else (w, v, -u), axis=-1)


def inside(p, fov):
    return (p[..., 1] >= fov[0]) & (p[..., 1] <= fov[1]) & (np.hypot(p[..., 0], p[..., 2]) <= fov[2])


def make_cloud(x, y, sp, view, meta):
    cloud = []
    normals = []
    stride = round(.6 / sp)
    for d in range(3):
        field = view(d)
        # Keep small noise out of tangent estimates. Never bridge missing
        # slices in distance measurement, even for partial acquisitions.
        valid = np.isfinite(field) & (np.hypot(x[None, :], field) < 86.8)
        blurred = gaussian_filter(np.where(valid, field, 0), .62 / sp) / np.maximum(
            .01, gaussian_filter(valid.astype(float), .62 / sp))
        dv, du = np.gradient(blurred, y, x)
        v, u = np.where(valid[::stride, ::stride])
        v *= stride
        u *= stride
        q = xyz(x[u], y[v], field[v, u], d)
        nn = xyz(-du[v, u], -dv[v, u], np.ones(len(v)), d)
        if d == 1: nn = -nn
        ln = np.linalg.norm(nn, axis=1)
        ok = inside(q, meta['fov']) & (ln < 2.7) & (np.abs(field[v, u] - blurred[v, u]) < .75)
        if d: ok &= q[:, 2] > -50
        cloud.append(q[ok])
        normals.append(nn[ok] / ln[ok, None])
    points = np.vstack(cloud)
    ns = np.vstack(normals)
    start = points[(np.abs(points[:, 0]) < 18) & (points[:, 1] > -18) & (points[:, 1] < 34) &
                   (ns[:, 2] > .55)]
    # Highest robust anterior cap in the central band, only for initialization.
    start = np.median(start[start[:, 2] > np.percentile(start[:, 2], 98.5)], axis=0)
    return points, ns, cKDTree(points), start


def shape(coef):
    return T + np.einsum('i,ijk->jk', coef, B, optimize=True)


def evaluate(V, base, R, scale):
    return ((V - center) * scale) @ R.T + base


def residuals(q, r, n):
    return (((q - r) * n).sum(1))


def optimize(data, pars, iterations, nd, rob, reg, step, subset=None):
    pts, nn, tree, start = data
    shift, R, scale, beta = pars
    if subset is None: subset = np.arange(len(fit_id))
    ref = neutral[subset]
    ns0 = N0[fit_id[subset]]
    wg = w0[subset]
    if nd:
        col = np.ascontiguousarray(basis[subset, :, :nd])
        mat = col.reshape(-1, nd)
    for it in range(iterations):
        v0 = ref + (mat @ beta[:nd]).reshape(-1, 3) if nd else ref
        offset = (v0 * scale) @ R.T
        q = offset + shift
        dst, idx = tree.query(q, distance_upper_bound=rob * 3 + 2.5)
        keep = idx < len(pts)
        m = idx[keep]
        n = nn[m]
        delta = residuals(q[keep], pts[m], n)
        ns = ns0[keep] @ R.T
        dot = (ns * n).sum(1)
        wt = wg[keep] * np.clip((dot - .05) / .55, 0., 1.) / (1. + (dst[keep] / rob)**2)
        if wt.sum() < 25: raise ValueError('insufficient surface overlap')
        off = offset[keep]
        J = np.empty((len(off), 7 + nd))
        J[:, :3] = n
        J[:, 3:6] = np.cross(off, n)
        J[:, 6] = (off * n).sum(1)
        if nd: J[:, 7:] = np.einsum('ij,ijk->ik', n @ R * scale, col[keep])
        wj = J.T * wt
        prior = np.r_[np.zeros(6), 3000., np.full(nd, reg)]
        H = wj @ J
        H.flat[::len(H) + 1] += prior + 1e-6
        rhs = -(wj @ delta + prior * np.r_[np.zeros(6), np.log(scale), beta[:nd]])
        update = np.linalg.solve(H, rhs)
        dt = step * min(1., 5 / max(np.linalg.norm(update[:3]), 1.e-6),
                        .10 / max(np.linalg.norm(update[3:6]), 1.e-6))
        shift = shift + dt * update[:3]
        R = Rotation.from_rotvec(dt * update[3:6]).as_matrix() @ R
        scale = np.clip(scale * np.exp(dt * update[6]), .82, 1.15)
        beta = beta.copy()
        beta[:nd] = np.clip(beta[:nd] + dt * update[7:], -3, 3)
        if np.linalg.norm(update[:3]) < .001 and np.linalg.norm(update[7:]) < .002: break
    return shift, R, scale, beta


def fit(path, out):
    now = time.perf_counter()
    x, y, sp, view, meta = get_maps(path)
    data = make_cloud(x, y, sp, view, meta)
    pts, nn, tree, start = data
    subset = np.arange(0, len(fit_id), 3)
    init = []
    for pitch in (-15., 0., 15.):
        pars = (start.copy(), Rotation.from_euler('x', pitch, degrees=True).as_matrix(), .96, np.zeros(170))
        pars = optimize(data, pars, 16, 0, 6., 0., .82, subset)
        q = evaluate(T[fit_id], *pars[:3])
        dist = tree.query(q, distance_upper_bound=9)[0]
        ok = (q[:, 1] > meta['fov'][0] + 2) & (q[:, 1] < meta['fov'][1] - 2)
        score = np.mean(np.minimum(dist[ok], 7.)**1.35)
        init.append((score, pars))
    scores = [a[0] for a in init]
    pars = init[np.argmin(scores)][1]
    pre = evaluate(T, *pars[:3])
    for it, nd, rob, reg in [(12, 20, 4., 28.), (12, 75, 2.7, 11.), (15, 170, 1.8, 4.), (10, 170, 1.25, 2.)]:
        pars = optimize(data, pars, it, nd, rob, reg, .78)
    tr, R, s, b = pars
    result = evaluate(shape(b), tr, R, s)
    report = []
    for p in [pre, result]:
        q = p[face]
        q = q[inside(q, meta['fov'])]
        dist = tree.query(q)[0]
        report.extend(np.percentile(dist, [50, 90]).round(2))
    np.savez(out,
             path_id=path.stem,
             pre=pre,
             result=result,
             tr=tr,
             R=R,
             scale=s,
             beta=b,
             meta=json.dumps(meta),
             scores=scores)
    return [
        path.stem, 'rough pre/post', *map(float, report), 'scale',
        round(float(s), 3), 'rot',
        Rotation.from_matrix(R).as_euler('xyz', degrees=True).round(1).tolist(), 'maxbeta',
        round(float(np.max(np.abs(b))), 2), 'seconds',
        round(time.perf_counter() - now, 1)
    ]
