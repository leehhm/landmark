"""Local H-patch subdivision and constrained H0 updates adapted for a new scan.

Each run derives material coordinates and closest-point targets before refinement.
Old vertex positions stay fixed. New samples in a split inherit their parent face.
"""
import numpy as np
from scipy.sparse import csr_matrix, diags
import evaluate as ev
import headlib as h

F, G = h.F, h.G
norm = ev.lengths


def combo(v, t, b):
    return np.einsum('ij,ijk->ik', b, v[t])


def mat(T, B, n):
    a = csr_matrix((B.ravel().copy(), T.ravel().copy(), np.arange(0, T.size + 1, 3)), shape=(len(T), n))
    a.sum_duplicates()
    a.eliminate_zeros()
    return a


def split(m, high, n):
    # Work on latest children so topology refinement exactly reproduces the old geometry.
    z = m['vertices_mm']
    mesh = m['faces']
    if n == 1: high = high & False
    cuts = np.unique(np.sort(mesh[high][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0)
    ids = {}
    size = len(z)
    for a, b in cuts.tolist():
        chain = [a, *range(size, size + n - 1), b]
        size += n - 1
        ids[a, b] = chain
        ids[b, a] = chain[::-1]
    I = np.eye(3)
    corners = []
    parents = []
    bases = []
    for p, (a, b, c) in enumerate(mesh.tolist()):
        pairs = ((a, b), (b, c), (c, a))
        if not high[p]:
            if all(e not in ids for e in pairs):
                corners.append([a, b, c])
                parents.append(p)
                bases.append(I)
                continue
            path = []
            for j, e in enumerate(pairs):
                chain = ids.get(e, e)
                for i, k in enumerate(chain[:-1]):
                    s = i / (len(chain) - 1)
                    path.append((k, I[j] * (1 - s) + I[(j + 1) % 3] * s))
            for i, (idx, w) in enumerate(path):
                j, v = path[(i + 1) % len(path)]
                corners.append([idx, j, size])
                parents.append(p)
                bases.append([w, v, [1 / 3] * 3])
            size += 1
            continue
        grid = {}
        for i in range(n + 1):
            for j in range(n - i + 1):
                if j == 0: k = ids[a, b][i]
                elif i == 0: k = ids[a, c][j]
                elif i + j == n: k = ids[b, c][j]
                else:
                    k = size
                    size += 1
                grid[i, j] = (k, np.array([n - i - j, i, j]) / n)
        for i in range(n):
            for j in range(n - i):
                tris = [[(i, j), (i + 1, j), (i, j + 1)]]
                if i + j + 2 <= n: tris.append([(i + 1, j), (i + 1, j + 1), (i, j + 1)])
                for tri in tris:
                    k, w = zip(*(grid[t] for t in tri))
                    corners.append(k)
                    bases.append(w)
                    parents.append(p)
    M = np.asarray(corners, 'i4')
    p = np.asarray(parents, 'i4')
    B = np.asarray(bases)
    parent = m['parent'][p]
    C = B @ m['local_to_parent'][p]
    verts = np.zeros((size, 3))
    verts[M] = B @ z[mesh[p]]
    verts[:len(z)] = z
    np.testing.assert_allclose(verts[M], B @ z[mesh[p]], atol=1.e-10, rtol=0.)
    assert (np.linalg.det(C) > 0).all()
    assert np.allclose(np.bincount(parent, np.linalg.det(C)), 1)
    sel = h.surface[parent]
    uv = B[sel] @ m['uv'][np.cumsum(h.surface[m['parent']])[p[sel]] - 1]
    result = dict(m, faces=M, parent=parent, local_to_parent=C, vertices_mm=verts, render_faces=M[sel], uv=uv)
    return result


def map_samples(m, d):
    p = m['parent']
    par = d['par']
    w = d['w']
    ptr = np.searchsorted(p, np.arange(len(F) + 1))
    nw = w.copy()
    fid = ptr[par].copy()
    inv = np.linalg.inv(m['local_to_parent'])
    order = np.argsort(par)
    chosen = ptr[par]
    for j in np.flatnonzero(np.diff(ptr) > 1):
        l, r = np.searchsorted(par[order], [j, j + 1])
        indices = order[l:r]
        group = np.arange(ptr[j], ptr[j + 1])
        for k in range(0, len(indices), max(1, 200000 // len(group))):
            rows = indices[k:k + max(1, 200000 // len(group))]
            sub = w[rows] @ inv[group]
            pick = sub.min(2).argmax(0)
            fid[rows] = group[pick]
            nw[rows] = sub[pick, np.arange(len(rows))]
    ids = m['faces'][fid].copy()
    assert np.allclose(combo(m['local_to_parent'], fid, nw), w, rtol=0, atol=1.e-10)
    assert nw.min() > -1.e-9
    return ids, nw, fid


def quality(z, ref, f):
    a = ev.cross(ref, f)
    b = ev.cross(z, f)
    ar = norm(b) / norm(a)
    cs = ev.dot(a, b) / norm(a) / norm(b)
    c0 = ev.contacts(ref, f)
    c1 = ev.contacts(z, f)
    edges, count = np.unique(np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
                             axis=0,
                             return_counts=True)
    u, v = edges.T
    stretch = norm(z[u] - z[v]) / norm(ref[u] - ref[v])
    return dict(triangles=len(f),
                nonmanifold_edges=int(sum(count > 2)),
                open_edges=int(sum(count == 1)),
                min_area_mm2=norm(b).min() / 2,
                min_area_ratio=ar.min(),
                max_area_ratio=ar.max(),
                min_edge_ratio=stretch.min(),
                max_edge_ratio=stretch.max(),
                over_3fold_stretch=sum(stretch > 3),
                under_third_stretch=sum(stretch < 1 / 3),
                max_normal_angle_deg=np.rad2deg(np.arccos(np.clip(cs.min(), -1, 1))),
                min_cos=cs.min(),
                reversed_normals=int(sum(cs <= 0)),
                initial_intersection_pairs=len(c0),
                final_intersection_pairs=len(c1),
                new_intersection_pairs=len(c1 - c0))


def shape_metrics(x, z, ref, f):
    # Intrinsic singular values for each piecewise-affine surface map.
    def basis(v):
        e1 = v[f[:, 1]] - v[f[:, 0]]
        e2 = v[f[:, 2]] - v[f[:, 0]]
        a = norm(e1)
        b = ev.dot(e1, e2) / a
        c = norm(np.cross(e1, e2)) / a
        out = np.zeros((len(f), 2, 2))
        out[:, 0, 0] = a
        out[:, 0, 1] = b
        out[:, 1, 1] = c
        return out, a * c * .5

    src, A = basis(x)
    dst, B = basis(z)
    base, C = basis(ref)
    sv = np.linalg.svd(dst @ np.linalg.inv(src), compute_uv=False)
    rel = (sv[:, 0] > 1.5) | (sv[:, 1] < 1 / 1.5)

    def extreme(b):
        s = np.linalg.svd(b @ np.linalg.inv(base), compute_uv=False)
        return C[(s[:, 0] > 3) | (s[:, 1] < 1 / 3)].sum()

    return dict(max_principal=sv[:, 0].max(),
                min_principal=sv[:, 1].min(),
                area_before=A.sum(),
                area_after=B.sum(),
                high_strain_mm2=A[rel].sum(),
                over3_area_start=extreme(src),
                over3_area_final=extreme(dst))


names = [s for s in ev.REGION_LABELS if s.endswith('_region')]
labels = np.array([ev.REGION_LABELS[k] for k in names] + ['기타 얼굴'])


def define():
    group = np.full(len(h.T), len(names), int)
    for i, k in enumerate(names):
        group[G[k]] = i
    group[G['eye_exteriors'] & G['left']] = names.index('left_orbital_region')
    group[G['eye_exteriors'] & G['right']] = names.index('right_orbital_region')
    return group


group = define()


def groups_at(tri, bc):
    # Weighted majority with a deterministic single owner for every sample.
    g = group[tri]
    weights = np.stack([np.sum((g == g[:, i:i + 1]) * bc, 1) for i in range(3)], 1)
    return g[np.arange(len(tri)), np.argmax(weights, axis=1)]


class Domain:
    """Same local displacement, normal, strain and collision guards as the H0 stage."""

    def __init__(self, m, d, active, step):
        x = self.x = m['vertices_mm']
        f = self.f = m['faces']
        self.orig = len(h.T)
        self.active = active
        self.step = step
        fw = d['forward']
        t, b, r = d['t'], d['b'], d['err']
        self.touch = ff = f[active[f].any(1)]
        edges = np.unique(np.sort(ff[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), 1), axis=0)
        self.edge = edges
        u, w = edges.T
        self.edge1 = norm(x[u] - x[w])
        conn = csr_matrix((np.ones(len(u)), (u, w)), shape=(len(x), len(x)))
        conn = conn + conn.T
        self.S = diags(1. / np.maximum(conn.sum(1).A1, 1)) @ conn
        self.old = ev.contacts(x, f)

        self.area = ev.cross(x, ff)
        self.inv = 1 / norm(self.area)

        # Keep all affected samples. Each initially over-limit reverse match must
        # not become worse, even if the reference includes a fixture or the FOV edge.
        i = np.flatnonzero(active[t].any(1))
        self.A = mat(t[i], b[i], len(x))
        self.T = t[i]
        self.Y = d['target'][i]
        self.gg = d['groups'][i]
        self.forward = fw[i]
        self.ceiling = np.maximum(1., r[i] + 1.e-9)
        self.kcorner = np.full(len(x), 10.)
        np.minimum.at(self.kcorner, u, self.edge1)
        np.minimum.at(self.kcorner, w, self.edge1)
        self.weight = np.r_[np.full(self.orig, .5), np.ones(len(x) - self.orig)]
        self.edges_lower = .61 * self.edge1
        self.edges_upper = 1.62 * self.edge1

    def violations(self, z):
        bad = np.zeros(len(z), bool)
        bad[norm(z - self.x) > .54] = 1
        a = ev.cross(z, self.touch)
        ar = norm(a)
        ratio = ar * self.inv
        cos = ev.dot(self.area, a) * self.inv / np.maximum(1.e-16, ar)
        bad[self.touch[(ratio < .51) | (ratio > 1.96) | (cos < .60)]] = 1
        dl = norm(z[self.edge[:, 0]] - z[self.edge[:, 1]])
        bad[self.edge[(dl < self.edges_lower) | (dl > self.edges_upper)]] = 1
        return bad

    def measure(self, z, q):
        v = self.A @ z
        r = norm(v - self.Y)
        idx = np.flatnonzero(self.forward & (r > .715))
        near = np.zeros(len(r))
        delta = np.zeros_like(v)
        if len(idx):
            ans = q(v[idx])
            near[idx] = ans[:, 0]
            delta[idx] = ans[:, 2:5]
        return v, r, near, delta

    def project(self, z, dz, vals):
        v, r, ne, delta = vals
        mix = np.ones(len(z))
        mx = self.ceiling
        for j in range(80):
            new = z + mix[:, None] * dz
            fail = self.violations(new)
            diff = self.A @ new
            fixed = norm(diff - self.Y)
            rows = (fixed > mx)
            fail |= self.active & ((np.abs(new[:, 1]) > 71. - self.step / 2 + 1e-8) |
                                   (np.hypot(new[:, 0], new[:, 2]) > 86. + 1e-8))
            # Constraint to previous nearest coordinates suffices by projection.
            rows |= self.forward & (fixed > .9999) & (norm(diff - v - delta) > mx)
            fail[self.T[rows]] = 1
            if not fail.any():
                bad = ev.contacts(new, self.f) - self.old
                if not bad: return new, j
                fail[self.f[np.array(list(bad)).ravel()]] = 1
            mix[fail] *= .39
            mix[mix < .006] = 0
        return z, 80

    def run(self, y, ff):
        iterations, step, peak_w, near_w, smooth, anchor = 20, .05, .85, 1.85, .27, 0.
        x = self.x.copy()
        z = x.copy()
        A = self.A
        At = A.T.tocsr()
        fw = self.forward
        g = self.gg
        F = self.S
        self.weight[:self.orig] = anchor
        with ev.tree(y, ff) as q:
            for it in range(iterations):
                vals = self.measure(z, q)
                v, r, ne, delta = vals

                def drive(a, direction, all_forward):
                    w = np.zeros(len(a))
                    hi = np.ones(len(labels))
                    np.maximum.at(hi, g[fw], a[fw])
                    excess = np.maximum(a - .961, 0.)
                    w[fw] = np.exp(-np.abs(a[fw] - .995) / .175) * .14 + .05 * np.minimum(excess[fw], 1.)**2
                    w[fw] += peak_w * np.exp((a[fw] - hi[g[fw]]) / .077) * np.minimum(excess[fw], 1.)
                    if not all_forward: w[~fw] = 1.8 * ((a[~fw] > .96) & (a[~fw] < 2.))
                    return w[:, None] * direction * (np.clip(excess / np.maximum(a, 1.e-8), 0,
                                                             1))[:, None], w * (excess > 0)

                d1, w1 = drive(r, self.Y - v, False)
                d2, w2 = drive(ne, delta, True)
                base = (At @ (w1 + near_w * w2))
                dz = At @ (d1 + near_w * d2)
                dz = (dz + smooth * (F @ dz)) / (base + smooth * (F @ base) + .004)[:, None]
                travel = np.minimum(step * (1. - .61 * it / iterations), self.kcorner * .36 + .003)
                dz = dz + .22 * (F @ dz) + .18 * ((F @ (z - x)) - (z - x))
                dz = dz * (np.minimum(travel / np.maximum(norm(dz), 1.e-12), .74) * self.weight)[:, None]
                dz[~self.active] = 0.
                z, count = self.project(z, dz, vals)

                if count >= 80: break
        return z
