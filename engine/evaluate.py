"""Surface fitting and independent numerical residual checks in GNM-aligned CT mm.

The target is the fixed CT surface used to fit the shape. These are in-sample
geometry residuals. They cannot establish anatomical correctness or the depth
of unobserved hair. The original comparison mask is fixed before refinement.
"""
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager
import os, tempfile, subprocess, ctypes as ct, csv, json
import numpy as np
from gnm_weights import open_head
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
SAT = HERE / 'collision.cpp'


@lru_cache(None)
def masks():
    with open_head() as d:
        return {str(n): v > 0 for n, v in zip(d['vertex_group_names'], d['vertex_groups'])}


@lru_cache(None)
def library():
    # Compile the exact-distance BVH and the existing nonadjacent-face SAT.
    with tempfile.TemporaryDirectory(prefix='ct_evaluate_') as temp:
        binpath = Path(temp) / 'eval.so'
        subprocess.run([
            'g++', '-O3', '-std=c++17', '-fPIC', '-fopenmp', '-shared',
            str(HERE / 'eval_bvh.cpp'),
            str(SAT), '-o',
            str(binpath)
        ],
                       check=True)
        lib = ct.CDLL(str(binpath))
    p, i = ct.c_void_p, ct.c_int
    for name, args, result in [('ev_build', [p, p, i], p), ('ev_query', [p, i, p, p], None),
                               ('ev_destroy', [p], None), ('intersections', [p, p, i, p, i], i)]:
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = result
    return lib


def _safe(v, f):
    if not (v.ndim == 2 and v.shape[1] == 3 and f.ndim == 2 and f.shape[1] == 3 and len(f) > 0
            and f.min() >= 0 and f.max() < len(v)):
        raise ValueError("Invalid mesh or empty comparison ROI")
    if not np.all(np.isfinite(v)) and not np.all(np.isfinite(v[np.unique(f)])):
        raise ValueError("Missing geometry on referenced triangle")


@contextmanager
def tree(vertices, faces):
    """Yield a callable returning [distance,triangle,dX,dY,dZ,w0,w1,w2] for each input point."""
    v = np.ascontiguousarray(vertices, 'f8')
    f = np.ascontiguousarray(faces, 'i4')
    _safe(v, f)
    lib = library()
    ptr = lib.ev_build(v.ctypes.data, f.ctypes.data, len(f))
    if not ptr: raise MemoryError('BVH allocation failed')

    def closest(points):
        if ptr is None: raise RuntimeError('Cannot query a closed surface index')
        q = np.ascontiguousarray(points, 'f8')
        if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all(): raise ValueError('Invalid query')
        result = np.empty((len(q), 8), 'f8')
        lib.ev_query(ptr, len(q), q.ctypes.data, result.ctypes.data)
        if not np.isfinite(result).all() or (result[:, 1] < 0).any():
            raise ArithmeticError('Missing closest point')
        return result

    try:
        yield closest
    finally:
        lib.ev_destroy(ptr)
        ptr = None


def contacts(vertices, faces):
    v = np.ascontiguousarray(vertices, 'f8')
    f = np.ascontiguousarray(faces, 'i4')
    _safe(v, f)
    pairs = np.empty((100000, 2), 'i4')
    n = library().intersections(v.ctypes.data, f.ctypes.data, len(f), pairs.ctypes.data, len(pairs))
    if n > len(pairs): raise ValueError("Too many intersecting faces")
    return set(map(tuple, pairs[:n]))


def ct_from_depth(depth, spacing):
    """Four independent view grids; original 1mm discontinuity cutoff, 4mm axial margin and 86mm radial FOV.

    depth must be a complete, regularly spaced acquisition as in volume.py.
    Grid sampling can repeatedly represent a patch visible to several views.
    """
    rows, n, cols = depth.shape
    step = float(spacing)
    if n != 4 or not np.isclose(rows * step, 150) or not np.isclose(cols * step, 180):
        raise ValueError('Expected complete four-view CBCT grids, no missing slices')
    w = (cols - 1) * step * .5
    h = (rows - 1) * step * .5
    x = np.arange(cols) * step - w
    y = np.arange(rows) * step - h
    verts = []
    faces = []
    off = 0
    for j in range(4):
        raw = depth[:, j, :]
        z = (w - step * raw if j in (0, 3) else step * raw - w).astype('f8')
        valid = np.isfinite(z) & (np.hypot(x[None, :], z) <= 86) & (np.abs(y[:, None]) <= h - 4)
        a = z[:-1, :-1]
        r = z[1:, 1:]
        shared = valid[:-1, :-1] & valid[1:, 1:]
        both = []
        for other, present, mid in ((z[:-1, 1:], valid[:-1, 1:], 1), (z[1:, :-1], valid[1:, :-1], cols)):
            span = np.maximum(np.maximum(a, r), other) - np.minimum(np.minimum(a, r), other)
            iy, ix = np.nonzero(shared & present & (span <= 1.))
            start = iy * cols + ix
            tri = np.column_stack((start, start + mid, start + cols + 1))
            if mid == cols: tri = tri[:, [0, 2, 1]]
            if j % 2: tri = tri[:, ::-1]
            both.append(tri)
        tris = np.concatenate(both).astype('i4')
        ii = np.unique(tris)
        lookup = np.full(rows * cols, -1, 'i4')
        lookup[ii] = np.arange(len(ii)) + off
        faces.append(lookup[tris])
        off += len(ii)
        iy, ix = np.divmod(ii, cols)
        verts.append(np.column_stack((x[ix], y[iy], z[iy, ix]) if j in (0, 3) else (z[iy,
                                                                                      ix], y[iy], -x[ix])))
    return np.concatenate(verts), np.concatenate(faces)


def gnm_mask(baseline, spacing):
    half = 75. - float(spacing) / 2. - 4.
    return masks()['skin_exterior'] & (np.abs(baseline[:, 1]) <= half) & (np.hypot(
        baseline[:, 0], baseline[:, 2]) <= 86.)


def lengths(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / np.maximum(lengths(v)[..., None], 1.e-15)


def dot(x, y):
    return np.einsum('...i,...i->...', x, y)


def cross(v, f):
    return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])


def normals(v, f):
    n = np.zeros_like(v)
    crosses = cross(v, f)
    for ids in f.T:
        np.add.at(n, ids, crosses)
    return unit(n)


def refine(baseline, faces, ct_vertices, ct_faces, gnm_roi, *, iterations=10):
    """Symmetric robust point-to-surface refinement at fixed GNM IDs.

    Smooth the displacement field, downweight opposing normals and distant
    reverse matches, and backtrack locally at large strain, flips or a new
    non-adjacent intersection. The evaluator separately keeps ALL residuals.
    """
    x = np.ascontiguousarray(baseline, 'f8')
    F = np.ascontiguousarray(faces, 'i4')
    y = np.ascontiguousarray(ct_vertices, 'f8')
    G = np.ascontiguousarray(ct_faces, 'i4')
    roi = np.asarray(gnm_roi, bool)
    R = F[roi[F].all(1)]
    _safe(x, F)
    _safe(y, G)
    idx = np.flatnonzero(roi)
    K = len(idx)
    start_area = cross(x, F)
    n0 = unit(start_area)
    area0 = lengths(start_area)
    initial = contacts(x, F)
    edges = np.unique(np.sort(np.vstack((F[:, :2], F[:, 1:], F[:, ::2])), axis=1), axis=0)
    edges = edges[roi[edges].any(1)]
    i, j = edges.T
    initial_edge = x[i] - x[j]
    length0 = lengths(initial_edge)
    wt = 1. / np.maximum(length0, .22)**2
    m = coo_matrix((np.r_[wt, wt], (np.r_[i, j], np.r_[j, i])), shape=(len(x), len(x))).tocsr()
    L = (diags(m.sum(axis=1).A1) - m).tocsr()[idx, :][:, idx]
    margin = np.minimum(86 - np.hypot(x[idx, 0], x[idx, 2]), 70.85 - np.abs(x[idx, 1]))
    penalty = .005 + .05 * np.maximum(1.25 / (np.maximum(margin, 0) + .4) - .5, 0)**2
    # Include all directions in the reverse term, decimated for fitting only.
    used = np.unique(G)
    step = max(1, len(used) // 42000)
    rank = np.full(len(x), -1, 'i4')
    rank[idx] = np.arange(K)

    def guard(v, delta):
        alpha = np.ones(len(x))
        for attempt in range(20):
            cand = v + delta * alpha[:, None]
            c = cross(cand, F)
            ratio = lengths(c) / np.maximum(1.e-20, area0)
            sign = dot(unit(c), n0)
            bad_face = (area0 > 1.e-12) & ((sign < .55) | (ratio < .38) | (ratio > 2.40))
            shear = lengths((cand[i] - cand[j]) - initial_edge) / np.maximum(length0, 1e-12)
            bad_edge = (length0 > 1.e-10) & (shear > .75)
            bad = np.zeros(len(x), bool)
            bad[F[bad_face]] = True
            bad[edges[bad_edge]] = True
            if bad.any() and attempt < 5:
                alpha[bad] *= .35
                continue
            hit = contacts(cand, F) - initial
            if hit: bad[F[np.unique(list(hit))]] = True
            if not bad.any(): return cand
            alpha[bad] *= .35
            if attempt >= 10: alpha[bad] = 0.
        return v

    v = x.copy()
    with tree(y, G) as nearest:
        before = nearest(x[idx])[:, 0]
        for t in range(iterations):
            u = min(1., t / 6)
            alpha = 2. * (.014**u)
            cap = min(6., 1.75 + t * .85)
            stop = used[(t % step)::step]
            q = v[idx]
            n = normals(v, F)[idx]
            out = nearest(q)
            d = out[:, 0]
            delta = out[:, 2:5]
            nn = unit(cross(y, G[out[:, 1].astype('i4')]))
            agreement = dot(n, nn)
            fw = np.clip((agreement + .2) / .85, .08, 1.) / (1 + (d / 5.)**2)
            fw *= 1. + u * np.minimum(2., np.maximum(d - .65, 0.)**.7)
            with tree(v, R) as query:
                back = query(y[stop])
            rev = rank[R[back[:, 1].astype('i4')]]
            bary = back[:, 5:]
            dst = -back[:, 2:5]
            # Avoid compensating a geometry mismatch by drifting along the tangent.
            axis = unit(np.einsum('ij,ijk->ik', bary, n[rev]))
            dst = .82 * axis * dot(dst, axis)[:, None] + .18 * dst
            bw = 1. / (1 + (back[:, 0] / (4.5 - 1.5 * u))**2)
            terms = coo_matrix(
                ((bary * bw[:, None]).ravel(), (rev.ravel(), np.repeat(np.arange(len(rev)), 3))),
                shape=(K, len(rev))).tocsr()
            wsum = terms.sum(axis=1).A1
            denom = np.maximum(wsum, 1.)
            reverse = terms @ dst / denom[:, None]
            weight = .45
            w = fw + weight * wsum / denom
            goal = w[:, None] * (q - x[idx]) + fw[:, None] * delta + weight * reverse
            proposal = spsolve((alpha * L + diags(w + penalty)).tocsc(), goal)
            proposal *= np.minimum(1., cap / np.maximum(lengths(proposal), 1.e-12))[:, None]
            requested = x[idx] + proposal
            requested[:, 1] = np.clip(requested[:, 1], np.minimum(-70.85, x[idx, 1]),
                                      np.maximum(70.85, x[idx, 1]))
            requested[:, ::2] *= np.minimum(1.,
                                            (86. - 1.e-8) / np.maximum(lengths(requested[:, ::2]), .1))[:,
                                                                                                        None]
            moves = np.zeros_like(x)
            moves[idx] = .88 * (requested - q)
            v = guard(v, moves)
        after = nearest(v[idx])[:, 0]
    final = contacts(v, F)
    c1 = cross(v, F)
    nz = area0 > 1.e-12
    area = lengths(c1[nz]) / area0[nz]
    report = dict(used_vertices=K,
                  steps=iterations,
                  changed=int((lengths(v - x) > 1.e-6).sum()),
                  max_move_mm=float(lengths(v - x).max()),
                  baseline_contacts=len(initial),
                  contacts=len(final),
                  new_intersections=len(final - initial),
                  min_area_ratio=float(area.min()),
                  max_area_ratio=float(area.max()),
                  min_normal_cosine=float(dot(n0[nz], unit(c1[nz])).min()),
                  mean_mm=[float(before.mean()), float(after.mean())],
                  max_mm=[float(before.max()), float(after.max())],
                  p95_mm=[float(np.percentile(before, 95)),
                          float(np.percentile(after, 95))],
                  within_1mm_pct=[float(np.mean(before <= 1) * 100),
                                  float(np.mean(after <= 1) * 100)])
    if report['new_intersections'] or report['min_normal_cosine'] < .54 or not np.array_equal(
            x[~roi], v[~roi]):
        raise ArithmeticError('Refinement geometry failed safety check')
    return v, report


REGION_LABELS = {
    'skin_exterior': '외부 피부 전체',
    'hockey_mask': '얼굴 중심부',
    'ears': '양쪽 귀',
    'ear_left': '왼쪽 귀',
    'ear_right': '오른쪽 귀',
    'forehead_region': '이마',
    'left_brow_region': '왼쪽 눈썹',
    'middle_brow_region': '미간',
    'right_brow_region': '오른쪽 눈썹',
    'left_temple_region': '왼쪽 관자놀이',
    'right_temple_region': '오른쪽 관자놀이',
    'left_orbital_region': '왼쪽 눈 주위',
    'right_orbital_region': '오른쪽 눈 주위',
    'left_zygomatic_region': '왼쪽 광대',
    'right_zygomatic_region': '오른쪽 광대',
    'nose_region': '코',
    'left_parotid_region': '왼쪽 귀밑',
    'right_parotid_region': '오른쪽 귀밑',
    'left_infraorbital_region': '왼쪽 눈 아래',
    'right_infraorbital_region': '오른쪽 눈 아래',
    'left_cheek_region': '왼쪽 볼',
    'right_cheek_region': '오른쪽 볼',
    'upper_lip_region': '윗입술',
    'lower_lip_region': '아랫입술',
    'chin_region': '턱',
    'upper_head': '이마 위 머리 표면',
    'remaining_skin': '기타 외부 피부',
}


def groups():
    m = masks()
    with open_head() as data:
        y = data['template_vertex_positions'][:, 1]
    others = m['skin_exterior'] & ~(m['hockey_mask'] | m['ears'])
    crown = others & (y > y[m['forehead_region']].max())
    d = {k: m[k] for k in REGION_LABELS if k in m}
    d.update(ear_left=m['ears'] & m['left'],
             ear_right=m['ears'] & m['right'],
             upper_head=crown,
             remaining_skin=others & ~crown)
    if any(k not in d for k in m if k.endswith('_region')): raise ValueError('Unaccounted face region')
    return d


def stats(values, weights=None):
    x = np.asarray(values, float)
    n = len(x)
    above = int((x > 1.).sum())
    result = dict(n=n, above_1mm=above, mean_mm=None, p95_mm=None, max_mm=None, within_1mm_pct=None)
    if not n: return result
    if not np.isfinite(x).all(): raise ValueError('Non-finite residual inside ROI')
    # Inverse empirical CDF, identical to earlier surface.csv even for non-area samples.
    if weights is None:
        index = (95 * n - 1) // 100
        p95 = np.partition(x, index)[index]
        avg = x.mean()
        pct = 100. * (n - above) / n
    else:
        if not np.all(weights > 0): raise ValueError('Degenerate evaluation triangle')
        order = np.argsort(x)
        w = weights / np.sum(weights)
        p95 = x[order[np.searchsorted(np.cumsum(w[order]), .95)]]
        avg = np.dot(x, w)
        pct = 100. * np.sum(w[x <= 1])
    result.update(mean_mm=float(avg), p95_mm=float(p95), max_mm=float(x.max()), within_1mm_pct=float(pct))
    return result


def boundary_diagnostics(ct_samples, queries, roi_faces, axial_limit_mm):
    """Describe reverse outliers without changing their values or membership.

    A boundary triangle touches at least one vertex on a degree-one edge in
    the fixed comparison mesh. This includes anatomical openings and the
    artificial border at the CT FOV limit. It does not identify an artifact.
    """
    edges = np.vstack((roi_faces[:, :2], roi_faces[:, 1:], roi_faces[:, ::2]))
    edges, n = np.unique(np.sort(edges, axis=1), return_counts=True, axis=0)
    bound = np.zeros(roi_faces.max() + 1, bool)
    bound[edges[n == 1]] = True
    touches = bound[roi_faces].any(axis=1)[queries[:, 1].astype('i4')]
    near = (np.hypot(ct_samples[:, 0], ct_samples[:, 2]) >= 86. - 2.) | (np.abs(ct_samples[:, 1])
                                                                         >= axial_limit_mm - 2.)
    distances = queries[:, 0]
    peak = distances.argmax()

    def count(mask):
        return {
            'n': int(mask.sum()),
            'ct_near_fov_n': int((near & mask).sum()),
            'gnm_boundary_triangle_n': int((touches & mask).sum()),
            'both_n': int((near & touches & mask).sum())
        }

    return {
        'direction':
        'ct_to_gnm',
        'ct_margin_width_mm':
        2.,
        'max_mm':
        float(distances[peak]),
        'max_ct_near_fov':
        bool(near[peak]),
        'max_gnm_boundary_triangle':
        bool(touches[peak]),
        'over_1mm':
        count(distances > 1.),
        'over_5mm':
        count(distances > 5.),
        'note':
        'All samples retained. A triangle can touch an anatomic opening or a cut edge. Counts do not establish the cause of a residual.',
    }


def evaluate(model,
             baseline,
             faces,
             ct_vertices,
             ct_faces,
             gnm_roi,
             outdir,
             *,
             model_source='model.npz',
             spacing=None):
    """Report fixed-baseline bidirectional sampled distances for a shared head mesh.

    CT faces are exactly those output by ct_from_depth(), or an equivalent pre-filtered mesh.
    All 17,821 model vertices must be in canonical GNM order and oriented CT millimetres.
    """
    outdir = Path(outdir)
    outdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    V = np.asarray(model, float)
    X = np.asarray(baseline, float)
    F = np.ascontiguousarray(faces, 'i4')
    Y = np.asarray(ct_vertices, float)
    G = np.ascontiguousarray(ct_faces, 'i4')
    r = np.asarray(gnm_roi, bool)
    _safe(X, F)
    _safe(V, F)
    _safe(Y, G)
    if X.shape != V.shape or r.shape != (len(X), ) or np.any(r & ~masks()['skin_exterior']):
        raise ValueError('Expected same shape and fixed external ROI')
    with open_head() as h:
        if not np.array_equal(h['triangles'], F): raise ValueError('GNM face topology or order changed')
    R = F[r[F].all(axis=1)]
    idx = np.flatnonzero(r)
    yu = np.unique(G)
    mid = np.array([[2, 2, 2], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float) / 6
    forms = [X, V]
    with tree(Y, G) as near:
        fwd = []
        area = []
        weights = []
        for Z in forms:
            fwd.append(near(Z[idx])[:, 0].copy())
            samples = np.einsum('ij,njk->nik', mid, Z[R]).reshape(-1, 3)
            area.append(near(samples)[:, 0].copy())
            weights.append(np.repeat(lengths(cross(Z, R)) / 8, 4))
    rev = []
    boundary = None
    for stage, Z in enumerate(forms):
        with tree(Z, R) as near:
            q = near(Y[yu])
            if stage == 0:
                # A CT sample always retains the same reference region. Barycentric
                # majority transfers the baseline vertex mask to each CT sample.
                ref_tri = R[q[:, 1].astype('i4')]
                ref_weights = q[:, 5:].copy()
            elif spacing is not None:
                boundary = boundary_diagnostics(Y[yu], q, R, 75. - float(spacing) / 2. - 4.)
            rev.append(q[:, 0].copy())
            del q
    regions = [[], []]
    rows = []
    all_groups = groups()
    for name, label in REGION_LABELS.items():
        region = all_groups[name]
        a = region[r]
        b = (region[R].astype('i1') @ mid.T).ravel() >= .5
        c = np.einsum('ij,ij->i', region[ref_tri], ref_weights) >= .5
        total = int(region.sum())
        observed = int(a.sum())
        for j, stage in enumerate(('baseline', 'registered')):
            metrics = {
                'gnm_to_ct': stats(fwd[j][a]),
                'ct_to_gnm': stats(rev[j][c]),
                'area_to_ct': stats(area[j][b], weights[j][b])
            }
            threshold = max((m['max_mm'] for m in metrics.values() if m['n']), default=None)
            status = ('above_1mm' if threshold is not None and threshold > 1 else 'no_ct' if threshold is None
                      else 'insufficient_support' if not all(m['n'] for m in metrics.values()) else
                      'partial_within_limit' if observed < total else 'within_sample_limit')
            base = dict(group=name,
                        label_ko=label,
                        n_total=total,
                        n_observed=observed,
                        coverage_pct=100. * observed / total if total else None,
                        status=status,
                        strict_max_mm=threshold)
            regions[j].append(dict(**base, **metrics))
            flat = {key + '_' + field: value for key, m in metrics.items() for field, value in m.items()}
            rows.append(dict(stage=stage, **base, **flat))
    summary = {
        'model_source':
        model_source,
        'strict_measured_status':
        'above_1mm' if regions[1][0]['strict_max_mm'] > 1 else 'within_sample_limit',
        'full_head_verified':
        False,
        'boundary_diagnostics':
        boundary,
        'limits': [
            'Distances are measured only on the fixed baseline CT overlap used for fitting.',
            'Coverage is the share of baseline GNM region vertices inside the comparison FOV. Some may lack a corresponding CT patch.',
            'Maximum is over evaluated samples only, not the continuous Hausdorff distance.',
            'CT samples on different views may represent the same surface.',
            'Reverse region names refer to the closest baseline GNM patch, not an independently annotated CT structure.',
            'No independent full-head measurement or clinical landmark truth is available.',
        ],
        'threshold_mm':
        1.,
        'gnm_comparison_faces':
        len(R),
        'ct_grid_faces':
        len(G),
        'ct_sample_count':
        len(yu),
        'gnm_roi_count':
        len(idx),
        'regions':
        regions[1],
        'regions_baseline':
        regions[0],
    }
    full = np.full(len(X), np.nan)
    full[r] = fwd[1]
    old = np.full(len(X), np.nan)
    old[r] = fwd[0]
    distances = outdir / 'distances.npz'
    tmp = distances.with_suffix('.part.npz')
    np.savez_compressed(tmp,
                        gnm_to_ct_mm=full,
                        baseline_gnm_to_ct_mm=old,
                        ct_indices=yu,
                        ct_to_gnm_mm=rev[1].astype('f4'),
                        baseline_ct_to_gnm_mm=rev[0].astype('f4'),
                        gnm_roi=r,
                        area_to_ct_mm=area[1].reshape(-1, 4),
                        baseline_area_to_ct_mm=area[0].reshape(-1, 4))
    tmp.replace(distances)
    with (outdir / 'regions.csv').open('w', encoding='utf-8-sig', newline='') as fh:
        out = csv.DictWriter(fh, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    dest = outdir / 'summary.json'
    tmp = dest.with_suffix('.part.json')
    tmp.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf8')
    tmp.replace(dest)
    return summary
