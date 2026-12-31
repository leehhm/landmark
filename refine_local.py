"""Optional H0-style local refinement on the current case's own surface grids."""
import argparse
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'engine'))
os.umask(0o077)
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np


def samples(v, f, r, y, g, h, ev, rm):
    # The surface comparison uses the same indexed input points before and
    # after patch refinement. Reverse ownership is fixed on the unmodified head.
    valid = r[f].all(1)
    clinical = valid & h.G['hockey_mask'][f].all(1)
    face_ids = np.flatnonzero(clinical)
    if not face_ids.size:
        raise ValueError('No central face triangles in the measured field')
    weights = np.array([[2, 2, 2], [4, 1, 1], [1, 4, 1], [1, 1, 4], [3, 3, 0], [0, 3, 3], [3, 0, 3]],
                       float) / 6
    par = np.repeat(face_ids, len(weights))
    b = np.tile(weights, (len(face_ids), 1))
    pos = rm.combo(v, f[par], b)
    with ev.tree(y, g) as q:
        match = q(pos)
    target = pos + match[:, 2:5]
    with ev.tree(v, f[valid]) as q:
        rev = q(y)
    rev_id = np.flatnonzero(valid)[rev[:, 1].astype(int)]
    take = clinical[rev_id]
    n = len(par)
    par = np.r_[par, rev_id[take]]
    b = np.vstack((b, rev[take, 5:]))
    pos = rm.combo(v, f[par], b)
    target = np.vstack((target, y[take]))
    d = dict(par=par,
             w=b,
             forward=np.arange(len(par)) < n,
             pos=pos,
             target=target,
             groups=rm.groups_at(f[par], b),
             err=ev.lengths(pos - target))
    return d, valid, clinical


def run(folder):
    os.environ.update(GNM_OUTPUT=str(folder), GNM_PHOTOS=str(folder / 'photos'))
    import headlib as h
    import evaluate as ev
    import remesh as rm
    dest = folder / 'local'
    if dest.exists():
        raise FileExistsError('The local/ result folder already exists. Keep it separate before another run.')
    with np.load(folder / 'model.npz') as data:
        v, f, r = data['vertices_mm'], data['faces'], data['gnm_roi']
        assert np.array_equal(f, h.F) and v.shape == h.T.shape
        assert np.array_equal(h.faces, data['render_faces']) and np.allclose(data['uv'], h.uv)
    with np.load(folder / 'surface6.npz') as ct:
        y, g, step = ct['vertices_mm'], ct['faces'], float(ct['spacing'])
    ev._safe(v, f)
    ev._safe(y, g)
    print('Freezing the forward and reverse correspondences', flush=True)
    d, valid, clinical = samples(v, f, r, y, g, h, ev, rm)
    fw = d['forward']
    high = np.zeros(len(f), bool)
    high[d['par'][fw & (d['err'] > .982)]] = True
    # Avoid cutting triangles that already intersect, and their neighbours.
    old = ev.contacts(v, f)
    if old:
        touched = np.unique(f[np.array(list(old)).ravel()])
        high &= ~np.isin(f, touched).any(1)
    base = dict(vertices_mm=v,
                faces=f,
                parent=np.arange(len(f)),
                local_to_parent=np.broadcast_to(np.eye(3), (len(f), 3, 3)),
                uv=h.uv)
    m = rm.split(base, high, 2)
    x, tri, par = m['vertices_mm'], m['faces'], m['parent']
    t, b, _ = rm.map_samples(m, d)
    d.update(t=t, b=b)
    np.testing.assert_allclose(rm.combo(x, t, b), d['pos'], atol=1e-9, rtol=0.)
    # New vertices shared with an out-of-scope triangle remain immobile.
    active = np.arange(len(x)) >= len(v)
    active[tri[~clinical[par]]] = False
    eligible = np.zeros(len(x), bool)
    eligible[t[fw & (d['err'] > .96)]] = True
    eligible[tri[eligible[tri].any(1)]] = True
    active &= eligible
    print(f'Refining {high.sum()} parent triangles, {active.sum()} movable vertices', flush=True)
    z = x.copy()
    if active.any():
        z = rm.Domain(m, d, active, step).run(y, g)
    assert np.array_equal(z[~active], x[~active]) and np.isfinite(z).all()
    before = ev.contacts(x, tri)
    inherited = {tuple(sorted((int(par[i]), int(par[j])))) for i, j in before}
    allowed = {tuple(sorted(pair)) for pair in old}
    if inherited - allowed:
        raise ArithmeticError('Subdivision introduced an intersection')
    quality = rm.quality(z, x, tri)
    if quality['reversed_normals'] or quality['new_intersection_pairs']:
        raise ArithmeticError('Rejected unsafe patch geometry')
    quality.update(rm.shape_metrics(x, z, x, tri))
    pos = rm.combo(z, t, b)
    fixed = ev.lengths(pos - d['target'])
    assert np.all(fixed <= np.maximum(1., d['err']) + 1e-7)
    near = np.empty(len(pos))
    with ev.tree(y, g) as q:
        near[fw] = q(pos[fw])[:, 0]
    with ev.tree(z, tri[valid[par]]) as q:
        near[~fw] = q(d['target'][~fw])[:, 0]
    assert np.all(near <= fixed + 1e-7)
    rows = []
    for idx, label in enumerate(['얼굴 중심부 전체', *rm.labels]):
        in_region = np.ones(len(pos), bool) if not idx else d['groups'] == idx - 1
        for direction, keep in [('gnm_to_ct', fw), ('ct_to_gnm', ~fw)]:
            for metric, value in [('before', d['err']), ('fixed_after', fixed), ('nearest_after', near)]:
                rows.append(
                    dict(region=label,
                         direction=direction,
                         metric=metric,
                         **ev.stats(value[keep & in_region])))
    dest.mkdir(mode=0o700)
    np.savez_compressed(dest / 'model.npz',
                        vertices_mm=z,
                        faces=tri,
                        render_faces=m['render_faces'],
                        uv=m['uv'],
                        parent=par,
                        local_to_parent=m['local_to_parent'],
                        landmarks68_mm=h.landmarks(z),
                        original_vertex_count=len(v),
                        updated=ev.lengths(z - x) > 1e-10)
    with (dest / 'head_mm.obj').open('w', encoding='ascii') as stream:
        np.savetxt(stream, z, fmt='v %.9f %.9f %.9f')
        np.savetxt(stream, tri + 1, fmt='f %d %d %d')
    if (folder / 'texture.jpg').is_file():
        import texture
        faces, uv = m['render_faces'], m['uv']
        binary, _ = texture.glb(z, h.normals(z, faces), (folder / 'texture.jpg').read_bytes(), faces, uv)
        (dest / 'head.glb').write_bytes(binary)
        texture.verify('local', faces, uv, local=True)
    h.writecsv(dest / 'regions.csv', rows)
    h.savejson(
        dest / 'checks.json',
        dict(method='portable H0, same-scan, in-sample',
             original_vertices=len(v),
             added_vertices=len(z) - len(v),
             moved=int((ev.lengths(z - x) > 1e-10).sum()),
             max_move_mm=ev.lengths(z - x).max(),
             original_vertices_fixed=True,
             quality=quality))
    print('Finished. In-sample comparison:', dest / 'regions.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Output directory from run.py')
    a = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O. Geometry checks require assertions.')
    run(a.run.expanduser().resolve())
