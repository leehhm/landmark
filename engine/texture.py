"""Bake registered photos to GNM's UV atlas, without adjusting the 3D fit.

Run after model.npz, cameras.npz, photo_inputs and photo_matte. The JPEG,
GLB and NPZ are private, identifiable artifacts. coverage.png is a binary
sampling map in UV space, not a geometric error or a CT visibility metric.
The support fraction includes eye shells; see skin_texel_pct for skin only.
"""
import hashlib
from io import BytesIO
import json
import struct
from PIL import Image, ImageOps
from scipy.spatial import cKDTree

from headlib import (PHOTOS, OUT, T, G, eye, ear, faces, uv, np, cv2, ndi, normals, unit, raster, sample,
                     proj, center, zbuf, pose_angle, stable, savejson)

W, H = 2304, 1536
CHUNK = 120000


def interpolate(vertex_data):
    """Evaluate per-vertex attributes on shared UV samples without a large gather."""
    result = np.zeros((len(TRI), vertex_data.shape[-1]), 'f4')
    for i in range(3):
        result += vertex_data[TRI[:, i]].astype('f4') * BARY[:, i, None]
    return result


def atlas():
    # Initialize once before baking or verifying the UV texture.
    global TRI, BARY, CO, HALO, NEAR, BALL, EAR, ANATOMY, INDEX, UV_COUNTS, FRONT
    index, b, _ = raster(uv * [W, H] - .5, np.ones(faces.shape), W, H)
    mask = index >= 0
    CO = np.flatnonzero(mask).astype('i4')
    INDEX = index[mask]
    TRI = faces[INDEX]
    BARY = b[mask]
    UV_COUNTS = np.bincount(INDEX, minlength=len(faces))
    # Keep the halo outside the triangle counts. It only prevents dark seams
    # when bilinear lookup/mipmapping accesses an adjacent empty texel.
    dis, nearest = ndi.distance_transform_edt(~mask, return_indices=True)
    halo = (dis > 0) & (dis <= 13)
    HALO = np.flatnonzero(halo)
    NEAR = nearest[0, halo] * W + nearest[1, halo]
    BALL = eye[TRI[:, 0]]
    EAR = (ear[TRI] * BARY).sum(1) > .5
    ANATOMY = interpolate(T)
    # Prefer the same frontal camera on the eyes, nose and lips across seams.
    x, y, z = ANATOMY.T
    FRONT = (stable((z - 73) / 23) * stable((y - 193) / 24) * stable((341 - y) / 23) * stable(
        (67 - np.abs(x)) / 18)).astype('f4')


def texture_image(values):
    out = np.zeros((W * H, ) + values.shape[1:], 'u1')
    out[CO] = values
    out[HALO] = out[NEAR]
    return Image.fromarray(out.reshape((H, W) + values.shape[1:]))


def native_image(path, photo):
    # RGB landmarks/cameras were estimated on a quarter-scale, EXIF-rotated frame.
    data = path.read_bytes()
    if hashlib.sha256(data).digest() != photo['source_sha256'].tobytes():
        raise ValueError('Source JPEG differs from the camera-fit source')
    with Image.open(BytesIO(data)) as orig:
        im = ImageOps.exif_transpose(orig).convert('RGB')
        if im.size != (4480, 6720):
            raise ValueError('Unexpected original camera resolution')
        return np.asarray(im)


def collect(path, j, f, v, xyz, n, p, warp, angle, frontal):
    # Test visibility at the original projection; only then apply the local 2D
    # photo alignment. The warp does not modify geometric/CT distance metrics.
    with np.load(path / 'photos' / f'{j:02d}.npz') as obs:
        conf, labels = obs['confidence'], obs['labels']
        orig = native_image(f, obs)
    with Image.open(path / 'photos' / 'matte' / f'{j:02d}.png') as im:
        matte = np.asarray(im)
    edge = cv2.distanceTransform(matte, cv2.DIST_L2, 5)
    buf = zbuf(v, p)[2]
    inc = (unit(center(p).astype('f4') - xyz) * n).sum(1)
    candidates = (inc > .105)
    if not frontal:
        candidates &= ~BALL  # keep only one pose/gaze for the eye shells
    ids = np.flatnonzero(candidates)
    uvp, dep = proj(xyz[ids], p)
    dz = sample(buf, uvp, cv2.INTER_NEAREST, border=1e5) - dep
    keep = np.abs(dz) < .85
    ids, pix = ids[keep], uvp[keep]
    moved = pix + sample(warp, (pix + .5) * .25 - .5)
    margin = sample(edge, moved)
    lab = sample(labels, moved, cv2.INTER_NEAREST)
    keep = (margin >= 2.5) & (lab != 3)
    # Allow dark crown/hair-band pixels recovered from the backdrop matte.
    # Avoid projecting headwear or neighboring faces onto central facial skin.
    keep &= ((FRONT[ids] < .8) | np.isin(lab, [2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]))
    if not frontal:
        keep &= ~((FRONT[ids] > .7) & np.isin(lab, [8, 9]))
    ids, q, lab = ids[keep], moved[keep], lab[keep]
    rgb = sample(orig, (q + .5) * 4 - .5, cv2.INTER_CUBIC).astype('f4')
    confq = sample(conf, q)
    weight = inc[ids]**4 * np.clip(margin[keep] / 13., .06, 1.) * (.45 + .55 * confq)
    if frontal:
        weight *= 1.65 + 8 * FRONT[ids]
    else:
        weight *= (1. - .76 * FRONT[ids])
        if abs(angle[1]) > 27:
            weight *= .72
        if abs(angle[0]) > 62:
            weight[EAR[ids]] *= 4
    return ids, rgb, weight, lab


def fill_missing(direct, xyz, color, best_lab):
    """Interpolate near holes locally; farther away use a smooth color prior.

    Never copy an iris to the hidden side of the globe. None of these inferred
    colors turn on the direct-observation flag.
    """
    seen = np.flatnonzero(direct & ~BALL)
    if not len(seen):
        raise ValueError('No visible skin')
    skin = seen[best_lab[seen] == 2]
    hair = seen[np.isin(best_lab[seen], [14, 16])]
    skin_color = np.median(color[skin if len(skin) else seen], axis=0)
    hair_color = np.median(color[hair], axis=0) if len(hair) else skin_color
    support = seen[::3]
    if len(support) < 18:
        raise ValueError('Insufficient RGB samples to interpolate surface colors')
    tree = cKDTree(xyz[support])
    gap = np.flatnonzero(~direct & ~BALL)
    for start in range(0, len(gap), CHUNK):
        h = gap[start:start + CHUNK]
        dist, idx = tree.query(xyz[h], k=18)
        w = 1 / (.075 + dist**2)
        local = (color[support[idx]] * w[..., None]).sum(1) / w.sum(1)[:, None]
        _, y, z = ANATOMY[h].T
        crown = np.maximum(stable((y - 339.) / 33.), stable((31. - z) / 32.) * stable((y - 199.) / 42.))
        prior = skin_color + (hair_color - skin_color) * crown[:, None]
        # Transition from neighboring observations to neutral skin/hair over 2-25 mm.
        color[h] = local + stable((dist[:, 0] - 2.) / 23.)[:, None] * (prior - local)
    for name in ['left', 'right']:
        sphere = BALL & G[name][TRI[:, 0]]
        seen = np.flatnonzero(sphere & direct)
        gap = np.flatnonzero(sphere & ~direct)
        if len(seen) < 8:
            color[gap] = skin_color
            continue
        intensity = color[seen].mean(1)
        base = np.median(color[seen[intensity >= np.percentile(intensity, 75)]], axis=0)
        color[gap] = base
        tree = cKDTree(xyz[seen])
        for start in range(0, len(gap), CHUNK):
            h = gap[start:start + CHUNK]
            dist, idx = tree.query(xyz[h], k=1, distance_upper_bound=1.6)
            valid = np.isfinite(dist)
            color[h[valid]] += (color[seen[idx[valid]]] - base) * stable(1 - dist[valid] / 1.6)[:, None]
    return len(hair) >= 100


def glb(vertices, normal, jpeg, faces=faces, uv=uv):
    # glTF uses Y up, metres, CCW triangle winding and UV origin at top-left.
    # Split vertices only at UV seams and preserve the geometric normals.
    table, inverse = np.unique(np.column_stack((faces.ravel(), uv.reshape(-1, 2))),
                               axis=0,
                               return_inverse=True)
    ix = table[:, 0].astype(int)
    pos = (vertices[ix] / 1000.).astype('<f4')
    tex = table[:, 1:].astype('<f4')
    nor = normal[ix].astype('<f4')
    index_type = 5123 if len(table) <= 65535 else 5125
    indices = inverse.ravel().astype('<u2' if index_type == 5123 else '<u4')
    if not np.all(ix[indices].reshape(-1, 3) == faces):
        raise ValueError('Inconsistent GLB vertex index')
    if not np.allclose(np.linalg.norm(nor, axis=1), 1, atol=1e-4):
        raise ValueError('Invalid normals')
    blob = bytearray()
    views = []
    access = []
    for arr, kind, dim, target in [(pos, 5126, 'VEC3', 34962), (nor, 5126, 'VEC3', 34962),
                                   (tex, 5126, 'VEC2', 34962), (indices, index_type, 'SCALAR', 34963)]:
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=arr.nbytes, target=target))
        access.append(dict(bufferView=len(views) - 1, componentType=kind, count=len(arr), type=dim))
        blob.extend(arr.tobytes())
        blob.extend(b'\0' * (-len(blob) % 4))
    access[0].update(min=pos.min(0).tolist(), max=pos.max(0).tolist())
    views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(jpeg)))
    blob.extend(jpeg)
    blob.extend(b'\0' * (-len(blob) % 4))
    primitive = dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2), indices=3, material=0)
    mat = dict(baseColorTexture=dict(index=0), metallicFactor=0., roughnessFactor=.85)
    doc = dict(asset=dict(version='2.0'),
               scene=0,
               scenes=[dict(nodes=[0])],
               nodes=[dict(mesh=0, name='GNM full head')],
               meshes=[dict(primitives=[primitive])],
               buffers=[dict(byteLength=len(blob))],
               bufferViews=views,
               accessors=access,
               images=[dict(bufferView=4, mimeType='image/jpeg')],
               textures=[dict(source=0)],
               materials=[dict(pbrMetallicRoughness=mat, doubleSided=True)])
    meta = json.dumps(doc, separators=(',', ':'), allow_nan=False).encode()
    meta += b' ' * (-len(meta) % 4)
    data = (struct.pack('<4sII', b'glTF', 2, 28 + len(meta) + len(blob)) +
            struct.pack('<I4s', len(meta), b'JSON') + meta + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    return data, len(table)


def bake(case, probe=False):
    path = OUT / case
    files = sorted(f for f in PHOTOS.iterdir() if f.is_file() and f.suffix.lower() in ('.jpg', '.jpeg'))
    params = np.load(path / 'cameras.npz')
    cams, warps = params['params'], params['warps']
    if len(files) != len(cams) or len(warps) != len(cams):
        raise ValueError('Number of cameras differs from photos')
    v = np.load(path / ('refined.npz' if probe else 'model.npz'))['vertices_mm']
    if v.shape != T.shape or not np.isfinite(v).all():
        raise ValueError('Invalid full head vertex array')
    R = np.load(path / 'initial.npz')['R']
    ang = np.array([pose_angle(p, R) for p in cams])
    order = np.argsort(np.linalg.norm(ang[:, :2], axis=1))
    normal = normals(v)
    xyz, n = interpolate(v), unit(interpolate(normal))
    colors = np.zeros_like(xyz)
    weight = np.zeros(len(TRI), 'f4')
    best = np.zeros_like(weight)
    winner = np.full(len(TRI), 255, 'u1')
    best_lab = np.zeros_like(winner)
    views = []
    for j in order:
        s, rgb, wt, lab = collect(path, j, files[j], v, xyz, n, cams[j], warps[j], ang[j], j == order[0])
        valid = (weight[s] > .045) & (wt > .025) & (lab == 2) & (best_lab[s] == 2) & np.all(
            (rgb > 40) & (rgb < 236), 1)
        gain = np.ones(3, 'f4')
        if valid.sum() > 500:
            b = s[valid]
            ratio = (colors[b] / weight[b, None] + 1.) / (rgb[valid] + 1.)
            gain = np.clip(np.median(ratio, axis=0), .9, 1.10)
            rgb *= gain
        colors[s] += rgb * wt[:, None]
        weight[s] += wt
        win = wt > best[s]
        winner[s[win]] = j
        best_lab[s[win]] = lab[win]
        best[s[win]] = wt[win]
        views.append(dict(photo=int(j), sampled_texels=len(s), gain=gain.tolist()))
    direct = weight > 0
    colors[direct] /= weight[direct, None]
    for item in views:
        item['dominant_texels'] = int((winner == item['photo']).sum())
    hair_support = fill_missing(direct, xyz, colors, best_lab)
    if not np.isfinite(colors).all():
        raise ValueError('Non-finite RGB')
    img = texture_image(np.clip(np.rint(colors), 0, 255).astype('u1'))
    cov = texture_image(direct.astype('u1') * 255)
    jpeg = BytesIO()
    img.save(jpeg, format='JPEG', quality=96, subsampling=0)
    glb_data, count = glb(v, normal, jpeg.getvalue())
    a, b, c = v[faces].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) * .5
    skin = ~eye[faces[:, 0]]
    fraction = np.bincount(INDEX[direct], minlength=len(faces)) / np.maximum(1, UV_COUNTS)
    flags = []
    if not hair_support:
        flags.append('sparse_hair_color_support')
    if min(r['sampled_texels'] for r in views) < 5000:
        flags.append('weak_view_support')

    def pct(region):
        return round(100 * float(direct[region].mean()), 3)

    stats = dict(
        atlas_wh=[W, H],
        texels=len(TRI),
        direct_texels=int(direct.sum()),
        direct_texel_pct=round(100 * float(direct.mean()), 3),
        skin_texel_pct=pct(~BALL),
        ears_texel_pct=pct(EAR),
        eye_shell_pct=pct(BALL),
        visible_face_region_pct=pct((FRONT > .7) & ~BALL),
        crown_texel_pct=pct(ANATOMY[:, 1] > 360),
        posterior_texel_pct=pct(ANATOMY[:, 2] < -20),
        estimated_direct_skin_area_pct=round(100 * float(np.average(fraction[skin], weights=areas[skin])), 3),
        uv_unsampled_skin_triangles=int((skin & (UV_COUNTS == 0)).sum()),
        glb_split_vertices=count,
        triangles=len(faces),
        units='metres',
        up='+Y',
        frontal_index=int(order[0]),
        views=views,
        review_flags=flags,
        scope=
        'UV percentages exclude padding. Direct means registered RGB sampled after visibility and matte tests. Eye shells include the hidden back. Skin excludes eye shells and includes textured hair and neck. Colors without support are interpolated or estimated. This is not CT coverage or a measurement of scalp position.'
    )
    if not probe:
        (path / 'texture.jpg').write_bytes(jpeg.getvalue())
        cov.save(path / 'coverage.png')
        (path / 'head.glb').write_bytes(glb_data)
        savejson(path / 'texture_checks.json', stats)
    return case, [
        stats[k] for k in ('direct_texel_pct', 'skin_texel_pct', 'ears_texel_pct', 'visible_face_region_pct',
                           'estimated_direct_skin_area_pct')
    ], flags


def verify(case, faces=faces, uv=uv, local=False):
    """Re-read the standalone GLB and check every triangle against model.npz."""
    path = OUT / case
    raw = (path / 'head.glb').read_bytes()
    assert struct.unpack_from('<4sII', raw) == (b'glTF', 2, len(raw))
    size, kind = struct.unpack_from('<I4s', raw, 12)
    assert kind == b'JSON' and size % 4 == 0
    doc = json.loads(raw[20:20 + size])
    blob = raw[28 + size:]
    assert struct.unpack_from('<I4s', raw, 20 + size) == (len(blob), b'BIN\x00')
    assert doc['buffers'] == [dict(byteLength=len(blob))]

    def view(i):
        record = doc['bufferViews'][i]
        offset, n = record['byteOffset'], record['byteLength']
        assert offset % 4 == 0 and offset + n <= len(blob)
        return blob[offset:offset + n]

    def attribute(i):
        a = doc['accessors'][i]
        dtype = {5126: '<f4', 5123: '<u2', 5125: '<u4'}[a['componentType']]
        return np.frombuffer(view(a['bufferView']), dtype).reshape(a['count'], -1)

    prim = doc['meshes'][0]['primitives'][0]
    pos, nor, tex = [attribute(prim['attributes'][k]) for k in ('POSITION', 'NORMAL', 'TEXCOORD_0')]
    ix = attribute(prim['indices']).reshape(-1, 3)
    assert np.allclose(np.linalg.norm(nor, axis=1), 1., atol=1e-5)
    assert np.allclose(tex[ix], uv, atol=1.e-7, rtol=0.)
    v = np.load(path / 'model.npz')['vertices_mm']
    error = np.max(np.linalg.norm(1000. * pos[ix].astype(float) - v[faces], axis=2))
    assert error < .00003
    if local:
        assert view(doc["images"][0]["bufferView"]) == (path.parent / "texture.jpg").read_bytes()
        return case, "OK", float(error)
    assert view(doc['images'][0]['bufferView']) == (path / 'texture.jpg').read_bytes()
    with Image.open(path / 'texture.jpg') as im:
        assert im.size == (W, H) and im.mode == 'RGB'
        im.load()
    stats = json.loads((path / 'texture_checks.json').read_text())
    with Image.open(path / 'coverage.png') as im:
        assert im.size == (W, H) and im.mode == 'L'
        coverage = np.asarray(im)
    assert ((coverage == 0) | (coverage == 255)).all()
    assert np.sum(coverage.ravel()[CO] > 0) == stats['direct_texels']
    assert sum(a['dominant_texels'] for a in stats['views']) == stats['direct_texels']
    return case, 'OK', float(error)
