"""Display estimated angle-visible points; preserve all original predictions.

The supplied model's depth convention is unknown. Fit only its predicted XY to
a static 468-vertex average-face template and test template self-occlusion.
This is an assumed-topology visualization, not ground-truth visibility.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

TOPOLOGY = Path(__file__).with_name('canonical_face_model.obj')


def template():
    vertices, faces = [], []
    for line in TOPOLOGY.read_text().splitlines():
        if line.startswith('v '): vertices.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '): faces.append([int(x.split('/')[0])-1 for x in line.split()[1:]])
    v, f = np.array(vertices), np.array(faces, int)
    assert v.shape == (468, 3) and f.shape[1] == 3 and f.min() == 0 and f.max() == 467
    fn = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])
    n = np.zeros_like(v)
    for i in range(3): np.add.at(n, f[:, i], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    # Original canonical face has +z toward its frontal camera.
    if np.median(n[:, 2]) < 0: n = -n
    return v, f, n


def rotation(angles):
    yaw, pitch, roll = np.radians(angles)
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ ry @ rx


def project(v, parameters):
    camera = v @ rotation(parameters[:3]).T
    xy = camera[:, :2] * [1, -1] * np.exp(parameters[3]) + parameters[4:6]
    return camera, xy


def fit_pose(v, xy, name):
    # Requested direction is a coarse initialization/constraint, not measured pose.
    if 'left_profile' in name: angles, low, high = [-85, 0, 0], [-110, -30, -35], [-55, 30, 35]
    elif 'right_profile' in name: angles, low, high = [85, 0, 0], [55, -30, -35], [110, 30, 35]
    elif 'left_half' in name: angles, low, high = [-40, 0, 0], [-80, -30, -35], [-10, 30, 35]
    elif 'right_half' in name: angles, low, high = [40, 0, 0], [10, -30, -35], [80, 30, 35]
    elif name == 'up': angles, low, high = [0, -55, 0], [-30, -85, -35], [30, -15, 35]
    else: angles, low, high = [0, 0, 0], [-25, -30, -35], [25, 30, 35]
    p = np.r_[angles, 0., 0., 0.]
    _, initial = project(v, p)
    scale = np.clip(np.ptp(xy[:, 1])/np.ptp(initial[:, 1]), .005, .2)
    p[3] = np.log(scale)
    p[4:] = np.median(xy-initial*scale, axis=0)
    # Dense points determine an approximate viewing direction. Individual
    # correspondence residuals are robustly downweighted; raw third output unused.
    solution = least_squares(lambda q: (project(v, q)[1]-xy).ravel(), p,
                             bounds=(np.r_[low, np.log(.005), -1., -1.],
                                     np.r_[high, np.log(.2), 2., 2.]),
                             loss='soft_l1', f_scale=.012, max_nfev=250)
    camera, _ = project(v, solution.x)
    if not solution.success:
        raise RuntimeError("Pose fit did not converge")
    return camera, rotation(solution.x[:3])


def ray_occlusion(camera, faces):
    # No assumed metric scale for the model output: only template depth ordering.
    tri = camera[faces]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    u, v = b[:, :2]-a[:, :2], c[:, :2]-a[:, :2]
    det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    good = np.abs(det)>1e-10
    safe = np.where(good, det, 1.)
    tolerance = np.ptp(camera[:, 2])*1e-5
    blockers = np.full(468, -1, int)
    for i, point in enumerate(camera):
        q = point[:2]-a[:, :2]
        beta = (q[:, 0]*v[:, 1]-q[:, 1]*v[:, 0])/safe
        gamma = (u[:, 0]*q[:, 1]-u[:, 1]*q[:, 0])/safe
        inside = good & (beta>=-1e-8) & (gamma>=-1e-8) & (beta+gamma<=1+1e-8)
        inside &= ~np.any(faces==i, axis=1)
        depth = a[:, 2]+beta*(b[:, 2]-a[:, 2])+gamma*(c[:, 2]-a[:, 2])
        ahead = np.flatnonzero(inside & (depth>point[2]+tolerance))
        if len(ahead): blockers[i] = ahead[np.argmax(depth[ahead])]
    return blockers, float(tolerance)


def visible_mask(xy, view):
    """Mask in original point order. XY is normalized to the input crop."""
    v, faces, normals = template()
    camera, r = fit_pose(v, xy, view)
    facing = (normals @ r.T)[:, 2]
    blockers, _ = ray_occlusion(camera, faces)
    return (facing >= -.03) & (blockers < 0)
