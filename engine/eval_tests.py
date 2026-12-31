"""Numerical tests run via python run.py --check."""
import os

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.umask(0o077)
import unittest
import numpy as np
import evaluate as ev


class SurfaceTests(unittest.TestCase):

    def test_projection(self):
        # Test multiple BVH leaves, exact ties, triangle interiors, edges, vertices.
        triangles = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
        points = (triangles + np.arange(32)[:, None, None] * np.array([0., 0., 3.])).reshape(-1, 3)
        faces = np.arange(len(points)).reshape(-1, 3)
        q = np.array([[.2, .3, 1.], [.75, .75, 0], [-1., -1., 0.], [.2, .3, 16.5], [0., 0., 99.]])
        with ev.tree(points, faces) as nearest:
            hits = nearest(q)
            self.assertRaises(ValueError, nearest, [[np.nan, 0., 0.]])
        self.assertRaises(RuntimeError, nearest, q)
        np.testing.assert_allclose(hits[:, 0], [1., np.sqrt(.125), np.sqrt(2.), 1.5, 6.])
        np.testing.assert_array_equal(hits[:, 1], [0, 0, 0, 5, 31])
        projected = np.einsum('ij,ijk->ik', hits[:, 5:], points[faces[hits[:, 1].astype(int)]])
        np.testing.assert_allclose(q + hits[:, 2:5], projected, atol=1e-12)
        np.testing.assert_allclose(hits[:, 5:].sum(1), 1.)
        self.assertTrue((hits[:, 5:] >= -1.e-12).all())

    def test_degenerate(self):
        with ev.tree([[0, 0, 0], [2, 0, 0], [3, 0, 0]], [[0, 1, 2]]) as nearest:
            np.testing.assert_allclose(nearest([[1., 1., 0.], [4., 0., 0.]])[:, 0], [1., 1.])

    def test_thresholds(self):
        x = np.array([.1, .95, 1., 1.00001])
        self.assertEqual(ev.stats(x)['within_1mm_pct'], 75.)
        self.assertEqual(ev.stats(x)['above_1mm'], 1)
        self.assertIsNone(ev.stats([])['max_mm'])
        weighted = ev.stats(x, np.array([.5, .25, .24, .01]))
        self.assertEqual(weighted['p95_mm'], 1.)
        self.assertAlmostEqual(weighted['within_1mm_pct'], 99.)
        self.assertEqual(weighted['max_mm'], x[-1])

    def test_ct_grid(self):
        # Constant depth over a 3 by 3 patch. Lateral jumps beyond 1 mm
        # are excluded before fitting, independently of model residuals.
        depth = np.full((500, 4, 600), np.nan)
        depth[240:243, 0, 300:303] = 280.
        verts, faces = ev.ct_from_depth(depth, .3)
        self.assertEqual((len(verts), len(faces)), (9, 8))
        self.assertTrue((ev.cross(verts, faces)[:, 2] > 0.).all())
        depth[241, 0, 301] = 284.
        verts, faces = ev.ct_from_depth(depth, .3)
        self.assertEqual(len(faces), 2)
        self.assertRaises(ValueError, ev.ct_from_depth, depth[1:], .3)

    def test_open_boundaries(self):
        q = np.zeros((2, 8))
        q[:, 0] = [.4, 6.]
        x = np.array([[0., 0., 0.], [85., 0., 0.]])
        f = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
        closed = ev.boundary_diagnostics(x, q, f, 70.85)
        self.assertFalse(closed['max_gnm_boundary_triangle'])
        opened = ev.boundary_diagnostics(x, q, f[:1], 70.85)
        self.assertTrue(opened['max_gnm_boundary_triangle'])
        self.assertEqual(opened['over_5mm']['both_n'], 1)

    def test_non_adjacent_contact(self):
        v = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [.2, .2, 1.], [.2, .2, -1.], [.5, .3, -1.]]
        self.assertEqual(ev.contacts(v, [[0, 1, 2], [3, 4, 5]]), {(0, 1)})

    def test_subdivision_coordinates(self):
        import headlib as h
        import remesh as rm
        f = h.F
        chosen = np.flatnonzero(h.surface)[:2]
        active = np.zeros(len(f), dtype=bool)
        active[chosen] = True
        start = dict(vertices_mm=h.T,
                     faces=f,
                     parent=np.arange(len(f)),
                     local_to_parent=np.broadcast_to(np.eye(3), (len(f), 3, 3)),
                     uv=h.uv)
        m = rm.split(start, active, 2)
        self.assertTrue(len(m['vertices_mm']) > len(h.T))
        np.testing.assert_array_equal(h.T, m['vertices_mm'][:len(h.T)])
        w = np.array([[.2, .3, .5], [.8, .1, .1]])
        t, b, _ = rm.map_samples(m, dict(par=chosen, w=w))
        np.testing.assert_allclose(rm.combo(m['vertices_mm'], t, b), rm.combo(h.T, f[chosen], w))
        self.assertEqual(m['render_faces'].shape + (2, ), m['uv'].shape)

    def test_vertical_surface(self):
        import volume
        v = np.full((48, 12, 12), -1000, dtype='f4')
        v[17:31, 3:9, 3:9] = 0
        low, g = volume.vertical(v, .3, False)
        high, f = volume.vertical(v, .3, True)
        self.assertEqual(len(low), 36)
        self.assertTrue((ev.cross(low, g)[:, 1] < 0).all())
        self.assertTrue((ev.cross(high, f)[:, 1] > 0).all())
        np.testing.assert_allclose(-low[:, 1], high[:, 1], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
