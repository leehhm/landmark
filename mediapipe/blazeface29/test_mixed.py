"""Checks specific to source splitting and mixed native/pseudo supervision."""
import unittest
from collections import Counter
import numpy as np
import torch

from prepare_multi import group_for
from train import point_loss
from wflw_mapping import map_wflw29
from sampling import BalancedDatasetBatchSampler


class MixedTests(unittest.TestCase):
    def test_equal_dataset_quota_with_small_pools(self):
        rows = [{'dataset': name} for name, n in [('a', 2), ('b', 3), ('c', 5), ('d', 18)] for _ in range(n)]
        sampler = BalancedDatasetBatchSampler(rows, 16)
        batches = list(sampler)
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual(Counter(rows[i]['dataset'] for i in batch), dict.fromkeys('abcd', 4))
        self.assertEqual(batches, list(BalancedDatasetBatchSampler(rows, 16)))
        self.assertNotEqual(batches, list(sampler))
        with self.assertRaises(ValueError):
            BalancedDatasetBatchSampler(rows, 15)
        large = list(BalancedDatasetBatchSampler(rows, 64))
        self.assertEqual(len(large), 1)
        self.assertEqual(Counter(rows[i]['dataset'] for i in large[0]), dict.fromkeys('abcd', 16))

    def test_source_families_across_300w_and_lp(self):
        self.assertEqual(group_for("300W", "/x/trainset/2086996835_2.jpg", "train"),
                         group_for("300W-LP", "/x/AFW_2086996835_4_9.jpg", "development"))
        self.assertEqual(group_for("300W", "/x/ibug/image_003_1.jpg", "test"),
                         group_for("300W-LP", "/x/IBUG_image_003_1_8.jpg", "development"))
        self.assertEqual(group_for("300W", "/x/testset/image_0026.jpg", "test"),
                         group_for("300W-LP", "/x/LFPW_image_test_0026_9.jpg", "development"))
        self.assertNotEqual(group_for("300W", "/x/trainset/image_0026.jpg", "train"),
                            group_for("300W-LP", "/x/LFPW_image_test_0026_9.jpg", "development"))

    def test_native_wflw_centers_and_derived_visibility(self):
        p = np.arange(196, dtype=np.float32).reshape(98, 2)
        q, unknown = map_wflw29(p)
        np.testing.assert_array_equal(q[26:28], p[96:98])
        np.testing.assert_array_equal(q[28], (p[90]+p[94])/2)
        self.assertFalse(unknown.any())
        visible = np.ones(98, dtype=bool); visible[94] = False
        _, mask = map_wflw29(p, visible)
        self.assertFalse(mask[28]); self.assertTrue(mask[26:28].all())

    def test_native_centers_not_treated_as_teacher(self):
        pred = torch.zeros(2, 1, 29, 2, requires_grad=True)
        target = torch.ones(2, 29, 2)
        active = torch.ones(2, 29, dtype=torch.bool)
        pseudo = torch.zeros_like(active); pseudo[0, 26:] = True
        loss = point_loss(pred, target, active, torch.ones(2, 1), 0., pseudo)
        loss.backward()
        self.assertEqual(float(pred.grad[0, :, 26:].abs().sum()), 0.)
        self.assertGreater(float(pred.grad[1, :, 26:].abs().sum()), 0.)


if __name__ == "__main__":
    unittest.main()
