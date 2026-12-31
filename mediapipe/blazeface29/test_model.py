"""Small numerical checks for conversion expansion, decoding and masked loss."""
from pathlib import Path
import unittest

import numpy as np
import torch

from geometry import anchors, decode, detections, preprocess
from model import expand_to_29, load_model
from prepare import source_group
from train import point_loss


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.original, _ = load_model(Path(__file__).parent / "checkpoints/pretrained/original6.pt")

    def test_expansion_and_frozen_detector_after_update(self):
        model = expand_to_29(self.original).train_points_only()
        x = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            old, old_scores = self.original(x)
        reg, scores = model(x)
        self.assertEqual(tuple(reg.shape), (2, 896, 62))
        torch.testing.assert_close(old[..., :4], reg[..., :4], rtol=0, atol=0)
        torch.testing.assert_close(old_scores, scores, rtol=0, atol=0)
        for old_id, new_id in [(0, 26), (1, 27), (3, 28)]:
            torch.testing.assert_close(old[..., 4+2*old_id:6+2*old_id],
                                       reg[..., 4+2*new_id:6+2*new_id], rtol=0, atol=0)
        optimizer = torch.optim.Adam([v for v in model.parameters() if v.requires_grad], lr=.001)
        reg[..., 4:].square().mean().backward()
        optimizer.step()
        with torch.no_grad():
            after, after_scores = model(x)
        torch.testing.assert_close(old[..., :4], after[..., :4], rtol=0, atol=0)
        torch.testing.assert_close(old_scores, after_scores, rtol=0, atol=0)
        self.assertFalse(torch.equal(reg[..., 4:], after[..., 4:]))

    def test_masked_target_and_pseudo_weight(self):
        prediction = torch.zeros(1, 3, 29, 2, requires_grad=True)
        target = torch.ones(1, 29, 2)
        mask = torch.ones(1, 29, dtype=torch.bool)
        mask[:, 4] = False
        target[:, 4] = float("nan")
        loss = point_loss(prediction, target, mask, torch.tensor([[1., 0., 0.]]), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(float(prediction.grad[:, :, 4].abs().sum()), 0.)
        self.assertEqual(float(prediction.grad[:, :, 26:].abs().sum()), 0.)
        self.assertEqual(float(prediction.grad[:, 1:].abs().sum()), 0.)

    def test_weighted_nms_and_decode(self):
        a = anchors()
        self.assertEqual(tuple(a.shape), (896, 2))
        reg = torch.zeros(896, 62)
        reg[:2, 2:4] = 64
        reg[1, 4:] = 2
        scores = torch.full((896, 1), -100.)
        scores[:2] = torch.tensor([[2.], [1.]])
        result = detections(reg, scores, threshold=.7)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["candidates"], [0, 1])
        _, points = decode(reg)
        expected = (points[:2] * torch.tensor(result[0]["weights"])[:, None, None]).sum(0)
        np.testing.assert_allclose(result[0]["points"], expected.numpy())

    def test_source_group_and_nonsquare_letterbox(self):
        self.assertEqual(source_group("AFW_2086996835_2_0.jpg"), source_group("AFW_2086996835_4_9.jpg"))
        image = np.full((200, 100, 3), 128, np.uint8)
        x, side, offset = preprocess(image)
        self.assertEqual(tuple(x.shape), (3, 128, 128))
        self.assertEqual(side, 200)
        np.testing.assert_array_equal(offset, [50, 0])
        point = np.array([20., 70.])
        np.testing.assert_allclose((point + offset) / side * side - offset, point)


if __name__ == "__main__":
    unittest.main()
