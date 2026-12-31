"""Epoch counts must survive multiple batch-size changes without losing updates."""
import unittest

from train import completed_epochs_for_resume


class EpochResumeTests(unittest.TestCase):
    def legacy(self):
        return {"trained_steps": 28 * 667,
                "settings": {"epochs": 10000, "sampling": "uniform", "steps_per_epoch": 667}}

    def test_legacy_completed_epoch(self):
        checkpoint = self.legacy()
        self.assertEqual(completed_epochs_for_resume(checkpoint), 28)

    def test_multiple_batch_changes_keep_actual_update_count(self):
        checkpoint = {"trained_steps": 28 * 667 + 2 * 167,
                      "completed_epochs": 30, "steps_in_epoch": 0,
                      "settings": {"epochs": 10000, "sampling": "uniform", "steps_per_epoch": 167,
                                   "start_epoch": 28, "start_step": 28 * 667}}
        self.assertEqual(completed_epochs_for_resume(checkpoint), 30)
        # A further batch-size change must still preserve the completed passes.
        checkpoint["settings"].update(steps_per_epoch=334, start_epoch=30,
                                      start_step=checkpoint["trained_steps"])
        checkpoint["trained_steps"] += 334
        checkpoint["completed_epochs"] = 31
        self.assertEqual(completed_epochs_for_resume(checkpoint), 31)

    def test_mid_epoch_legacy_rejected(self):
        checkpoint = self.legacy()
        checkpoint["trained_steps"] = 19300
        with self.assertRaisesRegex(ValueError, "epoch-boundary"):
            completed_epochs_for_resume(checkpoint)

    def test_inconsistent_new_counters_rejected(self):
        checkpoint = self.legacy()
        checkpoint.update(completed_epochs=27, steps_in_epoch=0)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            completed_epochs_for_resume(checkpoint)

    def test_step_training_not_treated_as_complete_passes(self):
        checkpoint = self.legacy()
        checkpoint["settings"].update(epochs=None, sampling="balanced")
        with self.assertRaisesRegex(ValueError, "uniform epoch"):
            completed_epochs_for_resume(checkpoint)


if __name__ == "__main__":
    unittest.main()
