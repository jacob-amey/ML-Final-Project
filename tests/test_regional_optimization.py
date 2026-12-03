"""Regression checks for regional promotion, release protection and capture augmentation."""

import json
from pathlib import Path
import random
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from leafcheck.preprocessing import PREPROCESSING_VERSION, prepare_batch
from leafcheck.regional_optimize import candidate_config, compare, summarize_health, wait_for_recharge
from leafcheck.regional_release_check import freeze_study
from leafcheck.regional_workflow import wait_for_trial
from leafcheck.scoring import PredictionScores
from leafcheck.train import regional_group_weights, training_mode


RULES = {"minimum_clean_gain": .003, "minimum_stress_gain": .008, "maximum_clean_loss": .002,
         "maximum_crop_loss": .002, "maximum_accuracy_loss": .003, "maximum_stress_loss": .003}


def trial(macro, accuracy=.92, crop=.96, stress=.47):
    return {"clean": {"macro_f1": macro, "accuracy": accuracy, "crop_accuracy": crop, "rare_f1": .54,
                      "high_confidence_errors": 100, "brier": .10}, "stress_mean_macro_f1": stress}


class RegionalOptimizationTests(unittest.TestCase):
    def test_frozen_batchnorm_preserves_buffers_and_updates_affine_gradients(self):
        norm = torch.nn.BatchNorm2d(2)
        dropout = torch.nn.Dropout()
        model = torch.nn.Sequential(norm, dropout)
        training_mode(model, freeze_batchnorm_statistics=True)
        before = norm.running_mean.clone()
        model(torch.ones(3, 2, 4, 4)).sum().backward()
        torch.testing.assert_close(norm.running_mean, before)
        self.assertEqual(norm.num_batches_tracked.item(), 0)
        self.assertIsNotNone(norm.weight.grad)
        self.assertTrue(dropout.training)
        training_mode(model)
        model(torch.ones(3, 2, 4, 4))
        self.assertEqual(norm.num_batches_tracked.item(), 1)

    def test_orientation_subset_averages_probabilities_in_registered_order(self):
        class CornerModel(torch.nn.Module):
            def forward(self, image):
                return image[:, 0, 0, :2]

        model = CornerModel().eval()
        image = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
        mirror = image.flip(-1)
        two = [model(view).softmax(1) for view in (image, mirror)]
        eight = [model(torch.rot90(view, k, (-2, -1))).softmax(1) for view in (image, mirror) for k in range(4)]
        for policy, expected in [({"name": "d4_subset_probability_mean", "views": [0, 4]}, two),
                                 ({"name": "d4_probability_mean"}, eight),
                                 ({"name": "d4_probability_mean", "batch_views": True}, eight)]:
            torch.testing.assert_close(PredictionScores(model, policy)(image).exp(), torch.stack(expected).mean(0))
        for invalid in ([], [0, 0], [8], [True]):
            with self.assertRaisesRegex(ValueError, "distinct indices"):
                PredictionScores(model, {"name": "d4_subset_probability_mean", "views": invalid})

    def test_repeat_view_weights_preserve_class_mass_and_ignore_source_buckets(self):
        rows = [{"image_id": str(i), "group_id": "grp_repeat" if i < 6 else "grp_publisher",
                 "class_name": "one" if i < 7 else "two",
                 "source": "retained88" if i < 6 else "another_source"} for i in range(12)]
        labels = [0] * 7 + [1] * 5
        weights = regional_group_weights(rows, labels, rows)
        self.assertAlmostEqual(float(sum(weights[:7])), 7.0, places=5)
        self.assertLess(float(weights[0]), float(weights[6]))
        self.assertEqual(weights[7:].tolist(), [1.0] * 5)

    def test_promotion_requires_practical_and_paired_evidence(self):
        root = Path("/regional-fixture")
        reference = trial(.74)
        with patch("leafcheck.regional_optimize.paired_interval", return_value=[.001, .005]) as interval:
            promising = compare(root, None, None, "candidate", trial(.744), "parent", reference, RULES)
            self.assertTrue(promising["repeat_required"])
            self.assertEqual(interval.call_args.args[-1], ("clean",))
            stress = compare(root, None, None, "candidate", trial(.739, stress=.48), "parent", reference, RULES)
            self.assertTrue(stress["repeat_required"])
            self.assertEqual(stress["endpoint"], "stress_macro_f1")
            lost_crop = compare(root, None, None, "candidate", trial(.744, crop=.955), "parent", reference, RULES)
            self.assertFalse(lost_crop["repeat_required"])
        with patch("leafcheck.regional_optimize.paired_interval", return_value=[-.001, .005]):
            noise = compare(root, None, None, "candidate", trial(.744), "parent", reference, RULES)
            self.assertFalse(noise["repeat_required"])

    def test_binary_health_uses_full_confusion_matrix(self):
        classes = ["crop_a__healthy", "crop_b__spot", "crop_b__rust"]
        clean = {"confusion_matrix": [[3, 1, 0], [2, 4, 1], [0, 1, 3]]}
        self.assertAlmostEqual(summarize_health(clean, classes), 12 / 15)

    def test_study_cannot_freeze_during_training_or_repeat(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for status, decision in [("active", "training"), ("idle", "awaiting seed repeat")]:
                (root / "state.json").write_text(json.dumps({"status": status, "stop_reason": "queue exhausted",
                                              "history": {"trial": {"decision": decision}}}))
                with self.assertRaisesRegex(ValueError, "development queue"):
                    freeze_study(root, root / "previous")
                self.assertFalse((root / "delivery_freeze.json").exists())

    def test_capture_mixing_preserves_range_shape_and_eval_contract(self):
        inp = torch.arange(3 * 32 * 32, dtype=torch.int32).remainder(256).to(torch.uint8).reshape(1, 32, 32, 3)
        spec = {"version": PREPROCESSING_VERSION, "mean": [0, 0, 0], "std": [1, 1, 1]}
        with patch.object(random, "random", return_value=.1):
            augmented = prepare_batch(inp, spec, "cpu", "dihedral_capture_mixed")
        clean = prepare_batch(inp, spec, "cpu")
        self.assertEqual(clean.shape, augmented.shape)
        self.assertTrue(torch.isfinite(augmented).all())
        self.assertTrue(((augmented >= 0) & (augmented <= 1)).all())
        self.assertFalse(torch.equal(clean, augmented))
        torch.testing.assert_close(clean, inp.permute(0, 3, 1, 2).float() / 255)

    def test_low_battery_terminates_the_owned_child_and_waits_for_its_checkpoint(self):
        child = Mock(returncode=0)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("trainer", 55), 0]
        with patch("leafcheck.regional_workflow.time.time", return_value=0):
            code, interruption = wait_for_trial(child, 300, lambda: "low battery")
        self.assertEqual((code, interruption), (0, "low battery"))
        child.send_signal.assert_called_once_with(signal.SIGTERM)
        self.assertEqual(child.wait.call_count, 2)

    def test_recharge_resumes_only_when_recovery_target_is_reached(self):
        states = [{"battery_percent": charge, "power_source": "AC Power", "free_disk_bytes": 10**10}
                  for charge in (17, 23, 30)]
        notice = Mock()
        with (patch("leafcheck.regional_optimize.resources", side_effect=states),
              patch("leafcheck.regional_optimize.time.time", return_value=0),
              patch("leafcheck.regional_optimize.time.sleep") as sleep):
            self.assertTrue(wait_for_recharge(Path("/fixture"), 1000, notice, 200))
        notice.assert_called_once_with()
        self.assertEqual(sleep.call_count, 2)

    def test_next_trial_inherits_promoted_augmentation(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "configs").mkdir()
            anchor = root / "parent"
            anchor.mkdir()
            (anchor / "model.pt").write_bytes(b"fixture")
            parent = {"augmentation": "dihedral_capture_mixed", "class_weight_power": .5, "label_smoothing": 0.}
            (anchor / "config.json").write_text(json.dumps(parent))
            base = {**parent, "augmentation": "dihedral_capture", "seed": 937}
            result = candidate_config(root, "weight030937", base, {"trial": "weight030", "hypothesis": "fixture"}, anchor)
            self.assertEqual(result["augmentation"], "dihedral_capture_mixed")
            self.assertEqual(result["class_weight_power"], .30)


if __name__ == "__main__":
    unittest.main()
