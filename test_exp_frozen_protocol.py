import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from anomaly_detection import RuleDetector
from experiment_io import read_json
from exp_frozen_protocol import Run, checked_creditcard, frozen_synthetic, plan, run_one
from frozen_rule_detector import FrozenRuleDetector
from m6_synthetic import load_protocol


class FrozenProtocolRunnerTests(unittest.TestCase):
    def test_schedule_uses_all_frozen_seeds_and_pilot_is_disjoint(self):
        protocol = load_protocol()
        runs = plan(protocol)
        self.assertEqual(len(runs), 71)
        self.assertEqual(len({job.path for job in runs}), 71)
        self.assertEqual(len([job for job in runs if job.dataset == "synthetic"]), 60)
        self.assertEqual([job.seed for job in runs if job.method == "hst"], protocol["seeds"])
        self.assertEqual([job.seed for job in runs if job.method == "unimneuron"], [11])
        self.assertEqual({job.seed for job in plan(protocol, pilot=True)}, {protocol["development_seed"]})

    def test_stream_keeps_paired_positions_and_frozen_transform(self):
        protocol = load_protocol()
        stable = frozen_synthetic(Run("synthetic", "stable_easy", 11, "all"), protocol)
        drift = frozen_synthetic(Run("synthetic", "drift_easy", 11, "all"), protocol)
        np.testing.assert_array_equal(stable.warmup, drift.warmup)
        np.testing.assert_array_equal(stable.calibration, drift.calibration)
        np.testing.assert_array_equal(stable.test[:9000], drift.test[:9000])
        np.testing.assert_array_equal(stable.metadata.label, drift.metadata.label)
        self.assertEqual(stable.config["center"], drift.config["center"])
        self.assertEqual(drift.metadata.position.iloc[[0, -1]].tolist(), [3001, 30000])
        self.assertEqual(drift.metadata.groupby("phase").label.sum().tolist(), [90, 90, 90])

    def test_wrong_creditcard_digest_is_rejected(self):
        with patch("exp_frozen_protocol.load_data", return_value=(None, {"sha256": "wrong"})):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                checked_creditcard(Path("creditcard.csv"), load_protocol()["creditcard"])

    def test_timeout_keeps_attempt_and_last_position(self):
        protocol = load_protocol()
        protocol["execution"]["max_seconds_per_run"] = 0
        job = Run("synthetic", "stable_easy", 11, "all")
        with tempfile.TemporaryDirectory() as output:
            with self.assertRaises(TimeoutError):
                run_one(job, protocol, None, Path(output))
            attempt = Path(output) / job.path / "attempt_001"
            summary = read_json(attempt / "summary.json")
            self.assertEqual(summary["status"], "incomplete")
            self.assertEqual(summary["segment"], "warmup")
            self.assertEqual(summary["last_position"], 1)
            self.assertEqual(summary["test_rows_processed"], 0)
            self.assertFalse((attempt / "metrics.csv").exists())

    def test_batched_rule_arithmetic_matches_scalar_reference(self):
        rng = np.random.default_rng(411)
        for n_features in (2, 29):
            with self.subTest(n_features=n_features):
                reference = RuleDetector(n_features=n_features, n_classes=1)
                batched = FrozenRuleDetector(n_features=n_features, n_classes=1)
                for index, row in enumerate(rng.random((230, n_features))):
                    if index:
                        np.testing.assert_array_equal(
                            reference._compute_rule_activations_and_dists(row),
                            batched._compute_rule_activations_and_dists(row),
                        )
                        self.assertEqual(reference.scores(row), batched.scores(row))
                    reference.learn(row)
                    batched.learn(row)
                self.assertEqual(reference.rules_created, batched.rules_created)
                for expected, actual in zip(reference.rules, batched.rules, strict=True):
                    np.testing.assert_array_equal(expected.center, actual.center)
                    np.testing.assert_array_equal(expected.class_counts, actual.class_counts)
                    self.assertEqual(expected.sigma, actual.sigma)
