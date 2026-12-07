import unittest

import numpy as np
import pandas as pd

from anomaly_detection import OnlineDetectors
from anomaly_metrics import checkpoint_metrics, predictive_metrics
from creditcard_data import FEATURES, FrozenScaler
from exp_anomaly_detection import synthetic_stream


class AnomalyExperimentTests(unittest.TestCase):
    def test_records_scores_before_learning_and_uses_strict_thresholds(self):
        detectors = OnlineDetectors(["x"], "all", 11)
        detectors.warm_up(np.full((250, 1), .3))
        events = []

        def watch(name, function):
            def watched(x):
                events.append(name)
                return function(x)
            return watched

        x = np.array([.42])
        activation = detectors.unim.activation_score(x)
        detectors.scorers = {name: (learner, watch(name, function))
                             for name, (learner, function) in detectors.scorers.items()}
        detectors.learners = {name: watch(name, function) for name, function in detectors.learners.items()}
        result = detectors.process([x], dict(activation=activation, distance=0, hst=1))
        self.assertEqual(events, ["activation", "distance", "hst", "unimneuron", "hst"])
        self.assertEqual(result.activation.iloc[0], activation)
        self.assertEqual(result.activation_alert.iloc[0], 0)
        self.assertEqual(detectors.unim.K, 251)

    def test_tied_scores_and_undefined_checkpoint_metrics(self):
        metrics = predictive_metrics(np.array([0, 1, 0]), np.array([.3, .3, .1]), np.array([1, 1, 0]))
        self.assertEqual(metrics["ap"], .5)
        self.assertEqual(metrics["false_alarm_rate"], .5)
        rows = pd.DataFrame(dict(position=[10001, 10002, 10003], label=[0, 0, 1],
                                 hst=[0., .1, .9], hst_alert=[0, 0, 1],
                                 hst_score_seconds=[0.] * 3, hst_update_seconds=[0.] * 3))
        checkpoints = list(checkpoint_metrics(rows, 2, {"hst": ("hst", None)}))
        self.assertEqual([row["rows"] for row in checkpoints], [2, 2, 1, 3])
        self.assertEqual(checkpoints[-1]["last_position"], 10003)
        self.assertIsNone(checkpoints[0]["ap"])
        self.assertIsNone(checkpoints[0]["recall"])
        self.assertIsNone(checkpoints[0]["precision"])
        self.assertEqual(checkpoints[-1]["ap"], 1.)

    def test_synthetic_scenarios_share_history_and_anomaly_positions(self):
        stable = synthetic_stream("stable-anomalies", 11)
        drift = synthetic_stream("drift-anomalies", 11)
        control = synthetic_stream("drift-only", 11)
        np.testing.assert_array_equal(stable[0], drift[0])
        np.testing.assert_array_equal(stable[1], control[1])
        np.testing.assert_array_equal(stable[3].label, drift[3].label)
        positive = drift[3].label == 1
        np.testing.assert_array_equal(stable[2][positive], drift[2][positive])
        np.testing.assert_array_equal(drift[2][~positive], control[2][~positive])
        self.assertEqual(int(positive.sum()), 60)
        self.assertEqual(control[3].label.sum(), 0)

    def test_missing_feature_is_imputed_using_warmup_median(self):
        warm = pd.DataFrame(np.tile([1., 3., 5., 7.], (len(FEATURES), 1)).T, columns=FEATURES)
        warm.loc[1, "V1"] = np.nan
        scaler = FrozenScaler(warm)
        future = warm.copy()
        future.loc[:, "V1"] = np.nan
        np.testing.assert_array_equal(scaler.transform(future)[:, 0], np.full(len(future), .5))
        self.assertEqual(scaler.median[0], 5.)


if __name__ == "__main__":
    unittest.main()
