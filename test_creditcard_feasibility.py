"""Focused checks of the anomaly adapter and frozen preprocessing."""
import copy
import unittest

import numpy as np
import pandas as pd

from anomaly_detection import RuleDetector
from creditcard_data import FEATURES, FrozenScaler


class ProtocolTests(unittest.TestCase):
    def test_scoring_is_read_only_and_distance_is_euclidean(self):
        model = RuleDetector(n_features=2, n_classes=1, random_state=11)
        model.learn(np.array([0., 0.]))
        state = copy.deepcopy(model.rules)
        activation, distance = model.scores(np.array([.3, .4]))
        self.assertAlmostEqual(distance, .5)  # Chebyshev would be .4
        self.assertEqual(model.K, 1)
        self.assertEqual(model.rules_created, 1)
        np.testing.assert_array_equal(model.rules[0].center, state[0].center)
        self.assertTrue(0 <= activation <= 1)
        model.learn(np.array([.3, .4]))
        self.assertEqual(model.K, 2)

    def test_transform_cannot_refit_on_future_extreme_values(self):
        warm = pd.DataFrame(np.ones((10, 29)), columns=FEATURES)
        scaler = FrozenScaler(warm)
        before = scaler.transform(warm)
        median, scale = scaler.median.copy(), scaler.scale.copy()
        future = warm * 1e6
        transformed = scaler.transform(future)
        np.testing.assert_array_equal(scaler.median, median)
        np.testing.assert_array_equal(scaler.scale, scale)
        np.testing.assert_array_equal(scaler.transform(warm), before)
        self.assertTrue(np.all((transformed > 0) & (transformed < 1)))
        self.assertNotIn("Class", FEATURES)
        self.assertNotIn("Time", FEATURES)


if __name__ == "__main__":
    unittest.main()
