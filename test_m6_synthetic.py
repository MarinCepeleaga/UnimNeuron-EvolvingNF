import unittest

import numpy as np

from m6_synthetic import generate_stream, load_protocol


class FrozenStreamTests(unittest.TestCase):
    def test_exact_counts_clean_initialization_and_reproducibility(self):
        p = load_protocol()
        seed = p["development_seed"]
        for scenario in p["synthetic"]["scenarios"]:
            x, y, phase = generate_stream(seed, scenario["name"])
            self.assertEqual(x.shape, (30000, 2))
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(int(y[:3000].sum()), 0)
            for name in ["stable", "transition", "post"]:
                self.assertEqual(int((phase == name).sum()), 9000)
                self.assertEqual(int(y[phase == name].sum()),
                                 0 if scenario["anomaly"] == "none" else 90)
            again = generate_stream(seed, scenario["name"])
            np.testing.assert_array_equal(x, again[0])
            np.testing.assert_array_equal(y, again[1])

    def test_paired_noise_drift_endpoints_and_anomaly_positions(self):
        seed = load_protocol()["development_seed"]
        stable, _, _ = generate_stream(seed, "stable_none")
        drift, _, _ = generate_stream(seed, "drift_none")
        expected = np.zeros((30000, 2))
        expected[12000:21000] = np.linspace([0., 0.], [.2, .2], 9000)
        expected[21000:] = .2
        np.testing.assert_allclose(drift - stable, expected, atol=1e-15)
        easy, y_easy, _ = generate_stream(seed, "drift_easy")
        hard, y_hard, _ = generate_stream(seed, "drift_hard")
        _, y_stable, _ = generate_stream(seed, "stable_easy")
        np.testing.assert_array_equal(y_easy, y_hard)
        np.testing.assert_array_equal(y_easy, y_stable)
        np.testing.assert_allclose(easy - drift, y_easy[:, None] * np.array([.3, .3]), atol=1e-15)
        np.testing.assert_allclose(hard - drift, y_hard[:, None] * np.array([.1, 0.]), atol=1e-15)


if __name__ == "__main__":
    unittest.main()
