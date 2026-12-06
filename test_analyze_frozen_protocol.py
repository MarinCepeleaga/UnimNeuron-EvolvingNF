import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_frozen_protocol import load_final, paired_results, summary, timing_results
from creditcard_feasibility import save
from m6_synthetic import load_protocol


class FinalAnalysisTests(unittest.TestCase):
    def test_incomplete_batch_is_rejected(self):
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)
            save(path / "batch.json", {"identity": {"pilot": False}, "status": "incomplete"})
            with self.assertRaisesRegex(ValueError, "complete final batch"):
                load_final(path, load_protocol())

    def test_contrasts_pair_by_seed_and_apply_one_bootstrap_index_matrix(self):
        protocol = load_protocol()
        seeds = protocol["seeds"]
        rows = []
        for scenario in protocol["synthetic"]["scenarios"]:
            for method in ("activation", "distance", "hst"):
                for i, seed in enumerate(seeds):
                    delta = i / 100 if method == "activation" else 0
                    for scope in ("overall", "transition"):
                        rows.append(dict(scenario=scenario["name"], scope=scope, method=method,
                                         seed=seed, ap=.1 + i / 100 + delta, false_alarm_rate=.01 + delta))
        frame = pd.DataFrame(rows).sample(frac=1, random_state=4)
        contrasts, individual, indices = paired_results(frame, protocol)
        self.assertEqual(len(contrasts), 13)
        self.assertEqual(len(individual), 130)
        self.assertEqual(indices.shape, (10000, 10))
        self.assertEqual(individual.seed.iloc[:10].tolist(), seeds)
        diffs = np.arange(10) / 100
        expect = np.percentile(diffs[indices].mean(axis=1), [2.5, 97.5])
        first = contrasts.iloc[0]
        self.assertAlmostEqual(first.mean_difference, diffs.mean())
        np.testing.assert_allclose([first.lower, first.upper], expect)

    def test_summary_retains_undefined_metrics_and_single_run_variability(self):
        frame = pd.DataFrame(dict(method=["hst", "activation"], ap=[None, .1]))
        aggregated = summary(frame, ["method"], ["ap"]).set_index("method")
        self.assertEqual(aggregated.loc["hst", "n"], 0)
        self.assertEqual(aggregated.loc["activation", "n"], 1)
        self.assertTrue(pd.isna(aggregated.loc["activation", "sample_sd"]))

    def test_shared_unimneuron_update_is_counted_once(self):
        frame = pd.DataFrame(dict(
            dataset=["synthetic"] * 3, scenario=["drift_easy"] * 3, seed=[11] * 3,
            scope=["overall"] * 3, rows=[1000] * 3,
            method=["activation", "distance", "hst"], update_model=["unimneuron", "unimneuron", "hst"],
            score_seconds=[2., 1., 1.], update_seconds=[4., 4., 1.],
        ))
        timing = timing_results(frame)
        self.assertEqual(len(timing), 5)
        update = timing.loc[(timing.operation == "update") & (timing.method == "unimneuron")]
        self.assertEqual(update.microseconds_per_row.tolist(), [4000.])
