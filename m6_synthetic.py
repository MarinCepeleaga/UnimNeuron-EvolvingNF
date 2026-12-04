"""Frozen M6 synthetic streams. Generation never depends on model results."""
import json
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).parent / "configs" / "m6_protocol.json"


def load_protocol():
    return json.loads(CONFIG_PATH.read_text())


def generate_stream(seed, scenario_name, protocol=None):
    """Return float64 features, anomaly labels and segment names in stream order.

    Channels isolate Gaussian noise from anomaly position sampling. Scenarios
    share residuals and positions for a given seed, enabling paired contrasts.
    The seed does not select or permute a real-world sequence.
    """
    p = (protocol or load_protocol())["synthetic"]
    scenarios = {s["name"]: s for s in p["scenarios"]}
    if scenario_name not in scenarios:
        raise ValueError(f"Unknown scenario: {scenario_name}")
    scenario = scenarios[scenario_name]
    w, c, n = p["warmup_rows"], p["calibration_rows"], p["phase_rows"]
    total = w + c + 3 * n
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 0])))
    pos_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1])))
    start = np.asarray(p["initial_mean"], dtype=np.float64)
    end = np.asarray(p["final_mean"], dtype=np.float64)
    means = np.tile(start, (total, 1))
    if scenario["drift"]:
        means[w + c + n:w + c + 2 * n] = np.linspace(start, end, n)
        means[w + c + 2 * n:] = end
    x = means + rng.normal(0., p["normal_std"], (total, 2))
    y = np.zeros(total, dtype=np.int8)
    phase = np.concatenate([np.repeat("warmup", w), np.repeat("calibration", c)] +
                           [np.repeat(name, n) for name in p["phase_names"]])
    # Sample for all scenarios so the random stream is independent of anomaly type.
    for i in range(3):
        idx = w + c + i * n + pos_rng.choice(n, p["anomalies_per_phase"], replace=False)
        if scenario["anomaly"] != "none":
            x[idx] += p["shifts"][scenario["anomaly"]]
            y[idx] = 1
    return x, y, phase


def fit_transform_parameters(warmup):
    """Fit only on the supplied clean warm-up, no labels/future samples."""
    center = np.median(warmup, axis=0)
    scale = np.subtract(*np.percentile(warmup, [75, 25], axis=0, method="linear"))
    scale = np.where(scale == 0., warmup.std(axis=0, ddof=0), scale)
    return center, np.where(scale == 0., 1., scale)


def transform(x, center, scale):
    return .5 + np.arctan((x - center) / scale) / np.pi
