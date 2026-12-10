"""Validate the frozen protocol on a development seed without final evaluation."""
import argparse
from project_paths import project_path
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from river.anomaly import HalfSpaceTrees

from anomaly_detection import RuleDetector
from experiment_io import digest, save
from m6_synthetic import (CONFIG_PATH, fit_transform_parameters, generate_stream,
                          load_protocol, transform)


def preflight(output):
    p = load_protocol()
    if output.exists():
        raise FileExistsError("Choose a new output file to preserve prior evidence")
    # Check every scenario structurally, using a seed outside the final seed list.
    seed = p["development_seed"]
    assert seed not in p["seeds"]
    cases = {}
    for case in p["synthetic"]["scenarios"]:
        x, y, phase = generate_stream(seed, case["name"], p)
        cases[case["name"]] = dict(rows=len(x), anomalies=int(y.sum()),
            data_sha256=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest())
    # Initial 3,000 observations are identical across all six scenarios.
    x, y, _ = generate_stream(seed, "drift_easy", p)
    center, scale = fit_transform_parameters(x[:1000])
    z = transform(x[:3064], center, scale)
    uni = RuleDetector(n_features=2, random_state=seed,
                       **p["models"]["unimneuron"]["kwargs"])
    hst = HalfSpaceTrees(seed=seed, **{k: v for k, v in p["models"]["hst"].items() if k != "seed"})
    calibration = []
    t0 = perf_counter()
    for i, row in enumerate(z):
        f = dict(zip(p["synthetic"]["features"], row))
        if i >= 1000:
            scores = (*uni.scores(row), hst.score_one(f))
            assert np.isfinite(scores).all()
            if i < 3000:
                calibration.append(scores)
        uni.learn(row)
        hst.learn_one(f)
    assert uni.K == len(z)
    assert not y[:3000].any()
    thresholds = np.quantile(calibration, .99, axis=0, method="higher")
    # The current Safe model uses no random draws; confirm same-input seed invariance.
    a = RuleDetector(n_features=2, n_classes=1, random_state=11)
    b = RuleDetector(n_features=2, n_classes=1, random_state=110)
    for row in z[:128]:
        a.learn(row)
        b.learn(row)
    assert a.scores(z[128]) == b.scores(z[128])
    output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(protocol_id=p["protocol_id"], protocol_sha256=digest(CONFIG_PATH),
        development_seed=seed, final_seeds_evaluated=[], real_test_rows_scored=0,
        scenarios=cases, synthetic_observations_processed=len(z),
        synthetic_smoke_test_rows=64, synthetic_smoke_metrics_computed=False,
        finite_scores=True, calibration_thresholds=thresholds.tolist(),
        rules_final=uni.n_rules_, rules_created=uni.rules_created,
        elapsed_seconds=perf_counter() - t0, seed_invariance_check=True,
        source_hashes={name: digest(Path(__file__).parent / name) for name in
            ["ENF_UnimNeuron_Safe.py", "anomaly_detection.py", "experiment_io.py",
             "m6_synthetic.py", "m6_preflight.py"]})
    save(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    preflight(project_path(parser.parse_args().output))
