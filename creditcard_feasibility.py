"""M6 technical checks; no tuning and no final experiment. Run with --help."""
import argparse
from project_paths import ROOT, project_path, dataset_path
import json
import platform
import subprocess
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import river
from river.anomaly import HalfSpaceTrees

from anomaly_detection import RuleDetector, calibration_diagnostics, model_configs
from creditcard_data import FEATURES, FrozenScaler, load_data, raw_features as raw_features
from experiment_io import digest, save


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    df, audit = load_data(args.csv)
    save(out / "data_audit.json", audit)
    warm = df.iloc[:5000].loc[lambda b: b.Class == 0]
    cal = df.iloc[5000:10000].loc[lambda b: b.Class == 0]
    scaler = FrozenScaler(warm)
    save(out / "preprocessing.json", dict(features=FEATURES, median=scaler.median.tolist(),
         scale=scaler.scale.tolist(), amount="log1p", mapping="0.5 + atan(z)/pi"))
    defaults, hst_config = model_configs(len(FEATURES), args.seed)
    sources = (Path(__file__).name, "creditcard_data.py", "anomaly_detection.py",
               "experiment_io.py", "ENF_UnimNeuron_Safe.py")
    save(out / "config.json", dict(purpose="M6 feasibility only; no tuning", seed=args.seed,
        smoke_test_rows=args.test_rows, methods=args.method, unimneuron=defaults, hst=hst_config,
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      pandas=pd.__version__, river=river.__version__),
        source_hashes={p: digest(ROOT / p) for p in sources},
        git_commit=(subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None) if shutil.which("git") else None))
    uni = RuleDetector(**defaults) if args.method != "hst" else None
    hst = HalfSpaceTrees(**hst_config) if args.method != "unimneuron" else None
    timing = dict(score_seconds=0., update_seconds=0.)

    def process(x, score=True):
        features = dict(zip(FEATURES, x))
        start = perf_counter()
        result = {}
        if score:
            if uni:
                result["activation"], result["distance"] = uni.scores(x)
            if hst:
                result["hst"] = float(hst.score_one(features))
            if not all(np.isfinite(v) for v in result.values()):
                raise ValueError("Non-finite score")
        timing["score_seconds"] += perf_counter() - start
        start = perf_counter()
        if uni:
            before = uni.K
            uni.learn(x)
            assert uni.K == before + 1, "Exactly one update required"
        if hst:
            hst.learn_one(features)
        timing["update_seconds"] += perf_counter() - start
        return result

    start = perf_counter()
    for i, x in enumerate(scaler.transform(warm), 1):
        process(x, score=False)
        if i % 1000 == 0:
            print(f"Warm-up {i}/{len(warm)}; rules={uni.n_rules_ if uni else 'n/a'}", flush=True)
    calibration = []
    for i, x in enumerate(scaler.transform(cal), 1):
        calibration.append(process(x))
        if i % 1000 == 0:
            print(f"Calibration {i}/{len(cal)}", flush=True)
    scores = pd.DataFrame(calibration)
    diagnostics = calibration_diagnostics(scores)
    thresholds = {k: report["threshold"] for k, report in diagnostics.items()}
    save(out / "thresholds.json", diagnostics)
    # Optional test prefix is explicitly recorded as viewed development evidence.
    test = df.iloc[10000:10000 + args.test_rows]
    records = []
    for row, x in zip(test.itertuples(), scaler.transform(test)):
        result = process(x)
        records.append(dict(position=int(row.Index + 1), original_row=int(row.original_row),
            label=int(row.Class), **result,
            **{k + "_alert": int(v > thresholds[k]) for k, v in result.items()}))
    if records:
        save(out / "smoke_scores.json", records)
    summary = dict(status="completed", final_experiment=False, total_seconds=perf_counter() - start,
        **timing, warmup_updates=len(warm), calibration_updates=len(cal),
        test_rows_viewed=len(test), test_frauds_viewed=int(test.Class.sum()),
        rule_count=uni.n_rules_ if uni else None,
        rule_creations=uni.rules_created if uni else None,
        constant_class_weights=uni.current_feature_weights.tolist() if uni else None)
    save(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing runs are never overwritten")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--method", choices=["all", "hst", "unimneuron"], default="all")
    parser.add_argument("--test-rows", type=int, default=0, help="Default keeps final test scores unseen")
    args = parser.parse_args()
    args.output = project_path(args.output)
    args.csv = dataset_path(args.csv)
    if not 0 <= args.test_rows <= 10000:
        parser.error("Feasibility test prefix must be between 0 and 10000")
    run(args)
