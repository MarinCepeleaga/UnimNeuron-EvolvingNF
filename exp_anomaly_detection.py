"""T28 prequential anomaly experiment. Run with --help for the available streams."""

import argparse
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import river
import sklearn
from river.anomaly import HalfSpaceTrees
from sklearn.metrics import average_precision_score

from creditcard_feasibility import (
    FEATURES, FrozenScaler, RuleDetector, calibration_diagnostics, digest,
    load_data, model_configs, save,
)

SCENARIOS = ("stable-anomalies", "drift-anomalies", "drift-only")
PHASES = ("stable", "transition", "post_drift")


def synthetic_stream(scenario, seed):
    """Make paired demo streams with the same normal draws and anomaly positions."""
    spec = dict(warmup=500, calibration=1000, rows_per_phase=1000,
                normal_mean=[.35, .35], normal_sd=.04, drift_shift=[.25, .15],
                anomaly_mean=[.85, .85], anomaly_sd=.015, anomalies_per_phase=20)
    normal_rng, anomaly_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    width = spec["rows_per_phase"]
    start = spec["warmup"] + spec["calibration"]
    x = normal_rng.normal(spec["normal_mean"], spec["normal_sd"], size=(start + 3 * width, 2))
    if scenario != "stable-anomalies":
        shift = np.r_[np.zeros(width), np.linspace(0, 1, width), np.ones(width)]
        x[start:] += shift[:, None] * spec["drift_shift"]
    labels = np.zeros(3 * width, dtype=int)
    if scenario != "drift-only":
        count = spec["anomalies_per_phase"]
        for offset in range(0, len(labels), width):
            indices = offset + anomaly_rng.choice(width, size=count, replace=False)
            labels[indices] = 1
            x[start + indices] = anomaly_rng.normal(spec["anomaly_mean"], spec["anomaly_sd"], (count, 2))
    x = np.clip(x, 0, 1)
    metadata = pd.DataFrame(dict(position=np.arange(start + 1, len(x) + 1),
                                 phase=np.repeat(PHASES, width), label=labels))
    config = dict(dataset=scenario, purpose="M7 development demo", generator=spec,
                  preprocessing="Generated on the unit scale and clipped to [0, 1]")
    return x[:spec["warmup"]], x[spec["warmup"]:start], x[start:], metadata, ["x1", "x2"], config


def creditcard_stream(path):
    frame, audit = load_data(path, allow_missing_features=True)
    warm = frame.iloc[:5000].loc[lambda b: b.Class == 0]
    calibration = frame.iloc[5000:10000].loc[lambda b: b.Class == 0]
    test = frame.iloc[10000:]
    scaler = FrozenScaler(warm)
    metadata = pd.DataFrame(dict(position=test.index + 1, original_row=test.original_row,
                                 time=test.Time, label=test.Class)).reset_index(drop=True)
    config = dict(dataset="MLG-ULB Credit Card Fraud Detection", audit=audit,
                  preprocessing=dict(amount="log1p", mapping="0.5 + atan(z)/pi",
                                     missing_features="warm-up median",
                                     median=scaler.median.tolist(), scale=scaler.scale.tolist()))
    return scaler.transform(warm), scaler.transform(calibration), scaler.transform(test), metadata, FEATURES, config


class OnlineDetectors:
    def __init__(self, features, method, seed, *, configs=None, rule_detector=RuleDetector):
        self.features = features
        unim_config, hst_config = model_configs(len(features), seed) if configs is None else configs
        self.unim = rule_detector(**unim_config) if method != "hst" else None
        self.scorers = {}
        self.learners = {}
        self.config = {}
        if self.unim is not None:
            self.scorers["activation"] = ("unimneuron", self.unim.activation_score)
            self.scorers["distance"] = ("unimneuron", self.unim.distance_score)
            self.learners["unimneuron"] = self.unim.learn
            self.config["unimneuron"] = unim_config
        if method != "unimneuron":
            hst = HalfSpaceTrees(**hst_config)
            self.scorers["hst"] = ("hst", hst.score_one)
            self.learners["hst"] = hst.learn_one
            self.config["hst"] = hst_config

    def inputs(self, x):
        inputs = {"unimneuron": x}
        if "hst" in self.learners:
            inputs["hst"] = dict(zip(self.features, x))
        return inputs

    def warm_up(self, rows, *, on_update=None):
        if "hst" in self.learners and len(rows) < self.config["hst"]["window_size"]:
            raise ValueError("Warm-up must cover at least one full HST window")
        for index, x in enumerate(rows):
            inputs = self.inputs(x)
            for name, learn in self.learners.items():
                learn(inputs[name])
            if on_update is not None:
                on_update(index)

    def process(self, rows, thresholds=None, *, on_update=None):
        """Record all scores and alerts before updating either model once."""
        columns = {}
        for name in self.scorers:
            columns[name] = np.empty(len(rows))
            columns[name + "_score_seconds"] = np.empty(len(rows))
            if thresholds is not None:
                columns[name + "_alert"] = np.empty(len(rows), dtype=int)
        for name in self.learners:
            columns[name + "_update_seconds"] = np.empty(len(rows))
        if self.unim is not None:
            columns["rule_count"] = np.empty(len(rows), dtype=int)
            columns["rule_created"] = np.empty(len(rows), dtype=int)

        for index, x in enumerate(rows):
            inputs = self.inputs(x)
            for name, (learner, score) in self.scorers.items():
                start = perf_counter()
                value = score(inputs[learner])
                columns[name + "_score_seconds"][index] = perf_counter() - start
                if not np.isfinite(value):
                    raise ValueError(f"{name} returned a non-finite score at segment row {index + 1}")
                columns[name][index] = value
                if thresholds is not None:
                    columns[name + "_alert"][index] = value > thresholds[name]
            prior_creations = self.unim.rules_created if self.unim is not None else 0
            for name, learn in self.learners.items():
                start = perf_counter()
                learn(inputs[name])
                columns[name + "_update_seconds"][index] = perf_counter() - start
            if self.unim is not None:
                columns["rule_count"][index] = self.unim.n_rules_
                columns["rule_created"][index] = self.unim.rules_created - prior_creations
            if on_update is not None:
                on_update(index)
        return pd.DataFrame(columns)


def predictive_metrics(labels, scores, alerts):
    positive = labels == 1
    alerted = alerts == 1
    tp = int((positive & alerted).sum())
    fp = int((~positive & alerted).sum())
    fn = int(positive.sum()) - tp
    tn = len(labels) - tp - fp - fn
    f1_denominator = 2 * tp + fp + fn
    return dict(
        positives=tp + fn, prevalence=(tp + fn) / len(labels),
        ap=float(average_precision_score(labels, scores)) if tp + fn else None,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / f1_denominator if f1_denominator else None,
        false_alarm_rate=fp / (fp + tn) if fp + tn else None,
        tp=tp, fp=fp, tn=tn, fn=fn,
    )


def summarize(block, scope, scorers):
    for name, (learner, _) in scorers.items():
        metrics = dict(scope=scope, method=name, rows=len(block),
                       first_position=int(block.position.iloc[0]), last_position=int(block.position.iloc[-1]))
        metrics.update(predictive_metrics(block.label, block[name], block[name + "_alert"]))
        metrics.update(score_seconds=float(block[name + "_score_seconds"].sum()),
                       update_model=learner, update_seconds=float(block[learner + "_update_seconds"].sum()))
        if learner == "unimneuron":
            created = int(block.rule_created.sum())
            metrics.update(rule_count=int(block.rule_count.iloc[-1]),
                           rule_creations=created, rule_creation_rate=created / len(block))
        yield metrics


def checkpoint_metrics(rows, size, scorers):
    for start in range(0, len(rows), size):
        end = min(start + size, len(rows))
        yield from summarize(rows.iloc[start:end], "window", scorers)
        yield from summarize(rows.iloc[:end], "cumulative", scorers)


def run(args):
    if args.synthetic:
        warm, calibration, test, metadata, features, data_config = synthetic_stream(args.synthetic, args.seed)
        checkpoint_size = data_config["generator"]["rows_per_phase"]
    else:
        warm, calibration, test, metadata, features, data_config = creditcard_stream(args.csv)
        checkpoint_size = 10000

    detectors = OnlineDetectors(features, args.method, args.seed)
    source = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    save(out / "config.json", dict(
        **data_config, seed=args.seed, features=features, models=detectors.config,
        warmup_rows=len(warm), calibration_rows=len(calibration), test_rows=len(test),
        checkpoint_rows=checkpoint_size, calibration_quantile=.99, quantile_method="higher",
        alert_condition="score > frozen threshold",
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      river=river.__version__, sklearn=sklearn.__version__),
        git_commit=commit,
        source_hashes={name: digest(source / name) for name in
                       [Path(__file__).name, "creditcard_feasibility.py", "ENF_UnimNeuron_Safe.py"]},
    ))
    start = perf_counter()
    detectors.warm_up(warm)
    calibrated = detectors.process(calibration)[list(detectors.scorers)]
    diagnostics = calibration_diagnostics(calibrated)
    thresholds = {name: info["threshold"] for name, info in diagnostics.items()}
    calibrated.to_csv(out / "calibration_scores.csv", index=False)
    save(out / "thresholds.json", diagnostics)

    rows = pd.concat([metadata, detectors.process(test, thresholds)], axis=1)
    result_columns = [name for name in rows if not name.endswith("_seconds")]
    rows[result_columns].to_csv(out / "scores.csv.gz", index=False)
    metrics = list(summarize(rows, "overall", detectors.scorers))
    if "phase" in rows:
        for phase, block in rows.groupby("phase", sort=False):
            metrics.extend(summarize(block, phase, detectors.scorers))
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(checkpoint_metrics(rows, checkpoint_size, detectors.scorers)).to_csv(
        out / "checkpoints.csv", index=False,
    )
    save(out / "summary.json", dict(status="completed", elapsed_seconds=perf_counter() - start,
                                   feature_weights=detectors.unim.current_feature_weights.tolist()
                                   if detectors.unim is not None else None))
    print(pd.DataFrame(metrics).reindex(
        columns=["scope", "method", "ap", "false_alarm_rate", "rule_count", "rule_creations"],
    ).to_string(index=False, na_rep="n/a"))
    print(f"Saved results to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stream = parser.add_mutually_exclusive_group(required=True)
    stream.add_argument("--synthetic", choices=SCENARIOS, help="Paired M7 development streams")
    stream.add_argument("--csv", type=Path, help="Original Credit Card CSV; scores the full test segment")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--method", choices=("all", "hst", "unimneuron"), default="all")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
