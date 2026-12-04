"""M6 technical checks; no tuning and no final experiment. Run with --help."""
import argparse
import hashlib
import inspect
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import river
from river.anomaly import HalfSpaceTrees
from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_data(path, *, allow_missing_features=False):
    df = pd.read_csv(path)
    if set(df.columns) != set(FEATURES + ["Time", "Class"]):
        raise ValueError("Unexpected CSV schema")
    if len(df) <= 10000 or not df.Class.isin([0, 1]).all():
        raise ValueError("Insufficient rows or invalid labels")
    required = df[["Time", "Class"]] if allow_missing_features else df
    if not np.isfinite(required.to_numpy(dtype=float)).all() or np.isinf(df.to_numpy(dtype=float)).any():
        raise ValueError("Missing/non-finite data: review before continuing")
    if (df.Amount < 0).any():
        raise ValueError("Negative Amount")
    report = dict(rows=len(df), columns=len(df.columns),
                  missing_values=int(df.isna().sum().sum()),
                  duplicate_rows=int(df.duplicated().sum()),
                  original_time_sorted=bool(df.Time.is_monotonic_increasing),
                  time_span_seconds=float(df.Time.max() - df.Time.min()),
                  sha256=digest(path), segments={})
    df["original_row"] = np.arange(1, len(df) + 1)
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    for name, a, b in [("warmup", 0, 5000), ("calibration", 5000, 10000),
                       ("test", 10000, len(df))]:
        block = df.iloc[a:b]
        report["segments"][name] = dict(rows=len(block),
            normal=int((block.Class == 0).sum()), fraud=int(block.Class.sum()),
            first_position=a + 1, last_position=b)
    return df, report


def raw_features(df):
    x = df[FEATURES].to_numpy(dtype=float, copy=True)
    x[:, -1] = np.log1p(x[:, -1])
    return x


class FrozenScaler:
    def __init__(self, warm_normal):
        x = raw_features(warm_normal)
        if not len(x) or np.isnan(x).all(axis=0).any():
            raise ValueError("Warm-up needs at least one valid normal value for every feature")
        self.median = np.nanmedian(x, axis=0)
        self.scale = np.subtract(*np.nanpercentile(x, [75, 25], axis=0))
        self.scale = np.where(self.scale == 0, np.nanstd(x, axis=0), self.scale)
        self.scale = np.where(self.scale == 0, 1., self.scale)

    def transform(self, frame):
        x = raw_features(frame)
        x = np.where(np.isnan(x), self.median, x)
        return .5 + np.arctan((x - self.median) / self.scale) / np.pi


class RuleDetector(EvolvingNeuroFuzzyUnimSafe):
    """Thin adapter: preserve original model, count creations, expose both scores."""
    def __init__(self, **kwargs):
        self.rules_created = 0
        super().__init__(**kwargs)

    def _create_rule(self, *args, **kwargs):
        super()._create_rule(*args, **kwargs)
        self.rules_created += 1

    def activation_score(self, x):
        if not self.rules:
            raise RuntimeError("Warm-up must create rules before scoring")
        activations, _ = self._compute_rule_activations_and_dists(x)
        return float(1 - activations.max())

    def distance_score(self, x):
        # Original internal distance is Chebyshev; M6 explicitly proposes Euclidean.
        centers = np.stack([r.center for r in self.rules])
        return float(np.linalg.norm(centers - x, axis=1).min())

    def scores(self, x):
        return self.activation_score(x), self.distance_score(x)

    def learn(self, x):
        self.partial_fit(x.reshape(1, -1), np.array([0]))


def model_configs(n_features, seed):
    unim = {k: v.default for k, v in inspect.signature(EvolvingNeuroFuzzyUnimSafe).parameters.items()
            if v.default is not inspect.Parameter.empty}
    unim.update(n_features=n_features, n_classes=1, random_state=seed)
    hst = dict(n_trees=10, height=8, window_size=250, seed=seed)
    return unim, hst


def calibration_diagnostics(scores):
    if scores.empty:
        raise ValueError("No normal observations available for threshold calibration")
    diagnostics = {}
    for name in scores:
        values = scores[name]
        threshold = float(np.quantile(values, .99, method="higher"))
        diagnostics[name] = dict(threshold=threshold,
            calibration_fpr=float((values > threshold).mean()),
            min=float(values.min()), max=float(values.max()),
            unique_scores=int(values.nunique()))
    return diagnostics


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
    save(out / "config.json", dict(purpose="M6 feasibility only; no tuning", seed=args.seed,
        smoke_test_rows=args.test_rows, methods=args.method, unimneuron=defaults, hst=hst_config,
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      pandas=pd.__version__, river=river.__version__),
        source_hashes={p: digest(Path(p)) for p in [__file__, "ENF_UnimNeuron_Safe.py"]},
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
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
    parser.add_argument("--csv", type=Path, default=Path("data/creditcard.csv"))
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing runs are never overwritten")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--method", choices=["all", "hst", "unimneuron"], default="all")
    parser.add_argument("--test-rows", type=int, default=0, help="Default keeps final test scores unseen")
    args = parser.parse_args()
    if not 0 <= args.test_rows <= 10000:
        parser.error("Feasibility test prefix must be between 0 and 10000")
    run(args)
