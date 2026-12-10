"""Verify and summarize a complete T28 final batch under the frozen M6 protocol."""

import argparse
from project_paths import project_path
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd

from experiment_io import digest, read_json, save
from exp_frozen_protocol import find_complete, plan
from m6_synthetic import CONFIG_PATH, load_protocol

METHODS = {"activation": "Activation", "distance": "Distance", "hst": "HST"}
COLORS = {"activation": "#277da1", "distance": "#d17a22", "hst": "#39815e"}
PREDICTIVE = ["ap", "precision", "recall", "f1", "false_alarm_rate", "tp", "fp", "tn", "fn", "prevalence"]
STRUCTURAL = ["rule_count", "rule_creations", "rule_creation_rate"]
ACCEPTED_FILES = {"config.json", "calibration.csv", "thresholds.json", "metrics.csv",
                  "checkpoints.csv", "scores.csv.gz"}


def load_final(directory, protocol):
    """Require the full planned matrix and check the artifacts against their saved hashes."""
    manifest = read_json(directory / "batch.json")
    identity = manifest["identity"]
    jobs = plan(protocol)
    if (manifest["status"] != "completed" or identity["pilot"]
            or identity["protocol_sha256"] != digest(CONFIG_PATH)
            or manifest["completed"] != [job.path.as_posix() for job in jobs]):
        raise ValueError("Expected the complete final batch matching the frozen M6 protocol")
    inputs = []
    checkpoints = []
    for job in jobs:
        attempt = find_complete(directory / job.path)
        if attempt is None:
            raise ValueError(f"Missing completed run: {job.path}")
        report = read_json(attempt / "summary.json")
        artifacts = report["artifacts_sha256"]
        if set(artifacts) != ACCEPTED_FILES:
            raise ValueError(f"Unexpected set of outputs: {attempt}")
        for name, saved_hash in artifacts.items():
            if digest(attempt / name) != saved_hash:
                raise ValueError(f"Output failed its recorded SHA-256: {attempt / name}")
        config = read_json(attempt / "config.json")
        spec = protocol[job.dataset]
        methods = list(METHODS) if job.method == "all" else (
            ["activation", "distance"] if job.method == "unimneuron" else ["hst"]
        )
        if job.dataset == "synthetic":
            scopes = ["overall", *spec["phase_names"]]
            expected_rows = len(spec["phase_names"]) * spec["phase_rows"]
        else:
            scopes = ["overall"]
            expected_rows = spec["rows"] - spec["warmup_rows"] - spec["calibration_rows"]
            if config["stream_sha256"] != spec["sha256"]:
                raise ValueError(f"Unexpected Credit Card input: {attempt}")
        if report["test_rows_processed"] != expected_rows or config["test_rows"] != expected_rows:
            raise ValueError(f"Unexpected test length: {attempt}")
        records = pd.read_csv(attempt / "metrics.csv", float_precision="round_trip")
        checkpoint = pd.read_csv(attempt / "checkpoints.csv", float_precision="round_trip")
        expected_grid = [(scope, method) for scope in scopes for method in methods]
        if list(zip(records.scope, records.method)) != expected_grid:
            raise ValueError(f"Unexpected metrics grid: {attempt}")
        endpoint = checkpoint.loc[checkpoint.scope == "cumulative", ["method", "rows"]]
        windows = (expected_rows + spec["checkpoint_test_rows"] - 1) // spec["checkpoint_test_rows"]
        if len(checkpoint) != 2 * windows * len(methods) or (
                endpoint.loc[endpoint.rows == expected_rows, "method"].tolist() != methods):
            raise ValueError(f"Incomplete checkpoints: {attempt}")
        inputs.append(records.assign(dataset=job.dataset, scenario=job.scenario, seed=job.seed))
        checkpoints.append(checkpoint.assign(dataset=job.dataset, scenario=job.scenario, seed=job.seed))
    return pd.concat(inputs, ignore_index=True), pd.concat(checkpoints, ignore_index=True)


def summary(frame, groups, columns):
    long = frame.melt(id_vars=groups, value_vars=columns, var_name="metric", value_name="value")
    return (long.groupby(groups + ["metric"], sort=False).value
            .agg(n="count", mean="mean", sample_sd="std").reset_index())


def paired_results(synthetic, protocol):
    seeds = protocol["seeds"]
    spec = protocol["statistics"]["bootstrap"]
    rng = np.random.Generator(np.random.PCG64(spec["seed"]))
    indices = rng.integers(len(seeds), size=(spec["n_resamples"], len(seeds)))

    def series(scenario, scope, method, metric):
        selected = synthetic.loc[(synthetic.scenario == scenario) & (synthetic.scope == scope)
                                 & (synthetic.method == method)]
        ordered = selected.set_index("seed").loc[seeds, metric].to_numpy(dtype=float)
        if ordered.shape != (len(seeds),) or not np.isfinite(ordered).all():
            raise ValueError(f"Incomplete paired values for {scenario}/{scope}/{method}/{metric}")
        return ordered

    comparisons = []
    individuals = []

    def compare(metric, scope, left_scenario, left_method, right_scenario, right_method):
        left = series(left_scenario, scope, left_method, metric)
        right = series(right_scenario, scope, right_method, metric)
        delta = left - right
        distribution = delta[indices].mean(axis=1)
        lo, hi = np.percentile(distribution, spec["ci_percentiles"], method=spec["quantile_method"])
        subject = dict(metric=metric, scope=scope, left_scenario=left_scenario, left_method=left_method,
                       right_scenario=right_scenario, right_method=right_method)
        comparisons.append(dict(**subject, n=len(seeds), mean_difference=delta.mean(),
                                sample_sd=delta.std(ddof=1), lower=lo, upper=hi))
        individuals.extend(dict(**subject, seed=seed, left=lval, right=rval, difference=diff)
                           for seed, lval, rval, diff in zip(seeds, left, right, delta))

    for scenario in protocol["synthetic"]["scenarios"]:
        if scenario["anomaly"] != "none":
            for method in ("activation", "distance"):
                name = scenario["name"]
                compare("ap", "overall", name, method, name, "hst")
    for method in ("activation", "distance"):
        compare("false_alarm_rate", "transition", "drift_none", method, "drift_none", "hst")
    for method in METHODS:
        compare("false_alarm_rate", "transition", "drift_none", method, "stable_none", method)
    return pd.DataFrame(comparisons), pd.DataFrame(individuals), indices


def timing_results(metrics):
    # One row per score and one per update function. Activation and distance share an update.
    overall = metrics.loc[metrics.scope == "overall"].copy()
    overall["score_us_per_row"] = overall.score_seconds / overall.rows * 1_000_000
    score = overall[["dataset", "scenario", "seed", "method", "score_us_per_row"]].rename(
        columns={"score_us_per_row": "microseconds_per_row"},
    ).assign(operation="score")
    updates = overall.drop_duplicates(["dataset", "scenario", "seed", "update_model"]).copy()
    updates["microseconds_per_row"] = updates.update_seconds / updates.rows * 1_000_000
    update = updates[["dataset", "scenario", "seed", "update_model", "microseconds_per_row"]].rename(
        columns={"update_model": "method"},
    ).assign(operation="update")
    return pd.concat([score, update], ignore_index=True)


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


def curve(ax, frame, metric, color, label, offset=0, bounds=None):
    series = frame.groupby("last_position", sort=True)[metric].agg(["mean", "std"])
    x = series.index.to_numpy() - offset
    if not len(x):
        raise ValueError(f"No data for plot series {label}")
    mu, sd = series["mean"].to_numpy(), series["std"].to_numpy()
    ax.plot(x, mu, marker="o", markersize=2.8, linewidth=1.6, color=color, label=label)
    if np.isfinite(sd).any():
        low, high = mu - sd, mu + sd
        if bounds is not None:
            low, high = np.clip(low, *bounds), np.clip(high, *bounds)
        ax.fill_between(x, low, high, color=color, alpha=.13, linewidth=0)


def figures(metrics, checkpoints, output, protocol):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": .20})
    synthetic = metrics.loc[(metrics.dataset == "synthetic") & (metrics.scope == "overall")]
    syn_check = checkpoints.loc[(checkpoints.dataset == "synthetic") & (checkpoints.scope == "window")]
    offset = protocol["synthetic"]["warmup_rows"] + protocol["synthetic"]["calibration_rows"]
    phase_rows = protocol["synthetic"]["phase_rows"]

    fig, ax = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
    cases = ["stable_easy", "drift_easy", "stable_hard", "drift_hard"]
    x = np.arange(len(cases))
    for i, (method, label) in enumerate(METHODS.items()):
        sub = synthetic.loc[synthetic.method == method]
        stats = sub.groupby("scenario").ap.agg(["mean", "std"]).loc[cases]
        ax.errorbar(x + (i - 1) * .19, stats["mean"], yerr=stats["std"], fmt="o", capsize=3,
                    color=COLORS[method], label=label, linewidth=1.5)
    ax.set_xticks(x, ["Stable\neasy", "Drift\neasy", "Stable\nhard", "Drift\nhard"])
    ax.set_ylabel("Average precision")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Synthetic anomaly ranking across ten seeds (mean ± SD)")
    save_figure(fig, output, "synthetic_average_precision")

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.7, 3.5), layout="constrained")
    for ax, scenario, title in zip(axes, ["stable_none", "drift_none"], ["Stable control", "Drift only"]):
        case = syn_check.loc[syn_check.scenario == scenario]
        for method, label in METHODS.items():
            curve(ax, case.loc[case.method == method], "false_alarm_rate", COLORS[method], label, offset, (0, 1))
        ax.axvspan(phase_rows, phase_rows * 2, color="#dbe3eb", alpha=.30)
        ax.set_title(title)
        ax.set_xlabel("Test observations processed")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Window false-alarm rate")
    axes[1].legend(frameon=False)
    fig.suptitle("Normal-only streams. Lines show means and bands show one SD")
    save_figure(fig, output, "synthetic_window_false_alarms")

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.7, 3.5), layout="constrained")
    for ax, prefix, title in zip(axes, ["stable", "drift"], ["Stable", "Drift"]):
        for case, color in zip(["none", "easy", "hard"], COLORS.values()):
            sub = syn_check.loc[(syn_check.scenario == f"{prefix}_{case}") & (syn_check.method == "activation")]
            curve(ax, sub, "rule_count", color, case.title(), offset)
        ax.axvspan(phase_rows, phase_rows * 2, color="#dbe3eb", alpha=.30)
        ax.set_title(title)
        ax.set_xlabel("Test observations processed")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0].set_ylabel("Rules after update")
    axes[1].legend(title="Anomaly type", frameon=False)
    fig.suptitle("UnimNeuron rule growth. Lines show means and bands show one SD")
    save_figure(fig, output, "synthetic_rule_growth")

    fig, ax = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
    real = checkpoints.loc[(checkpoints.dataset == "creditcard") & (checkpoints.scope == "cumulative")]
    offset = protocol["creditcard"]["warmup_rows"] + protocol["creditcard"]["calibration_rows"]
    for method, label in METHODS.items():
        curve(ax, real.loc[real.method == method], "ap", COLORS[method], label, offset, (0, 1))
    ax.set_xlabel("Chronological test transactions processed")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel("Cumulative average precision")
    ax.set_title("Credit Card. HST mean ± SD across ten seeds")
    ax.legend(frameon=False)
    save_figure(fig, output, "creditcard_cumulative_average_precision")


def analyze(batch, output):
    protocol = load_protocol()
    metrics, checkpoints = load_final(batch, protocol)
    synthetic = metrics.loc[metrics.dataset == "synthetic"]
    credit = metrics.loc[metrics.dataset == "creditcard"]
    syn_summary = summary(synthetic, ["scenario", "scope", "method"], PREDICTIVE + STRUCTURAL)
    real_summary = summary(credit, ["method"], PREDICTIVE + STRUCTURAL)
    contrasts, seed_differences, indices = paired_results(synthetic, protocol)
    timing = timing_results(metrics)
    data = {
        "run_metrics": metrics, "run_checkpoints": checkpoints,
        "synthetic_summary": syn_summary, "creditcard_summary": real_summary,
        "paired_contrasts": contrasts, "paired_differences_by_seed": seed_differences,
        "timing_by_run": timing,
        "timing_summary": summary(timing, ["dataset", "scenario", "operation", "method"], ["microseconds_per_row"]),
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, table in data.items():
        table.to_csv(output / f"{name}.csv", index=False)
    np.save(output / "bootstrap_indices.npy", indices)
    figures(metrics, checkpoints, output, protocol)
    save(output / "analysis_manifest.json", dict(
        status="completed", protocol_id=protocol["protocol_id"],
        protocol_sha256=digest(CONFIG_PATH), batch_sha256=digest(batch / "batch.json"),
        script_sha256=digest(Path(__file__)), n_runs=len(plan(protocol)),
        n_contrasts=len(contrasts), bootstrap=protocol["statistics"]["bootstrap"],
        interval_description="Pointwise descriptive percentile bootstrap intervals on paired seed differences",
        output_sha256={path.name: digest(path) for path in sorted(output.iterdir()) if path.is_file()},
    ))
    print(f"Verified {len(plan(protocol))} runs. Saved {len(contrasts)} contrasts, summary tables and figures in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        analyze(project_path(args.batch), project_path(args.output))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
