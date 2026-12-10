"""Run the frozen T28 synthetic and Credit Card experiments sequentially."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import distributions
import os
from pathlib import Path
import platform
import shutil
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import river
import sklearn

from anomaly_detection import OnlineDetectors, calibration_diagnostics
from anomaly_metrics import checkpoint_metrics, summarize
from creditcard_data import FEATURES, FrozenScaler, load_data
from experiment_io import atomic_save, digest, read_json, save
from frozen_rule_detector import FrozenRuleDetector
from project_paths import project_path, dataset_path, comparable_identity
from m6_synthetic import CONFIG_PATH, fit_transform_parameters, generate_stream, load_protocol, transform

ROOT = Path(__file__).resolve().parent
PILOT_SCENARIOS = {"stable_none", "drift_none", "stable_easy", "drift_easy"}
SOURCE_FILES = (
    "exp_frozen_protocol.py", "m6_synthetic.py", "creditcard_data.py",
    "anomaly_detection.py", "anomaly_metrics.py", "experiment_io.py",
    "frozen_rule_detector.py", "ENF_UnimNeuron_Safe.py", "project_paths.py",
)


@dataclass(frozen=True)
class Run:
    dataset: str
    scenario: str
    seed: int
    method: str

    @property
    def path(self):
        return Path(self.dataset, self.scenario, f"seed_{self.seed}")


@dataclass
class Stream:
    warmup: np.ndarray
    calibration: np.ndarray
    test: np.ndarray
    warmup_positions: np.ndarray
    calibration_positions: np.ndarray
    metadata: pd.DataFrame
    features: list[str]
    config: dict


def plan(protocol, suite="all", pilot=False):
    """Keep the saved scenario and seed order, with the reserved seed for the pilot."""
    jobs = []
    if suite != "creditcard":
        seeds = [protocol["development_seed"]] if pilot else protocol["seeds"]
        scenarios = [case["name"] for case in protocol["synthetic"]["scenarios"]]
        if pilot:
            scenarios = [case for case in scenarios if case in PILOT_SCENARIOS]
        jobs.extend(Run("synthetic", scenario, seed, "all") for seed in seeds for scenario in scenarios)
    if suite != "synthetic" and not pilot:
        jobs.append(Run("creditcard", "unimneuron", protocol["seeds"][0], "unimneuron"))
        jobs.extend(Run("creditcard", "hst", seed, "hst") for seed in protocol["seeds"])
    return jobs


def frozen_synthetic(job, protocol):
    spec = protocol["synthetic"]
    x, y, phase = generate_stream(job.seed, job.scenario, protocol)
    w, c = spec["warmup_rows"], spec["calibration_rows"]
    offset = w + c
    if len(x) != offset + len(spec["phase_names"]) * spec["phase_rows"] or y[:offset].any():
        raise ValueError("Frozen synthetic generator returned unexpected segments")
    center, scale = fit_transform_parameters(x[:w])
    z = transform(x, center, scale)
    meta = pd.DataFrame({"position": np.arange(offset + 1, len(z) + 1),
                         "phase": phase[offset:], "label": y[offset:]})
    config = dict(stream_sha256=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
                  center=center.tolist(), scale=scale.tolist())
    return Stream(z[:w], z[w:offset], z[offset:], np.arange(1, w + 1),
                  np.arange(w + 1, offset + 1), meta, spec["features"], config)


def checked_creditcard(path, spec):
    frame, audit = load_data(path)
    if audit["sha256"] != spec["sha256"]:
        raise ValueError(f"{path} does not match the SHA-256 in the frozen protocol")
    if len(frame) != spec["rows"] or spec["features"] != FEATURES:
        raise ValueError("Credit Card shape or feature order differs from the frozen protocol")
    return frame, audit


def frozen_creditcard(source, spec):
    frame, audit = source
    w = spec["warmup_rows"]
    stop = w + spec["calibration_rows"]
    warmup = frame.iloc[:w].loc[lambda b: b.Class == 0]
    calibration = frame.iloc[w:stop].loc[lambda b: b.Class == 0]
    test = frame.iloc[stop:]
    scaler = FrozenScaler(warmup)
    meta = pd.DataFrame({"position": test.index + 1, "original_row": test.original_row,
                         "time": test.Time, "label": test.Class}).reset_index(drop=True)
    config = dict(stream_sha256=audit["sha256"], center=scaler.median.tolist(),
                  scale=scaler.scale.tolist(), amount_transform="log1p")
    return Stream(scaler.transform(warmup), scaler.transform(calibration), scaler.transform(test),
                  warmup.index.to_numpy() + 1, calibration.index.to_numpy() + 1,
                  meta, spec["features"], config)


def find_complete(folder):
    for attempt in sorted(folder.glob("attempt_*"), reverse=True):
        path = attempt / "summary.json"
        if path.is_file() and read_json(path)["status"] == "completed":
            return attempt
    return None


class Progress:
    def __init__(self, path, limit):
        self.started = perf_counter()
        self.limit = limit
        self.path = path
        self.state = dict(status="running", segment="preparing", last_position=0, test_rows_processed=0)

    def update(self, segment, positions):
        self.state["segment"] = segment

        def after_row(index):
            position = int(positions[index])
            self.state["last_position"] = position
            if segment == "test":
                self.state["test_rows_processed"] = index + 1
            self.check_deadline()
            if (index + 1) % 5000 == 0:
                self.write()

        return after_row

    def check_deadline(self):
        if perf_counter() - self.started >= self.limit:
            raise TimeoutError(f"{self.state['segment']} reached the {self.limit}-second run limit "
                               f"at position {self.state['last_position']}")

    def write(self, **fields):
        self.state.update(elapsed_seconds=perf_counter() - self.started, **fields)
        atomic_save(self.path, self.state)


def run_one(job, protocol, source, output):
    folder = output / job.path
    folder.mkdir(parents=True, exist_ok=True)
    number = 1 + max((int(p.name.split("_")[1]) for p in folder.glob("attempt_*")), default=0)
    attempt = folder / f"attempt_{number:03}"
    attempt.mkdir()
    progress = Progress(attempt / "summary.json", protocol["execution"]["max_seconds_per_run"])
    progress.write()
    try:
        spec = protocol[job.dataset]
        stream = (frozen_synthetic(job, protocol) if job.dataset == "synthetic"
                  else frozen_creditcard(source, spec))
        models = protocol["models"]
        unim = dict(models["unimneuron"]["kwargs"], n_features=len(stream.features), random_state=job.seed)
        hst = dict(models["hst"], seed=job.seed)
        detector = OnlineDetectors(stream.features, job.method, job.seed, configs=(unim, hst),
                                   rule_detector=FrozenRuleDetector)
        save(attempt / "config.json", dict(
            **asdict(job), **stream.config, models=detector.config, features=stream.features,
            warmup_rows=len(stream.warmup), calibration_rows=len(stream.calibration),
            test_rows=len(stream.test), checkpoint_rows=spec["checkpoint_test_rows"],
        ))
        detector.warm_up(stream.warmup, on_update=progress.update("warmup", stream.warmup_positions))
        cal = detector.process(stream.calibration,
                               on_update=progress.update("calibration", stream.calibration_positions))
        diagnostics = calibration_diagnostics(cal[list(detector.scorers)])
        thresholds = {name: row["threshold"] for name, row in diagnostics.items()}
        cal.assign(position=stream.calibration_positions).to_csv(attempt / "calibration.csv", index=False)
        save(attempt / "thresholds.json", diagnostics)
        test = detector.process(stream.test, thresholds,
                                on_update=progress.update("test", stream.metadata.position.to_numpy()))
        expected_updates = len(stream.warmup) + len(stream.calibration) + len(stream.test)
        if detector.unim is not None and detector.unim.K != expected_updates:
            raise RuntimeError("UnimNeuron update count differs from the number of online observations")
        rows = pd.concat([stream.metadata, test], axis=1)
        records = list(summarize(rows, "overall", detector.scorers))
        if job.dataset == "synthetic":
            for phase, block in rows.groupby("phase", sort=False):
                records.extend(summarize(block, phase, detector.scorers))
        pd.DataFrame(records).to_csv(attempt / "metrics.csv", index=False)
        checkpoints = checkpoint_metrics(rows, spec["checkpoint_test_rows"], detector.scorers)
        pd.DataFrame(checkpoints).to_csv(attempt / "checkpoints.csv", index=False)
        detail = rows[[col for col in rows if not col.endswith("_seconds")]]
        detail.to_csv(attempt / "scores.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 3})
        files = ("config.json", "calibration.csv", "thresholds.json", "metrics.csv", "checkpoints.csv", "scores.csv.gz")
        progress.check_deadline()
        progress.write(status="completed", artifacts_sha256={name: digest(attempt / name) for name in files})
    except (Exception, KeyboardInterrupt) as error:
        progress.write(status="incomplete", error_type=type(error).__name__, error=str(error))
        raise


def provenance():
    git = (subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
           if shutil.which("git") else None)
    cpu = platform.processor() or platform.machine()
    return dict(
        git_commit=git.stdout.strip() if git and git.returncode == 0 else None,
        source_hashes={p: digest(ROOT / p) for p in SOURCE_FILES}, protocol_sha256=digest(CONFIG_PATH),
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                         river=river.__version__, sklearn=sklearn.__version__,
                         os=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(),
                         memory_bytes=psutil.virtual_memory().total),
        packages=sorted({f"{dist.metadata['Name']}=={dist.version}" for dist in distributions()
                         if dist.metadata.get("Name")}),
    )


def run_batch(output, csv_path, suite, pilot, resume):
    protocol = load_protocol()
    if protocol["status"] != "frozen" or protocol["execution"]["parallel_runs"]:
        raise ValueError("Expected the frozen sequential T28 protocol")
    if (protocol["online"]["threshold_quantile"], protocol["online"]["quantile_method"],
            protocol["online"]["alert_comparison"]) != (.99, "higher", ">"):
        raise ValueError("Calibration settings differ from the evaluator")
    jobs = plan(protocol, suite, pilot)
    if not jobs:
        raise ValueError("The development pilot only runs synthetic streams")
    identity = dict(protocol_id=protocol["protocol_id"], pilot=pilot, jobs=[asdict(job) for job in jobs],
                    reference_environment=protocol["environment"], **provenance())
    source = None
    if any(job.dataset == "creditcard" for job in jobs):
        source = checked_creditcard(csv_path, protocol["creditcard"])
    batch = output / "batch.json"
    output.mkdir(parents=True, exist_ok=resume)
    lock = output / ".running"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()}\n")
    try:
        if resume and comparable_identity(read_json(batch)["identity"]) != comparable_identity(identity):
            raise ValueError("Batch identity changed; use a new output directory for a different source or environment")
        if source is not None:
            save(output / "creditcard_audit.json", source[1])
        completed = [job.path.as_posix() for job in jobs if find_complete(output / job.path)]
        state = dict(identity=identity, status="running", completed=completed)
        atomic_save(batch, state)
        print(f"Frozen batch: {len(jobs)} scheduled runs, {len(completed)} already complete", flush=True)
        for index, job in enumerate(jobs, 1):
            key = job.path.as_posix()
            if key in completed:
                continue
            print(f"[{index}/{len(jobs)}] Running {job.dataset}/{job.scenario}, seed {job.seed} ({job.method})",
                  flush=True)
            try:
                run_one(job, protocol, source, output)
            except (Exception, KeyboardInterrupt):
                atomic_save(batch, {**state, "status": "incomplete", "failed_run": key})
                raise
            completed.append(key)
            atomic_save(batch, state)
            print(f"[{index}/{len(jobs)}] Complete", flush=True)
        atomic_save(batch, {**state, "status": "completed"})
        print(f"Finished {len(completed)} runs in {output}", flush=True)
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Local output directory for one batch")
    parser.add_argument("--csv", type=Path, default=None, help="CSV path or T28_CREDITCARD_CSV; relative to project root")
    parser.add_argument("--suite", choices=["all", "synthetic", "creditcard"], default="all")
    parser.add_argument("--pilot", action="store_true", help="Four synthetic scenarios on the reserved development seed")
    parser.add_argument("--resume", action="store_true", help="Continue the same batch, keeping completed runs")
    args = parser.parse_args()
    try:
        run_batch(project_path(args.output), dataset_path(args.csv), args.suite, args.pilot, args.resume)
    except (OSError, ValueError, TimeoutError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
