"""Run isolated T28-v3 models with hard wall-time and sampled RSS budgets."""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import psutil

from anomaly_detection import calibration_diagnostics
from detectors_v3 import DetectorsV3, MODELS, SCORES
from experiment_io import atomic_save, digest, read_json, save
from exp_frozen_protocol import (SOURCE_FILES, checked_creditcard, frozen_creditcard,
                                 frozen_synthetic, provenance)
from metrics_v3 import summarize, checkpoints
from project_paths import project_path, dataset_path, relative_path, comparable_identity, java_runtime_files

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'configs/t28_v3_protocol.json'
ARTIFACTS = ('config.json', 'calibration.csv', 'thresholds.json', 'metrics.csv',
             'checkpoints.csv', 'scores.csv.gz')


@dataclass(frozen=True)
class Job:
    dataset: str
    scenario: str
    seed: int
    method: str

    @property
    def key(self):
        return f'{self.dataset}/{self.scenario}/{self.method}/seed_{self.seed}'


def plan(protocol, pilot=False):
    seeds = [protocol['development_seed']] if pilot else protocol['seeds']
    jobs = [Job('synthetic', s['name'], seed, model)
            for seed in seeds for s in protocol['synthetic']['scenarios'] for model in MODELS]
    for model in MODELS:
        real_seeds = seeds if model in ('hst', 'oif') else seeds[:1]
        jobs.extend(Job('creditcard', 'chronological', seed, model) for seed in real_seeds)
    return jobs


def protocol_signature(protocol):
    p = dict(protocol)
    for name in ('status', 'frozen_on', 'freeze_evidence'):
        p.pop(name, None)
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()


def identity(protocol, csv):
    p = provenance()
    sources = set(SOURCE_FILES) | {'exp_v3.py', 'detectors_v3.py', 'metrics_v3.py',
                                 'analyze_v3.py', 'requirements.txt', 'requirements-m6.txt', 'scripts/t28-v3',
                                 'project_paths.py', 'run_project.py'} | {x.name for x in ROOT.glob('test_*.py')}
    p['source_hashes'] = {name: digest(ROOT / name) for name in sorted(sources)}
    p['protocol_sha256'] = protocol_signature(protocol)
    p['dataset_sha256'] = digest(csv)
    p['runtime_environment'] = {name: os.environ.get(name) for name in
                                ('CAPYMOA_JVM_ARGS', 'OMP_NUM_THREADS',
                                 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    p['java_runtime_hashes'] = {name: digest(path) for name, path in java_runtime_files().items()}
    return p


def load_protocol(path=PROTOCOL):
    p = read_json(path)
    if p['protocol_id'] != 'T28-v3' or set(p['models']) != set(MODELS):
        raise ValueError('Expected the four-model T28-v3 protocol')
    if (p['online']['threshold_quantile'], p['online']['quantile_method'],
        p['online']['alert_comparison'], p['online']['calibration_update'],
        p['preprocessing']['frozen']) != (.99, 'higher', '>', True, True):
        raise ValueError('Unsupported online evaluation policy')
    return p


def verify_run(folder, job, protocol, pilot):
    report = read_json(folder / 'summary.json')
    if report['status'] != 'completed' or set(report['artifacts_sha256']) != set(ARTIFACTS):
        raise ValueError(f'Incomplete run: {folder}')
    for name, expected in report['artifacts_sha256'].items():
        if digest(folder / name) != expected:
            raise ValueError(f'Artifact hash mismatch: {folder / name}')
    config = read_json(folder / 'config.json')
    if config['job'] != asdict(job) or config['protocol_signature'] != protocol_signature(protocol):
        raise ValueError('Run configuration mismatch')
    expected = (protocol['synthetic']['phase_rows'] * 3 if job.dataset == 'synthetic' else
                protocol['execution']['pilot_creditcard_test_rows'] if pilot else
                protocol['creditcard']['rows'] - protocol['creditcard']['warmup_rows'] - protocol['creditcard']['calibration_rows'])
    if config['test_rows'] != expected or report['test_rows_processed'] != expected:
        raise ValueError('Truncated run')
    if job.dataset == 'creditcard' and config['stream_sha256'] != protocol['creditcard']['sha256']:
        raise ValueError('Wrong Credit Card stream')
    if report['updates'] != config['warmup_rows'] + config['calibration_rows'] + expected:
        raise ValueError('Incorrect update count')
    metrics = pd.read_csv(folder / 'metrics.csv')
    scopes = ['overall', *protocol['synthetic']['phase_names']] if job.dataset == 'synthetic' else ['overall']
    if list(zip(metrics.scope, metrics.method)) != [(scope, method) for scope in scopes for method in SCORES[job.method]]:
        raise ValueError('Incomplete metric grid')
    checkpoint = pd.read_csv(folder / 'checkpoints.csv')
    size = protocol[job.dataset]['checkpoint_test_rows']
    if len(checkpoint) != 2 * ((expected + size - 1) // size) * len(SCORES[job.method]):
        raise ValueError('Incomplete checkpoint grid')
    scores = pd.read_csv(folder / 'scores.csv.gz')
    if len(scores) != expected or not scores.position.is_monotonic_increasing or scores.position.duplicated().any():
        raise ValueError('Invalid score positions')
    if not np.isfinite(scores[list(SCORES[job.method])].to_numpy()).all():
        raise ValueError('Non-finite score artifact')
    return report


def completed_attempt(folder, job, protocol, pilot):
    for attempt in sorted(folder.glob('attempt_*'), reverse=True):
        summary = attempt / 'summary.json'
        if summary.exists() and read_json(summary)['status'] == 'completed':
            verify_run(attempt, job, protocol, pilot)
            return attempt
    return None


def worker(request):
    req = read_json(request)
    job, p, folder = Job(**req['job']), req['protocol'], request.resolve().parent
    state = dict(status='running', segment='preparing', last_position=0, test_rows_processed=0)
    def progress(segment, positions):
        state['segment'] = segment
        atomic_save(folder / 'progress.json', state)
        def update(i):
            state['last_position'] = int(positions[i])
            if segment == 'test':
                state['test_rows_processed'] = i + 1
            if (i + 1) % 100 == 0 or i + 1 == len(positions):
                atomic_save(folder / 'progress.json', state)
        return update
    try:
        if job.dataset == 'synthetic':
            stream = frozen_synthetic(job, p)
        else:
            source = checked_creditcard(dataset_path(os.environ.get('T28_WORKER_CSV', req['csv'])), p['creditcard'])
            stream = frozen_creditcard(source, p['creditcard'])
            if req['pilot']:
                n = p['execution']['pilot_creditcard_test_rows']
                stream.test = stream.test[:n]
                stream.metadata = stream.metadata.iloc[:n].copy()
        detector = DetectorsV3(stream.features, job.method, job.seed, p['models'])
        save(folder / 'config.json', dict(job=asdict(job), protocol_signature=protocol_signature(p),
             **stream.config, models=detector.config, features=stream.features,
             warmup_rows=len(stream.warmup), calibration_rows=len(stream.calibration), test_rows=len(stream.test)))
        detector.warm_up(stream.warmup, on_update=progress('warmup', stream.warmup_positions))
        cal = detector.process(stream.calibration, on_update=progress('calibration', stream.calibration_positions))
        diagnostics = calibration_diagnostics(cal[list(detector.scorers)])
        thresholds = {name: item['threshold'] for name, item in diagnostics.items()}
        cal.assign(position=stream.calibration_positions).to_csv(folder / 'calibration.csv', index=False)
        save(folder / 'thresholds.json', diagnostics)
        before = time.perf_counter()
        test = detector.process(stream.test, thresholds, on_update=progress('test', stream.metadata.position.to_numpy()))
        test_seconds = time.perf_counter() - before
        rows = pd.concat([stream.metadata, test], axis=1)
        records = list(summarize(rows, 'overall', detector.scorers))
        if job.dataset == 'synthetic':
            for phase in p['synthetic']['phase_names']:
                records.extend(summarize(rows.loc[rows.phase == phase], phase, detector.scorers))
        pd.DataFrame(records).to_csv(folder / 'metrics.csv', index=False)
        pd.DataFrame(checkpoints(rows, p[job.dataset]['checkpoint_test_rows'], detector.scorers)).to_csv(folder / 'checkpoints.csv', index=False)
        rows.drop(columns=[c for c in rows if c.endswith('_seconds')]).to_csv(folder / 'scores.csv.gz', index=False)
        expected = len(stream.warmup) + len(stream.calibration) + len(stream.test)
        if detector.updates != expected or (detector.unim is not None and detector.unim.K != expected):
            raise ValueError('Learner update count mismatch')
        atomic_save(folder / 'worker_result.json', dict(**state, updates=detector.updates,
                    test_seconds=test_seconds, artifacts_sha256={n: digest(folder / n) for n in ARTIFACTS}))
    except BaseException as error:
        atomic_save(folder / 'worker_error.json', dict(**state, error_type=type(error).__name__, error=str(error)))
        raise


def tree_rss(pid):
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for process in processes:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def kill_group(process):
    if process.poll() is None:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGKILL)
        else:
            for child in psutil.Process(process.pid).children(recursive=True):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            process.kill()
    process.wait()


def supervise(command, folder, seconds, rss_limit, interval=1, env=None):
    started, peak, reason = time.perf_counter(), 0, None
    with (folder / 'worker.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=(os.name == 'posix'))
        try:
            while process.poll() is None:
                peak = max(peak, tree_rss(process.pid))
                if peak > rss_limit:
                    reason = 'memory_limit'
                elif time.perf_counter() - started >= seconds:
                    reason = 'time_limit'
                if reason:
                    kill_group(process)
                    break
                time.sleep(interval)
        except BaseException:
            kill_group(process)
            raise
    return dict(returncode=process.returncode, limit_reason=reason,
                wall_seconds=time.perf_counter() - started, peak_rss_bytes=peak)


def run_one(job, p, csv, output, pilot):
    parent = output / job.key
    parent.mkdir(parents=True, exist_ok=True)
    number = 1 + max((int(x.name.split('_')[1]) for x in parent.glob('attempt_*')), default=0)
    folder = parent / f'attempt_{number:03}'
    folder.mkdir()
    save(folder / 'request.json', dict(job=asdict(job), protocol=p, csv=relative_path(csv), pilot=pilot))
    atomic_save(folder / 'summary.json', dict(status='running'))
    limit = p['execution']['pilot_max_seconds_per_run' if pilot else 'max_seconds_per_run']
    try:
        resources = supervise([sys.executable, str(ROOT / 'exp_v3.py'), '--worker', str(folder / 'request.json')],
                              folder, limit, p['execution']['max_rss_bytes'], p['execution']['memory_sample_seconds'], env=dict(os.environ, T28_WORKER_CSV=str(csv.resolve())))
        progress_path = folder / 'progress.json'
        state = read_json(progress_path) if progress_path.exists() else {}
        success = resources['returncode'] == 0 and resources['limit_reason'] is None
        result = folder / ('worker_result.json' if success else 'worker_error.json')
        if result.exists():
            state.update(read_json(result))
        state.update(resources, status='completed' if success else 'incomplete')
        atomic_save(folder / 'summary.json', state)
        if not success:
            raise RuntimeError(f'{job.key}: {resources}; see {folder / "worker.log"}')
        verify_run(folder, job, p, pilot)
    except BaseException as error:
        state = read_json(folder / 'summary.json')
        atomic_save(folder / 'summary.json', dict(state, status='incomplete', error=str(error)))
        raise
    return folder


def pilot_report(output, p):
    runs = []
    for job in plan(p, True):
        folder = completed_attempt(output / job.key, job, p, True)
        if folder is None:
            raise ValueError('Pilot is incomplete')
        r = read_json(folder / 'summary.json')
        expected = (p['creditcard']['rows'] - p['creditcard']['warmup_rows'] - p['creditcard']['calibration_rows']
                    if job.dataset == 'creditcard' else r['test_rows_processed'])
        # Conservative whole-process linear projection, including artifact overhead.
        projection = r['wall_seconds'] * expected / r['test_rows_processed']
        runs.append(dict(job=asdict(job), wall_seconds=r['wall_seconds'], projected_final_seconds=projection,
                         peak_rss_bytes=r['peak_rss_bytes']))
    passed = all(r['projected_final_seconds'] <= p['execution']['max_seconds_per_run'] and
                 r['peak_rss_bytes'] <= p['execution']['max_rss_bytes'] for r in runs)
    report = dict(passed=passed, runs=runs, projection='Whole-process wall time scaled by test rows; estimate, not guarantee')
    save(output / 'pilot_report.json', report)
    return report


def run_batch(output, csv, pilot=False, resume=False):
    p = load_protocol()
    if not pilot and p['status'] != 'frozen':
        raise ValueError('Final runs require a frozen protocol and successful pilot')
    ident = identity(p, csv)
    if ident['dataset_sha256'] != p['creditcard']['sha256']:
        raise ValueError('Credit Card input SHA-256 mismatch')
    jobs = plan(p, pilot)
    ident.update(pilot=pilot, jobs=[asdict(j) for j in jobs])
    output.mkdir(parents=True, exist_ok=resume)
    batch = output / 'batch.json'
    lock = output / '.running'
    with lock.open('x') as handle:
        handle.write(str(os.getpid()))
    try:
        if resume and comparable_identity(read_json(batch)['identity']) != comparable_identity(ident):
            raise ValueError('Batch identity changed; use a new output directory')
        if not pilot and comparable_identity(p['freeze_evidence']['runtime_identity']) != comparable_identity(identity(p, csv)):
            raise ValueError('Frozen source/environment differs from the validated pilot')
        save(output / 'protocol.json', p)
        completed = [j.key for j in jobs if completed_attempt(output / j.key, j, p, pilot)]
        state = dict(status='running', identity=ident, completed=completed)
        atomic_save(batch, state)
        for i, job in enumerate(jobs, 1):
            if job.key in completed:
                continue
            print(f'[{i}/{len(jobs)}] {job.key}', flush=True)
            try:
                run_one(job, p, csv, output, pilot)
            except BaseException:
                atomic_save(batch, dict(state, status='incomplete', failed_run=job.key))
                raise
            completed.append(job.key)
            atomic_save(batch, state)
        atomic_save(batch, dict(state, status='completed'))
        if pilot:
            print('Pilot feasibility:', pilot_report(output, p)['passed'], flush=True)
    finally:
        lock.unlink()


def freeze(pilot, csv):
    p = load_protocol()
    if p['status'] != 'draft':
        raise ValueError('Only a draft protocol can be frozen')
    batch = read_json(pilot / 'batch.json')
    current = identity(p, csv)
    expected = dict(current, pilot=True, jobs=[asdict(j) for j in plan(p, True)])
    if batch['status'] != 'completed' or comparable_identity(batch['identity']) != comparable_identity(expected) or batch['completed'] != [j.key for j in plan(p, True)]:
        raise ValueError('Pilot identity or completeness mismatch')
    report = pilot_report(pilot, p)
    if not report['passed']:
        raise ValueError('Pilot exceeds projected final budgets; document an amendment before retrying')
    result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-q'], cwd=ROOT, capture_output=True, text=True)
    (pilot / 'freeze_tests.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise ValueError('Tests failed; protocol remains draft')
    p.update(status='frozen', frozen_on=datetime.now(timezone.utc).isoformat(),
             freeze_evidence=dict(pilot=relative_path(pilot), pilot_manifest_sha256=digest(pilot / 'batch.json'),
                                  pilot_report_sha256=digest(pilot / 'pilot_report.json'),
                                  tests_sha256=digest(pilot / 'freeze_tests.log'), runtime_identity=current))
    atomic_save(PROTOCOL, p)
    print('T28-v3 frozen after successful pilot and tests')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--csv', type=Path, default=None, help='CSV path or T28_CREDITCARD_CSV; relative to project root')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--freeze', type=Path, metavar='PILOT_BATCH')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(project_path(args.worker))
    elif args.freeze:
        freeze(project_path(args.freeze), dataset_path(args.csv))
    elif args.output:
        run_batch(project_path(args.output), dataset_path(args.csv), args.pilot, args.resume)
    else:
        parser.error('--output or --freeze is required')


if __name__ == '__main__':
    main()
