"""Continue an already running pilot, then freeze, run and analyze T28-v3.

This controller never changes parameters or budgets. Any failed gate stops it.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

from experiment_io import atomic_save, digest, read_json
from exp_v3 import ROOT, load_protocol
from project_paths import project_path, dataset_path, relative_path


def wait_for_pilot(pilot, stale_seconds):
    while True:
        manifest = read_json(pilot / 'batch.json')
        if manifest['status'] == 'completed':
            return
        if manifest['status'] != 'running':
            raise RuntimeError(f"Pilot stopped with status {manifest['status']}; no freeze or final run")
        activity = [pilot / 'batch.json', *pilot.glob('**/progress.json'), *pilot.glob('**/summary.json')]
        if time.time() - max(p.stat().st_mtime for p in activity) > stale_seconds:
            raise RuntimeError('Pilot is stale; inspect its worker log and resource limits')
        time.sleep(10)


def snapshot(batch):
    manifest = read_json(batch / 'batch.json')
    target = batch / 'source_snapshot'
    for name, expected in manifest['identity']['source_hashes'].items():
        source = ROOT / name
        if digest(source) != expected:
            raise RuntimeError(f'Source changed before snapshot: {name}')
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)


def complete(pilot, final, csv, status):
    status.parent.mkdir(parents=True, exist_ok=True)
    lock = status.with_suffix('.lock')
    lock.touch(exist_ok=False)
    state = dict(status='running', stage='waiting_for_pilot', pilot=relative_path(pilot),
                 final=relative_path(final), controller_sha256=digest(Path(__file__)))
    atomic_save(status, state)
    def run(stage, arguments):
        state['stage'] = stage
        atomic_save(status, state)
        subprocess.run([sys.executable, *arguments], cwd=ROOT, check=True)
    try:
        wait_for_pilot(pilot, load_protocol()['execution']['pilot_max_seconds_per_run'] + 120)
        snapshot(pilot)
        run('validating_and_freezing', ['exp_v3.py', '--freeze', str(pilot), '--csv', str(csv)])
        run('final_experiment', ['exp_v3.py', '--output', str(final), '--csv', str(csv)])
        snapshot(final)
        run('analysis', ['analyze_v3.py', '--batch', str(final), '--output', str(final / 'analysis')])
        state.update(status='completed', stage='completed')
        atomic_save(status, state)
    except BaseException as error:
        state.update(status='incomplete', error_type=type(error).__name__, error=str(error))
        atomic_save(status, state)
        raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--final', type=Path, required=True)
    parser.add_argument('--csv', type=Path, default=None)
    parser.add_argument('--status', type=Path, required=True)
    args = parser.parse_args()
    complete(project_path(args.pilot), project_path(args.final), dataset_path(args.csv), project_path(args.status))
