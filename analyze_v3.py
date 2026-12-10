"""Validate complete T28-v3 batches and generate five-score comparisons."""
import argparse
from project_paths import project_path
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_frozen_protocol import summary, timing_results
from detectors_v3 import SCORES
from experiment_io import read_json, save, digest
from exp_v3 import plan, completed_attempt, protocol_signature

METHODS = ('activation', 'distance', 'hst', 'zscore', 'oif')
PREDICTIVE = ['ap', 'roc_auc', 'precision', 'recall', 'f1', 'false_alarm_rate']


def load_final(batch):
    p = read_json(batch / 'protocol.json')
    manifest = read_json(batch / 'batch.json')
    jobs = plan(p)
    if (p['status'] != 'frozen' or manifest['status'] != 'completed' or manifest['identity']['pilot']
            or manifest['identity']['protocol_sha256'] != protocol_signature(p)
            or manifest['identity']['jobs'] != [dict(dataset=j.dataset, scenario=j.scenario, seed=j.seed, method=j.method) for j in jobs]
            or manifest['completed'] != [j.key for j in jobs]):
        raise ValueError('Expected a complete frozen final T28-v3 batch')
    metrics, windows, resources = [], [], []
    for job in jobs:
        folder = completed_attempt(batch / job.key, job, p, False)
        if folder is None:
            raise ValueError(f'Missing run: {job.key}')
        extra = dict(dataset=job.dataset, scenario=job.scenario, seed=job.seed)
        metrics.append(pd.read_csv(folder / 'metrics.csv').assign(**extra))
        windows.append(pd.read_csv(folder / 'checkpoints.csv').assign(**extra))
        report = read_json(folder / 'summary.json')
        resources.append(dict(**extra, model=job.method, wall_seconds=report['wall_seconds'],
                              peak_rss_bytes=report['peak_rss_bytes']))
    return p, pd.concat(metrics, ignore_index=True), pd.concat(windows, ignore_index=True), pd.DataFrame(resources)


def contrasts(frame, p):
    seeds = p['seeds']
    spec = p['statistics']['bootstrap']
    rng = np.random.Generator(np.random.PCG64(spec['seed']))
    indices = rng.integers(len(seeds), size=(spec['n_resamples'], len(seeds)))
    records, pairs = [], []
    def compare(metric, scope, left_scenario, left_method, right_scenario, right_method):
        def values(scenario, method):
            selected = frame.loc[(frame.scenario == scenario) & (frame.method == method) & (frame.scope == scope)]
            if selected.seed.duplicated().any():
                raise ValueError('Duplicate paired seeds')
            v = selected.set_index('seed').loc[seeds, metric].to_numpy(float)
            if not np.isfinite(v).all():
                raise ValueError('Undefined paired metric')
            return v
        left, right = values(left_scenario, left_method), values(right_scenario, right_method)
        delta = left - right
        low, high = np.percentile(delta[indices].mean(axis=1), spec['ci_percentiles'], method=spec['quantile_method'])
        fields = dict(metric=metric, scope=scope, left_scenario=left_scenario, left_method=left_method,
                      right_scenario=right_scenario, right_method=right_method)
        records.append(dict(**fields, n=len(seeds), mean_difference=delta.mean(), sample_sd=delta.std(ddof=1), lower=low, upper=high))
        pairs.extend(dict(**fields, seed=seed, left=float(a), right=float(b), difference=float(a-b)) for seed,a,b in zip(seeds,left,right))
    for s in p['synthetic']['scenarios']:
        if s['anomaly'] != 'none':
            for left in ('activation', 'distance'):
                for right in ('hst', 'zscore', 'oif'):
                    compare('ap', 'overall', s['name'], left, s['name'], right)
    for left in ('activation', 'distance'):
        for right in ('hst', 'zscore', 'oif'):
            compare('false_alarm_rate', 'transition', 'drift_none', left, 'drift_none', right)
    for method in METHODS:
        compare('false_alarm_rate', 'transition', 'drift_none', method, 'stable_none', method)
    return pd.DataFrame(records), pd.DataFrame(pairs), indices


def analyze(batch, output):
    p, metrics, windows, resources = load_final(batch)
    output.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(output / 'metrics.csv', index=False)
    summary(metrics, ['dataset','scenario','scope','method'], PREDICTIVE).to_csv(output / 'summary.csv', index=False)
    comparison, pairs, indices = contrasts(metrics.loc[metrics.dataset == 'synthetic'], p)
    comparison.to_csv(output / 'contrasts.csv', index=False)
    pairs.to_csv(output / 'paired_values.csv', index=False)
    np.save(output / 'bootstrap_indices.npy', indices)
    timing_results(metrics).to_csv(output / 'timing.csv', index=False)
    resources.to_csv(output / 'resources.csv', index=False)
    for (dataset, scenario), group in windows.loc[windows.scope == 'window'].groupby(['dataset', 'scenario']):
        fig, ax = plt.subplots(figsize=(9,4))
        for method in METHODS:
            curve = group.loc[group.method == method].groupby('last_position').false_alarm_rate.mean()
            ax.plot(curve.index, curve.values, label=method)
        if dataset == 'synthetic':
            offset = p['synthetic']['warmup_rows'] + p['synthetic']['calibration_rows']
            for i in (1, 2):
                ax.axvline(offset + i*p['synthetic']['phase_rows'], color='grey', linestyle=':', linewidth=1)
        ax.set(xlabel='Stream position', ylabel='Windowed false-positive rate', title=f'{dataset}: {scenario}')
        ax.legend(); fig.tight_layout()
        for ext in ('png','pdf'):
            fig.savefig(output / f'fpr_{dataset}_{scenario}.{ext}')
        plt.close(fig)
    phase = metrics.loc[(metrics.dataset == 'synthetic') & (metrics.scope != 'overall')]
    for scenario, group in phase.groupby('scenario'):
        if group.ap.notna().any():
            table = group.pivot_table(index='scope', columns='method', values='ap').reindex(p['synthetic']['phase_names'])
            ax = table.reindex(columns=METHODS).plot.bar(figsize=(9,4), ylim=(0,1), title=scenario, ylabel='Average precision')
            ax.figure.tight_layout()
            ax.figure.savefig(output / f'ap_phases_{scenario}.png')
            ax.figure.savefig(output / f'ap_phases_{scenario}.pdf')
            plt.close(ax.figure)
    save(output / 'analysis.json', dict(protocol_id=p['protocol_id'], batch_sha256=digest(batch/'batch.json'),
         comparisons=len(comparison), note='Descriptive pointwise bootstrap intervals; Credit Card seeds are not independent datasets',
         artifacts_sha256={f.name:digest(f) for f in output.iterdir() if f.is_file()}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    analyze(project_path(args.batch), project_path(args.output))
