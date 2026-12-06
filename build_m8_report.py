"""Build the standalone M8 report from a verified, unchanged final batch.

This is presentation code; it never runs or modifies the experimental models.
"""
import argparse
import json
from pathlib import Path
import re
import shutil

import pandas as pd

from analyze_frozen_protocol import load_final
from creditcard_feasibility import digest, save
from exp_frozen_protocol import find_complete, read_json
from m6_synthetic import CONFIG_PATH, load_protocol

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / 'docs/m8/M8_progress_report.template.tex'
EXPERIMENT = 'a01a2f4a8c517e660fed43b0e7e396c424e302c2'
TABLE_FILES = ('synthetic_summary.csv', 'creditcard_summary.csv', 'paired_contrasts.csv',
               'timing_summary.csv', 'run_metrics.csv', 'paired_differences_by_seed.csv')
METHODS = {'activation': 'Activation', 'distance': 'Distance', 'hst': 'HST'}


def one(frame, **keys):
    selected = frame
    for column, value in keys.items():
        selected = selected.loc[selected[column] == value]
    if len(selected) != 1:
        raise ValueError(f'Expected one row for {keys}, found {len(selected)}')
    return selected.iloc[0]


def pm(row, digits, scale=1):
    mean = f'{row["mean"] * scale:.{digits}f}'
    if row['n'] == 1:
        return mean
    return mean + r' \pm ' + f'{row["sample_sd"] * scale:.{digits}f}'


def table(columns, header, rows):
    return '\n'.join([r'\begin{center}', r'\small', r'\begin{tabular}{' + columns + '}',
                      r'\toprule', header + r' \\', r'\midrule',
                      *[' & '.join(row) + r' \\' for row in rows],
                      r'\bottomrule', r'\end{tabular}', r'\end{center}'])


def build(batch, output):
    protocol = load_protocol()
    analysis = batch / 'analysis'
    manifest = read_json(analysis / 'analysis_manifest.json')
    identity = read_json(batch / 'batch.json')['identity']
    if identity['git_commit'] != EXPERIMENT:
        raise ValueError('This M8 interpretation is specific to experimental commit a01a2f4')
    if (manifest['status'] != 'completed' or manifest['n_runs'] != 71
            or manifest['n_contrasts'] != 13
            or manifest['batch_sha256'] != digest(batch / 'batch.json')
            or manifest['protocol_sha256'] != digest(CONFIG_PATH)):
        raise ValueError('Analysis provenance does not match the final batch')
    for name, expected in manifest['output_sha256'].items():
        if digest(analysis / name) != expected:
            raise ValueError(f'Analysis artifact changed: {name}')
    metrics, _ = load_final(batch, protocol)
    frames = {name: pd.read_csv(analysis / name, float_precision='round_trip') for name in TABLE_FILES}
    pd.testing.assert_frame_equal(metrics, frames['run_metrics.csv'])
    syn, real, contrasts, timing = [frames[n] for n in TABLE_FILES[:4]]

    def s(scenario, method, metric, scope='overall'):
        return one(syn, scenario=scenario, scope=scope, method=method, metric=metric)

    def r(method, metric):
        return one(real, method=method, metric=metric)

    # Verify the narrative against raw, checksum-verified per-observation outputs.
    checked = 0
    for seed in protocol['seeds']:
        for scenario in ('stable_easy', 'drift_easy'):
            attempt = find_complete(batch / 'synthetic' / scenario / f'seed_{seed}')
            rows = pd.read_csv(attempt / 'scores.csv.gz')
            anomalies = rows.loc[rows.label == 1]
            if len(anomalies) != 270 or anomalies.rule_created.iloc[0] != 1:
                raise ValueError('Easy-anomaly narrative no longer matches saved observations')
            for method in ('activation', 'distance'):
                alerts = anomalies[method + '_alert']
                if alerts.iloc[0] != 1 or alerts.iloc[1:].sum() != 0:
                    raise ValueError('First-anomaly-only narrative does not hold')
            checked += 1

    rows = []
    for scenario, label in [('stable_easy', 'Stable, easy'), ('drift_easy', 'Drift, easy'),
                            ('stable_hard', 'Stable, hard'), ('drift_hard', 'Drift, hard')]:
        rows.append([label] + ['$' + pm(s(scenario, method, 'ap'), 5) + '$' for method in METHODS])
    blocks = {'TABLE_1': table('lccc', 'Scenario & Activation AP & Distance AP & HST AP', rows)}
    rows = []
    for method, label in METHODS.items():
        delta = one(contrasts, metric='false_alarm_rate', scope='transition',
                    left_scenario='drift_none', right_scenario='stable_none',
                    left_method=method, right_method=method)
        rows.append([label, '$' + pm(s('stable_none', method, 'false_alarm_rate', 'transition'), 2, 100) + '$',
                     '$' + pm(s('drift_none', method, 'false_alarm_rate', 'transition'), 2, 100) + '$',
                     f'${delta.mean_difference * 100:+.2f}$',
                     f'$[{delta.lower * 100:+.2f}, {delta.upper * 100:+.2f}]$'])
    blocks['TABLE_2'] = table('lcccc', r'Score & No drift FPR (\%) & Drift FPR (\%) & Difference (pp) & 95\% interval (pp)', rows)
    blocks['TABLE_3'] = table('lccc', r'Score & AP & Recall (\%) & FPR (\%)', [
        [label] + ['$' + pm(r(method, metric), digits, scale) + '$'
                   for metric, digits, scale in [('ap', 3, 1), ('recall', 2, 100), ('false_alarm_rate', 2, 100)]]
        for method, label in METHODS.items()])
    delta = one(contrasts, metric='ap', scope='overall', left_scenario='drift_hard',
                right_scenario='drift_hard', left_method='distance', right_method='hst')
    winners = sum(s(sc, 'hst', 'ap')['mean'] == max(s(sc, m, 'ap')['mean'] for m in METHODS)
                  for sc in ('stable_easy', 'drift_easy', 'stable_hard', 'drift_hard'))
    blocks['SYNTHETIC_FINDINGS'] = (
        f'HST has the highest mean AP in {winners} scenarios. In drift/hard, distance exceeds HST by '
        f'{delta.mean_difference:.5f}, with a descriptive paired interval '
        f'$[{delta.lower:.5f},{delta.upper:.5f}]$; absolute AP remains low. '
        r'In both easy scenarios, each UnimNeuron score detects exactly one of 270 anomalies per seed '
        r'(recall 0.37\%). HST mean recall is '
        f'{s("stable_easy", "hst", "recall")["mean"]*100:.2f}' + r'\% in stable/easy and '
        f'{s("drift_easy", "hst", "recall")["mean"]*100:.2f}' + r'\% in drift/easy.')
    blocks['REAL_FINDINGS'] = (
        f'Activation detects {r("activation", "tp")["mean"]:.0f} of 454 frauds with '
        f'{r("activation", "fp")["mean"]:.0f} false alerts; distance detects '
        f'{r("distance", "tp")["mean"]:.0f} with {r("distance", "fp")["mean"]:,.0f} false alerts. '
        'HST averages higher recall but also more false alerts, and its AP varies markedly across seeds. '
        'These comparisons describe one fixed dataset, not independent transaction populations.').replace('2,936', r'2\,936')
    blocks['STRUCTURAL_FINDINGS'] = (
        r'\textbf{Structural evidence.} In anomaly-free synthetic streams, UnimNeuron ends with $'
        + pm(s('stable_none', 'activation', 'rule_count'), 1) + '$ rules without drift and $'
        + pm(s('drift_none', 'activation', 'rule_count'), 1) + '$ with drift. Test-phase creations are $'
        + pm(s('stable_none', 'activation', 'rule_creations'), 1) + '$ and $'
        + pm(s('drift_none', 'activation', 'rule_creations'), 1)
        + '$, respectively. Increased activation FPR is therefore not accompanied by more final rules in these controls. '
        + f'On Credit Card, the model ends with {r("activation", "rule_count")["mean"]:.0f} rules after '
        + f'{r("activation", "rule_creations")["mean"]:.0f} test-phase creations.')
    def t(method, operation):
        return one(timing, dataset='creditcard', method=method, operation=operation)
    blocks['TIMING_FINDINGS'] = (
        r'\textbf{Processing cost.} On Credit Card, activation and distance scoring take '
        + f'{t("activation", "score")["mean"]:.1f} and {t("distance", "score")["mean"]:.1f}'
        + r' $\mu$s/point; their shared update takes '
        + f'{t("unimneuron", "update")["mean"]:.1f}' + r' $\mu$s/point. HST scoring takes $'
        + pm(t('hst', 'score'), 1) + r'$ and updating $' + pm(t('hst', 'update'), 1)
        + r'$ $\mu$s/point (mean $\pm$ SD). These instrumented timings exclude I/O and metrics; they are not end-to-end throughput.')
    content = TEMPLATE.read_text(encoding='utf-8')
    for key, block in blocks.items():
        token = '@@' + key + '@@'
        if content.count(token) != 1:
            raise ValueError(f'Expected exactly one template token {token}')
        content = content.replace(token, block)
    if re.search(r'@@[A-Z_0-9]+@@', content):
        raise ValueError('Unresolved template token')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding='utf-8')
    evidence = output.parent / 'evidence'
    evidence.mkdir(exist_ok=True)
    for name in TABLE_FILES + ('analysis_manifest.json',):
        shutil.copyfile(analysis / name, evidence / name)
    shutil.copyfile(batch / 'batch.json', evidence / 'batch.json')
    shutil.copyfile(CONFIG_PATH, evidence / 'm6_protocol.json')
    save(evidence / 'm8_build_manifest.json', dict(
        experimental_commit=EXPERIMENT, batch=batch.name,
        batch_sha256=digest(batch / 'batch.json'), analysis_manifest_sha256=digest(analysis / 'analysis_manifest.json'),
        template_sha256=digest(TEMPLATE), builder_sha256=digest(Path(__file__)),
        report_sha256=digest(output), verified_runs=71, verified_easy_runs=checked,
        source_hashes=identity['source_hashes'], actual_environment=identity['environment'],
        reference_environment=identity['reference_environment'],
        inputs_sha256={name: digest(analysis / name) for name in TABLE_FILES},
    ))
    print(f'Verified 71 runs, analysis artifacts and {checked} easy-scenario traces. Built {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Standalone .tex report path')
    args = parser.parse_args()
    build(args.batch, args.output)
