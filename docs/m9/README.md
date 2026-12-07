# M9 · Final T28 results

These tables and figures serve both the M8 and M9 milestones. Average
precision (AP) and false-positive rate (FPR) are proportions in the summary
CSVs. Variability is reported as sample standard deviation. The paired
contrasts use pointwise 95% descriptive bootstrap intervals over ten
paired synthetic seeds.

## Tables

| Result | Files |
|---|---|
| Synthetic results | [Average precision](tables/synthetic_ap.md) · [Full summary CSV](tables/synthetic_summary.csv) |
| Credit Card results | [Summary CSV](tables/creditcard_summary.csv) |
| The 13 paired contrasts specified in M6 | [Readable table](tables/contrasts.md) · [Contrasts CSV](tables/paired_contrasts.csv) · [Differences by seed](tables/paired_differences_by_seed.csv) |
| Scoring and update times | [Timing summary CSV](tables/timing_summary.csv) |

## Figures

| Figure | Files |
|---|---|
| Synthetic average precision | [PDF](figures/synthetic_average_precision.pdf) · [PNG](figures/synthetic_average_precision.png) |
| Synthetic false alarms by window | [PDF](figures/synthetic_window_false_alarms.pdf) · [PNG](figures/synthetic_window_false_alarms.png) |
| Synthetic rule growth | [PDF](figures/synthetic_rule_growth.pdf) · [PNG](figures/synthetic_rule_growth.png) |
| Cumulative Credit Card average precision | [PDF](figures/creditcard_cumulative_average_precision.pdf) · [PNG](figures/creditcard_cumulative_average_precision.png) |

## Reproduce the analysis

Use the analysis command in the [main README](../../README.md#run-the-final-study)
with the completed batch and a fresh analysis output directory. The analysis
verifies completed attempts and their output hashes before generating
CSV tables and figures. It also writes `run_metrics.csv` and
`run_checkpoints.csv` for per-run results, `timing_by_run.csv` for per-run
timings, `bootstrap_indices.npy` for the common resampling indices, and
`analysis_manifest.json` for provenance and output hashes.

The timing tables report microseconds per test observation. They count
scoring separately for each score and count the shared UnimNeuron update
once. Blank summary entries cover undefined values or standard deviations
based on fewer than two observations. Keep the local completed batch with
the code snapshot to regenerate the analysis.
