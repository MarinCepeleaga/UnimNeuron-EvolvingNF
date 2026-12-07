# M7 · Implementation demo

`exp_anomaly_detection.py` compares the UnimNeuron rule-activation and Euclidean
rule-distance scores with River's Half-Space Trees (HST). Both rule scores use
the same UnimNeuron instance. Each observation is scored and checked against
the frozen calibration thresholds before either model learns from it. Test
labels are used to calculate metrics.

Run the demo from the repository root using the development dependencies
shared with the classification benchmarks. Choose fresh output paths for
each run. [requirements.txt](../requirements.txt)

```powershell
python -m pip install -r requirements.txt
python exp_anomaly_detection.py --synthetic stable-anomalies --seed 11 --output results_m7/demo_stable
python exp_anomaly_detection.py --synthetic drift-anomalies --seed 11 --output results_m7/demo_drift
python exp_anomaly_detection.py --synthetic drift-only --seed 11 --output results_m7/demo_drift_only
python exp_anomaly_detection.py --synthetic drift-anomalies --seed 11 --method hst --output results_m7/demo_hst
python -m unittest -v test_creditcard_feasibility test_exp_anomaly_detection
```

The three synthetic scenarios share normal warm-up and calibration data. The
two scenarios with anomalies also share their anomaly observations and
positions. The three test phases have 1,000 observations each. The two
anomaly scenarios have 20 clearly separated injected anomalies per phase.
The stable comparison uses the same phase boundaries with zero shift.
Compare phase-specific false-alarm rates across the three runs and use the
drift-only run to see how the methods behave when all observations are normal.

## Credit Card development run

```powershell
python exp_anomaly_detection.py --csv data/creditcard.csv --seed 11 --output results_m7/creditcard_11
```

This command runs one seed. Use `--method hst` for HST-only checks. If River
already cached the original dataset, you can pass that CSV path to `--csv`.
Real-data checkpoints are at intervals of 10,000 test transactions and at the
end of the stream. The CSV's time field orders transactions and supports
temporal analysis.

## Run outputs

Each run saves `config.json`, `calibration_scores.csv`, `thresholds.json`,
`scores.csv.gz`, `metrics.csv`, `checkpoints.csv`, and `summary.json`.
The summary marks a completed run. The metric tables give average precision
(AP), precision, recall, F1, false-alarm rate, confusion counts, and separate
scoring and update times. The UnimNeuron update times are shared across its
two score rows. The rule columns give end-of-window rule count and the number
and rate of rule creations. Blank cells indicate metrics that do not apply.

See the [M7 implementation checkpoint](../M7_Checkpoint_Implementacao_Grupo28.docx)
for the milestone report and the [main README](../README.md) for the final
study's checksum validation and batch schedule.
