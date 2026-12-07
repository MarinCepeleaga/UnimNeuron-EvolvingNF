# UnimNeuron

Group 28’s T28 study compares two UnimNeuron anomaly scores with River’s
Half-Space Trees. The scores use rule activation and Euclidean distance to the
nearest rule center. Six synthetic scenarios measure how drift affects
detection and false alarms. The chronological Credit Card stream evaluates
fraud detection on real data.

## Run the final study

Run these commands from the repository root with Python 3.13.2. Save the
original MLG–ULB `creditcard.csv` in `data/`, or pass its existing path to
`--csv`. The runner checks the file’s SHA-256 against the frozen protocol.
[Dataset source and M6 protocol](docs/M6_PROTOCOL.md) · [Frozen configuration](configs/m6_protocol.json)

```powershell
python -m pip install -r requirements-final.txt
python -m unittest discover -q
python exp_frozen_protocol.py --pilot --output results_final/pilot_verification
python exp_frozen_protocol.py --csv data/creditcard.csv --output results_final/t28_m6_v2
python analyze_frozen_protocol.py --batch results_final/t28_m6_v2 --output results_final/t28_m6_v2/analysis
```

The pilot runs four synthetic scenarios on a reserved development seed and
needs no Credit Card CSV. The final batch runs six synthetic scenarios on
ten seeds, then one Credit Card UnimNeuron run and ten Credit Card Half-Space
Trees runs.

Choose fresh output directories for new runs and analysis. To continue an
interrupted batch, repeat its command with `--resume` using the source version
and environment recorded in `batch.json`. The current analyzer can read
completed batches from before the code reorganization. Pass the completed
batch directory to `--batch`.

The final runner uses shared modules for loading Credit Card data, online
scoring and calibration, and evaluation metrics.
[`creditcard_data.py`](creditcard_data.py) · [`anomaly_detection.py`](anomaly_detection.py) · [`anomaly_metrics.py`](anomaly_metrics.py)

## Results

The final tables and figures cover average precision, false alarms, rule
growth, paired comparisons, and timing. Both milestones link to the same
archived results. [M8](docs/m8/README.md) · [M9 and results index](docs/m9/README.md)

## Python environments

- Final T28 runs and analysis, verified with Python 3.13.2. [requirements-final.txt](requirements-final.txt)
- Original classification benchmarks and M7 development demo. [requirements.txt](requirements.txt)
- Historical M6 feasibility environment, frozen with Python 3.12.3. [requirements-m6.txt](requirements-m6.txt)

## Background

- [M6 feasibility checks](docs/M6_FEASIBILITY.md)
- [M7 implementation demo](docs/M7_DEMO.md)
- [Original UnimNeuron classification experiments](docs/CLASSIFICATION_EXPERIMENTS.md)

## License

[MIT](LICENSE)
