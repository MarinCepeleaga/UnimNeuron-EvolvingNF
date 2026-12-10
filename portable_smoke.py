"""Short generated-data check of the selected models; not a scientific pilot."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import numpy as np
from anomaly_detection import calibration_diagnostics
from detectors_v3 import DetectorsV3, MODELS
from exp_v3 import load_protocol
from project_paths import project_path


def run(output, m6_only=False):
    p = load_protocol()
    records = []
    for dimensions in (2, 29):
        data = np.random.default_rng(42).normal(.5, .02, (330, dimensions))
        for model in (('unimneuron', 'hst') if m6_only else MODELS):
            detector = DetectorsV3([f'x{i}' for i in range(dimensions)], model, 11, p['models'])
            detector.warm_up(data[:250])
            calibration = detector.process(data[250:290])
            thresholds = {name: v['threshold'] for name, v in calibration_diagnostics(calibration[list(detector.scorers)]).items()}
            result = detector.process(data[290:], thresholds)
            if detector.updates != len(data) or not np.isfinite(result[list(detector.scorers)]).all().all():
                raise RuntimeError(f'Smoke check failed for {model}/{dimensions}')
            records.append(dict(model=model, dimensions=dimensions, scores=list(detector.scorers),
                                updates=detector.updates, calibration_updates=True, finite_scores=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle:
        json.dump(dict(status='passed', purpose='generated-data smoke check, not scientific results',
                       checks=records, packages={name: importlib.metadata.version(name) for name in
                       (('numpy','pandas','river') if m6_only else ('numpy','pandas','river','capymoa','torch'))}), handle, indent=2)
        handle.write('\n')
    print(f'Passed {len(records)} model/dimension checks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--m6-only', action='store_true')
    args = parser.parse_args()
    run(project_path(args.output), args.m6_only)
