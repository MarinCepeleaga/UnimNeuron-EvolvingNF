# T28-v3: post-M6 four-model extension

This extension evaluates four learners and five anomaly scores: UnimNeuron
activation and distance, River Half-Space Trees, cumulative Welford Z-score,
and CapyMOA Online Isolation Forest. The original M6 experiment, its settings
and its archived results remain unchanged. V3 is a new comparison designed
after the M6 results; it is not a retrospective preregistration.

## Data and online policy

Keep all six original synthetic scenarios and ten paired seeds. Each model
runs in a separate process: 240 synthetic runs and 22 chronological Credit Card
runs (one each for deterministic UnimNeuron and Z-score; ten each for HST and
OIF). The two UnimNeuron scores share a single learner update.

Fit median/IQR preprocessing, including the original fallbacks, only on the
normal warm-up observations. The Credit Card Amount transform remains log1p.
Freeze preprocessing before calibration. Calibration is normal-only and uses
score-before-update: all four models keep learning. Its recorded scores set
fixed 99th-percentile thresholds with the `higher` quantile method. Test
observations follow transform, score, alert (`score > threshold`), then learn.
All test observations update the models, regardless of alerts. Labels select
normal observations in the initial segments and are used only for evaluation
during testing. No future observations fit preprocessing or calibrate thresholds.

## New learners

Z-score stores cumulative count, mean and M2 per feature using Welford. With
at least two prior observations, it returns the maximum absolute standardized
deviation across features using sample variance M2/(n-1). Negative numerical
variance is clipped to zero; standard deviations have a floor of 1e-8. A
constant feature at its mean contributes zero, and deviations remain finite.
The model does not forget old observations and may adapt slowly to drift.

OIF uses the official CapyMOA `score_instance` and `train` API with unlabeled
instances. Ten trees and a 250-observation window are moderate starting costs,
aligned numerically with HST but not claims of equivalent capacity. The other
backend defaults are explicitly recorded in the protocol, including adaptive
growth, 32 maximum leaf samples, subsampling 1, branching factor 2, axis-parallel
splits and one worker. No parameters are selected on final AP.

## Validation and budgets

The pilot uses all six full synthetic scenarios on the reserved development
seed and 10,000 test transactions after the complete initial Credit Card
segments. There are 28 isolated model executions. Limits are 600 wall-clock
seconds and 4 GiB aggregate process-tree RSS per pilot run, sampled every
second. The final limit is 3,600 seconds and the same memory ceiling. Runtime
startup, imports, loading and artifact generation count toward wall time.
Scoring and learning times are also recorded separately.

The Java heap is capped at 1 GiB (`-Xmx1g -Xss2m`); this is an operational
runtime setting, not a model hyperparameter. Native numerical thread counts
are fixed to one. The RSS figure includes Python, JVM and other descendants;
it is sampled process memory, not exact retained model size. Progress is
persisted every 100 observations and at segment boundaries; a forced stop can
therefore report a position up to 99 observations behind actual processing.

Pilot projections conservatively scale whole-process wall time by test-row
count. They are estimates, not guarantees, and cannot prove that memory will
remain bounded for learners whose state can grow. Final executions retain
active time and memory limits. Failed runs are never analyzed as completed.

Freeze requires the complete validated pilot, passing resource projections,
matching source/environment/data identities and successful tests. An amendment
is required before changing configurations or budgets. Final runs cannot start
with a draft protocol. Interrupted runs restart from their beginning; completed
runs are retained only after artifact hash verification. A hard interruption
may leave `.running`; verify its recorded PID is no longer active before
removing that lock and using `--resume`.

## Metrics and interpretation

AP is primary. ROC-AUC, precision, recall, F1 and FPR are complementary.
Undefined values are null, including ROC-AUC for a single-class segment.
Report synthetic AP by phase and FPR by windows. Bootstrap contrasts compare
each UnimNeuron score with HST, Z-score and OIF, plus drift-versus-stable FPR
for all five scores. Intervals are descriptive and pointwise. Credit Card
seeds measure algorithm randomness, not independent datasets.

## Reproduction

Use Python 3.13.2 and `requirements.txt` for the full project. Install Java 21
separately and expose it through `JAVA_HOME` or `PATH`. Java is not a Python
package. The optional `.runtime-v3/java` directory is a local fallback, not
part of the shared project. See the root README for platform-specific setup.

```bash
python -m venv .venv
# Activate .venv as described in README, then:
python -m pip install -r requirements.txt
python -m unittest discover -q
python run_project.py exp_v3.py --pilot --output results_final/t28_v3_pilot
python run_project.py exp_v3.py --freeze results_final/t28_v3_pilot
python run_project.py exp_v3.py --output results_final/t28_v3_final
python run_project.py analyze_v3.py --batch results_final/t28_v3_final --output results_final/t28_v3_final/analysis
```

All relative CLI paths are resolved from the project root, even if the script
is invoked from another working directory. Supply an external dataset with
`--csv` or `T28_CREDITCARD_CSV`; CLI arguments take precedence. Worker requests
store relative paths; a transient environment variable carries external input
locations across drives when needed. Neither input location nor Java install
location participates in resume identity. Dataset bytes and JVM binaries do.

Use a new directory for new runs. To continue an interrupted batch, repeat
its command with `--resume` without changing the saved source, environment,
protocol or dataset. Preserve the environment and runtime with the batch.
The analyzer reads the batch's saved protocol and verifies its complete run
matrix and artifact hashes before generating tables and figures. Conclusions
must wait until that validation succeeds.

## Continue a running pilot automatically

For a pilot already started in another process, the controller below waits for
its completion and invokes the same freeze, final-run and analysis gates. It
stops on failure, never changes budgets, and records its stage in a JSON file.
Use fresh final and status paths. After a failure, inspect the logs and resume
the relevant individual command; do not start a second controller for the same
batch. No scientific conclusions are generated before a complete final batch.

```bash
python run_project.py complete_v3.py --pilot results_final/t28_v3_pilot --final results_final/t28_v3_final --status results_final/t28_v3_pipeline.json
```

## Historical batches and source changes

Moving an unchanged checkout, dataset and runtime does not invalidate hashes.
A changed implementation or dependency set still requires a new batch and a
new pilot. Therefore this portability revision must not resume the earlier
pilot using its revised source. That pilot retains its original environment
and source snapshot. Historical logs and manifests are not rewritten; their
old file names and local paths are provenance, not current installation rules.
