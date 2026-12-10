# UnimNeuron — T28

This project compares anomaly scores from UnimNeuron's evolving fuzzy rules
with streaming detectors. The T28-v3 extension contains **four models and five
scores**: UnimNeuron (`activation`, `distance`), River Half-Space Trees (`hst`),
cumulative Welford Z-score (`zscore`) and CapyMOA Online Isolation Forest (`oif`).
The original M6 experiment and its archived results remain available separately.

## Install on another machine

Copy or clone the source project. Do not copy virtual environments, Java
installations or running-process lock files. Use **Python 3.13.2** for the tested
configuration. Activate an isolated environment before installing dependencies:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell, instead:
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

There are exactly two dependency files:

| Install | Purpose | Java needed? |
|---|---|---|
| `requirements.txt` | Full project: four-model comparison, analysis and original classification benchmarks | Yes, for CapyMOA/OIF |
| `requirements-m6.txt` | M6 experiment and analysis, without CapyMOA or PyTorch | No |

The main file includes the M6 file, so **do not install both separately**.
The versions include transitive dependencies tested in a clean environment.
The official PyTorch CPU wheel index is listed in the main requirements file;
no CUDA toolkit is needed for this study. With `uv` instead of pip, use
`uv pip install --index-strategy unsafe-best-match -r requirements.txt` because
the pinned packages come from PyPI and the official PyTorch index.

For an M6-only environment, replace the install command above with:

```bash
python -m pip install -r requirements-m6.txt
```

`requirements-final.txt` and `requirements-v3.txt` have been consolidated and
removed. Historical manifests may mention their former names or the former
minimal M6 lock; these records have deliberately not been edited.

### Java is an external requirement

Install a **Java 21 JDK or JRE**, such as Eclipse Temurin, separately from pip.
Check `java -version`. Set `JAVA_HOME` to its installation directory if Java is
not discoverable on `PATH`. Do not add a colleague's installation path to the
project. The launcher discovers Java and applies `-Xmx1g -Xss2m`; the runner
also enforces the experiment's aggregate process-memory limit.

Python, Java and platform-specific wheels are not included in the repository.
The clean validation covers Linux x86_64. The Python launcher supports Windows
path conventions and macOS Java discovery, but those platforms have not been
executed in this validation; wheel availability must be checked there.

## Dataset locations and commands

Place the original MLG–ULB `creditcard.csv` in `data/`, or configure an external
file. The runner verifies its SHA-256 against the protocol. The dataset is not
bundled or automatically downloaded.

```bash
# Relative to the project root; use your own absolute path if appropriate:
export T28_CREDITCARD_CSV=../datasets/creditcard.csv
# PowerShell equivalent:
# $env:T28_CREDITCARD_CSV = "../datasets/creditcard.csv"
```

An explicit `--csv` overrides the environment variable. Relative input, output,
batch and pilot paths always refer to the **project root**, not the shell's
working directory. Use the active Python environment and the portable launcher:

```bash
python run_project.py exp_v3.py --pilot --output results_final/t28_v3_pilot
python run_project.py exp_v3.py --freeze results_final/t28_v3_pilot
python run_project.py exp_v3.py --output results_final/t28_v3_final
python run_project.py analyze_v3.py --batch results_final/t28_v3_final --output results_final/t28_v3_final/analysis
```

For an external dataset supplied explicitly:

```bash
python run_project.py exp_v3.py --pilot --csv ../datasets/creditcard.csv --output results_final/pilot_external
```

The full pilot evaluates six synthetic scenarios and a chronological Credit
Card prefix. Freeze is permitted only after passing tests and resource gates.
Use fresh output directories for new experiments. The complete comparison can
take many hours. [Protocol, budgets and automatic continuation](docs/T28_V3_PROTOCOL.md).

From another working directory, invoke the launcher's location, for example
`python ../UnimNeuron-EvolvingNF/run_project.py exp_v3.py --help`. The optional
`scripts/t28-v3` Bash wrapper also uses the active environment; it no longer
requires a virtual environment named `.venv-v3`.

## Original M6 experiment

M6 remains independent of CapyMOA and Java:

```bash
python run_project.py exp_frozen_protocol.py --pilot --output results_final/m6_pilot
python run_project.py exp_frozen_protocol.py --csv ../datasets/creditcard.csv --output results_final/m6_final
python run_project.py analyze_frozen_protocol.py --batch results_final/m6_final --output results_final/m6_final/analysis
```

The M6 pilot needs no Credit Card file. The scientific M6 configuration and
archived result files are preserved. [M6 protocol](docs/M6_PROTOCOL.md) ·
[Results index](docs/m9/README.md).

## Verification, moving folders and resuming

```bash
python -m unittest discover -q
python run_project.py portable_smoke.py --output results_portability/smoke.json
```

The smoke test checks all four models with two and 29 features using generated
data, including online calibration. It is a technical check, not a scientific
pilot. In an M6-only environment, use `--m6-only`; the OIF unit test is skipped
when CapyMOA is not installed.

Resume by repeating the original run command with `--resume`, supplying the
current dataset location. Identity uses relative source-file keys, file content
hashes, dependency versions and numerical/runtime settings. `JAVA_HOME` and
Git checkout metadata are excluded from compatibility comparisons. Copying an
unchanged checkout and runtime to another folder therefore does not require
the original absolute paths.

Moving folders is different from changing code or the environment. Changed
source, data bytes, versions or recorded hardware characteristics still reject
resume; start a new batch instead of mixing timing evidence across machines.
Completed artifacts are hash-verified; unfinished runs restart from the
beginning. Never remove a `.running` lock while its process is active.

Historical pilot logs may retain local absolute paths. They are preserved as
provenance and are not rewritten. In particular, the portability revision is
new source: an older pilot must continue with its original source snapshot and
environment. Do not replace code underneath an active pilot or its controller.

## Background

- [M6 feasibility evidence](docs/M6_FEASIBILITY.md)
- [M7 development demo](docs/M7_DEMO.md)
- [Original classification experiments](docs/CLASSIFICATION_EXPERIMENTS.md)
- [Dependency and portability validation](docs/PORTABILITY.md)

## License

[MIT](LICENSE)
