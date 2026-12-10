# Portability and dependency review

## Dependency decisions

The four former installation files are consolidated into two:

| Former file | Current decision |
|---|---|
| `requirements.txt` | Main full-project installation, including the four-model comparison and original classification imports |
| `requirements-final.txt` | Removed; its numerical/analysis dependencies are in `requirements-m6.txt` |
| `requirements-m6.txt` | Retained as the sole necessary lightweight installation, with pinned numerical dependencies and no CapyMOA/PyTorch |
| `requirements-v3.txt` | Removed; its packages are in the main file, which includes the M6 file |

Every installed Python distribution is pinned in the relevant requirements
set. CPython 3.13.2 was used for both clean environments. The tested full set
contains 47 distributions; M6 contains 21. CapyMOA 0.11.0 imports PyTorch at
startup, so the full installation includes CPU PyTorch even though no neural
network baseline is added. The original classification code additionally
requires evolvingfuzzysystems and scikit-posthocs and their dependencies.

Java 21 is external, not pip-installable through these files. Install it
independently and expose it through JAVA_HOME or PATH. The Linux validation
used Eclipse Temurin 21.0.13.1. Requirements use public version constraints for
PyTorch, allowing the CPU local version suffix from its official wheel index.
Other operating systems and architectures were not executed here.

Historical dependency inventories and manifests remain unchanged, including
references to former requirement names and old source paths. They describe
previous executions, not today's installation commands. In particular, the
historical pandas 3.1.1 feasibility record is not silently rewritten to the
pandas 2.2.3 used by the verified final/portable environment.

## Paths and resume semantics

`project_paths.py` resolves relative CLI paths against the checkout root.
`--csv` takes precedence over `T28_CREDITCARD_CSV`, followed by the default
`data/creditcard.csv`. Input file content, not its location, establishes dataset
identity. Worker output directories are derived from the request's location;
new requests no longer persist an absolute output folder.

`run_project.py` uses the caller's activated Python environment and discovers
Java without a personal absolute path. It sets numerical thread counts and
JVM limits consistently. The Bash wrapper delegates to this launcher. On
Windows, termination uses the process tree instead of a POSIX-only signal.

Resume comparisons exclude JAVA_HOME and Git checkout metadata. Relative
source keys, content hashes, package versions, Java release/library hashes,
parameters and numerical settings remain checked. Hardware/OS characteristics
remain recorded and checked: relocation on the same environment is supported;
mixing different machines' timing evidence is not silently accepted.

Old logs are not migrated or rewritten. Revising source or dependencies is a
real identity change, so historical batches still require their exact source
snapshot/environment. This review was prepared in a separate checkout while
the original pilot and controller continued to use their original files.

## Validation

The accompanying `portability_validation.json` records the performed checks.
Validation uses generated data and temporary output directories, not modified
scientific results. A copy with spaces in its directory name was invoked from
an unrelated working directory. All four models were exercised with two and
29 features, including online calibration. A saved miniature batch was moved
along with the project and Java runtime, supplied the same dataset bytes under
a new filename, and resumed using the normal runner. Both completed-run reuse
and restarting an incomplete run were checked. Corrupt artifacts must still
be rejected by their hashes.

Limitations: Linux x86_64 was tested; Windows/macOS support is not certified.
Fresh machines need access to the package indexes and a separate Java install.
The real dataset is not included in the sharing archive. Full scientific
experiments are intentionally not rerun by this portability review.
