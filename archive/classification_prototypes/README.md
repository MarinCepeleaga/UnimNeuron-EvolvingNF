# Classification prototypes

These files preserve earlier model experiments for reference. The active
classification benchmark uses the Safe and Passive-Aggressive variants.

- [`evolving_nf_advanced.py`](evolving_nf_advanced.py) implements an experimental
  evolving classifier with per-feature Gaussian rules and rule merging.
- [`models.py`](models.py) implements a standalone fuzzy neural network. It
  retains imports from the original project layout, including
  `experiments.calculate`, `experiments.plots`, and `models.operators`.
- [`operators.py`](operators.py) contains the fuzzy logic operators written for
  that standalone model.

See the [classification experiments guide](../../docs/CLASSIFICATION_EXPERIMENTS.md)
for the runnable benchmarks.
