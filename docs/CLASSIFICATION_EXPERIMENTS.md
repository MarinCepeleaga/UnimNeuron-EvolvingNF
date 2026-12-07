# Original UnimNeuron classification experiments

These experiments accompany *UnimNeuron: Automatic Connective Selection for
Interpretable Evolving Neuro-Fuzzy Rules*. The UnimNeuron automatically selects
an AND, OR, or compromise connective from the data in a non-stationary stream.

## Run the experiments

From the repository root, install [`requirements.txt`](../requirements.txt)
and run the comparison or the ablation study.

```bash
python -m pip install -r requirements.txt
python exp_sota_comparison.py
python exp_ablation.py
```

- **State-of-the-art comparison.** [`exp_sota_comparison.py`](../exp_sota_comparison.py)
  benchmarks evolving fuzzy systems, including the UnimNeuron Safe and
  Passive-Aggressive models. It writes accuracy and rule-growth plots, rule
  exports, and LaTeX summary tables to [`results_exp/`](../results_exp/).
- **Ablation study.** [`exp_ablation.py`](../exp_ablation.py) compares
  `FULL` with `FIXED_AND`, `FIXED_OR`, `FIXED_COMP`, and `NO_W` to examine
  adaptive connective selection and feature weighting. It writes accuracy
  plots and a LaTeX summary to [`results_exp3/`](../results_exp3/).
  An earlier ablation snapshot is in [`results_exp2/`](../results_exp2/).

Both experiments use prequential evaluation, predicting each observation
before training on it. Features are min–max normalized to `[0, 1]` and
synthetic datasets use fixed seeds. Minor numerical differences may occur
across platforms.

## Interpreting rules

Each UnimNeuron corresponds to the antecedent of a fuzzy rule. The comparison
exports human-readable rules with feature names, linguistic terms, feature
relevance weights, and statistics on adaptive AND, OR, and compromise
behavior. Rule exports also describe support, dispersion, and class
preferences where available.

Earlier model prototypes are kept for reference. [Classification prototype archive](../archive/classification_prototypes/README.md)
