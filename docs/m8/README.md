# M8 report reproduction

The M8 report evaluates the unchanged implementation at experimental commit
`a01a2f4a8c517e660fed43b0e7e396c424e302c2`, using local batch
`results_final/t28_m6_v2_20261206`. Report preparation does not change model
parameters, scores, thresholds, or the original analysis.

## Build the report

Use the dependencies in `requirements-final.txt`. From the repository root:

```bash
python build_m8_report.py --batch results_final/t28_m6_v2_20261206 --output "../PDF/M8/M8_progress_report.tex"
```

The builder verifies all 71 completed runs and their artifact hashes, the
analysis output hashes, and the analysis-to-batch link. It checks the
first-anomaly-only claim directly against all 20 easy-scenario score files.
It embeds the three tables and numerical findings in a standalone LaTeX
file; no additional TeX inputs or external bibliography are required.

Edit `docs/m8/M8_progress_report.template.tex` for prose changes and rerun the
builder. The final document is `../PDF/M8/M8_progress_report.tex`. The builder
also archives the summary inputs, per-run metrics, all 13 paired contrasts,
batch identity and protocol under `../PDF/M8/evidence/`, with a separate
`m8_build_manifest.json` identifying the builder, template and report hashes.
Do not edit the original batch or its analysis manifest.

The complete original batch (including compressed scores) must remain
available to reproduce verification. The report evidence folder alone is a
presentation archive, not a replacement for the complete batch. It contains
no transaction-level Credit Card data.

Open the generated `.tex` in the Codex LaTeX editor, or compile the standalone
file in a working LaTeX environment. Include references in the 2–3-page limit.
The current native compiler could not fetch its required Tectonic bundle
(`default_bundle_v33.tar.index.gz`); compilation, page count and visual review
remain unverified. This is an environment failure, not a confirmed TeX source
error. Do not mark the document ready for submission until the PDF is checked.

## Recorded environments

The M6 reference configuration listed Python 3.12.3 and pandas 3.1.1. The actual
batch manifest records Python 3.13.2, pandas 2.2.3, NumPy 2.2.6, River 0.26.1,
scikit-learn 1.6.1 and Linux. The Windows comment in `requirements-final.txt`
does not describe this batch's operating system; use the manifest as evidence.
Environment changes are disclosed, and earlier pilot timing is not pooled
with the final batch.

## Interpretation boundaries

- Merging is attempted immediately after creating a rule with support 1, but
  the evaluated configuration requires support at least 10 for both rules.
  Merging therefore cannot occur in this configuration. `max_rules=None`
  also leaves pruning inactive. The inherited implementation is preserved.
- The constant dummy class keeps feature weights uniform at `1/d`. This
  study does not evaluate learned feature relevance.
- The protocol/adapter tests do not establish full fidelity to the published
  UnimNeuron method. Conclusions refer to this supplied implementation and
  its anomaly-score adaptation.
- First-anomaly detection followed by missed anomalies is consistent with
  adaptation to the anomalous region; it is not proof of the cause of every
  error. Follow-up diagnostics and fixes are exploratory and separate.
- Timing excludes I/O and metric computation. Process memory, explicit drift
  recovery time and connective-regime stability have not been measured.

## Sources checked for the report

- P. V. de Campos Souza (2026), *UnimNeuron: Automatic Connective Selection
  for Interpretable Neuro-Fuzzy Rules*, FUZZ-IEEE.
  [Institutional bibliographic record](https://run.unl.pt/entities/publication/eef60d0e-db95-4c0a-afa8-e08bbb895a99/full),
  [DOI](https://doi.org/10.1109/FUZZ69877.2026.11626369).
- [Original source repository](https://github.com/pdecampossouza/UnimNeuron-EvolvingNF).
  The local Git history attributes the merge conditions to `46c4520` and
  the constant-class adapter to `ce8f784`.
- S. C. Tan, K. M. Ting and T. F. Liu (2011), *Fast Anomaly Detection for
  Streaming Data*, IJCAI, pp. 1511–1516.
  [Original proceedings paper](https://ijcai.org/proceedings/2011/0254.pdf).
- [MLG–ULB Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
  Dataset counts and splits in the report are verified from the local
  checksum-identified batch, not inferred from search summaries.
