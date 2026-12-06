# UnimNeuron: Automatic Connective Selection for Interpretable Evolving Neuro-Fuzzy Systems

## Group 28 · T28 final experiments

The final runner loads [M6 v2.0](docs/M6_PROTOCOL.md) and its
[frozen configuration](configs/m6_protocol.json). It runs six synthetic
scenarios on ten seeds, followed by one Credit Card UnimNeuron run and ten
Credit Card HST runs. Each run starts with fresh models and uses the frozen
warm-up, calibration and test order. The runner checks the original Credit
Card CSV against the SHA-256 in the protocol.

From the repository root in an environment using Python 3.13.2:

```powershell
python -m pip install -r requirements-final.txt
python -m unittest -q test_creditcard_feasibility test_m6_synthetic test_exp_anomaly_detection test_exp_frozen_protocol test_analyze_frozen_protocol
python exp_frozen_protocol.py --pilot --output results_final/pilot_verification
python exp_frozen_protocol.py --csv data/creditcard.csv --output results_final/t28_m6_v2
python analyze_frozen_protocol.py --batch results_final/t28_m6_v2 --output results_final/t28_m6_v2/analysis
```

Pass the original CSV's existing path to `--csv` if it is already in River's
cache. The pilot command runs four scenarios using development seed
`20261204`. The final batch uses the ten seeds in the protocol. To continue
an interrupted batch, repeat its command with `--resume`. Each attempt records
its status, last processed position and error, if any. Completed attempts
are reused when the protocol, source and environment identity match.

The batch manifest records the environment, hardware, commit and source
hashes. The analysis verifies the completed attempts and their output hashes
before generating per-run metrics, mean and sample SD, paired differences
with pointwise descriptive bootstrap intervals, and paper figures. FPR and
AP are stored as proportions in the CSVs. The timing table records scoring
per score and updating per model. The Credit Card file and per-observation
results are local. Archive the analysis tables and figures used in the paper
alongside the code snapshot.

| Analysis output | Contents |
|---|---|
| `run_metrics.csv`, `run_checkpoints.csv` | Predictive and structural results by run, phase and checkpoint. |
| `synthetic_summary.csv`, `creditcard_summary.csv` | Sample size, mean and sample SD for each metric. Blank entries cover undefined values or SDs based on fewer than two observations. |
| `paired_contrasts.csv` | The 13 contrasts specified in M6, including difference estimates and pointwise 95% descriptive intervals. |
| `paired_differences_by_seed.csv`, `bootstrap_indices.npy` | The paired values and the common resampling indices used for every interval. |
| `timing_summary.csv` | Scoring and update costs in microseconds per test observation, with the shared UnimNeuron update counted once. |
| PDF and PNG figures | Synthetic ranking, false alarms, rule growth, and cumulative Credit Card ranking. |

## Group 28 · M8 report

The [M8 reproduction guide](docs/m8/README.md) records the report command,
references, environment change and implementation limitations. Generate the
standalone report and its evidence archive from the unchanged final batch:

```bash
python build_m8_report.py --batch results_final/t28_m6_v2_20261206 --output "../PDF/M8/M8_progress_report.tex"
```

The builder verifies batch and analysis hashes and generates the three tables
and numerical findings from the saved CSVs. The evaluated configuration has
no effective merging or pruning, and the constant dummy class keeps feature
weights uniform. These limitations are disclosed without modifying the
experimental implementation. PDF compilation and pagination must be verified
before submission; see the reproduction guide for the current compiler issue.

## Group 28 · T28 implementation checkpoint (M7)

`exp_anomaly_detection.py` compares the UnimNeuron rule-activation and Euclidean
rule-distance scores with River's Half-Space Trees (HST). Both rule scores use
the same UnimNeuron instance. Each observation is scored and checked against
the frozen calibration thresholds before either model learns from it. Test
labels are used to calculate metrics.

Run the demo from the repository root in PowerShell, using the Python
environment with `requirements.txt` installed. Choose fresh output paths for
each run.

```powershell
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
This configuration is for demo and development. The final study uses the
separate [frozen M6 protocol](docs/M6_PROTOCOL.md).

The M7 runner can also process a chronological Credit Card stream for
development. Use the final runner above for the frozen checksum and batch
schedule.

```powershell
python exp_anomaly_detection.py --csv data/creditcard.csv --seed 11 --output results_m7/creditcard_11
```

This command runs one seed. Use `--method hst` for the additional HST seeds
specified in M6. If River already cached the original dataset, you can pass
that CSV path to `--csv` directly. Real-data checkpoints are at 10,000 test
transactions and the end of the stream. The CSV's time field orders
transactions and supports temporal analysis. The Credit Card data has no
annotated drift phases.

Each run saves `config.json`, `calibration_scores.csv`, `thresholds.json`,
`scores.csv.gz`, `metrics.csv`, `checkpoints.csv`, and `summary.json`.
The summary marks a completed run. The metric tables give average precision
(AP), precision, recall, F1, false-alarm rate, confusion counts, and separate
scoring and update times. The UnimNeuron update times are shared across its
two score rows. The rule columns give end-of-window rule count and the number
and rate of rule creations. Blank cells indicate metrics that do not apply.

## Grupo 28: protocolo M6 fechado

O protocolo v2.0 foi congelado em **4 de dezembro de 2026**. Inclui os seis
cenários sintéticos para estudar drift e a validação real com Credit Card.

- Guia completo: [docs/M6_PROTOCOL.md](docs/M6_PROTOCOL.md).
- Configuração fixa: [configs/m6_protocol.json](configs/m6_protocol.json).
- Ambiente mínimo: [requirements-m6.txt](requirements-m6.txt).
- Evidência real: [docs/m6_real_evidence.json](docs/m6_real_evidence.json).
- Evidência sintética: [docs/m6_synthetic_preflight.json](docs/m6_synthetic_preflight.json).
- Identidade dos ficheiros: [docs/m6_freeze_manifest.json](docs/m6_freeze_manifest.json).

Verificações técnicas, sem executar as experiências finais:

```bash
.venv/bin/python -m unittest test_creditcard_feasibility test_m6_synthetic -v
.venv/bin/python m6_preflight.py --output results_m6/nova_verificacao_sintetica.json
```

O gerador `m6_synthetic.py` lê a configuração congelada. O preflight usa a seed
de desenvolvimento 20261204, fora das seeds finais. O protótipo do M7
demonstra as métricas e os checkpoints num cenário de desenvolvimento.
Não modificar o protocolo a partir de resultados finais: guardar uma revisão
datada e identificar todas as experiências afetadas quando uma alteração for necessária.

## Grupo 28: verificação técnica do M6 com Credit Card

O script `creditcard_feasibility.py` verifica o dataset e a viabilidade dos
scores de anomalia. É uma experiência preliminar, não a avaliação final nem
uma substituição dos experimentos sintéticos necessários para estudar drift.
Executar na raiz deste repositório, com o CSV original em `data/creditcard.csv`:

```bash
.venv/bin/python creditcard_feasibility.py --output results_m6/nova_verificacao
.venv/bin/python -m unittest test_creditcard_feasibility -v
```

O ambiente `.venv` desta máquina já contém as dependências. Numa instalação
nova, criar um ambiente Python e instalar `requirements.txt` antes de executar.
Cada execução exige uma pasta de saída nova para preservar resultados anteriores.
O CSV original e os resultados locais estão excluídos do Git.

O script ordena por `Time` de forma estável e preserva duplicados. Usa os
normais das primeiras 5 000 linhas para warm-up e os normais das 5 000 seguintes
para calibração. Ajusta a transformação apenas no warm-up; extrai os scores antes
de atualizar. A distância proposta é euclidiana, calculada no adaptador: a
distância interna original do UnimNeuron é Chebyshev e não foi alterada.

Por defeito, **não calcula scores no segmento de teste final**. A auditoria
conta os seus rótulos para verificar a divisão. A opção `--test-rows N` permite
um teste técnico explícito sobre um prefixo de até 10 000 transações; se usada,
esse prefixo fica registado como observado, não devendo orientar ajustes do modelo.
Não há cálculo de AP nem conclusão de eficácia nesta verificação preliminar.

Para verificar a baseline independentemente:

```bash
.venv/bin/python creditcard_feasibility.py --method hst --output results_m6/nova_baseline
```

Os ficheiros JSON guardam auditoria, SHA-256, parâmetros de pré-processamento,
configuração dos modelos, versões, hashes do código, limiares e resumo técnico.
Se houver teste de um prefixo, também guardam os scores e alertas desse prefixo.
Os tempos são agregados nesta verificação; a avaliação final deve separar os
custos por método e implementar as métricas e checkpoints do M6.

### Verificação realizada em 4 de dezembro de 2026

- 284 807 linhas, 31 colunas; 492 fraudes; sem valores em falta ou infinitos.
- Sequência original já ordenada por `Time`; 1 081 linhas duplicadas preservadas.
- Warm-up: 4 997 normais e 3 fraudes excluídas.
- Calibração: 4 965 normais e 35 fraudes excluídas.
- Teste reservado: 274 807 transações, incluindo 454 fraudes.
- Seed 11: warm-up e calibração concluídos em aproximadamente 16 segundos nesta
  máquina; 20 regras finais; scores finitos; zero transações de teste pontuadas.
- Taxa de falsos alarmes na calibração: cerca de 0,987% em cada score.

Risco observado: com a classe constante, os pesos das 29 features ficam em
1/29. O score de ativação variou apenas entre aproximadamente 0,48275862 e
0,48283355 na calibração. Isto não prova incapacidade de deteção, mas exige
preservar a precisão dos scores e avaliar a utilidade do ranking sem confundir
a pequena amplitude com um erro de execução. Não se alteraram pesos ou
hiperparâmetros em função destes valores.

Estas escolhas e a limitação dos pesos estão registadas na versão 2.0 do
protocolo. No M7, completar avaliação, checkpoints e demo.

This repository provides a **reproducible and anonymous research codebase** accompanying the paper:

> *UnimNeuron: Automatic Connective Selection for Interpretable Evolving Neuro-Fuzzy Rules*

The project introduces the **UnimNeuron**, a novel neuro-fuzzy neuron whose logical connective
(AND / OR / COMP) is **automatically selected from data**, enabling transparent and adaptive
rule-based reasoning in **non-stationary data streams**.

---

## 🔹 Quick Start

```bash
git clone https://github.com/pdecampossouza/UnimNeuron-EvolvingNF.git
cd UnimNeuron-EvolvingNF
pip install -r requirements.txt
python exp_sota_comparison.py
python exp_ablation.py
```

All figures, LaTeX tables, and exported rules will be generated automatically.

---

## 📁 Repository Structure

```
UnimNeuron-EvolvingNF/
├── ENF_UnimNeuron_PA.py
├── ENF_UnimNeuron_Safe.py
├── exp_sota_comparison.py
├── exp_ablation.py
├── results_exp/
│   └── <dataset_name>/
│       ├── *_acc_all_models.png
│       ├── *_rules_all_models.png
│       ├── rules_*.tex
│       └── summary tables (.tex)
├── results_exp2/
│   └── <dataset_name>/
│       ├── *_acc_ablation.png
│       └── ablation summary (.tex)
├── README.md
```

---

## 🔬 Experiments

### Experiment 1 – State-of-the-Art Comparison
- Benchmarks UnimNeuron models against evolving fuzzy systems
- Evaluated under **prequential (test-then-train)** protocol
- Includes accuracy, rule growth, drift markers, and statistical tests

Run:
```bash
python exp_sota_comparison.py
```

---

### Experiment 2 – Ablation Study
Evaluates the contribution of each UnimNeuron component:
- FULL, FIXED_AND, FIXED_OR, FIXED_COMP, NO_W

Run:
```bash
python exp_ablation.py
```

---

## 🔍 Interpretability & Rules

Each UnimNeuron corresponds to the **antecedent of a fuzzy rule**.
Rules are automatically exported in LaTeX, including:
- Feature names
- Linguistic labels
- Feature relevance weights
- Logical regime statistics (AND / OR / COMP)

---

## 📦 Dependencies

Main dependencies:
```
numpy
matplotlib
tqdm
river
evolvingfuzzysystems
scipy
scikit-posthocs
```

---

## 📝 Anonymity & Reproducibility

This repository is structured for **anonymous peer review**.
All results reported in the paper can be reproduced by running the scripts.


---

## 🔍 Experimental protocol

All streams follow a **prequential test-then-train** protocol.  
Features are min–max normalized to `[0,1]`.  
Reported metrics include accuracy, rule growth, runtime, and stability indicators.

---

## 🔍 Interpretability

The repository supports exporting **human-readable fuzzy rules** for UnimNeuron-based models, including:
- feature relevance weights,
- adaptive connective behavior (AND / OR / COMP),
- rule support and dispersion,
- class preferences.

These exports are intended to support interpretability analysis in the paper.

---

## 📝 Reproducibility notes

- Synthetic datasets use fixed random seeds.
- Minor numerical differences may occur across platforms.
- Repository is anonymized for double-blind review.

---

## 📖 License and citation

License: to be defined.  
Citation details will be added after publication.
