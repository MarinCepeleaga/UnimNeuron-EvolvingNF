# M6 · Verificação técnica

O protocolo v2.0 foi congelado em **4 de dezembro de 2026**. Inclui seis
cenários sintéticos para estudar drift e a validação real com Credit Card.

- [Protocolo M6](M6_PROTOCOL.md) e [configuração congelada](../configs/m6_protocol.json)
- [Instalação M6 atual, sem CapyMOA](../requirements-m6.txt) e [inventário do ambiente](m6_environment.txt)
- [Evidência real](m6_real_evidence.json) e [evidência sintética](m6_synthetic_preflight.json)
- [Manifesto do freeze](m6_freeze_manifest.json)

## Verificação sintética

Na raiz do repositório, usar o ambiente histórico do M6 com Python 3.12.3
e instalar as dependências congeladas. Escolher um caminho de saída novo.

```bash
python -m pip install -r requirements-m6.txt
python -m unittest -v test_creditcard_feasibility test_m6_synthetic
python m6_preflight.py --output results_m6/nova_verificacao_sintetica.json
```

O gerador `m6_synthetic.py` lê a configuração congelada. O preflight usa a
seed de desenvolvimento 20261204, reservada para verificações técnicas.

## Verificação com Credit Card

O script `creditcard_feasibility.py` verifica o dataset e a viabilidade dos
scores de anomalia. Executar na raiz do repositório, com o CSV original em
`data/creditcard.csv` ou indicar o caminho com `--csv`. Cada execução exige
uma pasta de saída nova para preservar resultados anteriores.

```bash
python creditcard_feasibility.py --output results_m6/nova_verificacao
python creditcard_feasibility.py --method hst --output results_m6/nova_baseline
```

O script ordena por `Time` de forma estável e preserva duplicados. Usa os
normais das primeiras 5 000 linhas para warm-up e os normais das 5 000 seguintes
para calibração. Ajusta a transformação apenas no warm-up e extrai os scores
antes de atualizar. O adaptador calcula a distância euclidiana aos centros.
O UnimNeuron usa internamente a distância Chebyshev.

Por defeito, a auditoria conta os rótulos do teste reservado para verificar a
divisão. A opção `--test-rows N` calcula também os scores e alertas de um
prefixo de até 10 000 transações e regista esse prefixo como observado. O
prefixo serve exclusivamente para verificação técnica. Esta verificação
regista diagnósticos de calibração e tempos agregados. A precisão média (AP)
e a avaliação de eficácia pertencem à execução final.

Os ficheiros JSON guardam auditoria, SHA-256, parâmetros de pré-processamento,
configuração dos modelos, versões, hashes do código, limiares e resumo técnico.
O CSV original e os resultados locais estão excluídos do Git.

### Verificação realizada em 4 de dezembro de 2026

- 284 807 linhas, 31 colunas e 492 fraudes, sem valores em falta ou infinitos.
- Sequência original já ordenada por `Time` e 1 081 linhas duplicadas preservadas.
- Warm-up com 4 997 normais e 3 fraudes excluídas.
- Calibração com 4 965 normais e 35 fraudes excluídas.
- Teste reservado com 274 807 transações, incluindo 454 fraudes.
- Seed 11 com warm-up e calibração concluídos em aproximadamente 16 segundos,
  20 regras finais, scores finitos e zero transações de teste pontuadas.
- Taxa de falsos alarmes na calibração de cerca de 0,987% em cada score.

Com a classe constante, os pesos das 29 features ficaram em 1/29. O score de
ativação variou entre aproximadamente 0,48275862 e 0,48283355 na calibração.
O protocolo regista a necessidade de preservar a precisão dos scores para
avaliar o ranking. Os pesos e hiperparâmetros foram mantidos durante esta
verificação.

A [demonstração M7](M7_DEMO.md) apresenta as métricas e os checkpoints num
cenário de desenvolvimento. As instruções da avaliação final estão no
[README](../README.md).
