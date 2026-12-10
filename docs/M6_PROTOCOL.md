# M6 — Protocolo experimental

Grupo 28. Deteção de anomalias com regras neuro-fuzzy evolutivas.

Versão 2.0 — congelada em 4 de dezembro de 2026. Substitui a proposta 1.0 centrada apenas no Credit Card.

## 1. Objetivo e decisões fechadas

Avaliar se os scores de ativação e distância às regras do UnimNeuron identificam anomalias e como alterações legítimas da distribuição afetam os falsos alarmes, comparando-os com Half-Space Trees (HST).

A experiência tem duas componentes obrigatórias. Os dados sintéticos permitem controlar separadamente drift e anomalias. O Credit Card Fraud Detection permite verificar a deteção de fraudes reais numa sequência cronológica. Não se atribuirá concept drift ao dataset real sem evidência independente.

- Baseline: HST do River, com 10 árvores, altura 8 e janela de 250 observações.
- Análise proposta: dois scores da mesma instância do UnimNeuron, ativação e distância euclidiana; limiares fixos.
- Dados: seis cenários sintéticos e o ficheiro original creditcard.csv.
- Ordem: cronológica ou de geração; sempre calcular scores antes da atualização.
- Preparação: transformação fixa estimada exclusivamente no warm-up normal.
- Repetições: dez seeds nos sintéticos; dez HST e um UnimNeuron determinístico no real.
- Avaliação: AP, precision, recall, F1, falsos alarmes, tempos e evolução das regras.
- Checkpoints: 1 000 observações sintéticas e 10 000 transações reais, além dos finais.
- Estatística: diferenças emparelhadas e intervalos descritivos nos sintéticos; descrição no real.

## Como consultar este guia

Dados reais: página 2. Cenários sintéticos: página 3. Modelos: página 4. Pré-processamento e sequência online: página 5. Métricas e repetições: página 6. Estatística e execução: página 7. Verificações e fecho: página 8.

A configuração operacional está em configs/m6_protocol.json. O texto e o JSON definem a mesma versão; uma divergência exige correção documentada antes de executar. A referência técnica já commitada é ce8f784; os novos ficheiros de freeze são identificados por hashes no manifesto.

O marco M6 tem como produto este protocolo e a evidência de viabilidade. Não exige os resultados finais. A data-alvo do enunciado era 20 de novembro de 2026, sem upload formal no Moodle; a data real deste freeze é a indicada acima.

<!-- page -->

# 2. Dataset real e divisão temporal

Usar o [Credit Card Fraud Detection original, MLG–ULB, no Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). O ficheiro local foi auditado: 284 807 linhas, 31 colunas e 492 fraudes, aproximadamente 0,173%. Não foram encontrados valores em falta ou infinitos. Existem 1 081 linhas duplicadas, que serão preservadas.

Segundo a [descrição do CreditCard no River](https://riverml.xyz/latest/api/datasets/CreditCard/), os dados representam transações de dois dias de setembro de 2013. São uma validação histórica; não sustentam afirmações sobre fraude atual ou drift de longo prazo.

Ordenar por Time em ordem crescente, com ordenação estável. Nos empates, preservar a ordem original. O ficheiro local já está nessa ordem. Guardar o identificador da linha original, sem modificar o CSV.

- Features: V1 a V28 e Amount, totalizando 29 variáveis numéricas.
- Time: apenas ordenação e acompanhamento temporal.
- Class: identificação da fraude; nunca entra nas features nem é fornecida ao modelo no teste.
- Não aplicar baralhamento, remoção de duplicados, SMOTE ou reequilíbrio.

## Segmentos fixos, com posições contadas a partir de 1

- Warm-up, posições 1–5 000: 4 997 normais utilizadas; 3 fraudes excluídas.
- Calibração, posições 5 001–10 000: 4 965 normais utilizadas; 35 fraudes excluídas.
- Teste, posições 10 001–284 807: todas as 274 807 transações, incluindo 454 fraudes e 274 353 normais.

Nos dois primeiros blocos, filtrar os rótulos normais preservando a ordem. Não transferir as fraudes excluídas para o teste. Esta seleção pressupõe acesso inicial a dados históricos validados como normais; é uma hipótese explícita da experiência.

No teste, todos os pontos entram na atualização, independentemente do rótulo ou alerta. Os rótulos são usados apenas na avaliação.

## Identidade e qualidade do ficheiro

SHA-256 do CSV original: consultar o valor integral em configs/m6_protocol.json e docs/m6_real_evidence.json. Verificar esse hash antes das experiências finais.

Se surgirem colunas inesperadas, valores em falta, infinitos, Amount negativo ou outro ficheiro, parar a execução e documentar o problema. Não introduzir limpeza automática silenciosa. Esta regra substitui a imputação genérica da versão 1.0, dado que a versão validada não tem valores em falta.

<!-- page -->

# 3. Streams sintéticos e controlos

Cada stream tem duas features e 30 000 observações. As primeiras 1 000 são warm-up normal; as seguintes 2 000 são calibração normal. Seguem-se três fases de teste, cada uma com 9 000 observações.

- Fase estável: posições 3 001–12 000.
- Fase de transição: posições 12 001–21 000.
- Fase pós-transição: posições 21 001–30 000.

Gerar ruído gaussiano independente nas duas features, com desvio-padrão 0,05. A média inicial é (0,30; 0,30). Sem drift, a média permanece constante. Com drift, passa linearmente para (0,50; 0,50) durante a transição, incluindo os dois extremos; permanece nessa média na última fase. A variância não muda.

## Seis cenários fixos

- stable_none: sem drift e sem anomalias; controlo de estabilidade.
- drift_none: com drift e sem anomalias; isola falsos alarmes do drift.
- stable_easy e drift_easy: sem/com drift e anomalias fáceis.
- stable_hard e drift_hard: sem/com drift e anomalias difíceis.

Nos cenários com anomalias, selecionar exatamente 90 posições distintas em cada fase de teste, equivalentes a 1%. Nesses pontos, somar um desvio à observação normal daquele instante: (0,30; 0,30) nas anomalias fáceis e (0,10; 0,00) nas difíceis. O rótulo muda para 1. Não adicionar linhas nem alterar a ordem. O total é 270 anomalias por stream contaminado.

Não injetar anomalias no warm-up ou na calibração. Os nomes “fácil” e “difícil” descrevem os desvios propostos, não garantem resultados favoráveis.

## Aleatoriedade e emparelhamento

Usar NumPy Generator com PCG64 e SeedSequence([seed, canal]). O canal 0 gera os resíduos gaussianos; o canal 1 escolhe as posições das anomalias sem reposição, percorrendo as três fases por ordem.

Para a mesma seed, todos os cenários partilham os mesmos resíduos. Os cenários contaminados partilham as mesmas posições de injeção. Todos os métodos recebem o mesmo stream. Isso permite comparar drift e tipo de anomalia sem introduzir diferenças aleatórias desnecessárias.

O gerador está em m6_synthetic.py. A seed 20261204 é reservada a verificações de desenvolvimento e não pertence às dez seeds finais.

<!-- page -->

# 4. Baseline e adaptação do UnimNeuron

HST: implementação HalfSpaceTrees do River 0.26.1, n_trees = 10, height = 8, window_size = 250, seed igual à seed da repetição e limites por defeito [0,1]. Os valores altos indicam maior suspeita de anomalia. [Documentação de HalfSpaceTrees](https://riverml.xyz/latest/api/anomaly/HalfSpaceTrees/).

UnimNeuron: EvolvingNeuroFuzzyUnimSafe, preservando o ficheiro original. O adaptador RuleDetector em creditcard_feasibility.py expõe os scores e conta criações de regras. Usar n_features = 29 no real e 2 nos sintéticos; n_classes = 1, classe constante 0 e random_state igual à seed da repetição.

## Parâmetros explícitos do UnimNeuron

- alpha_add = 0,3; tau_merge = 0,7; lambda_sim = 0,5.
- buffer_size_similarity = 200; buffer_size_separability = 200.
- max_rules = None; e = 0,5; act_min_update = 0,3.
- dist_safe_factor = 3,0; forget_counts = 0,99.
- min_rules_for_merge = 5; min_support_for_merge = 10.

Estes são os argumentos da implementação existente, incluindo argumentos mantidos pela API que podem não influenciar o algoritmo. Não se assume que alterar um argumento sem uso modifique o comportamento. O código e os seus hashes são a referência de implementação.

## Dois scores, uma única instância

Activation: S_act(x) = 1 − max_j a_j(x), usando as ativações existentes das regras antes da atualização.

Distance: S_dist(x) = min_j ||x − c_j||₂, a distância euclidiana mínima aos centros, no espaço transformado. A distância interna original é Chebyshev; não será reutilizada como se fosse euclidiana, nem alterada dentro do modelo.

Calcular os dois scores e atualizar uma única vez por observação. Não construir dois modelos diferentes para os dois scores. Os rótulos de anomalia não são usados na aprendizagem das regras.

## Limitação conhecida e âmbito

Com uma única classe, os pesos das features permanecem uniformes em 1/d. Na calibração real observou-se amplitude muito pequena do score de ativação. Guardar float64 sem arredondamento; avaliar o ranking antes de concluir sobre utilidade. Não alterar pesos após observar resultados de teste.

Ficam fora da experiência principal: fusão de scores, limiares adaptativos, outras variantes do UnimNeuron e procura de hiperparâmetros. O estudo avalia sinais das regras, não todas as capacidades supervisionadas do classificador.

<!-- page -->

# 5. Pré-processamento e avaliação online

No Credit Card, aplicar log1p apenas a Amount. Nos sintéticos, usar diretamente as duas features antes da normalização. Não aplicar PCA adicional ou seleção de features.

Calcular, por feature, a mediana e o intervalo interquartil usando apenas o warm-up normal. Usar quantis lineares. Se o intervalo interquartil for zero, usar o desvio-padrão populacional (ddof = 0); se também for zero, usar 1.

Aplicar z = (x − mediana) / escala e u = 0,5 + arctan(z) / π. A transformação coloca os valores em (0,1), preservando extremos sem clipping explícito. Todos os métodos recebem exatamente o mesmo vetor transformado.

Guardar os parâmetros e mantê-los fixos na calibração e no teste. O warm-up é uma fase inicial de ajuste em lote: depois de estimar a transformação nesse bloco, percorrê-lo cronologicamente para inicializar os modelos. Nenhum dado de calibração ou teste intervém nesse ajuste.

## Sequência por observação

- Transformar a observação com os parâmetros fixos.
- Calcular os três scores antes de qualquer atualização.
- Guardar os scores e, no teste, comparar com os limiares para emitir alertas.
- Atualizar HST uma vez e UnimNeuron uma vez com a mesma observação.

Durante a calibração, seguir a mesma ordem score-then-update, usando apenas os normais do bloco real ou todos os pontos do bloco sintético, que é limpo. Não congelar os modelos; apenas o pré-processamento está fixo nessa fase.

## Limiares fixos

Para cada score, usar o percentil 99 dos seus scores de calibração, com método higher. Emitir alerta apenas quando score > limiar, nunca quando score é igual ao limiar.

Registar o limiar e a taxa efetiva de falsos alarmes da calibração. O objetivo é aproximadamente 1%; empates podem dar uma taxa diferente. Não há garantia de manter 1% no teste.

No teste, os modelos continuam a aprender com todos os pontos, incluindo anomalias e alertas. Não usar rótulos nem alertas para filtrar atualizações. Os limiares e a transformação permanecem fixos até ao fim. Reinicializar modelos e pré-processamento em cada repetição.

<!-- page -->

# 6. Repetições, métricas e checkpoints

Seeds finais: 11, 22, 33, 44, 55, 66, 77, 88, 99 e 110. Não substituir seeds em função dos resultados.

Sintéticos: seis cenários por dez seeds, totalizando 60 combinações. Cada combinação produz três séries de scores a partir de duas instâncias de modelos. Nos cenários sem anomalias, AP e recall não se aplicam.

Real: dez execuções de HST na mesma sequência cronológica. Executar UnimNeuron uma vez, com seed 11: a implementação atual não faz sorteios aleatórios após inicialização. A seed não cria novas amostras do dataset. Se o código mudar esse comportamento, registar uma revisão antes de executar.

## Métricas fixas

- Principal: Average Precision (AP), calculada por soma de incrementos de recall multiplicados pela precision, agrupando scores empatados. Não usar área trapezoidal como substituto de AP.
- Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN).
- Taxa de falsos alarmes (FPR) = FP/(FP+TN). Guardar também TP, FP, TN e FN.
- Reportar prevalência de anomalias em cada conjunto ou janela. Accuracy não é métrica principal.
- Guardar tempos de scoring e atualização por modelo, excluindo I/O e cálculo das métricas. A atualização partilhada do UnimNeuron conta uma vez; indicar se os dois scores são medidos em conjunto.
- Guardar número de regras após a atualização e criações efetivas por observação da janela. A diferença líquida de regras não substitui a contagem de criações.

Métricas com denominador zero ficam como null/não aplicável. AP fica não aplicável se não houver positivos; precision se não houver alertas; recall se não houver positivos. F1 segue a sua fórmula, incluindo zero quando o denominador é positivo.

## Checkpoints definidos antecipadamente

Sintéticos: a cada 1 000 observações de teste e no fim de cada fase. As fronteiras das fases coincidem com checkpoints. Real: a cada 10 000 transações de teste, mais o bloco final de 4 807.

Guardar métricas acumuladas e por janela não sobreposta; nos sintéticos, também métricas por fase. FPR exclui anomalias do denominador. Não escolher o melhor checkpoint como resultado final nem interromper por desempenho desfavorável.

<!-- page -->

# 7. Estatística e condições de execução

Nos sintéticos, apresentar média e desvio-padrão amostral (ddof = 1) das dez seeds, separadamente por cenário e método. Mostrar diferenças emparelhadas calculadas sobre a mesma seed; não misturar cenários num único valor.

## Contrastes pré-definidos

- AP: cada score do UnimNeuron menos HST, em cada um dos quatro cenários com anomalias.
- FPR na fase de transição: cada score do UnimNeuron menos HST no cenário drift_none.
- Efeito do drift: FPR de transição em drift_none menos FPR do mesmo período em stable_none, separadamente para cada um dos três scores.

Para cada contraste, reamostrar com reposição as dez diferenças por seed, mantendo o emparelhamento. Usar 10 000 reamostragens, NumPy PCG64 com seed 424242, média por reamostragem e percentis 2,5 e 97,5, com interpolação linear. Reutilizar os mesmos índices de bootstrap entre contrastes.

Os intervalos são descritivos e individuais, não simultâneos. Não calcular p-values nem alegar um vencedor global por selecionar contrastes favoráveis. Reportar todos os contrastes pré-definidos; dez seeds dão precisão limitada.

No real, apresentar média, desvio-padrão e valores individuais de HST, comparados com o resultado determinístico do UnimNeuron. Não realizar inferência sobre uma população de datasets a partir das seeds. Janelas e transações consecutivas não são repetições independentes.

## Ambiente e execução

Referência verificada: Python 3.12.3, NumPy 2.2.6, pandas 3.1.1 e River 0.26.1. O ambiente histórico permanece registado em `m6_environment.txt`. Para uma instalação atual compatível, usar `requirements-m6.txt`; este ficheiro já não representa o lock histórico mínimo. Guardar também o inventário completo do ambiente, commit e hashes do código por execução final.

Executar sequencialmente na mesma máquina para comparar tempos. Guardar CPU, memória e sistema operativo. Limite operacional: 3 600 segundos por execução de um método num stream. Se ocorrer timeout, guardar estado incompleto e última posição; não apresentar o prefixo como resultado completo.

Não omitir silenciosamente falhas nem substituir seeds. Uma falha técnica corrigida permite repetir a configuração idêntica. Se os recursos forem insuficientes para o protocolo, criar uma revisão explícita que se aplique a todas as execuções afetadas, sem selecionar parâmetros por qualidade de deteção.

Guardar configuração, identidade do dataset, transformação, limiares, scores sem arredondamento, alertas, rótulos de avaliação, checkpoints, métricas finais, tempos e mensagens de erro. Manter resultados reais por transação e o CSV fora do Git.

<!-- page -->

# 8. Verificações realizadas e fecho do M6

A viabilidade técnica foi verificada antes do freeze. Estes resultados não são evidência de eficácia final.

- Real: warm-up e calibração concluídos com seed 11 em cerca de 16 segundos; 20 regras finais e scores finitos. A taxa de falsos alarmes na calibração foi aproximadamente 0,987% em cada score.
- HST executado isoladamente produziu os mesmos diagnósticos de calibração que a execução conjunta. O hash do CSV permaneceu igual.
- Sintéticos: os seis cenários foram verificados com a seed de desenvolvimento 20261204, incluindo limites de fase, contagem exata de anomalias, emparelhamento e repetibilidade.
- O preflight sintético executou warm-up, calibração e 64 observações de desenvolvimento, sem calcular métricas de eficácia. Nenhuma seed sintética final foi avaliada.
- Testes verificam que calcular scores não atualiza as regras, que a distância é euclidiana e que valores futuros não alteram a normalização.
- Os rótulos do teste real foram contados na auditoria, mas os seus scores não foram calculados. Não foram escolhidos parâmetros por resultados de teste.

## Riscos conhecidos e decisões

Preservar a precisão do score de ativação, cuja amplitude é pequena com os pesos uniformes. Monitorizar crescimento das regras e tempo sem alterar max_rules depois de ver resultados. Manter a hipótese de dados históricos normais na inicialização. Não confundir AP elevada com taxa baixa de falsos alarmes, nem variação temporal no real com drift comprovado.

O protótipo existente ainda não é o executor final: faltam a agregação completa de métricas, checkpoints e a demonstração do M7. A conclusão do M6 significa que essas funcionalidades têm especificação fechada, não que todas já estejam implementadas.

## Checklist de fecho

- Baseline, scores e parâmetros definidos explicitamente.
- Dataset real validado e seis cenários sintéticos definidos.
- Ordem, pré-processamento, seeds, repetições e limiares fixados.
- Métricas, checkpoints, contrastes estatísticos e falhas definidos.
- Evidência técnica e configurações guardadas no repositório.
- Freeze datado de 4 de dezembro de 2026; sem resultados finais usados para ajuste.

## Política de alterações

Correções de erros serão registadas com data, motivo, ficheiros e execuções afetadas. Repetir todas as execuções afetadas. Alterações metodológicas exigem nova versão, preservando esta configuração e identificando os resultados já observados. Extensões motivadas pelos resultados ficam como exploratórias.

