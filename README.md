# Projeto_Deteccao_de_Anomalias_em_Transacoes

# 🕵️ Detecção de Anomalias em Transações Financeiras (Fraude de Cartão de Crédito)

Projeto de Machine Learning cujo objetivo é identificar transações **fraudulentas** em um conjunto de dados de cartão de crédito. É um exemplo clássico de **detecção de anomalias em dados desbalanceados**, onde a imensa maioria das transações é legítima e apenas uma fração mínima é fraude.

Este README explica, em linguagem simples, o que o projeto faz, por que cada etapa existe e o que se pode concluir dele — sem precisar abrir o notebook para entender o processo.

---

## 📌 Por que esse problema é difícil?

Imagine 100.000 transações de cartão de crédito. Normalmente, menos de 1% delas são fraude. Isso cria uma armadilha:

> Um modelo "preguiçoso" que simplesmente **chuta que toda transação é normal** já acerta mais de 99% das vezes — mas nunca detecta uma fraude sequer.

Ou seja, **acurácia alta não significa modelo bom**. Por isso, o projeto inteiro é construído em torno de responder à pergunta certa: *"o modelo está realmente pegando as fraudes, ou só está acertando por sorte de estatística?"*

---

## 🗂️ Sobre os dados

O projeto usa o dataset público **Credit Card Fraud Detection**, com transações de cartões europeus feitas em setembro de 2013. As colunas são:

| Coluna | O que significa |
|---|---|
| `Time` | Segundos desde a primeira transação registrada |
| `V1` a `V28` | Variáveis "anônimas", geradas por uma técnica chamada PCA para proteger os dados reais dos clientes |
| `Amount` | Valor da transação |
| `Class` | O que queremos prever: `0` = transação normal, `1` = fraude |

Como as colunas `V1`–`V28` foram anonimizadas propositalmente, não sabemos o que cada uma representa fisicamente (ex: não sabemos se é "local da compra" ou "horário do dia") — apenas que estatisticamente ajudam o modelo a diferenciar fraude de não-fraude.

---

## 🧭 O passo a passo do projeto

### 1. Carregar e explorar os dados
Os dados são baixados de um repositório público e carregados em uma tabela (DataFrame do pandas) para inspeção inicial.

### 2. Medir o desbalanceamento
Antes de treinar qualquer modelo, o projeto calcula qual a proporção de fraudes vs. transações normais — confirmando que o dataset é fortemente desbalanceado (fraudes são a exceção, não a regra).

### 3. Engenharia de atributos (Feature Engineering)
Duas transformações são aplicadas à coluna `Amount` (valor da transação):
- **Transformação logarítmica**: valores de transação costumam ter poucas compras muito altas e muitas baixas. O log "achata" essa distribuição, ajudando o modelo a aprender melhor.
- **Padronização (Standard Scaling)**: coloca os valores em uma escala comum (média 0, desvio padrão 1), o que ajuda modelos sensíveis a escala, como a Regressão Logística.

### 4. Separar treino e teste
Os dados são divididos em 70% treino / 30% teste. É usada uma técnica chamada `stratify`, que garante que a **proporção de fraudes seja mantida** nos dois conjuntos — evitando, por exemplo, que o conjunto de teste fique sem nenhuma fraude por azar.

### 5. Modelo baseline: Regressão Logística
Um primeiro modelo simples e rápido de treinar, usado como ponto de partida/comparação para os modelos mais complexos que vêm depois.

### 6. Métricas corretas para dados desbalanceados
Em vez de olhar só a acurácia, o projeto usa:
- **Recall**: de todas as fraudes que realmente existem, quantas o modelo conseguiu pegar? (a métrica mais importante aqui — recall baixo = fraudes passando despercebidas)
- **Precision**: das transações que o modelo marcou como fraude, quantas eram fraude de verdade? (precision baixa = muitos alarmes falsos)
- **F1-score**: um equilíbrio entre as duas métricas acima
- **Curva ROC / AUC**: mostra o desempenho do modelo em diferentes níveis de sensibilidade
- **Curva Precision-Recall**: especialmente útil quando os dados são muito desbalanceados, como neste caso

### 7. Técnicas de balanceamento de classes
Duas estratégias para ajudar o modelo a "prestar mais atenção" nas fraudes (a classe minoritária):
- **Undersampling**: reduz a quantidade de transações normais até ficar do mesmo tamanho das fraudes. Simples, mas descarta dados.
- **Oversampling com SMOTE**: cria exemplos *sintéticos* de fraude (não apenas cópias), interpolando entre fraudes reais parecidas. Preserva mais informação que o undersampling.

### 8. Modelo mais robusto: Random Forest
Um modelo que combina várias árvores de decisão treinadas de formas diferentes e "vota" na resposta final. Também usa `class_weight="balanced"`, que dá mais peso ao erro na classe de fraude durante o treino, compensando o desbalanceamento sem precisar reamostrar os dados manualmente.

### 9. Pipelines do scikit-learn
Em vez de aplicar as transformações manualmente e depois o modelo, o projeto organiza tudo em um **Pipeline**: um único objeto que executa escalonamento + modelo em sequência. Isso evita um erro comum chamado **vazamento de dados** (quando informação do teste "vaza" para o treino) e facilita reaproveitar o mesmo fluxo depois.

### 10. Ajuste do limiar de decisão (threshold)
Por padrão, um modelo classifica como fraude quando a probabilidade prevista é maior que 50%. O projeto testa **baixar esse limiar** (ex: para 30%), tornando o modelo mais "desconfiado" — ele passa a detectar mais fraudes, ao custo de gerar mais falsos alarmes. Essa é uma decisão de negócio: geralmente vale mais a pena investigar um alarme falso do que deixar uma fraude passar.

### 11. Modelo avançado: XGBoost
Um algoritmo de *boosting*, onde cada nova árvore de decisão tenta corrigir os erros das árvores anteriores (diferente do Random Forest, onde as árvores são treinadas em paralelo e depois votam). É um dos modelos mais usados em competições de ciência de dados por seu desempenho em dados tabulares.

### 12. Importância das variáveis
Depois de treinar o XGBoost, o projeto verifica quais colunas (`V1`...`V28`, `Amount`, etc.) mais influenciaram as decisões do modelo — útil para entender o comportamento do modelo mesmo sem saber o significado original de cada variável anonimizada.

### 13. Ajuste de hiperparâmetros (GridSearchCV)
Hiperparâmetros são "configurações" do modelo definidas antes do treino (ex: quantas árvores usar, quão profundas elas podem ser). O `GridSearchCV` testa várias combinações automaticamente, usando validação cruzada, e escolhe a combinação que maximiza o Recall — priorizando detectar o máximo de fraudes possível.

### 14. Explicabilidade com SHAP
Modelos como o XGBoost costumam ser "caixas-pretas": funcionam bem, mas é difícil explicar por que uma decisão específica foi tomada. A técnica **SHAP** resolve isso mostrando, para cada variável, o quanto ela empurrou a previsão para "fraude" ou para "normal". Isso é essencial em um sistema real de detecção de fraude, onde muitas vezes é preciso justificar por que uma transação foi bloqueada ou sinalizada.

---

## ✅ Conclusões do projeto

Ao final do notebook, o fluxo completo demonstra que:

1. **Acurácia não é uma métrica confiável** para este tipo de problema — é preciso olhar Recall, Precision, F1, ROC-AUC e a curva Precision-Recall.
2. **O desbalanceamento das classes precisa ser tratado explicitamente**, seja via balanceamento dos dados (Undersampling / SMOTE) ou via ajuste de peso das classes no próprio modelo (`class_weight="balanced"`, `scale_pos_weight`).
3. **Modelos mais complexos (Random Forest, XGBoost) tendem a superar o baseline (Regressão Logística)** em capacidade de capturar padrões não-lineares nos dados.
4. **O limiar de decisão é um botão de ajuste de negócio**, não uma regra fixa — baixar o threshold aumenta o Recall (mais fraudes detectadas) ao custo de mais falsos positivos, e essa troca deve ser calibrada de acordo com o custo real de cada erro.
5. **Otimizar hiperparâmetros com validação cruzada (GridSearchCV)** ajuda a extrair mais desempenho do modelo de forma sistemática, em vez de tentativa e erro manual.
6. **Explicabilidade (SHAP) é tão importante quanto performance** em aplicações sensíveis como detecção de fraude — é preciso não só detectar bem, mas também conseguir justificar cada decisão.

> Observação: os valores numéricos exatos de cada métrica (Recall, Precision, AUC, etc.) dependem da execução do notebook, já que os resultados não estavam salvos nas células. Ao rodar o notebook do início ao fim, essas métricas aparecerão impressas logo abaixo de cada modelo treinado.

### 🚀 Possíveis próximos passos
- Testar outras técnicas de balanceamento, como `SMOTEENN` ou `ADASYN`.
- Fazer validação cruzada estratificada (`StratifiedKFold`) para uma avaliação mais robusta.
- Testar outros modelos, como `LightGBM` ou redes neurais.
- Calibrar o limiar de decisão com base em custos reais de negócio (custo de investigar um falso positivo vs. custo de uma fraude não detectada).
- Colocar o modelo final em produção via uma API, com monitoramento periódico de performance (*model monitoring*), já que padrões de fraude mudam com o tempo (*concept drift*).

---

## 🛠️ Tecnologias e bibliotecas usadas

| Biblioteca | Para que serve no projeto |
|---|---|
| `pandas` | Manipulação dos dados em formato de tabela |
| `numpy` | Operações numéricas (ex: transformação logarítmica) |
| `scikit-learn` | Divisão treino/teste, modelos (Regressão Logística, Random Forest), métricas, Pipeline, GridSearchCV |
| `imbalanced-learn` (`imblearn`) | Técnica de oversampling SMOTE |
| `xgboost` | Modelo de gradient boosting |
| `shap` | Explicabilidade do modelo |
| `matplotlib` | Gráficos (curva ROC, Precision-Recall, importância de variáveis) |

## ▶️ Como rodar o projeto

1. Instale as dependências:
   ```bash
   pip install pandas numpy scikit-learn imbalanced-learn xgboost shap matplotlib
   ```
2. Abra o notebook `Projeto_Deteccao_de_Anomalias_em_Transacoes_DOCUMENTADO.ipynb` no Jupyter, Google Colab ou VS Code.
3. Execute as células em ordem, de cima para baixo — o dataset é baixado automaticamente de uma URL pública, não é necessário nenhum download manual.

## 📁 Estrutura esperada do repositório

```
.
├── Projeto_Deteccao_de_Anomalias_em_Transacoes_DOCUMENTADO.ipynb
└── README.md
```
