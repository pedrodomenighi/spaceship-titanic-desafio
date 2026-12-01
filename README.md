# Spaceship Titanic — Comparação Crítica de Modelos de Aprendizado de Máquina

Trabalho prático em trio para a disciplina de Aprendizado de Máquina, aplicado ao desafio **Spaceship Titanic** do Kaggle (classificação binária avaliada por **Acurácia**).

## Integrantes
- [Carlos Henrique Güllich Scherer]
- [Pedro Rafael Domenighi]
- 

## Obtenção dos Dados
Os dados não estão incluídos neste repositório conforme as regras da disciplina. Baixe `train.csv` e `test.csv` na página oficial do desafio no Kaggle (`spaceship-titanic`), após aceitar as regras, e salve-os na pasta `data/`:

data/
├── train.csv
└── test.csv

## Instalação e Execução
1. Instale as dependências:
   pip install -r requirements.txt

2. Execute o pipeline completo (semente fixa = 42):
   python spaceship_titanic_pipeline.py

## Saídas Geradas
- `figuras/`: gráficos da EDA, matrizes de confusão por técnica, curva de perda/validação da MLP e gráfico comparativo final.
- `submissoes/`: arquivos `submission_1_logreg.csv`, `submission_2_hgb.csv`, `submission_3_mlp.csv` e `submission_4_stacking.csv` prontos para envio ao Kaggle.
- `resumo_resultados.csv`: tabela numérica exata utilizada no relatório.