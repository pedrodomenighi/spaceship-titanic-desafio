"""
Trabalho Prático de Aprendizado de Máquina — Spaceship Titanic (Kaggle)
Protocolo: StratifiedKFold (5 folds), métrica oficial: Acurácia, semente fixa = 42.
Modelos:
  - Baseline: DummyClassifier (most_frequent)
  - Tentativa 1 (Linear): Regressão Logística
  - Tentativa 2 (Árvores / Boosting): HistGradientBoostingClassifier
  - Tentativa 3 (Rede Neural): MLPClassifier (com curva de perda por época)
  - Tentativa 4 (Bônus / Ensemble): StackingClassifier combinando as 3 técnicas
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# 0. CONFIGURAÇÕES GLOBAIS E REPRODUTIBILIDADE

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR = "data"          # Coloque train.csv e test.csv nesta pasta
FIG_DIR = "figuras"
SUB_DIR = "submissoes"

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(SUB_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

# 1. CARREGAMENTO DOS DADOS

train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

print(f"Formato treino: {train_df.shape} | Formato teste: {test_df.shape}")
print("\nTipos de dados:\n", train_df.dtypes)
print("\nValores ausentes no treino (%):\n", (train_df.isna().mean() * 100).round(2))
print("\nDistribuição da variável-alvo (Transported):")
print(train_df["Transported"].value_counts(normalize=True).round(4))

# 2. ANÁLISE EXPLORATÓRIA DOS DADOS (EDA) E GERAÇÃO DE FIGURAS

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

# Figura 1: Balanceamento da variável-alvo e taxa por CryoSleep
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.countplot(data=train_df, x="Transported", ax=axes[0])
axes[0].set_title("Distribuição da Variável-Alvo (Transported)")
axes[0].set_ylabel("Quantidade de Passageiros")

cryo_rate = train_df.groupby("CryoSleep", dropna=False)["Transported"].mean().reset_index()
cryo_rate["CryoSleep"] = cryo_rate["CryoSleep"].astype(str)
sns.barplot(data=cryo_rate, x="CryoSleep", y="Transported", ax=axes[1])
axes[1].set_title("Taxa de Transporte por CryoSleep")
axes[1].set_ylabel("Proporção Transported = True")
axes[1].set_ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig1_alvo_e_cryosleep.png"), dpi=150)
plt.close()

# Figura 2: Valores ausentes por atributo
missing_pct = (train_df.drop(columns=["Transported"]).isna().mean() * 100).sort_values(ascending=True)
plt.figure(figsize=(8, 5))
missing_pct.plot(kind="barh", color="#4C72B0")
plt.title("Percentual de Valores Ausentes por Atributo (Treino)")
plt.xlabel("Ausentes (%)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig2_ausentes.png"), dpi=150)
plt.close()

# Figura 3: Gastos (escala log) vs. Transported e Deck/Side
eda_tmp = train_df.copy()
eda_tmp["TotalSpend"] = eda_tmp[SPEND_COLS].sum(axis=1)
eda_tmp["LogTotalSpend"] = np.log1p(eda_tmp["TotalSpend"])
cabin_split = eda_tmp["Cabin"].str.split("/", expand=True)
eda_tmp["Deck"] = cabin_split[0]
eda_tmp["Side"] = cabin_split[2]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=eda_tmp, x="Transported", y="LogTotalSpend", ax=axes[0])
axes[0].set_title("Distribuição de log(1 + Gasto Total) por Classe")

deck_rate = eda_tmp.groupby("Deck")["Transported"].mean().reset_index().sort_values("Deck")
sns.barplot(data=deck_rate, x="Deck", y="Transported", ax=axes[1])
axes[1].set_title("Taxa de Transporte por Convés (Cabin Deck)")
axes[1].set_ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig3_gastos_e_deck.png"), dpi=150)
plt.close()

# Verificação de regra determinística descoberta na EDA:
cryo_spend_max = train_df.loc[train_df["CryoSleep"] == True, SPEND_COLS].sum(axis=1).max()
print(f"\n[Achado EDA] Gasto máximo observado em passageiros com CryoSleep=True: {cryo_spend_max}")