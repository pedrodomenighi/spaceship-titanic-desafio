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