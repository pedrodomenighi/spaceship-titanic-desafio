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

# 3. ENGENHARIA DE ATRIBUTOS SEM VAZAMENTO (PURAMENTE POR LINHA)

class SpaceshipFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Executa transformações determinísticas linha a linha (sem estatísticas globais),
    garantindo ausência total de vazamento de dados durante a validação cruzada.
    """
    def __init__(self):
        self.spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        # 1. Decomposição de Cabin (Deck/Num/Side)
        cabin_parts = df["Cabin"].astype("string").str.split("/", expand=True)
        df["Deck"] = cabin_parts[0].replace("<NA>", np.nan)
        df["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
        df["Side"] = cabin_parts[2].replace("<NA>", np.nan)

        # 2. Número do passageiro no grupo (gggg_pp -> pp)
        id_parts = df["PassengerId"].astype("string").str.split("_", expand=True)
        df["PersonInGroup"] = pd.to_numeric(id_parts[1], errors="coerce")

        # 3. Conversão segura de booleanos com NaN para numérico (0.0 / 1.0 / NaN)
        for bool_col in ["CryoSleep", "VIP"]:
            df[bool_col] = df[bool_col].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})

        # 4. Regras de consistência física descobertas na EDA (estritamente por linha):
        #    - Em CryoSleep=1 ou Age<=12, todos os gastos são 0.
        #    - Se houver gasto > 0, CryoSleep é obrigatoriamente 0.
        known_spend_sum = df[self.spend_cols].sum(axis=1, min_count=1)
        is_cryo_or_child = (df["CryoSleep"] == 1.0) | (df["Age"] <= 12)
        for col in self.spend_cols:
            df.loc[is_cryo_or_child & df[col].isna(), col] = 0.0

        df.loc[(known_spend_sum > 0) & df["CryoSleep"].isna(), "CryoSleep"] = 0.0

        # 5. Atributos derivados de gastos + transformação log1p para reduzir assimetria
        df["TotalSpend"] = df[self.spend_cols].sum(axis=1)
        df["HasSpent"] = (df["TotalSpend"] > 0).astype(float)
        df["LogTotalSpend"] = np.log1p(df["TotalSpend"].clip(lower=0))

        for col in self.spend_cols:
            df[f"Log_{col}"] = np.log1p(df[col].clip(lower=0))

        # 6. Remoção de identificadores de alta cardinalidade / colunas decompostas
        cols_to_drop = ["PassengerId", "Cabin", "Name"] + self.spend_cols + ["TotalSpend"]
        return df.drop(columns=cols_to_drop)


NUM_COLS = [
    "Age", "CabinNum", "PersonInGroup", "CryoSleep", "VIP", "HasSpent",
    "LogTotalSpend", "Log_RoomService", "Log_FoodCourt",
    "Log_ShoppingMall", "Log_Spa", "Log_VRDeck",
]
CAT_COLS = ["HomePlanet", "Destination", "Deck", "Side"]


def build_preprocessor(scale_numeric=True):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUM_COLS),
            ("cat", Pipeline(cat_steps), CAT_COLS),
        ],
        remainder="drop",
    )

# 4. PROTOCOLO ÚNICO DE AVALIAÇÃO

X = train_df.drop(columns=["Transported"])
y = train_df["Transported"].astype(int)
X_test = test_df.copy()

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

resultados = []


def avaliar_e_registrar(nome, estimador, sub_filename=None):
    """Avalia o estimador no protocolo único (CV 5 folds), gera matriz de confusão e submissão."""
    t0 = time.perf_counter()
    cv_res = cross_validate(
        estimador, X, y, cv=cv, scoring="accuracy", return_train_score=True, n_jobs=-1
    )
    oof_preds = cross_val_predict(estimador, X, y, cv=cv, n_jobs=-1)
    estimador.fit(X, y)
    elapsed = time.perf_counter() - t0

    train_acc = cv_res["train_score"].mean()
    val_acc = cv_res["test_score"].mean()
    val_std = cv_res["test_score"].std()

    print(f"\n{'='*65}")
    print(f"MODELO: {nome}")
    print(f"Acurácia Treino (CV):    {train_acc:.4f}")
    print(f"Acurácia Validação (CV): {val_acc:.4f} ± {val_std:.4f}")
    print(f"Tempo total (CV + fit):  {elapsed:.2f} s")
    print("\nRelatório por Classe (Out-of-Fold):")
    print(classification_report(y, oof_preds, target_names=["False", "True"], digits=4))

    # Matriz de Confusão Out-of-Fold
    cm = confusion_matrix(y, oof_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["False", "True"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Matriz de Confusão (CV 5-Fold) — {nome}")
    plt.tight_layout()
    safe_name = nome.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    plt.savefig(os.path.join(FIG_DIR, f"cm_{safe_name}.png"), dpi=150)
    plt.close()

    # Geração do arquivo de submissão do Kaggle (Transported precisa ser booleano True/False)
    if sub_filename:
        test_preds = estimador.predict(X_test).astype(bool)
        sub = pd.DataFrame({
            "PassengerId": test_df["PassengerId"],
            "Transported": test_preds,
        })
        sub_path = os.path.join(SUB_DIR, sub_filename)
        sub.to_csv(sub_path, index=False)
        print(f"Submissão salva em: {sub_path} (True={test_preds.mean():.2%})")

    resultados.append({
        "Tecnica": nome,
        "Acuracia_Treino_CV": round(train_acc, 4),
        "Acuracia_Validacao_CV": round(val_acc, 4),
        "Desvio_Padrao_CV": round(val_std, 4),
        "Tempo_s": round(elapsed, 2),
    })
    return estimador

# 5. BASELINE + 3 TÉCNICAS DISTINTAS (+ 1 BÔNUS)

# --- BASELINE: DummyClassifier ---
pipe_dummy = Pipeline([
    ("fe", SpaceshipFeatureEngineer()),
    ("prep", build_preprocessor(scale_numeric=False)),
    ("clf", DummyClassifier(strategy="most_frequent")),
])
avaliar_e_registrar("Baseline (Dummy)", pipe_dummy, sub_filename=None)

# --- TENTATIVA 1: Regressão Logística (Família Linear) ---
pipe_lr = Pipeline([
    ("fe", SpaceshipFeatureEngineer()),
    ("prep", build_preprocessor(scale_numeric=True)),
    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
])
grid_lr = GridSearchCV(
    pipe_lr,
    param_grid={"clf__C": [0.05, 0.2, 1.0, 5.0]},
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
)
grid_lr.fit(X, y)
print(f"\n[GridSearch] Melhor Regressão Logística: {grid_lr.best_params_}")
best_lr = avaliar_e_registrar(
    "Regressao Logistica", grid_lr.best_estimator_, sub_filename="submission_1_logreg.csv"
)

# --- TENTATIVA 2: HistGradientBoostingClassifier (Ensemble de Árvores) ---
pipe_hgb = Pipeline([
    ("fe", SpaceshipFeatureEngineer()),
    ("prep", build_preprocessor(scale_numeric=False)),
    ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
])
grid_hgb = GridSearchCV(
    pipe_hgb,
    param_grid={
        "clf__learning_rate": [0.03, 0.06, 0.1],
        "clf__max_leaf_nodes": [15, 31, 63],
        "clf__min_samples_leaf": [20, 40],
        "clf__l2_regularization": [0.0, 1.0],
    },
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
)
grid_hgb.fit(X, y)
print(f"\n[GridSearch] Melhor HistGradientBoosting: {grid_hgb.best_params_}")
best_hgb = avaliar_e_registrar(
    "HistGradientBoosting", grid_hgb.best_estimator_, sub_filename="submission_2_hgb.csv"
)
# --- TENTATIVA 3: Rede Neural MLPClassifier (Família Redes Neurais) ---
pipe_mlp = Pipeline([
    ("fe", SpaceshipFeatureEngineer()),
    ("prep", build_preprocessor(scale_numeric=True)),
    ("clf", MLPClassifier(
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )),
])
grid_mlp = GridSearchCV(
    pipe_mlp,
    param_grid={
        "clf__hidden_layer_sizes": [(64, 32), (128, 64)],
        "clf__alpha": [0.001, 0.01, 0.1],
        "clf__learning_rate_init": [0.001, 0.003],
    },
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
)
grid_mlp.fit(X, y)
print(f"\n[GridSearch] Melhor MLP: {grid_mlp.best_params_}")
best_mlp = avaliar_e_registrar(
    "Rede Neural MLP", grid_mlp.best_estimator_, sub_filename="submission_3_mlp.csv"
)

# Figura obrigatória para Redes Neurais: Curva de Perda e Acurácia de Validação por Época
mlp_model = best_mlp.named_steps["clf"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(mlp_model.loss_curve_, marker="o", markersize=3, color="#C44E52")
axes[0].set_title("MLP — Curva de Perda (Log-Loss) por Época")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Perda (Treino)")

axes[1].plot(mlp_model.validation_scores_, marker="o", markersize=3, color="#55A868")
axes[1].set_title("MLP — Acurácia de Validação Interna por Época")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("Acurácia (Early Stopping)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_mlp_curva_perda.png"), dpi=150)
plt.close()

# --- TENTATIVA 4 (BÔNUS): StackingClassifier (Combinação das 3 famílias) ---
stacking = StackingClassifier(
    estimators=[
        ("lr", grid_lr.best_estimator_),
        ("hgb", grid_hgb.best_estimator_),
        ("mlp", grid_mlp.best_estimator_),
    ],
    final_estimator=LogisticRegression(C=1.0, random_state=RANDOM_STATE),
    cv=5,
    n_jobs=-1,
)
avaliar_e_registrar(
    "Stacking Ensemble", stacking, sub_filename="submission_4_stacking.csv"
)

# 6. TABELA E GRÁFICO COMPARATIVO FINAL

df_res = pd.DataFrame(resultados)
print("\n" + "=" * 65)
print("RESUMO COMPARATIVO (COPIAR PARA A TABELA DO RELATÓRIO):")
print(df_res.to_string(index=False))
df_res.to_csv("resumo_resultados.csv", index=False)

# Gráfico comparativo Treino vs. Validação
df_plot = df_res.melt(
    id_vars="Tecnica",
    value_vars=["Acuracia_Treino_CV", "Acuracia_Validacao_CV"],
    var_name="Conjunto",
    value_name="Acuracia",
)
df_plot["Conjunto"] = df_plot["Conjunto"].replace({
    "Acuracia_Treino_CV": "Treino (CV)",
    "Acuracia_Validacao_CV": "Validação (CV)",
})

plt.figure(figsize=(9.5, 5))
ax = sns.barplot(data=df_plot, x="Tecnica", y="Acuracia", hue="Conjunto")
plt.ylim(0.45, 0.92)
plt.title("Comparação de Acurácia — Treino vs. Validação (5-Fold CV)")
plt.xticks(rotation=15, ha="right")
for container in ax.containers:
    ax.bar_label(container, fmt="%.4f", fontsize=8, padding=2)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig_comparacao_modelos.png"), dpi=150)
plt.close()

print("\nExecução concluída! Figuras salvas em ./figuras/ e submissões em ./submissoes/.")