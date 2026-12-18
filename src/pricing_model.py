"""
Modelo predictivo de tasa de interés (pricing).

Pregunta de negocio: dado un segmento (entidad, región, producto, tipo de
persona, rango de monto y ticket), ¿qué tasa E.A. es esperable en el mercado?
Sirve para benchmarking de pricing frente a competidores.

Validación temporal: se entrena con 2024 y se evalúa con 2025.
Las métricas se ponderan por monto, igual que la tasa del tablero.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import COLOR_MAIN, FIGURES, RANDOM_STATE

CATEGORICAL = ["entidad", "region", "tipo_persona", "producto", "rango_smlmv"]
NUMERIC = ["log_ticket", "mes_del_anio"]
FEATURES = CATEGORICAL + NUMERIC


def prepare(df):
    X = df[CATEGORICAL].astype(str).astype("category").copy()
    X["log_ticket"] = np.log(df["ticket"])
    X["mes_del_anio"] = df["fecha"].dt.month
    return X


def split(df, test_from="2025-01-01"):
    tr, te = df[df["fecha"] < test_from], df[df["fecha"] >= test_from]
    return tr, te


def _metrics(y, p, w):
    return {"MAE_pp": round(mean_absolute_error(y, p, sample_weight=w), 2),
            "R2": round(r2_score(y, p, sample_weight=w), 3)}


def train_and_evaluate(df):
    tr, te = split(df)
    Xtr, Xte = prepare(tr), prepare(te)
    # Alinear categorías entre train y test
    for c in CATEGORICAL:
        cats = sorted(set(Xtr[c].astype(str)) | set(Xte[c].astype(str)))
        Xtr[c] = pd.Categorical(Xtr[c].astype(str), categories=cats)
        Xte[c] = pd.Categorical(Xte[c].astype(str), categories=cats)
    ytr, yte, wtr, wte = tr["tasa"], te["tasa"], tr["monto"], te["monto"]

    results = {}
    # 1) Línea base: tasa promedio ponderada del rango de monto
    base = tr.groupby("rango_smlmv", observed=True).apply(
        lambda g: np.average(g["tasa"], weights=g["monto"]), include_groups=False)
    p_base = te["rango_smlmv"].map(base).astype(float).fillna(np.average(ytr, weights=wtr))
    results["Línea base (promedio por rango)"] = _metrics(yte, p_base, wte)

    # 2) Regresión lineal regularizada
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC)])
    ridge = make_pipeline(pre, Ridge(alpha=1.0))
    ridge.fit(Xtr, ytr, ridge__sample_weight=wtr)
    results["Ridge (lineal)"] = _metrics(yte, ridge.predict(Xte), wte)

    # 3) Gradient Boosting (captura no linealidades e interacciones)
    gbm = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
        l2_regularization=1.0, categorical_features="from_dtype",
        random_state=RANDOM_STATE)
    gbm.fit(Xtr, ytr, sample_weight=wtr)
    p_gbm = gbm.predict(Xte)
    results["Gradient Boosting"] = _metrics(yte, p_gbm, wte)

    imp = permutation_importance(gbm, Xte, yte, sample_weight=wte, n_repeats=5,
                                 random_state=RANDOM_STATE, n_jobs=1)
    importance = pd.Series(imp.importances_mean, index=Xte.columns).sort_values()

    res = pd.DataFrame(results).T
    pred = te.assign(tasa_predicha=p_gbm)
    return res, gbm, importance, pred, Xtr.dtypes


def plot_results(importance, pred):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].barh(importance.index, importance.values, color=COLOR_MAIN)
    axes[0].set_title("Importancia de variables (permutación)")
    axes[0].set_xlabel("Aumento del error al permutar la variable")

    s = pred.sample(min(3000, len(pred)), random_state=RANDOM_STATE)
    axes[1].scatter(s["tasa"], s["tasa_predicha"], s=np.sqrt(s["monto"]) / 2e3,
                    alpha=0.35, color=COLOR_MAIN)
    lims = [s[["tasa", "tasa_predicha"]].min().min(), s[["tasa", "tasa_predicha"]].max().max()]
    axes[1].plot(lims, lims, "--", color="grey")
    axes[1].set_xlabel("Tasa real (%)")
    axes[1].set_ylabel("Tasa predicha (%)")
    axes[1].set_title("Real vs. predicho (prueba: 2025)")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "08_modelo_tasa.png", bbox_inches="tight")
    return fig


def simulate(model, dtypes, **profile):
    """Predice la tasa esperada para un perfil. Ejemplo:
    simulate(model, dtypes, entidad="Bancamia S.A.", region="Caribe",
             tipo_persona="Natural", producto="Credito popular productivo urbano",
             rango_smlmv="2 - 3 SMLMV", ticket_millones=3.5, mes=3)
    """
    row = pd.DataFrame([{c: profile[c] for c in CATEGORICAL}])
    for c in CATEGORICAL:
        row[c] = pd.Categorical(row[c], categories=dtypes[c].categories)
    row["log_ticket"] = np.log(profile["ticket_millones"] * 1e6)
    row["mes_del_anio"] = profile.get("mes", 1)
    return float(model.predict(row[FEATURES])[0])
