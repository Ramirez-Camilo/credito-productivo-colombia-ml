"""
Pronóstico del monto desembolsado.

Enfoque: un modelo GLOBAL de Gradient Boosting entrenado sobre todas las series
entidad x región (en vez de un modelo por serie). Así el modelo aprende de
muchas series cortas a la vez, algo clave cuando solo hay ~15 meses de historia.
El modelo aprende una CORRECCIÓN sobre la media móvil de 3 meses (target =
log(monto) - media_3), lo que lo vuelve más estable con poca historia.

Se compara contra dos líneas base: ingenua (mes anterior) y media móvil 3 meses.
Para pronosticar se usa el modelo que gane en la validación temporal: con
pocos meses de historia es normal (y sano reportarlo) que una línea base simple
le gane a un modelo complejo.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from config import COLOR_GREY, COLOR_MAIN, FIGURES, RANDOM_STATE

LAGS = (1, 2, 3)
FEATURES = ["lag_1", "lag_2", "lag_3", "tendencia_3", "mes_del_anio",
            "entidad", "region"]
MODELS = {"gbm": "Gradient Boosting global", "ingenuo": "Ingenuo (mes anterior)",
          "media3": "Media móvil 3 meses"}


def build_panel(df):
    """Serie mensual por entidad x región, completando meses sin desembolso con 0."""
    panel = df.groupby(["entidad", "region", "fecha"])["monto"].sum()
    full = pd.MultiIndex.from_product(
        [panel.index.levels[0], panel.index.levels[1], sorted(df["fecha"].unique())],
        names=["entidad", "region", "fecha"])
    panel = panel.reindex(full, fill_value=0).reset_index()
    panel["y"] = np.log1p(panel["monto"])
    return panel.sort_values(["entidad", "region", "fecha"]).reset_index(drop=True)


def add_features(panel):
    g = panel.groupby(["entidad", "region"])["y"]
    for k in LAGS:
        panel[f"lag_{k}"] = g.shift(k)
    panel["media_3"] = panel[["lag_1", "lag_2", "lag_3"]].mean(axis=1)
    panel["tendencia_3"] = panel["lag_1"] - panel["lag_3"]
    panel["mes_del_anio"] = panel["fecha"].dt.month
    for c in ("entidad", "region"):
        panel[c] = panel[c].astype("category")
    return panel


def make_model():
    return HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=20,
        l2_regularization=5.0, categorical_features="from_dtype",
        random_state=RANDOM_STATE)


def wape(y_true, y_pred):
    return np.abs(y_true - y_pred).sum() / np.abs(y_true).sum() * 100


def backtest(df, test_months=3):
    """Validación temporal: entrena con el pasado y predice los últimos meses (1 paso adelante)."""
    panel = add_features(build_panel(df)).dropna(subset=["lag_3"])
    cut = sorted(panel["fecha"].unique())[-test_months]
    train, test = panel[panel["fecha"] < cut], panel[panel["fecha"] >= cut].copy()

    model = make_model().fit(train[FEATURES], train["y"] - train["media_3"])
    test["pred_gbm"] = np.expm1(model.predict(test[FEATURES]) + test["media_3"]).clip(0)
    test["pred_ingenuo"] = np.expm1(test["lag_1"])
    test["pred_media3"] = np.expm1(test["media_3"])

    rows = []
    total = test.groupby("fecha")[["monto", "pred_gbm", "pred_ingenuo", "pred_media3"]].sum()
    for key, name in MODELS.items():
        col = f"pred_{key}"
        rows.append({
            "clave": key, "modelo": name,
            "WAPE_series_%": round(wape(test["monto"], test[col]), 2),
            "MAPE_total_mercado_%": round(
                (np.abs(total["monto"] - total[col]) / total["monto"]).mean() * 100, 2),
        })
    return pd.DataFrame(rows), test, total


def forecast(df, horizon=3):
    """Pronostica `horizon` meses de forma recursiva con el modelo ganador del backtest."""
    bt, _, bt_total = backtest(df)
    best = bt.sort_values("MAPE_total_mercado_%").iloc[0]
    key = best["clave"]

    panel = build_panel(df)
    model = None
    if key == "gbm":
        hist = add_features(panel.copy()).dropna(subset=["lag_3"])
        model = make_model().fit(hist[FEATURES], hist["y"] - hist["media_3"])

    # Intervalo aproximado a partir del error relativo observado en el backtest
    rel_err = (bt_total["monto"] - bt_total[f"pred_{key}"]) / bt_total[f"pred_{key}"]
    spread = max(rel_err.abs().max(), 0.08)

    work = panel[["entidad", "region", "fecha", "monto", "y"]].copy()
    last = work["fecha"].max()
    dates = []
    for h in range(1, horizon + 1):
        nxt = last + pd.DateOffset(months=h)
        new = work[work["fecha"] == work["fecha"].max()][["entidad", "region"]].copy()
        new["fecha"], new["monto"], new["y"] = nxt, np.nan, np.nan
        work = pd.concat([work, new], ignore_index=True)
        feat = add_features(work.copy())
        row = feat[feat["fecha"] == nxt]
        if key == "gbm":
            yhat = model.predict(row[FEATURES]) + row["media_3"].values
        elif key == "media3":
            yhat = np.log1p(np.expm1(row[["lag_1", "lag_2", "lag_3"]]).mean(axis=1)).values
        else:
            yhat = row["lag_1"].values
        work.loc[work["fecha"] == nxt, "y"] = yhat
        work.loc[work["fecha"] == nxt, "monto"] = np.expm1(yhat).clip(0)
        dates.append(nxt)

    out = work[work["fecha"].isin(dates)].groupby("fecha")["monto"].sum().to_frame("pronostico")
    out["limite_inferior"] = out["pronostico"] * (1 - spread)
    out["limite_superior"] = out["pronostico"] * (1 + spread)
    out = out / 1e12
    out.attrs["modelo"] = best["modelo"]
    return out, model


def plot_forecast(df, fc, bt_total):
    hist = df.groupby("fecha")["monto"].sum() / 1e12
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(hist.index, hist.values, marker="o", color=COLOR_MAIN, label="Real")
    ax.plot(bt_total.index, bt_total["pred_gbm"] / 1e12, "s--", color="#FB8C00",
            label="Backtest Gradient Boosting")
    ax.plot(bt_total.index, bt_total["pred_media3"] / 1e12, "^--", color="#8E24AA",
            label="Backtest media móvil 3m")
    ax.plot(fc.index, fc["pronostico"], "o--", color="#43A047",
            label=f"Pronóstico ({fc.attrs.get('modelo', '')})")
    ax.fill_between(fc.index, fc["limite_inferior"], fc["limite_superior"],
                    color="#43A047", alpha=0.15, label="Intervalo aproximado")
    ax.axvline(hist.index.max(), color=COLOR_GREY, ls=":")
    ax.set_title("Pronóstico del monto desembolsado (billones COP)")
    ax.legend(fontsize=8, loc="upper left")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "07_pronostico_desembolsos.png", bbox_inches="tight")
    return fig
