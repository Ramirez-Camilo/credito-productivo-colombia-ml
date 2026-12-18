"""
Ejecuta el proyecto completo: carga -> descriptivo -> modelos -> reportes.

Uso:
    python src/run_pipeline.py                 # usa data/raw/ o la muestra
    python src/run_pipeline.py ruta/datos.csv  # usa un archivo específico
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")

import descriptive as d
import forecasting as fc
import pricing_model as pm
import segmentation as sg
from config import REPORTS
from data_loader import load_data


def main(path=None):
    df = load_data(path)

    print("\n=== 1. Análisis descriptivo ===")
    k = d.kpis(df)
    for key, val in k.items():
        print(f"  {key}: {val}")
    for plot in (d.plot_monthly, d.plot_market_share, d.plot_regions,
                 d.plot_ticket_vs_rate, d.plot_rate_by_range, d.plot_pricing_structure):
        plot(df)

    print("\n=== 2. Pronóstico de desembolsos ===")
    bt, _, bt_total = fc.backtest(df)
    print(bt.drop(columns="clave").to_string(index=False))
    forecast, _ = fc.forecast(df)
    print(f"Modelo elegido para pronosticar: {forecast.attrs['modelo']}")
    print(forecast.round(3).to_string())
    fc.plot_forecast(df, forecast, bt_total)

    print("\n=== 3. Modelo de tasa (pricing) ===")
    res, model, importance, pred, dtypes = pm.train_and_evaluate(df)
    print(res.to_string())
    pm.plot_results(importance, pred)

    print("\n=== 4. Segmentación de entidades ===")
    feats, profile, scores, X = sg.run(df)
    print(profile.to_string())
    sg.plot_clusters(feats, X)

    metrics = {
        "kpis": k,
        "pronostico_backtest": bt.to_dict(orient="records"),
        "pronostico_modelo_elegido": forecast.attrs["modelo"],
        "pronostico_billones": {f"{i:%Y-%m}": round(v, 3)
                                for i, v in forecast["pronostico"].items()},
        "modelo_tasa": res.to_dict(orient="index"),
        "importancia_variables_tasa": importance.sort_values(ascending=False).round(3).to_dict(),
        "segmentacion_silhouette": scores.round(3).to_dict(),
        "segmentos": feats["segmento_competitivo"].to_dict(),
    }
    REPORTS.mkdir(exist_ok=True)
    with open(REPORTS / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nListo. Gráficos en reports/figures/ y métricas en reports/metricas.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
