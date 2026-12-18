"""Crea y ejecuta los notebooks del proyecto (python src/build_notebooks.py)."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = """import sys, warnings
sys.path.append("../src")
warnings.filterwarnings("ignore")
import pandas as pd
pd.set_option("display.float_format", "{:,.2f}".format)
from data_loader import load_data
df = load_data()"""

NOTEBOOKS = {
    "01_analisis_descriptivo.ipynb": [
        ("md", """# 01 · Análisis descriptivo del mercado de crédito productivo

**Objetivo:** entender el tamaño, la concentración, la distribución regional y la estructura de precios (tasas) del crédito productivo y popular productivo en Colombia (ene-2024 a mar-2025).

Este notebook reproduce en Python los indicadores del tablero de Power BI (ver carpeta `images/`)."""),
        ("code", SETUP),
        ("code", "df.head()"),
        ("md", "## 1. Indicadores principales (KPIs)"),
        ("code", "import descriptive as d\nk = d.kpis(df)\npd.Series(k).to_frame('valor')"),
        ("md", """**Lectura:** el índice HHI (Herfindahl-Hirschman) mide la concentración del mercado. Entre 1.500 y 2.500 se considera un mercado *moderadamente concentrado*; el Top 5 concentra cerca de tres cuartas partes del monto."""),
        ("md", "## 2. Evolución mensual"),
        ("code", "d.plot_monthly(df);"),
        ("code", """m = df.groupby('fecha')['monto'].sum() / 1e12
pd.DataFrame({'monto_billones': m, 'var_mensual_%': m.pct_change() * 100}).T"""),
        ("md", "## 3. Participación de mercado"),
        ("code", "d.plot_market_share(df);"),
        ("code", "d.entity_table(df)"),
        ("md", "## 4. Regiones"),
        ("code", "d.plot_regions(df);"),
        ("md", "## 5. Pricing: ticket vs. tasa"),
        ("code", "d.plot_ticket_vs_rate(df);"),
        ("code", "d.plot_rate_by_range(df);"),
        ("code", "d.plot_pricing_structure(df);"),
        ("md", """## Conclusiones

1. **Mercado concentrado:** el líder tiene alrededor de un tercio del monto y el Top 5 cerca del 75 %.
2. **Estacionalidad de fin de año:** noviembre es el mes con mayor desembolso.
3. **Centro Oriente y Pacífico** concentran la mayor parte del monto; el **Llano** es la región más pequeña y una posible oportunidad de expansión.
4. **Relación inversa ticket–tasa:** los créditos pequeños (≤ 6 SMLMV, crédito popular) pagan tasas de 50–65 %, mientras los de más de 60 SMLMV están por debajo del 25 %. Esto refleja mayor riesgo y mayor costo operativo por peso prestado en montos pequeños."""),
    ],
    "02_pronostico_desembolsos.ipynb": [
        ("md", """# 02 · Pronóstico del monto desembolsado

**Pregunta de negocio:** ¿cuánto se va a desembolsar en los próximos 3 meses?

**Enfoque:**
- Se construye un panel de series mensuales **entidad × región** (102 series).
- Se entrena un **modelo global de Gradient Boosting** que aprende una corrección sobre la media móvil de 3 meses, con rezagos, tendencia, mes, entidad y región como variables.
- Se compara contra dos líneas base: **ingenua** (mes anterior) y **media móvil 3 meses**.
- **Validación temporal (backtest):** se entrena con datos hasta dic-2024 y se evalúa en ene–mar 2025. Nunca se usa información del futuro para predecir el pasado.
- Se pronostica con el modelo que gane en el backtest."""),
        ("code", SETUP + "\nimport forecasting as fc"),
        ("md", "## 1. Validación temporal"),
        ("code", "bt, test, bt_total = fc.backtest(df)\nbt.drop(columns='clave')"),
        ("md", """**Métricas:**
- **WAPE por serie:** error absoluto total / monto real total, sumando todas las series entidad × región.
- **MAPE del mercado:** error porcentual promedio sobre el total mensual del mercado."""),
        ("md", "## 2. Pronóstico a 3 meses"),
        ("code", "forecast, model = fc.forecast(df)\nprint('Modelo elegido:', forecast.attrs['modelo'])\nforecast"),
        ("code", "fc.plot_forecast(df, forecast, bt_total);"),
        ("md", """## Conclusiones

- Con solo **15 meses** de historia no hay suficientes ciclos para aprender estacionalidad anual; por eso una línea base simple compite muy bien con un modelo complejo. **Reportarlo es parte de un buen trabajo de ciencia de datos:** un modelo más complejo no siempre es mejor.
- El Gradient Boosting supera al modelo ingenuo, pero no a la media móvil; el pronóstico usa el ganador del backtest.
- **Siguiente paso:** con 24 meses o más de historia (disponible en la fuente pública) se puede incorporar estacionalidad anual (rezago 12) y variables macro (tasa de política monetaria del Banco de la República, inflación)."""),
    ],
    "03_modelo_tasa_y_segmentacion.ipynb": [
        ("md", """# 03 · Modelo de tasa (pricing) y segmentación de competidores

**Parte A – Regresión:** predecir la tasa E.A. esperada de un segmento según entidad, región, producto, tipo de persona, rango de monto y ticket. Útil para hacer *benchmarking* de precios frente a la competencia.

**Parte B – Clustering:** agrupar entidades según su modelo de negocio con K-Means."""),
        ("code", SETUP + "\nimport pricing_model as pm\nimport segmentation as sg"),
        ("md", """## A. Modelo de tasa

Validación temporal: entrenamiento con 2024, prueba con ene–mar 2025. Las métricas se ponderan por monto (igual que la tasa ponderada del tablero)."""),
        ("code", "res, model, importance, pred, dtypes = pm.train_and_evaluate(df)\nres"),
        ("code", "pm.plot_results(importance, pred);"),
        ("md", "### Simulador de tasa\nEjemplo: ¿qué tasa cobra el mercado a un microempresario urbano en el Caribe por un crédito de 3,5 millones?"),
        ("code", """for entidad in ['Bancamia S.A.', 'Banco Mundo Mujer S.A.', 'Banagrario', 'Bancolombia']:
    t = pm.simulate(model, dtypes, entidad=entidad, region='Caribe', tipo_persona='Natural',
                    producto='Credito popular productivo urbano', rango_smlmv='2 - 3 SMLMV',
                    ticket_millones=3.5, mes=3)
    print(f'{entidad:<25} tasa esperada: {t:.1f} % E.A.')"""),
        ("md", """**Lectura:** el **producto** y el **rango de monto** explican la mayor parte de la tasa; la entidad agrega un diferencial propio (su posicionamiento de precio). Ridge y Gradient Boosting rinden parecido, señal de que la relación es mayormente aditiva. Ambos mejoran mucho a la línea base que solo usa el rango de monto."""),
        ("md", "## B. Segmentación de entidades (K-Means)"),
        ("code", "feats, profile, scores, X = sg.run(df)\nscores.to_frame().T"),
        ("md", "El número de grupos (k) se elige con el **coeficiente de silueta** (más alto = grupos mejor separados)."),
        ("code", "profile"),
        ("code", "sg.plot_clusters(feats, X);"),
        ("code", "feats[['segmento_competitivo', 'tasa_ponderada', 'pct_popular', 'crecimiento_pct']].sort_values('segmento_competitivo')"),
        ("md", """## Conclusiones

- **Microfinancieras de alta tasa** (Mundo Mujer, Bancamía, Mibanco, Banco W): ticket bajo, foco en crédito popular, tasas altas y el mayor crecimiento.
- **Banca de alto ticket:** tasas bajas, clientes mayoritariamente persona jurídica y participación en descenso.
- **Banca universal / ticket medio:** el grupo más numeroso, con tasas intermedias.
- **Líder de volumen (banca de fomento):** un caso aparte por su tamaño y su foco rural.

**Uso de negocio:** comparar el pricing propio contra el grupo competitivo correcto, no contra el promedio del mercado."""),
    ],
}


def build():
    NB_DIR.mkdir(exist_ok=True)
    ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(c) if t == "md" else nbf.v4.new_code_cell(c)
                    for t, c in cells]
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                     "language": "python"}
        ep.preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
        nbf.write(nb, NB_DIR / name)
        print("Notebook ejecutado:", name)


if __name__ == "__main__":
    build()
