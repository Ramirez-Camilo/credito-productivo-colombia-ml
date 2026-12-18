# Mercado de Crédito Productivo en Colombia: análisis descriptivo y predictivo con Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-yellow) ![Licencia](https://img.shields.io/badge/licencia-MIT-green)

Proyecto de analítica sobre el mercado de **crédito productivo y crédito popular productivo** en Colombia (enero 2024 – marzo 2025). Une un **tablero de Power BI** (análisis descriptivo) con **modelos de Machine Learning en Python** (análisis predictivo):

| Pregunta de negocio | Técnica | Resultado |
|---|---|---|
| ¿Qué tan grande y concentrado es el mercado? | KPIs, HHI, participación | Top 5 = 75 % del monto · HHI ≈ 1.640 |
| ¿Cuánto se va a desembolsar en los próximos meses? | Pronóstico de series de tiempo (Gradient Boosting global vs. líneas base) | MAPE 7,7 % en validación temporal |
| ¿Qué tasa es esperable para un segmento? | Regresión (Ridge, Gradient Boosting) | MAE ≈ 1,8 p.p. · R² = 0,98 |
| ¿Cómo se agrupan los competidores? | Clustering (K-Means + PCA) | 4 grupos competitivos (silueta 0,55) |

---

## 1. Tablero de Power BI (descriptivo)

| Mercado y posicionamiento | Regiones y oportunidades | Pricing y ticket |
|---|---|---|
| ![](images/dashboard_mercado.png) | ![](images/dashboard_regiones.png) | ![](images/dashboard_pricing.png) |

**Indicadores clave:** COP 16,90 billones desembolsados · ~1,85 millones de créditos · ticket promedio COP 9,15 millones · tasa ponderada 35,33 % E.A.

> El archivo `.pbix` no se incluye porque supera el límite de tamaño de GitHub. Las capturas muestran el tablero y el notebook `01` reproduce sus indicadores en Python.

## 2. Hallazgos principales

1. **Mercado concentrado.** Banagrario lidera con un 33 % del monto y el Top 5 suma un 75 % (HHI ≈ 1.640, *moderadamente concentrado*).
2. **Pico de fin de año.** Noviembre de 2024 fue el mes con más desembolsos (COP 1,5 billones).
3. **Dos regiones dominan.** Centro Oriente (COP 5,4 billones) y Pacífico (COP 3,5 billones) concentran más de la mitad del monto. El Llano (COP 1,1 billones) es la región más pequeña y una posible oportunidad de expansión.
4. **Relación inversa entre ticket y tasa (r ≈ −0,7).** Los créditos de ≤ 1 SMLMV pagan cerca de 66 % E.A., mientras los de 90–120 SMLMV pagan cerca de 20 %. El tamaño del crédito es el principal determinante del precio.
5. **El producto explica la mayor parte de la tasa.** En el modelo de pricing, el producto (popular vs. productivo) es por mucho la variable más importante, seguida del rango de monto y de la entidad.
6. **Cuatro modelos de negocio competidores:** microfinancieras de alta tasa y alto crecimiento, banca universal de ticket medio, banca empresarial de alto ticket y el líder de fomento rural.

## 3. Modelos de Machine Learning

### 3.1 Pronóstico de desembolsos
Un **modelo global de Gradient Boosting** entrenado sobre 102 series (entidad × región) con rezagos, tendencia, mes y variables categóricas. Se valida con **backtest temporal**: entrenamiento hasta diciembre de 2024 y prueba de enero a marzo de 2025.

| Modelo | WAPE por serie | MAPE del mercado |
|---|---|---|
| Gradient Boosting global | 11,0 % | 8,9 % |
| Ingenuo (mes anterior) | 12,0 % | 10,5 % |
| **Media móvil 3 meses** | **9,6 %** | **7,7 %** |

Con solo 15 meses de historia, la media móvil gana el backtest y es la que se usa para pronosticar. Que un modelo complejo no siempre sea mejor es un resultado válido y se reporta tal cual. Con 24 meses o más se podría agregar estacionalidad anual y variables macro.

![Pronóstico](reports/figures/07_pronostico_desembolsos.png)

### 3.2 Modelo de tasa (pricing)
Regresión de la tasa E.A. de cada segmento. Se entrena con 2024, se prueba con 2025 y las métricas se ponderan por monto.

| Modelo | MAE (p.p.) | R² |
|---|---|---|
| Línea base (promedio por rango) | 4,67 | 0,88 |
| Ridge (lineal) | 1,86 | 0,98 |
| **Gradient Boosting** | **1,81** | **0,98** |

Incluye un **simulador** que estima la tasa esperada para un perfil (entidad, región, producto, rango, ticket).

![Modelo de tasa](reports/figures/08_modelo_tasa.png)

### 3.3 Segmentación de competidores
K-Means sobre 7 variables por entidad: tamaño, ticket, tasa, porcentaje de crédito popular, porcentaje rural, porcentaje de persona jurídica y crecimiento. El número de grupos se elige con el coeficiente de silueta.

![Segmentación](reports/figures/09_segmentacion_entidades.png)

## 4. Estructura del proyecto

```
├── data/
│   ├── raw/          # aquí van los datos reales (no se suben a GitHub)
│   └── sample/       # muestra de datos lista para ejecutar el proyecto
├── images/           # capturas del tablero de Power BI
├── notebooks/
│   ├── 01_analisis_descriptivo.ipynb
│   ├── 02_pronostico_desembolsos.ipynb
│   └── 03_modelo_tasa_y_segmentacion.ipynb
├── reports/
│   ├── figures/      # gráficos generados
│   └── metricas.json # métricas de todos los modelos
├── src/
│   ├── config.py               # rutas, columnas y constantes
│   ├── data_loader.py          # carga, limpieza y validación
│   ├── descriptive.py          # KPIs y gráficos descriptivos
│   ├── forecasting.py          # pronóstico de desembolsos
│   ├── pricing_model.py        # modelo de tasa + simulador
│   ├── segmentation.py         # clustering de entidades
│   ├── generate_sample_data.py # genera la muestra de datos
│   ├── build_notebooks.py      # crea y ejecuta los notebooks
│   └── run_pipeline.py         # ejecuta todo el proyecto
└── requirements.txt
```

## 5. Cómo ejecutarlo

```bash
git clone https://github.com/TU-USUARIO/credito-productivo-colombia-ml.git
cd credito-productivo-colombia-ml
pip install -r requirements.txt
python src/run_pipeline.py
```

Genera todos los gráficos en `reports/figures/` y las métricas en `reports/metricas.json`.

### Datos
- **Fuente:** Superintendencia Financiera de Colombia, *Tasas y desembolsos por modalidad de crédito* (formato 414, "Tasas de interés activas por tipo de crédito"). Se descarga desde superfinanciera.gov.co → Estadísticas e informes → Estadísticas dinámicas → Tasas de interés.
- **Datos reales:** coloca la exportación (CSV o Excel) en `data/raw/` y ejecuta el pipeline. Si los nombres de columna son distintos, ajústalos en `COLUMN_MAP` dentro de `src/config.py`.
- **Muestra incluida:** como el archivo original pesa demasiado para GitHub, el repositorio trae en `data/sample/` un **conjunto de datos sintético** con la misma estructura, calibrado para reproducir los totales del tablero (monto, participaciones, regiones, tasas por rango). Los totales coinciden con el tablero, pero el detalle por registro es simulado. Por eso las métricas de los modelos son ilustrativas y cambiarán al usar los datos reales.

## 6. Herramientas
Power BI · Python · pandas · NumPy · scikit-learn · matplotlib · Jupyter

## Autor
**Tu Nombre** · [LinkedIn](https://www.linkedin.com/in/tu-perfil) · tu.correo@ejemplo.com
