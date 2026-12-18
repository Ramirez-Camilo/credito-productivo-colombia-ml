"""Configuración central del proyecto: rutas, nombres de columnas y constantes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SAMPLE = ROOT / "data" / "sample"
FIGURES = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"

SAMPLE_FILE = DATA_SAMPLE / "desembolsos_credito_productivo_muestra.csv"

# Columnas estándar con las que trabaja todo el proyecto.
# Si usas la exportación real de la Superfinanciera (formato 414), ajusta
# COLUMN_MAP para que cada nombre de la fuente apunte a su nombre estándar.
STANDARD_COLUMNS = [
    "fecha",            # fecha de corte (mensual)
    "entidad",          # nombre de la entidad financiera
    "region",           # región geográfica
    "tipo_persona",     # Natural / Jurídica
    "producto",         # producto / modalidad de crédito
    "rango_smlmv",      # rango de monto desembolsado en SMLMV
    "monto",            # monto desembolsado (COP)
    "num_creditos",     # número de créditos desembolsados
    "tasa",             # tasa efectiva anual ponderada (%)
]

COLUMN_MAP = {
    # "nombre_en_la_fuente": "nombre_estandar",
    "fecha_corte": "fecha",
    "nombre_entidad": "entidad",
    "tipo_de_persona": "tipo_persona",
    "producto_de_credito": "producto",
    "rango_monto_desembolsado": "rango_smlmv",
    "montos_desembolsados": "monto",
    "numero_de_creditos": "num_creditos",
    "tasa_efectiva_promedio": "tasa",
}

# Orden lógico de los rangos de monto (de menor a mayor)
RANGO_ORDER = [
    "<= 1 SMLMV", "1 - 2 SMLMV", "2 - 3 SMLMV", "3 - 4 SMLMV", "4 - 5 SMLMV",
    "5 - 6 SMLMV", "Mayor a 6 SMLMV", "12 - 25 SMLMV", "25 - 30 SMLMV",
    "30 - 60 SMLMV", "60 - 90 SMLMV", "90 - 120 SMLMV",
]

# Punto medio aproximado de cada rango, en SMLMV (para estimar ticket)
RANGO_MIDPOINT = {
    "<= 1 SMLMV": 0.7, "1 - 2 SMLMV": 1.5, "2 - 3 SMLMV": 2.5, "3 - 4 SMLMV": 3.5,
    "4 - 5 SMLMV": 4.5, "5 - 6 SMLMV": 5.5, "Mayor a 6 SMLMV": 9.0,
    "12 - 25 SMLMV": 18.0, "25 - 30 SMLMV": 27.5, "30 - 60 SMLMV": 45.0,
    "60 - 90 SMLMV": 75.0, "90 - 120 SMLMV": 105.0,
}

# Salario mínimo mensual legal vigente (COP)
SMLMV = {2024: 1_300_000, 2025: 1_423_500}

RANDOM_STATE = 42

# Estilo de gráficos (alineado con el tablero de Power BI)
COLOR_MAIN = "#1E88E5"
COLOR_ACCENT = "#00BCD4"
COLOR_GREY = "#9E9E9E"
