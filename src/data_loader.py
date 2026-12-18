"""Carga, limpieza y validación de los datos de desembolsos."""
from pathlib import Path

import numpy as np
import pandas as pd

from config import COLUMN_MAP, DATA_RAW, RANGO_ORDER, SAMPLE_FILE, STANDARD_COLUMNS


def find_raw_file():
    """Devuelve el primer CSV/XLSX que encuentre en data/raw (datos reales), o None."""
    for ext in ("*.csv", "*.xlsx", "*.parquet"):
        files = sorted(Path(DATA_RAW).glob(ext))
        if files:
            return files[0]
    return None


def _read_any(path):
    path = Path(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if path.suffix == ".xlsx":
        return pd.read_excel(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Formato no soportado: {path.suffix}")


def clean(df):
    """Normaliza nombres de columnas, tipos y valores inválidos."""
    df = df.copy()
    df.columns = (df.columns.str.strip().str.lower()
                  .str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
                  .str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"))
    df = df.rename(columns=COLUMN_MAP)

    missing = [c for c in STANDARD_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(
            f"Faltan columnas {missing}. Ajusta COLUMN_MAP en src/config.py "
            f"(columnas encontradas: {list(df.columns)})")

    df = df[STANDARD_COLUMNS]
    raw_dates = df["fecha"].astype(str)
    fechas = pd.to_datetime(raw_dates, errors="coerce", format="ISO8601")  # 2024-01-31
    otras = fechas.isna()
    fechas[otras] = pd.to_datetime(raw_dates[otras], errors="coerce", dayfirst=True)  # 31/01/2024
    df["fecha"] = fechas
    for col in ("monto", "num_creditos", "tasa"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n0 = len(df)
    df = df.dropna(subset=["fecha", "monto", "num_creditos", "tasa"])
    df = df[(df["monto"] > 0) & (df["num_creditos"] > 0) & df["tasa"].between(0, 100)]
    for col in ("entidad", "region", "tipo_persona", "producto", "rango_smlmv"):
        df[col] = df[col].astype(str).str.strip()

    # Datos mensuales: si la fuente es semanal se agrega por mes
    df["fecha"] = df["fecha"].dt.to_period("M").dt.to_timestamp()
    keys = ["fecha", "entidad", "region", "tipo_persona", "producto", "rango_smlmv"]
    df["_tasa_x_monto"] = df["tasa"] * df["monto"]
    df = df.groupby(keys, as_index=False)[["monto", "num_creditos", "_tasa_x_monto"]].sum()
    df["tasa"] = df.pop("_tasa_x_monto") / df["monto"]

    df["ticket"] = df["monto"] / df["num_creditos"]
    df["mes"] = df["fecha"].dt.strftime("%Y-%m")
    order = [r for r in RANGO_ORDER if r in df["rango_smlmv"].unique()]
    order += sorted(set(df["rango_smlmv"]) - set(order))
    df["rango_smlmv"] = pd.Categorical(df["rango_smlmv"], categories=order, ordered=True)
    df["segmento"] = np.where(df["producto"].str.contains("popular", case=False),
                              "Popular productivo", "Productivo")
    print(f"Registros cargados: {n0:,} | después de limpieza y agregación: {len(df):,}")
    return df.reset_index(drop=True)


def load_data(path=None):
    """
    Carga los datos. Prioridad:
      1. La ruta que se pase como argumento.
      2. Un archivo real dentro de data/raw/.
      3. La muestra sintética de data/sample/.
    """
    if path is None:
        path = find_raw_file()
    if path is None:
        path = SAMPLE_FILE
        print("Usando datos de EJEMPLO (sintéticos). Para usar datos reales, "
              "coloca la exportación de la Superfinanciera en data/raw/.")
    else:
        print(f"Usando datos de: {path}")
    return clean(_read_any(path))
