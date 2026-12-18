"""
Genera un dataset de EJEMPLO (sintético) con la misma estructura del reporte
de tasas y desembolsos de la Superintendencia Financiera de Colombia
(formato 414) para crédito productivo y popular productivo.

Los datos están calibrados para reproducir los totales que muestra el tablero
de Power BI del proyecto (monto total, participación por entidad y región,
tasa ponderada, tasa por rango de monto, evolución mensual). NO son datos
reales a nivel de registro: sirven para que el repositorio sea reproducible
sin subir el archivo original (que pesa demasiado para GitHub).

Uso:
    python src/generate_sample_data.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from config import RANGO_MIDPOINT, SMLMV, SAMPLE_FILE, RANDOM_STATE

rng = np.random.default_rng(RANDOM_STATE)

# --- Evolución mensual del mercado (billones COP, leída del tablero) --------
MONTHLY_TOTAL_BILL = {
    "2024-01": 0.82, "2024-02": 1.00, "2024-03": 1.19, "2024-04": 0.98,
    "2024-05": 1.32, "2024-06": 0.92, "2024-07": 0.92, "2024-08": 1.32,
    "2024-09": 1.05, "2024-10": 1.09, "2024-11": 1.50, "2024-12": 1.15,
    "2025-01": 1.30, "2025-02": 1.26, "2025-03": 1.08,
}

# --- Entidades -------------------------------------------------------------
# nombre: (participación %, ticket objetivo en millones, efecto tasa en p.p.,
#          % del monto en crédito popular productivo, % persona jurídica)
ENTITIES = {
    "Banagrario":              (33.23,  9.6, -7.0, 0.22, 0.10),
    "Banco Mundo Mujer S.A.":  (14.14,  4.3,  4.0, 0.62, 0.02),
    "Mibanco S.A.":            ( 9.88,  6.2,  2.5, 0.45, 0.04),
    "Bancamia S.A.":           ( 9.84,  4.6,  4.5, 0.62, 0.02),
    "Banco Caja Social S.A.":  ( 8.28, 15.15, 0.0, 0.25, 0.10),
    "Bancolombia":             ( 6.00, 16.93, -3.0, 0.20, 0.35),
    "Banco W S.A.":            ( 3.50,  5.2,  3.5, 0.55, 0.03),
    "Banco de Bogota":         ( 3.00, 13.18, -2.0, 0.25, 0.30),
    "Bancien":                 ( 2.50, 18.36,  1.0, 0.30, 0.15),
    "Banco Popular":           ( 2.00, 14.41, -2.0, 0.25, 0.30),
    "Davibank":                ( 1.50, 98.67, -4.0, 0.00, 0.60),
    "Banco de Occidente":      ( 1.40, 84.32, -4.0, 0.00, 0.60),
    "Coopcentral":             ( 1.20, 30.23, -3.0, 0.05, 0.40),
    "AV Villas":               ( 1.00, 81.34, -3.5, 0.00, 0.55),
    "Banco Coomeva":           ( 1.00, 20.00, -1.0, 0.10, 0.30),
    "GM Financial Colombia":   ( 0.80, 89.22, -3.0, 0.00, 0.50),
    "Banco Finandina":         ( 0.72, 25.00,  0.0, 0.05, 0.30),
}
# Tendencia mensual de cada entidad (crecimiento % por mes) para que las
# entidades no se muevan todas igual: microfinancieras ganan terreno y la
# banca de alto ticket lo pierde (supuesto ilustrativo).
ENTITY_DRIFT = {"Banagrario": 0.4, "Banco Mundo Mujer S.A.": 1.2, "Mibanco S.A.": 0.9,
                "Bancamia S.A.": 1.0, "Banco Caja Social S.A.": -0.3,
                "Bancolombia": -0.8, "Banco W S.A.": 1.5, "Banco de Bogota": -0.5,
                "Bancien": 0.6, "Banco Popular": -0.6, "Davibank": -2.0,
                "Banco de Occidente": -1.8, "Coopcentral": 0.8, "AV Villas": -1.5,
                "Banco Coomeva": 0.0, "GM Financial Colombia": -2.2,
                "Banco Finandina": 0.3}

# Ticket promedio objetivo (millones): el del tablero cuando aparece, y para
# las demás un valor coherente con su enfoque (microfinanzas = ticket bajo)
ENTITY_TICKET = {e: v[1] for e, v in ENTITIES.items()}
ENTITY_TICKET.update({"Banagrario": 12.5, "Banco Mundo Mujer S.A.": 5.0,
                      "Mibanco S.A.": 7.0, "Bancamia S.A.": 5.2, "Banco W S.A.": 6.0})

# --- Regiones (billones COP, leído del tablero) ------------------------------
REGIONS = {"Centro Oriente": 5.4, "Pacifico": 3.5, "Caribe": 2.4,
           "Eje Cafetero": 2.3, "Sur": 2.1, "Llano": 1.1}
REGION_RATE_EFFECT = {"Centro Oriente": -0.8, "Pacifico": 0.5, "Caribe": 1.0,
                      "Eje Cafetero": -0.3, "Sur": 0.8, "Llano": 1.2}
RURAL_TILT = {"Centro Oriente": 0.9, "Pacifico": 1.0, "Caribe": 1.0,
              "Eje Cafetero": 1.1, "Sur": 1.3, "Llano": 1.4}

# --- Productos y rangos ------------------------------------------------------
POPULAR = ["Credito popular productivo urbano", "Credito popular productivo rural"]
PRODUCTIVO = ["Credito productivo urbano", "Credito productivo rural"]
RANGOS_POPULAR = ["<= 1 SMLMV", "1 - 2 SMLMV", "2 - 3 SMLMV",
                  "3 - 4 SMLMV", "4 - 5 SMLMV", "5 - 6 SMLMV"]
RANGOS_PRODUCTIVO = ["Mayor a 6 SMLMV", "12 - 25 SMLMV", "25 - 30 SMLMV",
                     "30 - 60 SMLMV", "60 - 90 SMLMV", "90 - 120 SMLMV"]
# Tasa base por rango (%), leída del gráfico "Tasa ponderada por rango"
RANGO_BASE_RATE = {
    "<= 1 SMLMV": 65.8, "1 - 2 SMLMV": 60.6, "2 - 3 SMLMV": 57.8,
    "3 - 4 SMLMV": 54.3, "4 - 5 SMLMV": 52.5, "5 - 6 SMLMV": 50.8,
    "Mayor a 6 SMLMV": 32.7, "12 - 25 SMLMV": 27.0, "25 - 30 SMLMV": 30.0,
    "30 - 60 SMLMV": 27.2, "60 - 90 SMLMV": 24.4, "90 - 120 SMLMV": 20.1,
}
PRODUCT_RATE_EFFECT = {POPULAR[0]: 0.6, POPULAR[1]: -0.8,
                       PRODUCTIVO[0]: 4.0, PRODUCTIVO[1]: -3.0}
JURIDICA_EFFECT = -5.0
TARGET_RATE = 35.33
SMLMV_AVG = (SMLMV[2024] * 12 + SMLMV[2025] * 3) / 15


def rango_weights(rangos, center):
    """Pesos (sobre el monto) centrados en un punto del log-tamaño."""
    x = np.log([RANGO_MIDPOINT[r] for r in rangos])
    w = np.exp(-0.5 * ((x - center) / 0.55) ** 2) + 1e-3
    return w / w.sum()


def entity_ticket(pct_pop, c_pop, c_prod):
    """Ticket (millones) implícito: monto total / número de créditos."""
    creds = 0.0
    for rangos, share, c in ((RANGOS_POPULAR, pct_pop, c_pop),
                             (RANGOS_PRODUCTIVO, 1 - pct_pop, c_prod)):
        w = rango_weights(rangos, c)
        creds += share * sum(wi / (RANGO_MIDPOINT[r] * SMLMV_AVG)
                             for wi, r in zip(w, rangos))
    return 1 / creds / 1e6


def calibrate_centers(pct_pop, target_ticket):
    """Encuentra el centro de los rangos para que el ticket se acerque al objetivo."""
    c_pop = np.log(2.0)
    lo, hi = np.log(5.0), np.log(150.0)
    f = lambda c: entity_ticket(pct_pop, c_pop, c) - target_ticket
    if f(lo) > 0:          # ticket muy bajo: mover también el popular
        g = lambda cp: entity_ticket(pct_pop, cp, lo) - target_ticket
        return brentq(g, np.log(0.3), np.log(8.0)), lo
    if f(hi) < 0:
        return c_pop, hi
    return c_pop, brentq(f, lo, hi)


def build():
    months = list(MONTHLY_TOTAL_BILL)
    names = list(ENTITIES)
    shares = np.array([ENTITIES[e][0] for e in names]) / 100
    region_names = list(REGIONS)
    region_share = np.array(list(REGIONS.values()))
    region_share = region_share / region_share.sum()

    centers = {e: calibrate_centers(ENTITIES[e][3], ENTITIES[e][1]) for e in names}
    # Mezcla regional de cada entidad (alrededor del promedio del mercado)
    entity_regions = {e: rng.dirichlet(region_share * 120) for e in names}
    entity_regions["Banagrario"] = (region_share * np.array(
        [RURAL_TILT[r] ** 2 for r in region_names]))
    entity_regions["Banagrario"] /= entity_regions["Banagrario"].sum()

    rows = []
    for m in months:
        total = MONTHLY_TOTAL_BILL[m] * 1e12
        year = int(m[:4])
        month_shock = rng.normal(0, 0.6)          # choque de tasa común del mes
        ent_noise = shares * rng.lognormal(0, 0.06, len(names))
        ent_noise = ent_noise / ent_noise.sum()
        for e, ent_amt_share in zip(names, ent_noise):
            share, _, ent_eff, pct_pop, pct_jur = ENTITIES[e]
            c_pop, c_prod = centers[e]
            ent_amt = total * ent_amt_share
            for r, r_share in zip(region_names, entity_regions[e]):
                reg_amt = ent_amt * r_share
                rural = min(0.85, 0.35 * RURAL_TILT[r] * (1.5 if e == "Banagrario" else 1))
                for prods, p_share, rangos, c in (
                        (POPULAR, pct_pop, RANGOS_POPULAR, c_pop),
                        (PRODUCTIVO, 1 - pct_pop, RANGOS_PRODUCTIVO, c_prod)):
                    if p_share <= 0:
                        continue
                    w_r = rango_weights(rangos, c)
                    for prod in prods:
                        prod_share = rural if "rural" in prod else 1 - rural
                        personas = ([("Natural", 1.0)] if prods is POPULAR else
                                    [("Natural", 1 - pct_jur), ("Juridica", pct_jur)])
                        for persona, per_share in personas:
                            if per_share <= 0:
                                continue
                            for rango, wr in zip(rangos, w_r):
                                amt = (reg_amt * p_share * prod_share * per_share * wr
                                       * rng.lognormal(0, 0.25))
                                ticket = (RANGO_MIDPOINT[rango] * SMLMV[year]
                                          * rng.lognormal(0, 0.08))
                                n = int(round(amt / ticket))
                                if n < 1:
                                    continue
                                tasa = (RANGO_BASE_RATE[rango] + ent_eff
                                        + PRODUCT_RATE_EFFECT[prod]
                                        + REGION_RATE_EFFECT[r]
                                        + (JURIDICA_EFFECT if persona == "Juridica" else 0)
                                        + month_shock + rng.normal(0, 2.0))
                                rows.append((f"{m}-01", e, r, persona, prod, rango,
                                             n * ticket, n, tasa))

    df = pd.DataFrame(rows, columns=["fecha", "entidad", "region", "tipo_persona",
                                     "producto", "rango_smlmv", "monto",
                                     "num_creditos", "tasa"])
    return calibrate(df, months, names)


def calibrate(df, months, names):
    """Ajustes finales (raking) para calzar los totales del tablero."""
    df = df.copy()
    df["n_float"] = df["num_creditos"].astype(float)
    # Objetivo por (mes, entidad): monto mensual x participación de la entidad
    shares = pd.Series({e: ENTITIES[e][0] for e in names})
    shares = shares / shares.sum()
    # Pesos de tendencia por entidad y mes, normalizados para que cada mes sume 1
    t_idx = {f"{m}-01": i - (len(months) - 1) / 2 for i, m in enumerate(months)}
    mix = pd.DataFrame({e: [shares[e] * np.exp(ENTITY_DRIFT[e] / 100 * t)
                            for t in t_idx.values()] for e in names}, index=list(t_idx))
    mix = mix.div(mix.sum(axis=1), axis=0)
    mix = mix.mul([MONTHLY_TOTAL_BILL[f[:7]] * 1e12 for f in mix.index], axis=0)
    target_me = mix.stack()            # objetivo de monto por (fecha, entidad)
    reg_target = pd.Series(REGIONS) / sum(REGIONS.values()) * 16.9e12
    for _ in range(25):
        # 1) región
        f_reg = reg_target / df.groupby("region")["monto"].sum()
        fac = df["region"].map(f_reg)
        df["monto"] *= fac
        df["n_float"] *= fac
        # 2) mes x entidad
        cur = df.groupby(["fecha", "entidad"])["monto"].transform("sum")
        tgt = target_me.reindex(pd.MultiIndex.from_arrays(
            [df["fecha"], df["entidad"]])).values
        fac = tgt / cur
        df["monto"] *= fac
        df["n_float"] *= fac
    # 3) ticket por entidad (ajusta el número de créditos)
    ent = df.groupby("entidad")[["monto", "n_float"]].sum()
    target_ticket = pd.Series({e: ENTITY_TICKET[e] * 1e6 for e in names})
    f_n = (ent["monto"] / target_ticket) / ent["n_float"]
    df["num_creditos"] = (df["n_float"] * df["entidad"].map(f_n)).round().clip(lower=1).astype(int)
    # 4) tasa ponderada por rango igual a la del tablero
    w = df.groupby("rango_smlmv").apply(
        lambda g: np.average(g["tasa"], weights=g["monto"]), include_groups=False)
    df["tasa"] = df["tasa"] + df["rango_smlmv"].map(pd.Series(RANGO_BASE_RATE) - w)
    # 5) pequeño ajuste global para calzar la tasa ponderada total del tablero
    df["tasa"] += TARGET_RATE - np.average(df["tasa"], weights=df["monto"])
    df["tasa"] = df["tasa"].clip(8, 80).round(2)
    df["monto"] = df["monto"].round(0).astype("int64")
    return df.drop(columns="n_float")


if __name__ == "__main__":
    df = build()
    SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAMPLE_FILE, index=False)
    print(f"Filas: {len(df):,}  |  Archivo: {SAMPLE_FILE}")
