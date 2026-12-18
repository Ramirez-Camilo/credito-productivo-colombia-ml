"""Análisis descriptivo: KPIs del mercado, concentración, regiones y pricing."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from config import COLOR_ACCENT, COLOR_GREY, COLOR_MAIN, FIGURES

plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "axes.titleweight": "bold",
    "axes.titlesize": 12, "font.size": 10,
})


def weighted_rate(g):
    return np.average(g["tasa"], weights=g["monto"])


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")


def kpis(df):
    """Indicadores principales del tablero."""
    by_ent = df.groupby("entidad")["monto"].sum().sort_values(ascending=False)
    shares = by_ent / by_ent.sum()
    ent_ticket = df.groupby("entidad").apply(
        lambda g: g["monto"].sum() / g["num_creditos"].sum(), include_groups=False)
    ent_rate = df.groupby("entidad").apply(weighted_rate, include_groups=False)
    return {
        "periodo": f"{df['fecha'].min():%Y-%m} a {df['fecha'].max():%Y-%m}",
        "monto_desembolsado_billones": round(df["monto"].sum() / 1e12, 2),
        "numero_creditos": int(df["num_creditos"].sum()),
        "ticket_promedio_millones": round(df["monto"].sum() / df["num_creditos"].sum() / 1e6, 2),
        "tasa_ponderada_pct": round(weighted_rate(df), 2),
        "ticket_promedio_entidades_millones": round(ent_ticket.mean() / 1e6, 2),
        "correlacion_ticket_tasa_entidades": round(ent_ticket.corr(ent_rate), 2),
        "participacion_top5_pct": round(shares.head(5).sum() * 100, 2),
        "indice_HHI": round((shares * 100).pow(2).sum(), 0),
        "lider": f"{shares.index[0]} ({shares.iloc[0]:.2%})",
    }


def market_share(df, top=5):
    s = df.groupby("entidad")["monto"].sum().sort_values(ascending=False)
    out = pd.concat([s.head(top), pd.Series({"Otros": s.iloc[top:].sum()})])
    return (out / s.sum() * 100).round(2)


def entity_table(df):
    t = df.groupby("entidad").agg(monto=("monto", "sum"), creditos=("num_creditos", "sum"))
    t["participacion_pct"] = t["monto"] / t["monto"].sum() * 100
    t["ticket_millones"] = t["monto"] / t["creditos"] / 1e6
    t["tasa_ponderada"] = df.groupby("entidad").apply(weighted_rate, include_groups=False)
    t["monto_billones"] = t.pop("monto") / 1e12
    return t.sort_values("participacion_pct", ascending=False).round(2)


def plot_monthly(df):
    m = df.groupby("fecha")["monto"].sum() / 1e12
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(m.index, m.values, marker="o", color=COLOR_MAIN, lw=2)
    ax.fill_between(m.index, m.values, m.min() * 0.95, color=COLOR_MAIN, alpha=0.08)
    peak = m.idxmax()
    ax.annotate(f"Máximo: {m.max():.2f} bill.\n({peak:%b %Y})", (peak, m.max()),
                xytext=(10, -35), textcoords="offset points", fontsize=9)
    ax.set_title("Evolución mensual del monto desembolsado")
    ax.set_ylabel("Billones COP")
    _save(fig, "01_evolucion_mensual")
    return fig


def plot_market_share(df):
    s = market_share(df).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [COLOR_GREY if i == "Otros" else COLOR_MAIN for i in s.index]
    ax.barh(s.index, s.values, color=colors)
    for i, v in enumerate(s.values):
        ax.text(v + 0.3, i, f"{v:.2f} %", va="center", fontsize=9)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title("Participación de mercado – Top 5 + Otros")
    _save(fig, "02_participacion_mercado")
    return fig


def plot_regions(df):
    r = (df.groupby("region")["monto"].sum() / 1e12).sort_values()
    piv = df.pivot_table(index="fecha", columns="region", values="monto", aggfunc="sum") / 1e12
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
    axes[0].barh(r.index, r.values, color=COLOR_MAIN)
    for i, v in enumerate(r.values):
        axes[0].text(v + 0.05, i, f"{v:.1f}", va="center", fontsize=9)
    axes[0].set_title("Tamaño del mercado por región (billones)")
    for col in piv.columns:
        axes[1].plot(piv.index, piv[col], marker=".", label=col)
    axes[1].set_title("Evolución mensual por región (billones)")
    axes[1].legend(fontsize=8, ncol=3)
    _save(fig, "03_regiones")
    return fig


def plot_ticket_vs_rate(df):
    t = entity_table(df)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(t["ticket_millones"], t["tasa_ponderada"], s=t["participacion_pct"] * 40,
               color=COLOR_MAIN, alpha=0.6, edgecolor="white")
    for name, row in t.head(6).iterrows():
        ax.annotate(name.replace(" S.A.", ""), (row["ticket_millones"], row["tasa_ponderada"]),
                    fontsize=8, xytext=(6, 4), textcoords="offset points")
    corr = t["ticket_millones"].corr(t["tasa_ponderada"])
    ax.set_xscale("log")
    ax.set_xlabel("Ticket promedio (millones COP, escala log)")
    ax.set_ylabel("Tasa ponderada (%)")
    ax.set_title(f"Relación inversa entre ticket y tasa (r = {corr:.2f})")
    _save(fig, "04_ticket_vs_tasa")
    return fig


def plot_rate_by_range(df):
    r = df.groupby("rango_smlmv", observed=True).apply(weighted_rate, include_groups=False)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(r.index.astype(str), r.values, color=COLOR_MAIN)
    for i, v in enumerate(r.values):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_title("Tasa ponderada por rango de desembolso")
    ax.set_ylabel("Tasa E.A. (%)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    _save(fig, "05_tasa_por_rango")
    return fig


def plot_pricing_structure(df):
    p = df.groupby(["tipo_persona", "producto"]).apply(weighted_rate, include_groups=False).unstack(0)
    fig, ax = plt.subplots(figsize=(9, 4))
    p.plot.barh(ax=ax, color=[COLOR_ACCENT, COLOR_MAIN])
    ax.set_xlabel("Tasa ponderada (%)")
    ax.set_ylabel("")
    ax.set_title("Estructura de pricing por producto y tipo de persona")
    _save(fig, "06_pricing_segmento")
    return fig
