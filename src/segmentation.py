"""
Segmentación de entidades (aprendizaje no supervisado, K-Means).

Agrupa a los competidores según su modelo de negocio: tamaño, ticket, tasa,
foco en crédito popular, ruralidad, tipo de cliente y crecimiento.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import FIGURES, RANDOM_STATE

FEATURES = ["log_monto", "log_ticket", "tasa_ponderada", "pct_popular",
            "pct_rural", "pct_juridica", "crecimiento_pct"]


def entity_features(df):
    w = lambda g: np.average(g["tasa"], weights=g["monto"])
    g = df.groupby("entidad")
    f = pd.DataFrame({
        "monto": g["monto"].sum(),
        "ticket": g["monto"].sum() / g["num_creditos"].sum(),
        "tasa_ponderada": g.apply(w, include_groups=False),
    })
    tot = f["monto"]
    f["pct_popular"] = df[df["segmento"] == "Popular productivo"].groupby("entidad")["monto"].sum() / tot
    f["pct_rural"] = df[df["producto"].str.contains("rural", case=False)].groupby("entidad")["monto"].sum() / tot
    f["pct_juridica"] = df[df["tipo_persona"].str.startswith("Jur")].groupby("entidad")["monto"].sum() / tot
    # Crecimiento: promedio mensual de los últimos 3 meses vs. los primeros 3
    m = df.pivot_table(index="fecha", columns="entidad", values="monto", aggfunc="sum").sort_index()
    f["crecimiento_pct"] = (m.tail(3).mean() / m.head(3).mean() - 1) * 100
    f = f.fillna(0)
    f["log_monto"], f["log_ticket"] = np.log(f["monto"]), np.log(f["ticket"])
    return f


def choose_k(X, k_range=range(2, 7)):
    scores = {}
    for k in k_range:
        labels = KMeans(k, n_init=20, random_state=RANDOM_STATE).fit_predict(X)
        scores[k] = silhouette_score(X, labels)
    return pd.Series(scores, name="silhouette")


def run(df, k=None):
    f = entity_features(df)
    X = StandardScaler().fit_transform(f[FEATURES])
    scores = choose_k(X)
    k = k or int(scores.idxmax())
    km = KMeans(k, n_init=20, random_state=RANDOM_STATE).fit(X)
    f["cluster"] = km.labels_
    profile = f.groupby("cluster").agg(
        entidades=("monto", "size"),
        participacion_pct=("monto", lambda s: s.sum() / f["monto"].sum() * 100),
        ticket_millones=("ticket", lambda s: s.median() / 1e6),
        tasa_ponderada=("tasa_ponderada", "mean"),
        pct_popular=("pct_popular", "mean"),
        pct_juridica=("pct_juridica", "mean"),
        crecimiento_pct=("crecimiento_pct", "mean"),
    ).round(2)
    profile["nombre_sugerido"] = profile.apply(name_cluster, axis=1)
    f["segmento_competitivo"] = f["cluster"].map(profile["nombre_sugerido"])
    return f, profile, scores, X


def name_cluster(row):
    """Nombre interpretable del grupo a partir de su perfil."""
    if row["ticket_millones"] > 50:
        return "Banca empresarial de alto ticket"
    if row["pct_popular"] > 0.4 and row["tasa_ponderada"] > 40:
        return "Microfinancieras de alta tasa"
    if row["participacion_pct"] > 25:
        return "Líder de volumen (banca de fomento)"
    return "Banca universal / ticket medio"


def plot_clusters(f, X):
    pcs = PCA(2, random_state=RANDOM_STATE).fit_transform(X)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for seg, idx in f.groupby("segmento_competitivo").indices.items():
        ax.scatter(pcs[idx, 0], pcs[idx, 1], s=np.sqrt(f["monto"].iloc[idx]) / 1.2e4 + 30,
                   alpha=0.7, label=seg)
    for i, name in enumerate(f.index):
        ax.annotate(name.replace(" S.A.", ""), pcs[i], fontsize=7, xytext=(4, 3),
                    textcoords="offset points")
    ax.set_title("Segmentación de entidades (K-Means, proyección PCA)")
    ax.set_xlabel("Componente principal 1")
    ax.set_ylabel("Componente principal 2")
    ax.legend(fontsize=8)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "09_segmentacion_entidades.png", bbox_inches="tight")
    return fig
