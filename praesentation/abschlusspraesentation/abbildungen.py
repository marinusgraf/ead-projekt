"""Abbildungen für die Abschlusspräsentation (Kapitel spektrales und hierarchisches Clustering).

Aufruf aus dem Projektordner:  .venv/bin/python praesentation/abschlusspraesentation/abbildungen.py
Voraussetzung: notebooks/aufbereitung.ipynb, notebooks/pca.ipynb, notebooks/umap.ipynb und notebooks/spektrales_clustering.ipynb wurden ausgeführt
(aufbereitete Metadaten, Hauptkomponenten, UMAP-Einbettung, Ergebnisse des spektralen Clusterings in data/pancanatlas/).
Die Rechnungen folgen notebooks/spektrales_clustering.ipynb und notebooks/hierarchisches_clustering.ipynb;
Stabilität, Ko-Clustering und die Ward-Bäume werden hier neu berechnet (zusammen etwa eineinhalb Minuten).
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from scipy import sparse
from scipy.cluster.hierarchy import linkage, fcluster, cophenet, dendrogram, set_link_color_palette
from scipy.spatial.distance import pdist
from scipy.sparse import csgraph, diags
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path("data/pancanatlas")
OUT = Path("praesentation/abschlusspraesentation/abbildungen")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0
Q = 15
K = 29
K_RASTER = list(range(5, 46))

# ---------------------------------------------------------------- Schrift und Farben passend zu den Folien
for f in ["FiraSans-Regular.otf", "FiraSans-SemiBold.otf"]:
    for ordner in ["/usr/share/texmf-dist", "/usr/share/texlive/texmf-dist"]:     # Arch bzw. Debian/Ubuntu
        p = Path(ordner) / "fonts/opentype/public/fira" / f
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            break
TEXT, MUTED, GRID = "#17212b", "#5c6872", "#d9dee2"
BLAU, ORANGE, PETROL, HELLGRAU = "#005F9E", "#E9A03B", "#006460", "#dfe3e6"
plt.rcParams.update({
    "font.family": "Fira Sans", "font.size": 8, "text.color": TEXT,
    "axes.labelcolor": TEXT, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titleweight": "semibold",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def de(x, nachkomma=0):
    """Zahl im deutschen Format: Tausenderpunkt, Dezimalkomma."""
    s = f"{x:,.{nachkomma}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def speichern(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  gespeichert:", name)


def auseinander(werte, mindestabstand):
    """Positionen (sortiert nach Ausgangswert) so verschieben, dass benachbarte mindestens mindestabstand auseinanderliegen."""
    reihenfolge = np.argsort(werte)
    neu = np.asarray(werte, dtype=float).copy()
    for _ in range(200):
        bewegt = False
        for i, j in zip(reihenfolge[:-1], reihenfolge[1:]):
            if neu[j] - neu[i] < mindestabstand:
                schub = (mindestabstand - (neu[j] - neu[i])) / 2
                neu[i] -= schub
                neu[j] += schub
                bewegt = True
        if not bewegt:
            break
    return neu


def labels_abstossen(punkte, mindestabstand, schritte=400):
    """2D-Beschriftungen von ihren Punkten aus so verschieben, dass sie sich nicht überdecken (einfache Abstoßung)."""
    lab = punkte.astype(float).copy()
    for _ in range(schritte):
        diff = lab[:, None, :] - lab[None, :, :]
        abst = np.sqrt((diff**2).sum(axis=2)) + np.eye(len(lab))
        zu_nah = (abst < mindestabstand) & ~np.eye(len(lab), dtype=bool)
        if not zu_nah.any():
            break
        kraft = (diff / abst[:, :, None] * (mindestabstand - abst)[:, :, None] * zu_nah[:, :, None]).sum(axis=1)
        lab += 0.3 * kraft + 0.02 * (punkte - lab)
    return lab


def ohne_achsen(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- Tumortypen: Reihenfolge, Namen und Farben wie in den Notebooks
NAME = {
    "GBM": "Glioblastom", "LGG": "Niedriggradiges Gliom",
    "PCPG": "Phäochromozytom/Paragangliom", "ACC": "Nebennierenrindenkarzinom",
    "UVM": "Uveamelanom (Auge)", "SKCM": "Melanom der Haut",
    "LAML": "Akute myeloische Leukämie", "DLBC": "Diffus großzelliges B-Zell-Lymphom", "THYM": "Thymom",
    "TGCT": "Keimzelltumor des Hodens",
    "KIRC": "Klarzelliges Nierenzellkarzinom", "KIRP": "Papilläres Nierenzellkarzinom", "KICH": "Chromophobes Nierenzellkarzinom",
    "LIHC": "Leberzellkarzinom", "CHOL": "Gallengangskarzinom", "PAAD": "Pankreaskarzinom",
    "STAD": "Magenkarzinom", "ESCA": "Speiseröhrenkarzinom", "COAD": "Dickdarmkarzinom", "READ": "Mastdarmkarzinom",
    "HNSC": "Plattenepithelkarzinom Kopf-Hals", "LUSC": "Plattenepithelkarzinom Lunge", "CESC": "Gebärmutterhalskarzinom",
    "BLCA": "Harnblasenkarzinom", "LUAD": "Adenokarzinom Lunge", "MESO": "Mesotheliom",
    "THCA": "Schilddrüsenkarzinom", "PRAD": "Prostatakarzinom", "BRCA": "Brustkrebs",
    "OV": "Eierstockkarzinom", "UCEC": "Endometriumkarzinom", "UCS": "Karzinosarkom der Gebärmutter",
    "SARC": "Sarkom (Weichgewebe)",
}
TYPES = list(NAME)
palette = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors[::2]) + list(plt.cm.Dark2.colors[:3])
FARBE = dict(zip(TYPES, palette))

# ================================================================ Daten laden
print("Lade Daten ...")
meta = pd.read_csv(DATA_DIR / "aufbereitet_proben.csv", dtype={"sample_type": str, "center": str, "portion": str})
study = meta["study"].to_numpy()
n = len(study)
Z50 = np.load(DATA_DIR / "pca_scores.npy")[:, :50].astype(np.float32)
cluster = np.load(DATA_DIR / "spektral_pca50_cluster.npy").astype(int)          # 1 … 29, nummeriert wie im Notebook
U = np.load(DATA_DIR / "spektral_pca50_einbettung.npy").astype(np.float64)
ew = np.load(DATA_DIR / "spektral_pca50_eigenwerte.npy")
E = np.load(DATA_DIR / "umap_2d.npy")
assert len(cluster) == len(Z50) == len(E) == n


def nachbarn(Y, K, block=2000):
    Y = np.asarray(Y, dtype=np.float32)
    sq = (Y**2).sum(axis=1)
    nb = np.empty((len(Y), K), dtype=np.int64)
    ab = np.empty((len(Y), K), dtype=np.float32)
    for s in range(0, len(Y), block):
        d2 = sq[s:s + block, None] - 2 * Y[s:s + block] @ Y.T + sq[None, :]
        d2[np.arange(d2.shape[0]), np.arange(s, s + d2.shape[0])] = np.inf
        idx = np.argpartition(d2, K, axis=1)[:, :K]
        d2k = np.take_along_axis(d2, idx, axis=1)
        o = np.argsort(d2k, axis=1)
        nb[s:s + block] = np.take_along_axis(idx, o, axis=1)
        ab[s:s + block] = np.sqrt(np.maximum(np.take_along_axis(d2k, o, axis=1), 0))
    return nb, ab


def graph(nb, ab, q):
    nb, ab = nb[:, :q], ab[:, :q]
    sigma = np.median(ab[:, -1])
    A = sparse.csr_matrix((np.exp(-ab**2 / (2 * sigma**2)).ravel(), (np.repeat(np.arange(len(nb)), q), nb.ravel())), shape=(len(nb), len(nb)))
    return A.maximum(A.T).tocsr()


def einbettung(W, anzahl=60):
    d = np.asarray(W.sum(axis=1)).ravel()
    M = diags(1 / np.sqrt(d)) @ W @ diags(1 / np.sqrt(d))
    w, V = eigsh(M, k=anzahl, which="LA", v0=np.random.default_rng(SEED).random(W.shape[0]))
    return V[:, ::-1] / np.sqrt(d)[:, None]


def kmeans(U, k, n_init=10):
    return KMeans(n_clusters=k, n_init=n_init, random_state=SEED).fit_predict(U[:, :k])


# ================================================================ 1. Eigenlücke und Stabilität
print("1 Eigenlücke und Stabilität")
rng = np.random.default_rng(SEED)
stabil = {k: [] for k in K_RASTER}
t0 = time.perf_counter()
for _ in range(10):
    a = np.sort(rng.choice(n, int(0.8 * n), replace=False))
    b = np.sort(rng.choice(n, int(0.8 * n), replace=False))
    g = np.intersect1d(a, b)
    Ua, Ub = einbettung(graph(*nachbarn(Z50[a], Q), Q)), einbettung(graph(*nachbarn(Z50[b], Q), Q))
    ia, ib = np.searchsorted(a, g), np.searchsorted(b, g)
    for k in K_RASTER:
        stabil[k].append(adjusted_rand_score(kmeans(Ua, k, 5)[ia], kmeans(Ub, k, 5)[ib]))
stab = pd.Series({k: np.mean(v) for k, v in stabil.items()})
print(f"  Stabilität in {time.perf_counter() - t0:.0f} Sekunden; k = 29: {stab[29]:.3f}, am stabilsten: {stab.sort_values().tail(3).round(3).to_dict()}")

luecke = np.diff(ew)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.9, 2.05))
a1.bar(np.arange(1, 50), luecke[:49], color=[ORANGE if k == K else BLAU for k in range(1, 50)], width=0.75)
a1.set_title("Eigenlücke nach k Eigenwerten", loc="left")
a1.set_xlabel("k")
a1.yaxis.set_major_formatter(lambda v, _: de(v, 3))
a1.annotate(f"k = {K}", (K, luecke[K - 1]), xytext=(6, -2), textcoords="offset points", fontsize=7, color=ORANGE, fontweight="semibold")
a2.plot(stab.index, stab.to_numpy(), color=BLAU, lw=1.6, marker="o", ms=2.5)
a2.plot(K, stab[K], "o", color=ORANGE, ms=5)
a2.set_title("Stabilität über Teilstichproben (mittlerer ARI)", loc="left")
a2.set_xlabel("Zahl der Cluster k")
a2.set_ylim(0.7, 1.0)
a2.yaxis.set_major_formatter(lambda v, _: de(v, 2))
fig.tight_layout(w_pad=2)
speichern(fig, "spektral_eigenluecke.pdf")

# ================================================================ 2. Heatmap Tumortyp × Cluster
print("2 Heatmap")
t = pd.crosstab(study, cluster, normalize="index").loc[TYPES]
fig, ax = plt.subplots(figsize=(5.9, 3.25))
ax.imshow(t * 100, cmap="Greys", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(t.shape[1]), t.columns, fontsize=5.5)
ax.set_yticks(range(len(TYPES)), TYPES, fontsize=5.2)
for i in range(t.shape[0]):
    for j in range(t.shape[1]):
        if t.iat[i, j] >= 0.1:
            ax.text(j, i, de(100 * t.iat[i, j]), ha="center", va="center", fontsize=3.8, color="white" if t.iat[i, j] > 0.5 else TEXT)
ax.grid(False)
ax.tick_params(length=0)
ax.set_xlabel("Cluster", fontsize=7)
speichern(fig, "spektral_heatmap.pdf")

# ================================================================ 3. Ko-Clustering: stärkste Paare
print("3 Ko-Clustering")
loesungen = {k: kmeans(U, k) for k in K_RASTER}


def ko_anteil(c):
    P = pd.crosstab(study, c, normalize="index").loc[TYPES].to_numpy()
    return P @ P.T


ko = pd.DataFrame(np.mean([ko_anteil(c) for c in loesungen.values()], axis=0), index=TYPES, columns=TYPES)


def gemeinsam_bis(a, b):
    ks = [k for k, c in loesungen.items() if pd.Series(c[study == a]).mode()[0] == pd.Series(c[study == b]).mode()[0]]
    return max(ks) if ks else np.nan


oben = np.triu(np.ones(ko.shape, dtype=bool), k=1)
paare = pd.DataFrame([(TYPES[i], TYPES[j], ko.iat[i, j]) for i, j in zip(*np.where(oben))], columns=["A", "B", "ko"])
paare = paare.sort_values("ko", ascending=False).reset_index(drop=True)
top = paare.head(12).copy()
top["bis"] = [gemeinsam_bis(a, b) for a, b in zip(top["A"], top["B"])]
print("  ", [(a, b, round(v, 2), k) for a, b, v, k in top.itertuples(index=False)])
fig, ax = plt.subplots(figsize=(4.4, 2.5))
y = np.arange(len(top))[::-1]
ax.barh(y, top["ko"] * 100, color=BLAU, height=0.68)
for yi, (_, r) in zip(y, top.iterrows()):
    ax.text(r["ko"] * 100 + 1, yi, f"{de(100 * r['ko'])} %   bis k = {int(r['bis'])}", va="center", fontsize=6.4, color=TEXT)
ax.set_yticks(y, [f"{NAME[a].split(' (')[0]} – {NAME[b].split(' (')[0]}" for a, b in zip(top["A"], top["B"])], fontsize=6.4)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 125)
ax.set_xticks([])
ax.grid(False)
ax.spines["bottom"].set_visible(False)
speichern(fig, "spektral_ko_paare.pdf")

# ================================================================ 4. Sankey-Diagramm Tumortyp → Cluster (Ausschnitt)
print("4 Sankey")
AUSWAHL = ["GBM", "LGG", "LIHC", "CHOL", "PAAD", "STAD", "ESCA", "COAD", "READ", "HNSC", "LUSC", "CESC", "BLCA", "UCEC", "UCS", "OV"]
m = np.isin(study, AUSWAHL)
fluss = pd.crosstab(study[m], cluster[m]).loc[AUSWAHL]
fluss = fluss.loc[:, fluss.sum(axis=0) >= 20]                                   # nur Cluster mit nennenswertem Anteil
fluss = fluss.where(fluss >= 5, 0)                                               # sehr dünne Bänder weglassen
cl_reihe = sorted(fluss.columns, key=lambda c: np.average(np.arange(len(AUSWAHL)), weights=fluss[c]))
fluss = fluss[cl_reihe]
skala, luecke_px = 1.0, 26
fig, ax = plt.subplots(figsize=(5.9, 3.5))
links, y0 = {}, 0
for t_ in AUSWAHL:
    links[t_] = y0
    y0 += fluss.loc[t_].sum() * skala + luecke_px
rechts, y1 = {}, 0
gesamt_links = y0
gesamt_rechts = sum(fluss[c].sum() * skala for c in cl_reihe) + luecke_px * (len(cl_reihe) - 1)
versatz = (gesamt_links - gesamt_rechts) / 2
y1 = versatz
for c in cl_reihe:
    rechts[c] = y1
    y1 += fluss[c].sum() * skala + luecke_px
x0, x1, breite = 0.0, 1.0, 0.035
pos_l = dict(links)
pos_r = dict(rechts)
for t_ in AUSWAHL:
    for c in cl_reihe:
        w = fluss.at[t_, c] * skala
        if w == 0:
            continue
        ya, yb = pos_l[t_], pos_r[c]
        weg = MplPath([(x0 + breite, ya), (0.5, ya), (0.5, yb), (x1 - breite, yb), (x1 - breite, yb + w), (0.5, yb + w), (0.5, ya + w), (x0 + breite, ya + w), (x0 + breite, ya)],
                      [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY])
        ax.add_patch(PathPatch(weg, facecolor=FARBE[t_], alpha=0.55, edgecolor="none"))
        pos_l[t_] += w
        pos_r[c] += w
mitte_l = auseinander([links[t_] + fluss.loc[t_].sum() * skala / 2 for t_ in AUSWAHL], 260)
for t_, ym in zip(AUSWAHL, mitte_l):
    h = fluss.loc[t_].sum() * skala
    ax.add_patch(plt.Rectangle((x0, links[t_]), breite, h, color=FARBE[t_]))
    ax.text(x0 - 0.012, ym, NAME[t_].split(" (")[0], ha="right", va="center", fontsize=5.6)
mitte_r = auseinander([rechts[c] + fluss[c].sum() * skala / 2 for c in cl_reihe], 260)
for c, ym in zip(cl_reihe, mitte_r):
    h = fluss[c].sum() * skala
    ax.add_patch(plt.Rectangle((x1 - breite, rechts[c]), breite, h, color=MUTED))
    ax.text(x1 + 0.012, ym, f"Cluster {c}", ha="left", va="center", fontsize=5.6)
ax.set_xlim(-0.32, 1.17)
ax.set_ylim(max(gesamt_links, y1) + 5, -5)
ohne_achsen(ax)
speichern(fig, "spektral_sankey.pdf")

# ================================================================ 5. UMAP-Bild nach Tumortyp und nach Cluster
print("5 UMAP nach Cluster")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.9, 2.7))
for t_ in TYPES:
    mm = study == t_
    a1.scatter(E[mm, 0], E[mm, 1], s=0.8, color=FARBE[t_], alpha=0.7, linewidths=0, rasterized=True)
farben_cl = list(plt.cm.tab20.colors) + list(plt.cm.Set1.colors) + list(plt.cm.Dark2.colors)
for c in range(1, K + 1):
    mm = cluster == c
    a2.scatter(E[mm, 0], E[mm, 1], s=0.8, color=farben_cl[(c * 7) % len(farben_cl)], alpha=0.7, linewidths=0, rasterized=True)
    x_, y_ = np.median(E[mm], axis=0)
    a2.text(x_, y_, str(c), fontsize=5.2, ha="center", va="center", fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
for a, titel in [(a1, "eingefärbt nach Tumortyp"), (a2, "eingefärbt nach Cluster (spektral, k = 29)")]:
    ohne_achsen(a)
    a.set_title(titel, loc="left")
fig.tight_layout(w_pad=1)
speichern(fig, "spektral_umap.pdf")

# ================================================================ 6. Netzwerk der Tumortypen
print("6 Netzwerk")
pos = {t_: np.median(E[study == t_], axis=0) for t_ in TYPES}
groesse = pd.Series(study).value_counts()
fig, ax = plt.subplots(figsize=(5.0, 3.3))
SCHWELLE = 0.4
for a, b, v in paare[paare["ko"] >= SCHWELLE].itertuples(index=False):
    (xa, ya), (xb, yb) = pos[a], pos[b]
    ax.plot([xa, xb], [ya, yb], color=BLAU, lw=0.6 + 4 * (v - SCHWELLE) / (1 - SCHWELLE), alpha=0.55, zorder=1)
punkte = np.array([pos[t_] for t_ in TYPES])
lab = labels_abstossen(punkte + np.array([0, 0.75]), mindestabstand=1.15)
for t_, (x_, y_), (lx, ly) in zip(TYPES, punkte, lab):
    ax.scatter(x_, y_, s=6 + 0.12 * groesse[t_], color=FARBE[t_], edgecolors="white", linewidths=0.6, zorder=2)
    if np.hypot(lx - x_, ly - y_) > 0.9:
        ax.plot([x_, lx], [y_, ly], color=GRID, lw=0.4, zorder=1)
    ax.text(lx, ly, t_, fontsize=5.4, ha="center", va="center", fontweight="semibold", zorder=3,
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
ohne_achsen(ax)
speichern(fig, "spektral_netzwerk.pdf")
print(f"  Kanten mit Ko-Clustering ≥ {SCHWELLE:.0%}: {(paare['ko'] >= SCHWELLE).sum()}")

# ================================================================ 7. Gestapelte Balken je Cluster
print("7 Balken")
tab = pd.crosstab(cluster, study)[TYPES]
fig, ax = plt.subplots(figsize=(5.9, 2.4))
unten = np.zeros(K)
for t_ in TYPES:
    ax.bar(tab.index, tab[t_], bottom=unten, color=FARBE[t_], width=0.8, linewidth=0)
    unten += tab[t_].to_numpy()
for c in tab.index:
    r = tab.loc[c][tab.loc[c] >= 0.15 * tab.loc[c].sum()].sort_values(ascending=False)
    ax.text(c, tab.loc[c].sum() + 15, "\n".join(r.index[:3]), ha="center", va="bottom", fontsize=4.6, linespacing=0.95)
ax.set_xticks(tab.index, tab.index, fontsize=5.5)
ax.tick_params(axis="x", length=0)
ax.set_xlabel("Cluster", fontsize=7)
ax.set_ylabel("Proben", fontsize=7)
ax.set_ylim(0, tab.sum(axis=1).max() * 1.22)
ax.yaxis.set_major_formatter(lambda v, _: de(v))
speichern(fig, "spektral_balken.pdf")

# ================================================================ Hierarchisches Clustering (wie notebooks/hierarchisches_clustering.ipynb)
print("8 Hierarchisches Clustering: Linkage-Vergleich")
Z50d = Z50.astype(np.float64)
abstaende = pdist(Z50d)
spektral = cluster
baeume, kennwerte = {}, {}
for art in ["ward", "average", "complete", "single"]:
    baeume[art] = linkage(abstaende, art)
    c29 = fcluster(baeume[art], K, "maxclust")
    kennwerte[art] = dict(koph=cophenet(baeume[art], abstaende)[0], groessen=np.sort(np.bincount(c29)[1:])[::-1],
                          ari=adjusted_rand_score(spektral, c29))
    print(f"  {art}: kophenetisch {kennwerte[art]['koph']:.3f}, größtes {kennwerte[art]['groessen'][0]}, "
          f"kleinstes {kennwerte[art]['groessen'][-1]}, ARI zu spektral {kennwerte[art]['ari']:.3f}")
TITEL_LINK = {"ward": "Ward", "average": "Average", "complete": "Complete", "single": "Single"}
fig, achsen = plt.subplots(1, 4, figsize=(5.9, 1.75), sharey=True)
for ax, art in zip(achsen, kennwerte):
    g = kennwerte[art]["groessen"]
    ax.bar(np.arange(1, len(g) + 1), g, color=ORANGE if art == "ward" else BLAU, width=0.8)
    ax.set_title(TITEL_LINK[art], loc="left")
    ax.text(0.98, 0.97, f"kleinstes: {de(g[-1])}\nunter 10 Proben: {(g < 10).sum()}", transform=ax.transAxes,
            ha="right", va="top", fontsize=6, color=TEXT)
    ax.set_xticks([1, 29])
    ax.set_xlabel("Cluster, nach Größe", fontsize=6.5)
    ax.yaxis.set_major_formatter(lambda v, _: de(v))
achsen[0].set_ylabel("Proben", fontsize=7)
fig.tight_layout(w_pad=0.6)
speichern(fig, "hier_linkage.pdf")

print("9 Höhensprung und Stabilität (Ward)")
baum = baeume["ward"]
hoehe = baum[:, 2]
sprung = pd.Series({k: hoehe[n - k] / hoehe[n - k - 1] for k in range(2, 61)})
rng = np.random.default_rng(SEED)
stabil_h = {k: [] for k in K_RASTER}
t0 = time.perf_counter()
for _ in range(10):
    a = np.sort(rng.choice(n, int(0.8 * n), replace=False))
    b = np.sort(rng.choice(n, int(0.8 * n), replace=False))
    g = np.intersect1d(a, b)
    ia, ib = np.searchsorted(a, g), np.searchsorted(b, g)
    ba, bb = linkage(Z50d[a], "ward"), linkage(Z50d[b], "ward")
    for k in K_RASTER:
        stabil_h[k].append(adjusted_rand_score(fcluster(ba, k, "maxclust")[ia], fcluster(bb, k, "maxclust")[ib]))
stab_h = pd.Series({k: np.mean(v) for k, v in stabil_h.items()})
print(f"  Stabilität in {time.perf_counter() - t0:.0f} Sekunden; k = 13: {stab_h[13]:.3f}, k = 29: {stab_h[29]:.3f}; "
      f"größte Sprünge: {sprung.sort_values().tail(4).round(3).to_dict()}")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.9, 2.05))
a1.bar(sprung.index, sprung.to_numpy() - 1, bottom=1, width=0.75,
       color=[ORANGE if k in (13, K) else BLAU for k in sprung.index])
a1.set_ylim(0.98, None)
a1.set_title("Höhensprung beim Schritt von k auf k − 1", loc="left")
a1.set_xlabel("k")
a1.yaxis.set_major_formatter(lambda v, _: de(v, 2))
for k in (13, K):
    a1.annotate(f"k = {k}", (k, sprung[k]), xytext=(0, 9 if k == K else 2), textcoords="offset points", ha="center",
                fontsize=7, color=ORANGE, fontweight="semibold")
a2.plot(stab.index, stab.to_numpy(), color=GRID, lw=1.4)
a2.text(45, stab[45] + 0.012, "spektral", ha="right", fontsize=6.5, color=MUTED)
a2.plot(stab_h.index, stab_h.to_numpy(), color=BLAU, lw=1.6, marker="o", ms=2.5)
a2.text(45, stab_h[45] - 0.035, "Ward", ha="right", fontsize=6.5, color=BLAU)
for k in (13, K):
    a2.plot(k, stab_h[k], "o", color=ORANGE, ms=5)
a2.set_title("Stabilität über Teilstichproben (mittlerer ARI)", loc="left")
a2.set_xlabel("Zahl der Cluster k")
a2.set_ylim(0.6, 1.0)
a2.yaxis.set_major_formatter(lambda v, _: de(v, 2))
fig.tight_layout(w_pad=2)
speichern(fig, "hier_hoehe_stabil.pdf")


def ordnen(c):
    """Cluster nach dem häufigsten Tumortyp (Reihenfolge TYPES) und Größe neu nummerieren, wie im Notebook."""
    tab = pd.crosstab(c, study)
    haupt = tab.idxmax(axis=1).map(TYPES.index)
    reihe = sorted(tab.index, key=lambda x: (haupt[x], -tab.loc[x].sum()))
    neu = {alt: i + 1 for i, alt in enumerate(reihe)}
    return np.vectorize(neu.get)(c)


hier13 = ordnen(fcluster(baum, 13, "maxclust"))
hier29 = ordnen(fcluster(baum, K, "maxclust"))
print(f"  ARI hierarchisch–spektral (k = 29): {adjusted_rand_score(spektral, hier29):.3f}")

print("10 Dendrogramm")
# Blätter des abgeschnittenen Baums = die 29 Cluster; Beschriftung mit Nummer und größten Tumortypen
roh29 = fcluster(baum, K, "maxclust")
blatt_von_knoten = {}
mitglieder = {i: [i] for i in range(n)}
for j, (a_, b_, _, _) in enumerate(baum):
    mitglieder[n + j] = mitglieder.pop(int(a_)) + mitglieder.pop(int(b_))
    if len(mitglieder) == K:
        break
for knoten_id, m_ in mitglieder.items():
    blatt_von_knoten[knoten_id] = np.asarray(m_)


def blattname(knoten_id):
    m_ = blatt_von_knoten[knoten_id]
    nr = pd.Series(hier29[m_]).mode()[0]
    anteile = pd.Series(study[m_]).value_counts()
    teile = [g for g, v in anteile.items() if v >= max(5, 0.1 * len(m_))][:3]
    return f"{', '.join(teile)}  ({de(len(m_))})  {nr:>2}"


set_link_color_palette([BLAU, PETROL, ORANGE, "#7a4f9e", "#b0413e", "#4f8a3a", "#8a6d3b"])
fig, ax = plt.subplots(figsize=(5.9, 3.45))
dendrogram(baum, truncate_mode="lastp", p=K, orientation="left", leaf_label_func=blattname, ax=ax,
           color_threshold=hoehe[n - 13], above_threshold_color=MUTED, show_contracted=False)
set_link_color_palette(None)
ax.tick_params(axis="y", labelsize=5.4, length=0)
ax.tick_params(axis="x", labelsize=6)
ax.grid(False)
ax.axvline(hoehe[n - 13], color=TEXT, ls=":", lw=0.8)
ax.axvline(hoehe[n - K], color=TEXT, ls="--", lw=0.8)
ymax = ax.get_ylim()[1]
ax.text(hoehe[n - 13], ymax, "k = 13", fontsize=6, va="bottom", ha="center")
ax.text(hoehe[n - K], ymax, "k = 29", fontsize=6, va="bottom", ha="center")
ax.set_xlabel("Verschmelzungshöhe (Zuwachs der Fehlerquadratsumme)", fontsize=6.5)
ax.xaxis.set_major_formatter(lambda v, _: de(v))
for s_ in ["left"]:
    ax.spines[s_].set_visible(False)
speichern(fig, "hier_dendrogramm.pdf")

print("11 Heatmap (hierarchisch, k = 29)")
t = pd.crosstab(study, hier29, normalize="index").loc[TYPES]
fig, ax = plt.subplots(figsize=(5.9, 3.25))
ax.imshow(t * 100, cmap="Greys", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(t.shape[1]), t.columns, fontsize=5.5)
ax.set_yticks(range(len(TYPES)), TYPES, fontsize=5.2)
for i in range(t.shape[0]):
    for j in range(t.shape[1]):
        if t.iat[i, j] >= 0.1:
            ax.text(j, i, de(100 * t.iat[i, j]), ha="center", va="center", fontsize=3.8, color="white" if t.iat[i, j] > 0.5 else TEXT)
ax.grid(False)
ax.tick_params(length=0)
ax.set_xlabel("Cluster", fontsize=7)
speichern(fig, "hier_heatmap.pdf")

print("12 Ko-Clustering: hierarchisch gegen spektral")
ko_h = pd.DataFrame(np.mean([ko_anteil(fcluster(baum, k, "maxclust")) for k in K_RASTER], axis=0), index=TYPES, columns=TYPES)
oben = np.triu(np.ones(ko.shape, dtype=bool), k=1)
vgl = pd.DataFrame([(TYPES[i], TYPES[j], ko.iat[i, j], ko_h.iat[i, j]) for i, j in zip(*np.where(oben))],
                   columns=["A", "B", "spektral", "hierarchisch"])
print(f"  Korrelation über {len(vgl)} Paare: {np.corrcoef(vgl['spektral'], vgl['hierarchisch'])[0, 1]:.3f}")
fig, ax = plt.subplots(figsize=(4.3, 3.0))
ax.plot([0, 100], [0, 100], color=GRID, lw=0.8, zorder=0)
ax.scatter(vgl["spektral"] * 100, vgl["hierarchisch"] * 100, s=5, color=MUTED, alpha=0.5, linewidths=0)
markiert = vgl[vgl[["spektral", "hierarchisch"]].max(axis=1) >= 0.45].reset_index(drop=True)
diff = markiert["hierarchisch"] - markiert["spektral"]
farbe = np.where(diff > 0.2, ORANGE, np.where(diff < -0.2, PETROL, BLAU))
xy = markiert[["spektral", "hierarchisch"]].to_numpy() * 100
ax.scatter(xy[:, 0], xy[:, 1], s=12, color=farbe, zorder=2)
# beschriftete Paare mit festem Versatz der Beschriftung (in Prozentpunkten), damit sich nichts überdeckt
VERSATZ = {("COAD", "READ"): (0, 5), ("UVM", "SKCM"): (0, 5), ("CHOL", "PAAD"): (0, 5), ("DLBC", "THYM"): (0, 5), ("ACC", "KICH"): (3, 5),
           ("MESO", "SARC"): (-8, 5), ("GBM", "LGG"): (2, 10), ("OV", "UCEC"): (-14, -5), ("PAAD", "STAD"): (8, 10),
           ("HNSC", "LUSC"): (12, 6), ("HNSC", "CESC"): (12, -3), ("UCEC", "UCS"): (12, -6), ("HNSC", "BLCA"): (14, 6),
           ("PAAD", "COAD"): (-14, 4), ("LIHC", "CHOL"): (12, -4)}
for (a_, b_), (x_, y_), f_ in zip(markiert[["A", "B"]].to_numpy(), xy, farbe):
    v = VERSATZ.get((a_, b_)) or VERSATZ.get((b_, a_))
    if v is None:
        continue
    lx, ly = x_ + v[0], y_ + v[1]
    if np.hypot(*v) > 6:
        ax.plot([x_, lx], [y_, ly - np.sign(v[1]) * 1.5], color=MUTED, lw=0.4, zorder=1)
    ax.text(lx, ly, f"{a_}–{b_}", fontsize=6, ha="center", va="center", color=f_, zorder=3,
            bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.8))
ax.text(97, 6, "nur spektral", ha="right", fontsize=6.5, color=PETROL, fontweight="semibold")
ax.text(3, 96, "nur Ward", ha="left", va="top", fontsize=6.5, color=ORANGE, fontweight="semibold")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_xlabel("Ko-Clustering spektral [%]", fontsize=7)
ax.set_ylabel("Ko-Clustering Ward [%]", fontsize=7)
ax.grid(False)
speichern(fig, "hier_vergleich.pdf")
print("fertig")
