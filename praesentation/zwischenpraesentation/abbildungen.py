"""Abbildungen für die Zwischenpräsentation.

Aufruf aus dem Projektordner:  .venv/bin/python praesentation/zwischenpraesentation/abbildungen.py
Voraussetzung: notebooks/aufbereitung.ipynb, notebooks/pca.ipynb und notebooks/umap.ipynb wurden einmal ausgeführt
(Binärdatei der Rohmatrix, aufbereitete Matrix, Hauptkomponenten, UMAP-Einbettung).
Die Rechnungen folgen den Notebooks. Erzeugt werden nur die Abbildungen, die zwischenpraesentation.tex verwendet; die Abschlusspräsentation greift für den Rückblick darauf zu.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

warnings.filterwarnings("ignore", message="IProgress not found")
warnings.filterwarnings("ignore", message="n_jobs value")

DATA_DIR = Path("data/pancanatlas")
OUT = Path("praesentation/zwischenpraesentation/abbildungen")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0

# ---------------------------------------------------------------- Schrift und Farben passend zu den Folien
for f in ["FiraSans-Regular.otf", "FiraSans-SemiBold.otf"]:
    for ordner in ["/usr/share/texmf-dist", "/usr/share/texlive/texmf-dist"]:     # Arch bzw. Debian/Ubuntu
        p = Path(ordner) / "fonts/opentype/public/fira" / f
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            break
TEXT, MUTED, GRID = "#17212b", "#5c6872", "#d9dee2"
BLAU, ORANGE, AQUA, GELB, ROSA, GRAU_SERIE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#9aa3ab"
HELLGRAU = "#dfe3e6"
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
    if s.startswith("-") and not s.strip("-0.,"):      # kein „-0,0“
        s = s[1:]
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def prozent(x, nachkomma=0):
    return de(100 * x, nachkomma) + " %"


def speichern(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  gespeichert:", name)


def ohne_achsen(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- Tumortypen: Gruppen, Farben, Namen
GRUPPEN = {   # Farbe nach Gewebegruppe; jeder Tumortyp wird zusätzlich direkt beschriftet
    "Plattenepithel, Harnblase": (BLAU, ["HNSC", "LUSC", "CESC", "BLCA"]),
    "Verdauungstrakt, Leber": (ORANGE, ["ESCA", "STAD", "COAD", "READ", "PAAD", "LIHC", "CHOL"]),
    "Niere": (AQUA, ["KIRC", "KIRP", "KICH"]),
    "Gehirn, Nebenniere, Melanome": (GELB, ["GBM", "LGG", "PCPG", "ACC", "UVM", "SKCM"]),
    "Brust, Gebärmutter, Eierstock": (ROSA, ["BRCA", "UCEC", "UCS", "OV"]),
    "weitere": (GRAU_SERIE, ["LUAD", "MESO", "THCA", "PRAD", "TGCT", "SARC", "LAML", "DLBC", "THYM"]),
}


def streubild(ax, E, study, s=2.0, beschriften=True, alpha=0.55, label_size=6.2, nur=None):
    # graue Gruppe zuerst, damit die farbigen Gruppen obenauf liegen
    reihenfolge = list(GRUPPEN)[::-1]
    for g in reihenfolge:
        farbe, typen = GRUPPEN[g]
        m = np.isin(study, typen)
        ax.scatter(E[m, 0], E[m, 1], s=s, color=farbe, alpha=alpha, linewidths=0, rasterized=True)
    if beschriften:
        platziert = []
        spanne = np.ptp(E, axis=0)
        for t in pd.Series(study).value_counts().index:     # große Typen zuerst
            if nur is not None and t not in nur:
                continue
            x, y = np.median(E[study == t], axis=0)
            # einfache Kollisionsvermeidung: Beschriftung nach oben/unten schieben, bis sie frei ist
            for versuch in [0, 1, -1, 2, -2, 3, -3]:
                yy = y + versuch * 0.045 * spanne[1]
                if all(abs(x - px) > 0.075 * spanne[0] or abs(yy - py) > 0.04 * spanne[1] for px, py in platziert):
                    break
            platziert.append((x, yy))
            ax.annotate(t, (x, yy), fontsize=label_size, ha="center", va="center", fontweight="semibold", color=TEXT,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))


# ================================================================ Daten laden
print("Lade Daten ...")
X_all = np.load(DATA_DIR / "geneExp_samples_x_genes.npy")                 # 11.069 × 20.531, Rohwerte
barcode = pd.read_csv(DATA_DIR / "geneExp_samples.csv")["barcode"]
gene_id = pd.read_csv(DATA_DIR / "geneExp_genes.csv")["gene_id"]
symbol = gene_id.str.split("|").str[0].to_numpy()

teile = barcode.str.split("-", expand=True)
cdr = pd.read_excel(DATA_DIR / "TCGA-CDR-SupplementalTableS1.xlsx", sheet_name="TCGA-CDR").set_index("bcr_patient_barcode")
quality = pd.read_csv(DATA_DIR / "merged_sample_quality_annotations.tsv", sep="\t")
rna_q = (quality[quality["platform"].isin(["IlluminaHiSeq_RNASeqV2", "IlluminaGA_RNASeqV2"])]
         .sort_values("platform", ascending=False).drop_duplicates("aliquot_barcode")
         .set_index("aliquot_barcode").reindex(barcode))
meta_all = pd.DataFrame({
    "barcode": barcode, "patient": teile[0] + "-" + teile[1] + "-" + teile[2], "sample_type": teile[3].str[:2],
})
meta_all["study"] = meta_all["patient"].map(cdr["type"]).fillna(rna_q["cancer type"].reset_index(drop=True))
meta_all["platform"] = rna_q["platform"].map({"IlluminaHiSeq_RNASeqV2": "HiSeq", "IlluminaGA_RNASeqV2": "GA"}).fillna("ohne Angabe").to_numpy()
meta_all["do_not_use"] = rna_q["Do_not_use"].to_numpy()
meta_all["gender"] = meta_all["patient"].map(cdr["gender"]).map({"FEMALE": "weiblich", "MALE": "männlich"})
assert meta_all["study"].nunique() == 33

# aufbereitete Daten (Standardlauf) aus den Notebooks
meta = pd.read_csv(DATA_DIR / "aufbereitet_proben.csv", dtype={"sample_type": str, "center": str, "portion": str})
genes = pd.read_csv(DATA_DIR / "aufbereitet_gene.csv")
Xc = np.load(DATA_DIR / "aufbereitet_matrix.npy")
Z = np.load(DATA_DIR / "pca_scores.npy")
Vt = np.load(DATA_DIR / "pca_ladungen.npy")
ev = np.load(DATA_DIR / "pca_erklaerte_varianz.npy")
E = np.load(DATA_DIR / "umap_2d.npy")
study = meta["study"].to_numpy()
zeile = pd.Series(np.arange(len(meta_all)), index=meta_all["barcode"]).loc[meta["barcode"]].to_numpy()   # Zeilen in X_all
import json
PARAMETER = json.load(open(DATA_DIR / "aufbereitet_parameter.json"))
GESCHLECHTSGENE = PARAMETER["parameter"]["entferne_gene"]          # im Aufbereitungs-Notebook aus den Daten bestimmt


def nachbarn(Y, K=15):
    Y = np.asarray(Y, dtype=np.float32)
    sq = (Y**2).sum(axis=1)
    nb = np.empty((len(Y), K), dtype=np.int64)
    for s in range(0, len(Y), 2000):
        d2 = sq[s:s + 2000, None] - 2 * Y[s:s + 2000] @ Y.T + sq[None, :]
        d2[np.arange(d2.shape[0]), np.arange(s, s + d2.shape[0])] = np.inf
        nb[s:s + 2000] = np.argpartition(d2, K, axis=1)[:, :K]
    return nb


def eta2(y, g):
    g = pd.Series(np.asarray(g, dtype=object))
    ok = g.notna().to_numpy()
    y, g = np.asarray(y)[ok], g[ok].to_numpy()
    mittel = pd.Series(y).groupby(g).transform("mean").to_numpy()
    return ((mittel - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def innerhalb(y, gruppe):
    return y - pd.Series(y).groupby(np.asarray(gruppe)).transform("mean").to_numpy()


# ================================================================ 1. Probentypen
print("1 Probentypen")
GRUPPE_PT = {"01": "Primärtumor", "03": "Primärtumor", "05": "Primärtumor",
             "11": "Normalgewebe", "06": "Metastase", "07": "Metastase", "02": "Rezidiv"}
FARBE_PT = {"Primärtumor": BLAU, "Normalgewebe": AQUA, "Metastase": ORANGE, "Rezidiv": ROSA}
pt = meta_all["sample_type"].map(GRUPPE_PT)
tab = pd.crosstab(meta_all["study"], pt)[list(FARBE_PT)]
tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(5.8, 2.45))
unten = np.zeros(len(tab))
for g, farbe in FARBE_PT.items():
    ax.bar(tab.index, tab[g], bottom=unten, color=farbe, width=0.74, label=f"{g} ({de(tab[g].sum())})",
           edgecolor="white", linewidth=0.5)
    unten += tab[g].to_numpy()
ax.set_ylabel("Proben")
ax.set_xlim(-0.7, len(tab) - 0.3)
ax.tick_params(axis="x", labelrotation=90, length=0, labelsize=6.8)
ax.yaxis.set_major_formatter(lambda v, _: de(v))
ax.legend(ncol=4, loc="upper right", fontsize=7, handlelength=1, handleheight=0.8, columnspacing=1.2)
speichern(fig, "probentypen.pdf")

# ================================================================ 3. Gene mit fehlenden Werten (für die folgenden Abbildungen)
print("3 Gene mit fehlenden Werten")
X_sel = X_all[zeile]                                     # Proben des Standardlaufs, alle Gene, Rohwerte
nan = np.isnan(X_sel)
nan_gen = nan.any(axis=0)

# ================================================================ 4. Werte vor und nach der Log-Transformation
print("4 Log-Transformation")
R = np.clip(X_sel[:, ~nan_gen], 0, None).astype(np.float64)   # ohne Gene mit fehlenden Werten, negative Werte auf 0
del X_sel, nan
rng = np.random.default_rng(SEED)
stich = rng.choice(len(R), 400, replace=False)


def verteilung(werte, mittel, varianz, log, name):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.8, 2.05), gridspec_kw={"width_ratios": [1.15, 1]})
    if not log:
        a1.hist(werte[werte <= 5000], bins=100, color=BLAU)
        a1.set_xlabel("Wert (abgeschnitten bei 5.000)")
        a1.text(0.97, 0.92, f"{prozent((werte > 5000).mean())} der Werte\nliegen über 5.000",
                transform=a1.transAxes, ha="right", va="top", fontsize=6.5, color=MUTED)
        a1.xaxis.set_major_formatter(lambda v, _: de(v))
    else:
        a1.hist(werte, bins=100, color=BLAU)
        a1.set_xlabel(r"$\log_2(\mathrm{Wert} + 1)$")
    a1.set_title("Verteilung aller Einträge", loc="left")
    a1.set_yticks([])
    a1.grid(False)
    a1.spines["left"].set_visible(False)
    # rechts: Varianz pro Gen gegen Mittelwert pro Gen
    o = np.argsort(varianz)[::-1]
    top = np.zeros(len(varianz), bool)
    top[o[:50]] = True
    a2.scatter(mittel[~top], varianz[~top], s=1.5, color=GRAU_SERIE, alpha=0.5, linewidths=0, rasterized=True)
    a2.scatter(mittel[top], varianz[top], s=5, color=ORANGE, linewidths=0, rasterized=True)
    anteil = varianz[top].sum() / varianz.sum()
    a2.set_title(f"ein Punkt pro Gen; orange: 50 Gene = {prozent(anteil)} der Varianz", loc="left")
    a2.set_xlabel("Mittelwert")
    a2.set_ylabel("Varianz")
    a2.grid(axis="both")
    if not log:
        a2.xaxis.set_major_locator(plt.MaxNLocator(3))
        a2.xaxis.set_major_formatter(lambda v, _: de(v))
        a2.yaxis.set_major_formatter(lambda v, _: de(v / 1e9))
        a2.set_ylabel("Varianz (Milliarden)")
    fig.tight_layout(w_pad=2.2)
    speichern(fig, name)
    print(f"  {name}: Top-50-Anteil an der Gesamtvarianz {anteil:.1%}")


# nur die Verteilung der Einträge (Folie „Die Werte vor der Transformation“)
werte = R[stich].ravel()
fig, ax = plt.subplots(figsize=(5.0, 2.0))
ax.hist(werte[werte <= 5000], bins=100, color=BLAU)
ax.set_xlabel("Wert (abgeschnitten bei 5.000)")
ax.text(0.97, 0.92, f"{prozent((werte > 5000).mean())} der Werte liegen über 5.000,\neinzelne bei mehreren Millionen",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color=MUTED)
ax.xaxis.set_major_formatter(lambda v_, _: de(v_))
ax.set_ylabel("Anzahl Einträge")
ax.set_yticks([])
ax.grid(False)
speichern(fig, "werte_roh_verteilung.pdf")

# nur die Varianz pro Gen gegen den Mittelwert pro Gen (Folie „Die Varianz der Gene vor der Transformation“)
mittel_r, var_r0 = R.mean(axis=0), R.var(axis=0)
top = np.zeros(len(var_r0), bool)
top[np.argsort(var_r0)[::-1][:50]] = True
fig, ax = plt.subplots(figsize=(5.0, 2.3))
ax.scatter(mittel_r[~top], var_r0[~top] / 1e9, s=2, color=GRAU_SERIE, alpha=0.5, linewidths=0, rasterized=True)
ax.scatter(mittel_r[top], var_r0[top] / 1e9, s=6, color=ORANGE, linewidths=0, rasterized=True)
i_alb = list(symbol[~nan_gen]).index("ALB")
ax.annotate("Albumin (ALB)", (mittel_r[i_alb], var_r0[i_alb] / 1e9), xytext=(6, 0), textcoords="offset points",
            fontsize=6.6, color=TEXT, ha="left", va="center")
ax.text(0.03, 0.92, f"ein Punkt pro Gen ({de(len(var_r0))} Gene)\norange: die 50 Gene mit der größten Varianz",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.8, color=MUTED)
ax.set_xlabel("Mittelwert des Gens")
ax.set_ylabel("Varianz (Milliarden)")
ax.xaxis.set_major_formatter(lambda v_, _: de(v_))
ax.yaxis.set_major_formatter(lambda v_, _: de(v_))
ax.grid(axis="both")
speichern(fig, "varianz_roh.pdf")

# Beispiel für die Varianz: Albumin (ALB) und der Anteil der stärksten Gene an der Gesamtvarianz
sym_r = symbol[~nan_gen]
var_r = R.var(axis=0)
o = np.argsort(var_r)[::-1]
gesamt = var_r.sum()
alb = R[:, list(sym_r).index("ALB")]
leber = np.isin(study, ["LIHC", "CHOL"])
fig, a2 = plt.subplots(figsize=(5.4, 0.95))
teile_v = [("ALB", var_r[o[0]]), ("Gene 2 bis 10", var_r[o[1:10]].sum()), ("Gene 11 bis 50", var_r[o[10:50]].sum()),
           (f"übrige {de(len(o) - 50)} Gene", var_r[o[50:]].sum())]
links = 0
for (name, w_), farbe in zip(teile_v, [ORANGE, BLAU, "#7fb0e8", HELLGRAU]):
    a2.barh(0, w_ / gesamt * 100, left=links, color=farbe, height=0.6, edgecolor="white", linewidth=1)
    a2.text(links + w_ / gesamt * 50, 0, prozent(w_ / gesamt), ha="center", va="center", fontsize=6.8,
            color="white" if farbe != HELLGRAU else TEXT, fontweight="semibold")
    a2.text(links + w_ / gesamt * 50, -0.48, name, ha="center", va="top", fontsize=6.4, color=TEXT)
    links += w_ / gesamt * 100
a2.set_xlim(0, 100)
a2.set_ylim(-0.6, 0.45)
a2.set_title(f"Anteil an der Varianz aller {de(len(o))} Gene", loc="left")
a2.axis("off")
speichern(fig, "varianz_anteil.pdf")
print(f"  ALB: Anteil {var_r[o[0]] / gesamt:.1%}, Leber-Median {np.median(alb[leber]):.0f}, Max {alb.max():.0f}, andere Median {np.median(alb[~leber]):.1f}")
L = np.log2(R + 1)
del R
verteilung(L[stich].ravel(), L.mean(axis=0), L.var(axis=0), True, "werte_log.pdf")

# ================================================================ 5. Varianz der Gene (nach Expressionsfilter und ohne Geschlechtsgene)
print("5 Genauswahl")
sym_ok = symbol[~nan_gen]
anteil = pd.DataFrame(L > 0).groupby(study).mean().max(axis=0).to_numpy()
var = L.var(axis=0)
filt = (anteil >= 0.5) & (var > 0)
geschlecht = np.isin(sym_ok, GESCHLECHTSGENE)
v = np.sort(var[filt & ~geschlecht])[::-1]
fig, ax = plt.subplots(figsize=(2.75, 2.1))
x = np.arange(1, len(v) + 1)
k90 = int(np.searchsorted(np.cumsum(v) / v.sum(), 0.9)) + 1                 # so viele Gene tragen 90 % der Varianz (wie D2)
ax.fill_between(x[:k90], v[:k90], color=BLAU, alpha=0.25, linewidth=0)
ax.plot(x, v, color=BLAU, lw=1.6)
ax.axvline(k90, color=MUTED, lw=0.8, ls=(0, (3, 2)))
ax.text(k90 + 150, v[0] * 0.8, f"{de(k90)} Gene:\n{prozent(v[:k90].sum() / v.sum())} der\nGesamtvarianz",
        fontsize=7.2, color=TEXT, va="top")
ax.set_xlabel("Gene, nach Varianz sortiert")
ax.set_ylabel(r"Varianz von $\log_2(x+1)$")
ax.xaxis.set_major_formatter(lambda v_, _: de(v_))
ax.xaxis.set_major_locator(plt.MultipleLocator(4000))
ax.set_xlim(0, len(v))
ax.set_ylim(0, None)
speichern(fig, "varianz_gene.pdf")
print(f"  {len(v)} Gene, {k90} Gene tragen {v[:k90].sum() / v.sum():.1%} der Varianz")

# ================================================================ 6. Geschlechtsgene
print("6 Geschlechtsgene")
# r² pro Gen innerhalb der Tumortypen (nur Tumortypen mit beiden Geschlechtern), wie notebooks/aufbereitung.ipynb, Abschnitt 4
gender = meta["gender"].to_numpy()
beide = meta.groupby("study")["gender"].nunique()
m = (meta["study"].isin(beide[beide == 2].index) & meta["gender"].notna()).to_numpy()
Lf = L[:, filt]
Rr = Lf[m] - pd.DataFrame(Lf[m]).groupby(study[m]).transform("mean").to_numpy()
w = (gender[m] == "weiblich").astype(float)
w -= w.mean()
r2 = ((w @ Rr) / np.sqrt((w**2).sum() * (Rr**2).sum(axis=0))) ** 2
r2 = pd.Series(r2, index=sym_ok[filt]).sort_values(ascending=False)
del Rr, Lf, L

fig, ax = plt.subplots(figsize=(5.0, 1.95))
top = r2.head(20)
farben = np.where(top.to_numpy() > 0.4, BLAU, GRAU_SERIE)
ax.bar(range(len(top)), top.to_numpy(), color=farben, width=0.75)
ax.axhline(0.4, color=MUTED, lw=0.8, ls=(0, (3, 2)))
ax.text(len(top) - 0.5, 0.42, "Schwelle 0,4", ha="right", va="bottom", fontsize=6.5, color=MUTED)
ax.set_xticks(range(len(top)), top.index, rotation=90, fontsize=6.2)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("durch das Geschlecht\nerklärter Anteil $r^2$")
ax.yaxis.set_major_formatter(lambda v_, _: de(v_, 1))
speichern(fig, "geschlecht.pdf")
eta_nachher = max(eta2(innerhalb(Z[:, j], study), gender) for j in range(20))
print(f"  über Schwelle: {list(top.index[top > 0.4])}; eta² Geschlecht nachher max {eta_nachher:.2%}")
print(f"  Gene des Y-Chromosoms im Datensatz nach B1: {[g for g in ['RPS4Y1', 'DDX3Y', 'KDM5D', 'PRKY', 'NLGN4Y'] if g in set(sym_ok)]}")

# ================================================================ PCA
print("9 Hauptkomponentenanalyse")
cum = np.cumsum(ev)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.8, 2.0))
a1.bar(np.arange(1, 51), ev[:50] * 100, color=BLAU, width=0.75)
a1.set_title("Anteil pro Hauptkomponente", loc="left")
a1.set_xlabel("Hauptkomponente")
a1.yaxis.set_major_formatter(lambda v_, _: de(v_) + " %")
a2.plot(np.arange(1, 101), cum * 100, color=BLAU, lw=1.8)
for k in [2, 10, 50]:
    a2.plot(k, cum[k - 1] * 100, "o", color=BLAU, ms=4)
    a2.annotate(f"{k}: {prozent(cum[k - 1])}", (k, cum[k - 1] * 100), xytext=(6, -10), textcoords="offset points",
                fontsize=6.6, color=TEXT)
a2.set_title("kumuliert", loc="left")
a2.set_xlabel("Zahl der Hauptkomponenten")
a2.set_ylim(0, 100)
a2.yaxis.set_major_formatter(lambda v_, _: de(v_) + " %")
fig.tight_layout(w_pad=2)
speichern(fig, "pca_varianz.pdf")

# Hauptkomponenten 1+2 und 3+4: farbig nur die Tumortypen, die diese zwei Achsen abspalten
# Kriterium: mindestens 45 % der 15 nächsten Nachbarn (in den zwei Achsen) aus dem eigenen Typ
NAME_LANG = {
    "GBM": "Glioblastom", "LGG": "Niedriggradiges Gliom", "PCPG": "Phäochromozytom/Paragangliom",
    "ACC": "Nebennierenrindenkarzinom", "UVM": "Uveamelanom (Auge)", "SKCM": "Melanom der Haut",
    "LAML": "Akute myeloische Leukämie", "DLBC": "Diffus großzelliges B-Zell-Lymphom", "THYM": "Thymom",
    "TGCT": "Keimzelltumor des Hodens", "KIRC": "Klarzelliges Nierenzellkarzinom", "KIRP": "Papilläres Nierenzellkarzinom",
    "KICH": "Chromophobes Nierenzellkarzinom", "LIHC": "Leberzellkarzinom", "CHOL": "Gallengangskarzinom",
    "PAAD": "Pankreaskarzinom", "STAD": "Magenkarzinom", "ESCA": "Speiseröhrenkarzinom", "COAD": "Dickdarmkarzinom",
    "READ": "Mastdarmkarzinom", "HNSC": "Plattenepithelkarzinom Kopf-Hals", "LUSC": "Plattenepithelkarzinom Lunge",
    "CESC": "Gebärmutterhalskarzinom", "BLCA": "Harnblasenkarzinom", "LUAD": "Adenokarzinom Lunge", "MESO": "Mesotheliom",
    "THCA": "Schilddrüsenkarzinom", "PRAD": "Prostatakarzinom", "BRCA": "Brustkrebs", "OV": "Eierstockkarzinom",
    "UCEC": "Endometriumkarzinom", "UCS": "Karzinosarkom der Gebärmutter", "SARC": "Sarkom (Weichgewebe)",
}
SCHWELLE_ABGESPALTEN = 0.45
FARBE_ABGESPALTEN = {"LGG": BLAU, "PCPG": ORANGE, "LIHC": AQUA, "UVM": GELB, "GBM": ROSA, "LAML": "#7d5ba6",   # eine Farbe pro Typ,
                     "KIRC": "#c0392b", "KIRP": "#f08a7e", "PRAD": "#34495e", "DLBC": "#16a085"}                  # gleich auf beiden Folien
for (i, j), name in [((0, 1), "pca_12.pdf"), ((2, 3), "pca_34.pdf")]:
    Y2 = Z[:, [i, j]]
    nb2 = nachbarn(Y2)
    rein2 = pd.Series((study[nb2] == study[:, None]).mean(axis=1)).groupby(study).mean().sort_values(ascending=False)
    farbig = rein2[rein2 >= SCHWELLE_ABGESPALTEN].index.tolist()
    print(f"  {name}: abgespalten {rein2[farbig].round(2).to_dict()}, nächste darunter {rein2.drop(farbig).head(2).round(2).to_dict()}")
    fig, ax = plt.subplots(figsize=(4.4, 3.5))
    grau = ~np.isin(study, farbig)
    ax.scatter(Y2[grau, 0], Y2[grau, 1], s=2.2, color=GRAU_SERIE, alpha=0.35, linewidths=0, rasterized=True,
               label="übrige Tumoren, noch überlappend")
    for t, f in ((t_, FARBE_ABGESPALTEN[t_]) for t_ in farbig):
        m = study == t
        ax.scatter(Y2[m, 0], Y2[m, 1], s=3.0, color=f, alpha=0.7, linewidths=0, rasterized=True, label=f"{NAME_LANG[t]} ({t})")
    ax.set_xlabel(f"Hauptkomponente {i + 1} ({prozent(ev[i])})")
    ax.set_ylabel(f"Hauptkomponente {j + 1} ({prozent(ev[j])})")
    ax.grid(axis="y")
    # abgespaltene Typen direkt an ihrer Punktwolke beschriften (Versatz von Hand, damit sich nichts überdeckt)
    VERSATZ, UEBRIGE = {
        "pca_12.pdf": ({"LGG": (10, 40, "center"), "GBM": (-10, 52, "center"), "PCPG": (0, -52, "center"),
                        "LIHC": (25, -55, "left"), "LAML": (-20, 0, "right"), "UVM": (18, -10, "left")}, (55, 72)),
        "pca_34.pdf": ({"LAML": (0, 22, "center"), "DLBC": (-12, 22, "right"), "KIRC": (10, 32, "left"),
                        "KIRP": (-12, -28, "center"), "PRAD": (18, -28, "left")}, (55, 20)),
    }[name]
    for t, f in ((t_, FARBE_ABGESPALTEN[t_]) for t_ in farbig):
        mx_, my_ = np.median(Y2[study == t], axis=0)
        dx, dy, ha_ = VERSATZ.get(t, (0, 30, "center"))
        ax.text(mx_ + dx, my_ + dy, "Akute myeloische\nLeukämie" if t == "LAML" else NAME_LANG[t], color=f, fontsize=7,
                fontweight="semibold", ha=ha_, va="center", zorder=7,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.text(*UEBRIGE, "übrige Tumoren", color=MUTED, fontsize=7, ha="center", va="center", zorder=7,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.xaxis.label.set_fontsize(8.5); ax.yaxis.label.set_fontsize(8.5)
    ax.tick_params(labelsize=7.5)
    speichern(fig, name)

# Ladungen: Gene mit den größten Gewichten an beiden Enden
PROGRAMME = {0: ("Schleimhaut, Plattenepithel", "Nervengewebe"), 1: ("Leber, Niere", "Plattenepithel, Bindegewebe"),  # (Ende −, Ende +)
             2: ("Niere, Leber", "Plattenepithel, Nervengewebe"), 3: ("Drüsenepithel", "Immunzellen")}
def ladungen(komponenten, datei):
    fig, axes = plt.subplots(1, len(komponenten), figsize=(5.9, 3.0), squeeze=False)
    for j, ax in zip(komponenten, axes[0]):
        o = np.argsort(Vt[j])
        k = np.r_[o[:5], o[-5:]]
        werte = Vt[j, k]
        ax.barh(np.arange(10), werte, color=np.where(werte < 0, ORANGE, BLAU), height=0.7)
        ax.set_yticks(np.arange(10), genes["name"].to_numpy()[k], fontsize=7)
        ax.tick_params(axis="y", length=0)
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_xticks([])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(f"Hauptkomponente {j + 1}", loc="left", pad=25)
        neg, pos = PROGRAMME[j]
        ax.text(0.0, 1.02, "+ " + pos.replace(", ", ",\n   "), transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=BLAU, fontweight="semibold")
        ax.text(0.0, -0.03, "− " + neg.replace(", ", ",\n   "), transform=ax.transAxes, ha="left", va="top", fontsize=7, color=ORANGE, fontweight="semibold")
        lim = np.abs(werte).max() * 1.05
        ax.set_xlim(-lim, lim)
    fig.tight_layout(w_pad=0.6)
    speichern(fig, datei)


ladungen([0, 1, 2, 3], "pca_ladungen.pdf")

# Beispiel Dimensionsreduktion: zwei Lebergene, die sich gemeinsam ändern, lassen sich durch eine Achse beschreiben
namen = genes["name"].tolist()
G2 = Xc[:, [namen.index("ALB"), namen.index("SERPINC1")]].astype(np.float64)       # zentriert, log2
_, s2, v2 = np.linalg.svd(G2, full_matrices=False)
anteil1 = s2[0] ** 2 / (s2**2).sum()
richtung = v2[0] * np.sign(v2[0, 0])
leber = np.isin(study, ["LIHC", "CHOL"])
fig, ax = plt.subplots(figsize=(3.3, 2.6))
ax.scatter(G2[~leber, 0], G2[~leber, 1], s=1.5, color=GRAU_SERIE, alpha=0.4, linewidths=0, rasterized=True, label="andere Tumortypen")
ax.scatter(G2[leber, 0], G2[leber, 1], s=2.5, color=ORANGE, alpha=0.7, linewidths=0, rasterized=True, label="Leber und Gallengang")
ax.set_title(f"Korrelation {de(np.corrcoef(G2.T)[0, 1], 2)}: beide steigen und fallen gemeinsam", loc="left", fontsize=6.8, color=BLAU)
ax.xaxis.set_major_locator(plt.MultipleLocator(5))
ax.yaxis.set_major_locator(plt.MultipleLocator(5))
ax.set_xlabel("Albumin (ALB), log$_2$, zentriert")
ax.set_ylabel("Antithrombin (SERPINC1), log$_2$, zentriert")
ax.set_aspect("equal", adjustable="datalim")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, fontsize=6.4, markerscale=3, handletextpad=0.2)
speichern(fig, "zwei_gene.pdf")
print(f"  ALB/SERPINC1: Korrelation {np.corrcoef(G2.T)[0, 1]:.2f}, erste Achse {anteil1:.1%}")

# ================================================================ UMAP
print("10 UMAP")
# Ziel der Dimensionsreduktion: vorher Tabelle ohne sichtbare Struktur, nachher Bild mit Gruppen
fig = plt.figure(figsize=(5.9, 2.55))
a1 = fig.add_axes([0.0, 0.08, 0.36, 0.8])
a2 = fig.add_axes([0.5, 0.02, 0.5, 0.86])
# echter Ausschnitt der aufbereiteten Matrix: erste Zeilen und Spalten, dazu die letzte Spalte
n_z, m_z = 8, 4
benannt = np.flatnonzero(~genes["name"].astype(str).str.startswith("?").to_numpy())      # Gene ohne Symbol überspringen
spalten_z = list(benannt[:m_z]) + [benannt[-1]]
kopf = [genes["name"].iloc[j] for j in spalten_z]
a1.set_xlim(0, m_z + 2.6); a1.set_ylim(n_z + 2, -1.2); a1.axis("off")
x_sp = [1.6 + j for j in range(m_z)] + [m_z + 2.1]
for j, (x_, k_) in enumerate(zip(x_sp, kopf)):
    a1.text(x_, -0.5, k_, ha="center", va="center", fontsize=6.2, fontweight="semibold", color=TEXT, rotation=0)
a1.text(m_z + 1.3, -0.5, "…", ha="center", va="center", fontsize=6.5, color=MUTED)
a1.plot([0.1, m_z + 2.6], [0.05, 0.05], color=MUTED, lw=0.6)
for i in range(n_z):
    a1.text(0.1, i + 0.6, f"Tumor {i + 1}", ha="left", va="center", fontsize=6.2, color=MUTED)
    for x_, j in zip(x_sp, spalten_z):
        a1.text(x_, i + 0.6, de(Xc[i, j], 1), ha="center", va="center", fontsize=6.2, color=TEXT)
    a1.text(m_z + 1.3, i + 0.6, "…", ha="center", va="center", fontsize=6.5, color=MUTED)
for x_ in [0.55] + x_sp:
    a1.text(x_, n_z + 0.6, "⋮", ha="center", va="center", fontsize=7, color=MUTED, fontfamily="DejaVu Sans")
a1.text(0.1, n_z + 1.6, "9.720 Tumoren × 9.089 Gene, log-transformiert und zentriert", ha="left", va="center", fontsize=5.6, color=MUTED)
a1.set_title("vorher: eine Tabelle mit 9.089 Spalten", loc="left", fontsize=7.5)

streubild(a2, E, study, s=1.2, alpha=0.5, beschriften=False)
ohne_achsen(a2)
a2.set_title("nachher: 2 Dimensionen, ähnliche Tumoren nah beieinander", loc="left", fontsize=7.5)
fig.text(0.75, 0.015, "Farbe: Gewebegruppe", ha="center", va="bottom", fontsize=5.6, color=MUTED)
fig.add_artist(mpl.patches.FancyArrowPatch((0.37, 0.5), (0.48, 0.5), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=14, color=BLAU, lw=2))
fig.text(0.425, 0.56, "Dimensions-\nreduktion", ha="center", va="bottom", fontsize=6.5, color=BLAU, fontweight="semibold")
speichern(fig, "ziel_dimred.pdf")

# UMAP neben der PCA: Farben wie in notebooks/umap.ipynb und pca_pc12.png, ohne Beschriftung der Tumortypen
TYPEN_NOTEBOOK = ["GBM", "LGG", "PCPG", "ACC", "UVM", "SKCM", "LAML", "DLBC", "THYM", "TGCT", "KIRC", "KIRP", "KICH", "LIHC", "CHOL", "PAAD",
                  "STAD", "ESCA", "COAD", "READ", "HNSC", "LUSC", "CESC", "BLCA", "LUAD", "MESO", "THCA", "PRAD", "BRCA", "OV", "UCEC", "UCS", "SARC"]
assert set(TYPEN_NOTEBOOK) == set(study)
palette_nb = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors[::2]) + list(plt.cm.Dark2.colors[:3])
with plt.rc_context(mpl.rcParamsDefault):
    fig = plt.figure(figsize=(13.02, 11.68), dpi=100)
    ax = fig.add_axes([0.025, 0.027, 0.97, 0.97])
    for t, f in zip(TYPEN_NOTEBOOK, palette_nb):
        m = study == t
        ax.scatter(E[m, 0], E[m, 1], s=18, alpha=0.8, color=f, linewidths=0)
    ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
    fig.savefig("praesentation/zwischenpraesentation/umap_abbildungen/umap_gene.png", dpi=100)
    plt.close(fig)

# Redundanz ohne bestimmtes Verfahren: stärkste Korrelation jedes Gens mit einem anderen Gen
S_r = Xc / Xc.std(axis=0)
C_r = (S_r.T @ S_r) / (len(S_r) - 1)
np.fill_diagonal(C_r, 0)
max_r = np.abs(C_r).max(axis=0)
del S_r, C_r
print("  Anteil der Gene mit einem Partner |r| >=", {t: round(float((max_r >= t).mean()), 3) for t in [0.5, 0.6, 0.7, 0.8, 0.9]})

print("fertig")
