# AGENTS.md

Hinweise für KI-Agenten und neue Gruppenmitglieder, die an diesem Repository arbeiten.
Die README richtet sich an Menschen, die das Projekt ausführen wollen; diese Datei sagt, **wie hier gearbeitet wird** und **worauf man achten muss**.

## Worum es geht

Gruppenarbeit (4 Personen) im Kurs *Effiziente Algorithmen in Data Science und KI*, Wintersemester 2026/27.
Aufgabe: einen Datensatz wählen, eine **Dimensionsreduktion** und ein **Clustering-Verfahren** anwenden und die Ergebnisse deuten.
Vorgegeben bzw. vereinbart: Hauptkomponentenanalyse (PCA) plus ein weiteres Verfahren (gewählt: UMAP) sowie **spektrales Clustering plus ein zweites Clustering-Verfahren**.

- **Datensatz:** TCGA PanCanAtlas, RNA-Seq-Genexpression (EB++-batch-korrigiert), 11.069 Proben $\times$ 20.531 Gene, 33 Tumortypen, dazu klinische Tabelle (CDR) und Qualitätsangaben.
- **Forschungsfrage:** *Welche Tumortypen ähneln sich in ihrer Genexpression?* Alles im Projekt (Aufbereitung, Methodenwahl, Maße, Abbildungen) ist auf diese Frage ausgerichtet.
  Neue Analysen müssen einen erkennbaren Bezug zu ihr haben.

## Stand des Projekts

| Teil | Status | Ort |
|---|---|---|
| Datensatz verstehen, Aufbereitungsentscheidungen A1–F4 | fertig | `datenaufbereitung.md` |
| Aufbereitung als parametrisierte Funktion, Prüfungen | fertig | `notebooks/aufbereitung.ipynb` |
| PCA | fertig | `notebooks/pca.ipynb` |
| UMAP (Erklärung und Anwendung) | fertig | `umap_erklaerung.md`, `notebooks/umap.ipynb` |
| Zwischenpräsentation | gehalten | `praesentation/zwischenpraesentation/` |
| Abschlusspräsentation: Rückblick, spektrales und hierarchisches Clustering (jeweils Vorgehen und Ergebnisse), Zusammenfassung mit Literatur | Entwurf fertig | `praesentation/abschlusspraesentation/` |
| Spektrales Clustering: Erklärung, Bezug zur Forschungsfrage, Entscheidungen | fertig | `spektrales_clustering/` |
| Spektrales Clustering auf den ersten 50 PCs | fertig | `notebooks/spektrales_clustering.ipynb` |
| Zweites Clustering-Verfahren: hierarchisches Clustering (Ward) auf den ersten 50 PCs | fertig | `notebooks/hierarchisches_clustering.ipynb`, `hierarchisches_clustering/` |
| **Spektrales Clustering auf dem UMAP-Graphen** | **offen, nächster Schritt** | `spektrales_clustering/04_umap.md` |
| Robustheit: Standardisieren (C4), Genanzahl (D2), Zahl der PCs (F1), Abstandsmaß (F2) | offen | siehe „Offene Fragen“ in den Notebooks |

## Aufbau des Repositorys

```
README.md                      Überblick, Einrichtung, Reihenfolge der Notebooks
datenaufbereitung.md           Datensatz (Teil 1) und alle Aufbereitungsentscheidungen mit Kürzeln A1 … F4 (Teil 2), Übersichtstabelle am Ende
umap_erklaerung.md             UMAP Schritt für Schritt (Graph, $\rho_i$/$\sigma_i$, Symmetrisieren, spektrale Einbettung, Optimierung), Abschnitt 7: Bezug zum spektralen Clustering
spektrales_clustering/         01_verfahren.md (allgemein), 02_forschungsfrage.md (Ziel, Auswertung, Regeln), 03_pca.md und 04_umap.md (Fragen und Entscheidungen je Weg)
hierarchisches_clustering/     01_verfahren.md (hierarchisches Clustering allgemein: Linkage, Ward, Wahl von k, Rechenaufwand)
notebooks/
  aufbereitung.ipynb           Download, Metadaten, Funktion aufbereiten(...), Prüfungen, speichert die Analysematrix
  pca.ipynb                    abgeschnittene SVD (100 PCs), erklärte Varianz, Deutung der Achsen über Ladungen
  umap.ipynb                   k-NN-Nachbarschaft in allen 9.089 Genen, UMAP-Bild, Untertypen, Robustheit
  spektrales_clustering.ipynb  spektrales Clustering auf 50 PCs (q = 15, k = 29), gemischte Cluster, Ko-Clustering, Rechenaufwand, Robustheit
  hierarchisches_clustering.ipynb  Ward auf 50 PCs (k = 13 und 29), Dendrogramm, Vergleich mit dem spektralen Clustering
praesentation/
  zwischenpraesentation/
    zwischenpraesentation.tex  Beamer-Folien (LuaLaTeX, Fira Sans), deutsch
    zwischenpraesentation.pdf  kompilierte Folien (trotz *.pdf in .gitignore absichtlich eingecheckt)
    abbildungen.py             erzeugt zwischenpraesentation/abbildungen/*.pdf (nicht eingecheckt) aus den Daten
    umap_abbildungen/*.png     eingecheckte PNGs aus dem UMAP-Teil
  abschlusspraesentation/
    abschlusspraesentation.tex Kopie der Vorlage: 1. Rückblick (Forschungsfrage, PCA, UMAP), 2. spektrales Clustering (Vorgehen),
                               3. spektrales Clustering auf unseren Daten (Ergebnisse und alternative Darstellungen),
                               4. hierarchisches Clustering (Motivation, Abgrenzung, Vorgehen), 5. hierarchisches Clustering auf unseren Daten (mit Vergleich),
                               6. Zusammenfassung und Einordnung in die Literatur (Hoadley und andere 2018 und weitere TCGA-Arbeiten);
                               holt Abbildungen des Rückblicks über \graphicspath aus ../zwischenpraesentation/
    abbildungen.py             erzeugt abschlusspraesentation/abbildungen/spektral_*.pdf und hier_*.pdf (nicht eingecheckt; Verteilung auf Cluster als gestapelte Balken, keine Heatmap);
                               braucht die Ergebnisse von notebooks/spektrales_clustering.ipynb, rechnet die Ward-Bäume wie notebooks/hierarchisches_clustering.ipynb neu
    abschlusspraesentation.pdf kompilierte Folien (wie bei der Zwischenpräsentation absichtlich eingecheckt)
literatur/README.md            zitierte TCGA-Arbeiten mit Links und Bezug zu unseren Ergebnissen; PDFs dort ablegen (nicht eingecheckt)
requirements.txt               gepinnte Abhängigkeiten (numpy 2.5, pandas 3.0, scikit-learn 1.9, scipy 1.18, umap-learn 0.6, …)
data/                          NICHT im Repository (.gitignore), wird von den Notebooks befüllt
```

## Datenfluss

Die Notebooks bauen streng aufeinander auf und tauschen Dateien über `data/pancanatlas/` aus (Pfade relativ zum Projektordner). Die Notebooks liegen in `notebooks/` und finden `data/` selbst, egal ob sie aus `notebooks/` (Jupyter) oder aus dem Projektordner gestartet werden;
`praesentation/zwischenpraesentation/abbildungen.py` immer **aus dem Projektordner** starten.

1. `notebooks/aufbereitung.ipynb` → `geneExp_samples_x_genes.npy` (Rohmatrix als float32-Cache), `aufbereitet_matrix.npy` ($9.720 \times 9.089$, $\log_2(x+1)$, zentriert, float32),
   `aufbereitet_proben.csv`, `aufbereitet_gene.csv`, `aufbereitet_parameter.json`
2. `notebooks/pca.ipynb` → `pca_scores.npy` ($9.720 \times 100$), `pca_ladungen.npy` ($100 \times 9.089$), `pca_erklaerte_varianz.npy`
3. `notebooks/umap.ipynb` → `umap_2d.npy`, `nachbarn_eingabe.npy` (15 nächste Nachbarn je Probe im Raum aller 9.089 Gene, Zeilenindizes)
4. `notebooks/spektrales_clustering.ipynb` (braucht nur 1 und 2) → `spektral_pca50_cluster.npy` (Cluster 1–29), `spektral_pca50_einbettung.npy` (60 Eigenvektoren), `spektral_pca50_eigenwerte.npy`
5. `notebooks/hierarchisches_clustering.ipynb` (braucht 1, 2 und 4) → `hierarchisch_pca50_baum.npy` (Ward-Linkage-Matrix), `hierarchisch_pca50_cluster.npy` (Spalten: Cluster für $k = 13$ und $k = 29$)

Zeilen aller abgeleiteten Arrays haben die Reihenfolge von `aufbereitet_proben.csv`, Gen-Spalten die von `aufbereitet_gene.csv`.
Metadaten immer so laden (sonst gehen führende Nullen verloren):

```python
meta = pd.read_csv(DATA_DIR / "aufbereitet_proben.csv", dtype={"sample_type": str, "center": str, "portion": str})
```

Wichtige Spalten in `meta`: `study` (Tumortyp-Kürzel, das Ziel-Label), `patient`, `plate`, `center`, `tss` (Klinik), `platform` (`HiSeq`/`GA`), `gender`, `age`, `zero_frac`.
Der histologische Typ steht nicht in `meta`, sondern wird bei Bedarf aus `TCGA-CDR-SupplementalTableS1.xlsx` (Spalte `histological_type`) über `patient` geholt.

## Festgelegte Entscheidungen (nicht stillschweigend ändern)

Die Aufbereitung ist in `notebooks/aufbereitung.ipynb` begründet und geprüft. Standard (`PARAMETER`):
nur Primärtumoren (`01`, bei LAML `03`), ohne `Do_not_use`, beide Sequenziergeräte, eine Probe pro Patient,
Gene mit fehlenden Werten entfernen, negative Werte $\to 0$, $\log_2(x+1)$, Expressionsfilter, 4 Geschlechtsgene entfernt (`XIST`, `TSIX`, `PRKY`, `NLGN4Y`),
Top-Varianz-Gene mit 90 % der Gesamtvarianz (9.089), zentriert, **nicht** standardisiert, `SEED = 0`.

- Robustheitsvarianten **nur über Parameter** von `aufbereiten(...)` erzeugen (`nur_hiseq`, `max_pro_typ`, `nan_regel`, `varianz_anteil`, `standardisieren`, …), nicht durch neuen Aufbereitungscode.
- Eine geänderte Entscheidung muss an drei Stellen nachgezogen werden: Notebook, `datenaufbereitung.md` (Abschnitt und Übersichtstabelle), README (Zahlen).
- Die Kürzel A1 … F4 sind projektweit Verweise; bei neuen Entscheidungen das Schema fortführen.

## Bekannte Fallstricke für die Analyse

- **Batch-Effekte:** Ab etwa PC 7 tragen die Achsen einen kleinen **Plattenanteil** (deutlich innerhalb BRCA), beim Magenkrebs ein Rest-**Zentrumseffekt** (Zentren `13`/`31`),
  bei UCEC/COAD/READ ein Rest-**Geräteeffekt** (`GA`). Ein auffälliges Cluster oder eine Aufspaltung innerhalb eines Tumortyps zuerst nach `plate`, `center` bzw. `platform` einfärben, bevor es biologisch gedeutet wird.
- **UMAP-Bild $\neq$ Messung:** Abstände zwischen Gruppen, Gruppengrößen und Lage im Bild sind nicht deutbar (hängen vom Seed ab; nur ~27 % der Nachbarn bleiben erhalten).
  Ähnlichkeit wird über **Nachbarschaften im Eingaberaum** gemessen, nicht über das 2D-Bild. Nicht auf UMAP-Koordinaten clustern (Ausnahme: die explorative k-Means-Teilung einzelner Tumortypen in `notebooks/umap.ipynb` 3.1, gegen Histologie geprüft).
- **Ungleiche Gruppengrößen:** BRCA > 1.000 Proben, CHOL/DLBC < 50. Nachbaranteile sind deshalb asymmetrisch; viele Clustering-Verfahren bevorzugen ähnlich große Cluster. Beim Clustering beachten und ggf. `max_pro_typ` als Vergleich nutzen.
- **Gemischte Tumortypen:** ESCA und CESC bestehen aus Plattenepithel- und Adenokarzinomen, die bei verschiedenen anderen Typen liegen; BRCA (ER+/ER−), THCA, TGCT, SARC zerfallen in Untertypen.
  Für die Bewertung eines Clusterings ist das erwartbar und kein Fehler.
- **Zwei Varianten des Maßes „Anteil eigener Typ“:** gemittelt über Tumortypen (Standard, z. B. 84 % in 50 PCs, 86 % in allen Genen) oder über Proben (88 %). Beim Zitieren angeben, welches gemeint ist.
- **Vorzeichen der PCs** werden in `notebooks/pca.ipynb` über Markergene festgelegt (`VORZEICHEN`); bei Neuberechnung beibehalten, sonst passen Texte und Folien nicht mehr.

## Nächste Schritte

Umgesetzt sind Aufbereitung, PCA, UMAP, spektrales Clustering und hierarchisches Clustering (Notebooks in `notebooks/`). Offen:

- **Spektrales Clustering auf dem UMAP-Graphen** (Plan und Entscheidungen in `spektrales_clustering/04_umap.md`).
- **Robustheit** der Clusterings: 20 und 100 statt 50 Hauptkomponenten, Gruppengrößen (`max_pro_typ`), jeweils **eine** Sache ändern.
- **Widersprüche zwischen den Verfahren** klären, zum Beispiel ob der Gallengang näher an der Leber oder an Bauchspeicheldrüse und Magen liegt.
- Neue Notebooks in `notebooks/` ablegen, Name ohne Präfix im bestehenden Schema (zum Beispiel `notebooks/umap_graph.ipynb`); Aufbau wie die anderen (siehe Konventionen).
  README-Tabellen (Dokumente, Reihenfolge, erzeugte Dateien) ergänzen.

## Konventionen

**Sprache und Stil (wichtig, wird von der Gruppe konsequent eingehalten):**
- Alles auf **Deutsch**: Markdown, Notebook-Text, Kommentare, Variablen- und Funktionsnamen (`aufbereiten`, `nachbarn`, `eigener_anteil`, `zeilen`, …), Plot-Titel, Achsen, Legenden. Bibliotheks-APIs und Parameter bleiben englisch.
- Fachbegriffe und Abkürzungen beim ersten Auftreten in einem Dokument ausschreiben und erklären (z. B. „Hauptkomponentenanalyse (PCA, *Principal Component Analysis*)“). Einheiten ausschreiben („Gigabyte“, nicht „GB“).
- Zahlen im Fließtext deutsch: Tausenderpunkt, Dezimalkomma (9.720; 1,9 Gigabyte; 84,4 %). Tumortypen mit deutschem Namen und TCGA-Kürzel (Namen-Dictionary `NAME` in den Notebooks, Tabelle in `datenaufbereitung.md` 1.4).
- Sachlich und verständlich für Kommilitonen ohne Biologie-Hintergrund; Vermutungen als solche kennzeichnen („Vermutung, nicht geprüft“).

**Notebooks:**
- Aufbau: Titel mit Forschungsfrage, Voraussetzung, nummerierte Gliederung („Aufbau“), Abschnitte mit Erklärung → Code → **„Beobachtungen:“** mit konkreten Zahlen → ggf. **„Entscheidung:“**; am Ende Speichern, Zusammenfassung, offene Fragen.
- Ausgaben werden **mit eingecheckt** (die Notebooks sind auch Bericht). Nach Codeänderungen das Notebook vollständig neu ausführen und alle Zahlen in den Markdown-Zellen, in der README und in den Folien mit den neuen Ausgaben abgleichen.
- Kurze, lesbare Rechnungen mit NumPy/SciPy bevorzugen, wo sie das Verfahren zeigen (eigene blockweise k-NN-Suche, `svds`), Hilfsfunktionen klein halten. Jede Zufälligkeit mit `SEED = 0` bzw. `random_state` festlegen.
- Plots: matplotlib, feste Farbe pro Tumortyp (`palette`/`color` wie in PCA- und UMAP-Notebook), verwandte Tumortypen nebeneinander (Reihenfolge von `NAME`).

**Präsentation:**
- Jede Präsentation hat einen eigenen Ordner unter `praesentation/`; kompilieren jeweils in ihrem Ordner mit `latexmk -lualatex <name>.tex` (braucht Fira Sans).
  Abbildungen aus dem Projektordner mit `.venv/bin/python praesentation/zwischenpraesentation/abbildungen.py`; das Skript braucht alle Dateien aus `data/pancanatlas/`.
  Die Abschlusspräsentation verwendet für den Rückblick dieselben Abbildungen; ihre eigenen erzeugt `.venv/bin/python praesentation/abschlusspraesentation/abbildungen.py` (etwa eineinhalb Minuten).
- Eigene Makros/Farben nutzen (`kasten`, `beispiel`, `\bild`, `\kennzahl`, `\gen`, Farben `titelbalken`, `petrol`, `blau`, `orange`). Neue Folien in `abschlusspraesentation.tex` ergänzen; die Zwischenpräsentation nicht mehr ändern.

**Git:**
- Commit-Nachrichten kurz, deutsch, klein geschrieben, beschreibend (z. B. „varianzfolie vor die pca-visualisierungen schieben“).
- Nie Daten (`data/`), `.venv/`, Checkpoints oder LaTeX-Hilfsdateien einchecken. `praesentation/context.md` ist absichtlich ignoriert.
- Mehrere Personen arbeiten parallel; vor größeren Änderungen an Notebooks (JSON, schwer zu mergen) den aktuellen Stand holen.

## Ausführen

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab            # Notebooks in der Reihenfolge Aufbereitung → PCA → UMAP
```

Nicht-interaktiv (z. B. für Agenten): `jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb`.

- Erster Lauf lädt ca. 1,9 Gigabyte von `api.gdc.cancer.gov`; insgesamt ca. 3 Gigabyte Platz, 16 Gigabyte Arbeitsspeicher empfohlen für die Aufbereitung.
- In Umgebungen **ohne Daten oder ohne Zugang zu `api.gdc.cancer.gov`** (z. B. Cloud-Sandbox) lassen sich die Notebooks nicht ausführen.
  Dann nur Text und Code bearbeiten, eingecheckte Ausgaben **nicht** durch Leerausgaben ersetzen, und klar sagen, dass das Ergebnis nicht ausgeführt wurde.
- UMAP übersetzt beim ersten Aufruf Code mit numba (einige Sekunden); eine Einbettung dauert ca. 20–60 Sekunden.

## Bekannte Kleinigkeiten

- In `notebooks/aufbereitung.ipynb` passen einige Unterabschnittsnummern nicht zur Gliederung (6.1 steht unter Abschnitt 7, 8.1/8.2 unter Abschnitt 9).
- `datenaufbereitung.md` erwähnt ein früheres `notebook_tcga_daten.ipynb`; es existiert nur noch in der Git-Historie.
