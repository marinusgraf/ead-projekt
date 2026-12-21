# EAD-Projekt: TCGA PanCanAtlas

Abschlussprojekt im Kurs *Effiziente Algorithmen in Data Science und KI* (KI: Künstliche Intelligenz; Wintersemester 2026/27).
Wir untersuchen Genexpressionsdaten von Tumoren mit Dimensionsreduktion (Hauptkomponentenanalyse, PCA, *Principal Component Analysis*, und eine weitere Methode,
zum Beispiel UMAP, *Uniform Manifold Approximation and Projection*)
und Clustering (spektrales Clustering und ein weiteres Verfahren).

**Forschungsfrage:** Welche Tumortypen ähneln sich in ihrer Genexpression?

## Daten

TCGA PanCanAtlas (*The Cancer Genome Atlas*, Pan-Cancer Atlas, 2018): Genexpression aus RNA-Sequenzierung (RNA: Ribonukleinsäure) von **11.069 Proben aus 33 Tumortypen**
für **20.531 Gene**, batch-korrigiert mit EB++ (*Empirical Bayes*, erweitert). Dazu kommen die klinischen Daten (Clinical Data Resource) und Qualitätsangaben pro Probe.

Quelle: <https://gdc.cancer.gov/about-data/publications/pancanatlas> (frei zugänglich, kein Login)

| Datei | Inhalt |
|---|---|
| `EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv` | Genexpression, Gene $\times$ Proben (1,9 Gigabyte) |
| `TCGA-CDR-SupplementalTableS1.xlsx` | klinische Daten pro Patient: Tumortyp, Geschlecht, Alter, Überleben |
| `merged_sample_quality_annotations.tsv` | Qualitätsangaben, unter anderem auszuschließende Proben |

Die Daten sind wegen ihrer Größe **nicht im Repository**. `notebooks/aufbereitung.ipynb` lädt sie beim ersten Ausführen automatisch nach `data/pancanatlas/`.

## Dokumente und Notebooks

| Datei | Inhalt |
|---|---|
| `datenaufbereitung.md` | Erklärung des Datensatzes (Herkunft, Aufbau, Gene, Proben, gemessene Werte, Batch-Effekte) und alle Entscheidungen für die Aufbereitung mit Optionen und Vorschlägen |
| `notebooks/aufbereitung.ipynb` | Lädt die Daten herunter, stellt die Metadaten zu Genen und Proben zusammen (Tumortyp, Geschlecht, Sequenziergerät, Qualitätsangaben), setzt die Entscheidungen aus `datenaufbereitung.md` als eine Funktion mit Parametern um, prüft die offenen Punkte (Geschlechtsgene, fehlende Werte, Platten- und Geräteeffekte, auffällige Proben, Gruppengrößen) und speichert die fertige Analysematrix ($9.720$ Primärtumoren $\times$ $9.089$ Gene) |
| `notebooks/pca.ipynb` | Hauptkomponentenanalyse (PCA, *Principal Component Analysis*) der aufbereiteten Primärtumoren: erklärte Varianz, Lage der Tumortypen in den ersten Hauptkomponenten, Bedeutung der Achsen (Gewebe- und Zellprogramme). Speichert die Hauptkomponenten. |
| `umap_erklaerung.md` | Erklärung von UMAP: Nachbarschaftsgraph, lokale Gewichte, Symmetrisieren, spektrale Einbettung als Start, Optimierung, Parameter und was man aus dem Bild ablesen darf |
| `notebooks/umap.ipynb` | Eingabe sind alle 9.089 Gene: Welche Tumortypen ähneln sich (Nachbarschaften)? UMAP-Bild, Tumortypen, die in histologische Untertypen zerfallen, und Robustheit gegenüber Parametern, Eingabe und Zufallsstartwert |
| `spektrales_clustering/` | vier kurze Dokumente: `01_verfahren.md` (das Verfahren allgemein), `02_forschungsfrage.md` (was das Clustering für die Forschungsfrage leisten soll, Auswertung, Regeln), `03_pca.md` und `04_umap.md` (Fragen und Entscheidungen für die beiden Wege) |
| `notebooks/spektrales_clustering.ipynb` | Spektrales Clustering auf den ersten 50 Hauptkomponenten: Nachbarschaftsgraph, Eigenvektoren mit `eigsh`, Clusterzahl aus Eigenlücke und Stabilität (29 Cluster), welche Tumortypen gemeinsam landen, Prüfung auf Untertypen und Batch-Effekte, Ko-Clustering über viele Clusterzahlen, Rechenaufwand und Robustheit |
| `hierarchisches_clustering/01_verfahren.md` | Erklärung des hierarchischen Clusterings (Algorithmus, Linkage-Regeln, Ward, Wahl von $k$, Rechenaufwand) |
| `notebooks/hierarchisches_clustering.ipynb` | Zweites Clustering-Verfahren: hierarchisches Clustering (Ward) auf denselben 50 Hauptkomponenten, Wahl der Linkage und von $k$, Dendrogramm, Prüfung auf Untertypen und Batch-Effekte, Vergleich mit dem spektralen Clustering, Rechenaufwand und Robustheit |

**Reihenfolge:** zuerst `notebooks/aufbereitung.ipynb` (lädt die Daten und bereitet sie auf), dann `notebooks/pca.ipynb`, dann `notebooks/umap.ipynb` und `notebooks/spektrales_clustering.ipynb`
(beide brauchen nur die Ergebnisse der ersten beiden), zuletzt `notebooks/hierarchisches_clustering.ipynb` (vergleicht mit dem spektralen Clustering).
Jedes Notebook verwendet Dateien, die die vorherigen in `data/pancanatlas/` gespeichert haben:

| Datei | erzeugt von | Inhalt |
|---|---|---|
| `aufbereitet_matrix.npy` | `notebooks/aufbereitung.ipynb` | Proben $\times$ Gene, $\log_2(x + 1)$, zentriert |
| `aufbereitet_proben.csv`, `aufbereitet_gene.csv` | `notebooks/aufbereitung.ipynb` | Metadaten in Zeilen- beziehungsweise Spaltenreihenfolge |
| `aufbereitet_parameter.json` | `notebooks/aufbereitung.ipynb` | Parameter der Aufbereitung, Protokoll der Schritte |
| `pca_scores.npy`, `pca_ladungen.npy`, `pca_erklaerte_varianz.npy` | `notebooks/pca.ipynb` | Koordinaten der Proben, Ladungen und erklärte Varianz der ersten 100 Hauptkomponenten |
| `umap_2d.npy`, `nachbarn_eingabe.npy` | `notebooks/umap.ipynb` | UMAP-Einbettung; die 15 nächsten Nachbarn jeder Probe im Raum aller 9.089 Gene |
| `spektral_pca50_cluster.npy`, `spektral_pca50_einbettung.npy`, `spektral_pca50_eigenwerte.npy` | `notebooks/spektrales_clustering.ipynb` | Cluster jeder Probe (29 Cluster), spektrale Einbettung (60 Eigenvektoren) und die 60 kleinsten Eigenwerte |
| `hierarchisch_pca50_baum.npy`, `hierarchisch_pca50_cluster.npy` | `notebooks/hierarchisches_clustering.ipynb` | Ward-Baum als Linkage-Matrix; Cluster jeder Probe für 13 und 29 Cluster |

## Einrichtung

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Beim ersten Lauf von `notebooks/aufbereitung.ipynb` werden etwa 1,9 Gigabyte heruntergeladen und einmalig in eine schnellere Binärdatei umgewandelt
(etwa 0,9 Gigabyte, ebenfalls in `data/pancanatlas/`). Die aufbereiteten Dateien brauchen weitere etwa 0,2 Gigabyte. Insgesamt werden etwa 3 Gigabyte Speicherplatz benötigt;
empfohlen sind mindestens 8 Gigabyte Arbeitsspeicher, für `notebooks/aufbereitung.ipynb` eher 16 Gigabyte (es hält mehrere Varianten der Matrix gleichzeitig im Speicher).
