# Spektrales Clustering und unsere Forschungsfrage

**Forschungsfrage:** Welche Tumortypen ähneln sich in ihrer Genexpression?

Daten: 9.720 Primärtumoren aus 33 Tumortypen, 9.089 Gene (logarithmiert, zentriert; `notebooks/aufbereitung.ipynb`). Das Verfahren selbst erklärt `01_verfahren.md`.

## 1. Was soll das Clustering leisten?

Das Clustering teilt die Tumoren in Gruppen, **ohne die Tumortypen zu kennen**. Erst danach vergleichen wir die Gruppen mit den Tumortypen. Drei Fälle:

| Fall | Bedeutung für die Forschungsfrage |
|---|---|
| ein Tumortyp = ein Cluster | erwartet; der Typ ist von den anderen abgegrenzt |
| **mehrere Tumortypen in einem Cluster** | **diese Typen ähneln sich**; das eigentliche Ergebnis |
| **ein Tumortyp auf mehrere Cluster verteilt** | Untertypen; manchmal ähnelt ein Teil einem anderen Tumortyp |

Dass Tumoren desselben Typs zusammenliegen, ist zu erwarten (84 % bis 86 % der nächsten Nachbarn stammen aus dem eigenen Typ, `notebooks/umap.ipynb`).
Interessant sind die **Ausnahmen**.

## 2. Warum spektrales Clustering?

- **Ähnlichkeit = Nachbarschaft:** Das Verfahren verbindet Tumoren über ihre nächsten Nachbarn. Das ist dasselbe Maß, mit dem wir Ähnlichkeit schon im UMAP-Notebook gemessen haben.
- **Beliebige Formen:** Tumortypen sind keine runden Wolken; manche gehen ineinander über oder bestehen aus Untertypen.
- **Effizient:** Mit dünn besetztem Graphen und `eigsh` ist es für 9.720 Proben in unter einer Sekunde berechnet (Kursbezug: effiziente Algorithmen).

## 3. Wie wir die Ergebnisse auswerten

- **Kreuztabelle Cluster $\times$ Tumortyp:** Welcher Anteil jedes Typs liegt in welchem Cluster? Die direkte Antwort auf die Forschungsfrage.
- **Gemischtes Cluster:** mindestens zwei Tumortypen mit je mindestens 10 % **ihrer eigenen** Proben im Cluster (so zählen auch kleine Typen).
- **Ko-Clustering über viele $k$:** Für zwei Tumortypen der Anteil ihrer Probenpaare im selben Cluster, gemittelt über $k = 5$ bis 45.
  Ergibt eine **Rangfolge** der Ähnlichkeit: Welche Paare bleiben auch bei vielen Clustern zusammen?
- **Verbindungen zwischen Clustern:** $\mathrm{cut}(A, B) / \sqrt{\mathrm{vol}(A)\mathrm{vol}(B)}$; zeigt, welche getrennten Cluster sich trotzdem ähneln.
- **Bereinigter Rand-Index** und **normalisierte Transinformation** (NMI, *Normalized Mutual Information*) gegen die Tumortypen nur als **Beschreibung**:
  Gerade die gemischten Cluster, die wir suchen, senken diese Werte.

## 4. Regeln

- **$k$ und alle Parameter ohne die Tumortypen wählen** (Eigenlücke, Stabilität). $k = 33$ ist höchstens ein gekennzeichneter Vergleich.
- **Ausgewertet wird nach den 33 Tumortypen.** Speiseröhre (ESCA) und Gebärmutterhals (CESC) bestehen aus Plattenepithel- und Adenokarzinomen und verteilen sich deshalb auf verschiedene Cluster.
  Sie werden nicht aufgeteilt; ihre Verteilung wird mit der Histologie erklärt (nächste Regel). Ihre Ko-Clustering-Werte sind ein Mittel über beide Untertypen.
- **Vor jeder Deutung prüfen**, ob ein gemischtes oder geteiltes Cluster an Platte, Zentrum oder Sequenziergerät liegt (Batch-Effekt) oder an bekannten Untertypen (Histologie, Östrogenrezeptor `ESR1` beim Brustkrebs).
- **Größeneffekt bedenken:** Normalized Cut teilt große Typen (Brustkrebs, über 1.000 Proben) eher und schlägt kleine (unter 50) eher anderen zu.
  Eine solche Verschmelzung ist nur dann Ähnlichkeit, wenn auch die Nachbarn der kleinen Gruppe aus der großen stammen.
- **Robustheit:** jeweils **eine** Setzung ändern und den ARI zwischen den Varianten messen.

## 5. Welcher Raum für den Graphen?

Spektrales Clustering braucht nur einen Graphen. Die Dimensionsreduktion entscheidet, **wo** die Nachbarn gesucht und **wie** die Kanten gewichtet werden:

| Weg | Graph | Dokument | Stand |
|---|---|---|---|
| nach PCA | $q$-NN-Graph auf den ersten 50 Hauptkomponenten, Gauß-Gewichte | `03_pca.md` | umgesetzt |
| mit UMAP | Nachbarschaftsgraph von UMAP auf allen Genen | `04_umap.md` | offen |

Kommen beide Wege auf dieselben gemischten Cluster, ist das Ergebnis nicht an eine Dimensionsreduktion gebunden.

## 6. Was wir erwarten

*Vermutung aus den Nachbarschaften in `notebooks/umap.ipynb`:* gemeinsame Cluster für Dick- und Mastdarm, die beiden Hirntumoren, die Plattenepithelkarzinome
(Kopf-Hals, Lunge, Speiseröhre, Gebärmutterhals), Speiseröhren-Adenokarzinom mit Magen, Gallengang mit Leber; die akute myeloische Leukämie ganz für sich.
Was die PCA-Variante davon bestätigt, steht in `03_pca.md`.
