# Spektrales Clustering mit UMAP

Noch nicht umgesetzt. Grundlagen von UMAP: `umap_erklaerung.md`; UMAP-Bild und Nachbarschaften: `notebook_umap.ipynb`.

## Warum UMAP und spektrales Clustering zusammenpassen

UMAP arbeitet in zwei Schritten: (1) einen gewichteten **Nachbarschaftsgraphen** bauen, (2) diesen Graphen in zwei Dimensionen nachbilden.
Den Startpunkt von Schritt 2 berechnet UMAP bereits als **spektrale Einbettung** dieses Graphen (Eigenvektoren 2 und 3, `umap_erklaerung.md`, Abschnitt 3).
Spektrales Clustering macht dieselbe Rechnung mit $k$ statt 2 Eigenvektoren und setzt k-Means dahinter.
Es übernimmt also das Verlässliche an UMAP (Nachbarschaften, Gewichte) und lässt das Unzuverlässige weg (Abstände und Lage im Bild).

## Fragen und Entscheidungen

| Frage | Entscheidung (Vorschlag) | Begründung |
|---|---|---|
| Was von UMAP verwenden? | **den Graphen aus Schritt 1**, nicht das Bild | im Bild sind nur 27 % der Nachbarn erhalten, und zwischen Zufallsstartwerten stimmen nur 51 % bis 54 % der Bild-Nachbarn überein |
| Eingabe? | **alle 9.089 Gene** | wie im UMAP-Notebook; trennt die Tumortypen am besten (86 % eigener Typ). Unterscheidet sich klar vom PCA-Weg |
| Nachbarzahl? | **15** (`n_neighbors`) | wie im UMAP-Notebook und im PCA-Weg, damit vergleichbar |
| Nachbarsuche? | **exakt**, über `fuzzy_simplicial_set` mit `knn_indices` und `knn_dists` | UMAP sucht ab etwa 4.000 Proben nur näherungsweise und zufallsabhängig; die exakten 15 Nachbarn liegen schon vor (`nachbarn_eingabe.npy`, Abstände neu berechnen) |
| Gewichte? | **die von UMAP**, unverändert | $w_{i \to j} = \exp(-(d_{ij} - \rho_i)/\sigma_i)$ mit dem Abstand $\rho_i$ zum nächsten Nachbarn; jede Probe hat dieselbe Gewichtssumme, dünne Tumortypen sind so genauso fest verbunden wie dichte |
| Symmetrisieren? | **unscharfe Vereinigung** $a + b - ab$ (UMAP-Standard) | Teil des UMAP-Graphen; anders als das Maximum im PCA-Weg |
| Clusterzahl, Zuordnung, Auswertung? | **wie im PCA-Weg** | Eigenlücke und Stabilität, k-Means, dieselben Maße (`02_forschungsfrage.md`) |

## Was wir vergleichen wollen

- **PCA-Weg gegen UMAP-Weg:** ARI zwischen beiden Lösungen und Korrelation ihrer Ko-Clustering-Matrizen. Stimmen die sechs gemischten Cluster überein?
- **Woher ein Unterschied kommt:** Eingabe und Gewichte unterscheiden sich gleichzeitig. Getrennt prüfen mit dem UMAP-Graphen **auf 50 Hauptkomponenten** gegen den $q$-NN-Graphen auf 50 Hauptkomponenten.
- **Kleine Tumortypen:** Bekommen Gallengang, Karzinosarkom oder Hodentumoren durch die UMAP-Gewichte eher eigene Cluster?

## Verworfene Wege

| Weg | Warum nicht |
|---|---|
| $q$-NN-Graph auf dem **UMAP-Bild** (`umap_2d.npy`) | die Inseln im Bild entstehen teilweise erst durch UMAP selbst; stark vom Startwert abhängig. Höchstens als Vergleich |
| UMAP mit **10 Dimensionen** und `min_dist = 0` | Empfehlung der UMAP-Entwickler für Clustering, aber zufallsabhängig und kann Gruppen künstlich trennen. Nur falls der Graph-Weg scheitert |

Das UMAP-Bild bleibt nützlich zur **Darstellung**: Bild nach Cluster statt nach Tumortyp einfärben.

## Offene Fragen

1. Ist der UMAP-Graph zusammenhängend, oder bildet die Leukämie wieder eine eigene Komponente?
2. Liefert die Eigenlücke ein ähnliches $k$ wie im PCA-Weg (29)?
3. Wie stark hängt das Ergebnis vom UMAP-Parameter `local_connectivity` ab (wie viele Nachbarn sicher Gewicht 1 bekommen)?
