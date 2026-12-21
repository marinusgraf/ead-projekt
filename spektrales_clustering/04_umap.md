# Spektrales Clustering mit UMAP

Noch nicht umgesetzt. Grundlagen von UMAP: `umap_erklaerung.md`; UMAP-Bild und Nachbarschaften: `notebooks/umap.ipynb`.

## UMAP und spektrales Clustering Schritt für Schritt

Beide Verfahren beginnen gleich: Sie bauen einen Nachbarschaftsgraphen und berechnen dessen **spektrale Einbettung**.
UMAP nimmt sie nur als **Startpunkt** für ein Bild, spektrales Clustering als **Ergebnis**, auf dem es k-Means rechnet.
Links steht das Verfahren der Folien (so umgesetzt im PCA-Weg), rechts UMAP mit Standardeinstellungen (`umap-learn` 0.6).

| Schritt | spektrales Clustering (Folien) | UMAP | Vergleich |
|---|---|---|---|
| 1. Nachbarn | exakt die $q$ nächsten Nachbarn, $q = 15$ | `n_neighbors` $= 15$, aber der Punkt selbst zählt mit: **14 echte Nachbarn**. Ab etwa 4.000 Punkten nur **näherungsweise** gesucht (NN-Descent), zufallsabhängig | gleiche Idee |
| 2. Gewichte | $\exp\left(-d_{ij}^2 / (2\sigma^2)\right)$, **ein** $\sigma$ für alle | $\exp\left(-\max(0, d_{ij} - \rho_i) / \sigma_i\right)$, je Punkt eigenes $\rho_i$ und $\sigma_i$ | **verschieden** |
| 3. Symmetrisieren | $\max(a, b)$ (Union-Graph) | $a + b - ab$ | ähnlich |
| 4. Laplace-Matrix | $L_{\mathrm{sym}} = I - D^{-1/2} W D^{-1/2}$ | dieselbe | **gleich** |
| 5. Eigenvektoren | die $k$ kleinsten, mit `eigsh` über die größten Eigenwerte von $D^{-1/2} W D^{-1/2}$ | Nummer 2 und 3 (der konstante erste wird verworfen), mit demselben Trick | **gleiche Rechnung**, $k$ statt 2 |
| 6. Rückrechnung | $z = D^{-1/2} u$, damit $U^\top D U = I$ | keine, $u$ direkt | verschieden, für das Bild unwichtig |
| 7. Getrennte Komponenten | jede wird ein eigenes Cluster | jede wird für sich eingebettet und dann nebeneinandergelegt | gleiche Folge |
| 8. Danach | k-Means auf den Zeilen $\to$ Cluster | auf einen festen Bereich skalieren, dann Anziehung und Abstoßung mit stochastischem Gradientenabstieg $\to$ Bild | **verschieden** |

**Schritt 2, die Gewichte, ist der eigentliche Unterschied.**

- **Feste Bandbreite (Folien):** Was „nah“ ist, gilt für alle Punkte gleich. In dichten Gruppen sind die Abstände klein und die Gewichte groß,
  in dünnen Gruppen umgekehrt. Dünne, uneinheitliche Gruppen hängen deshalb schwächer zusammen und werden eher anderen Gruppen zugeschlagen.
- **UMAP:** Der nächste Nachbar bekommt immer Gewicht 1 ($\rho_i$ ist sein Abstand), und $\sigma_i$ wird so gewählt, dass die Gewichte jedes Punktes
  in Summe $\log_2 15 \approx 3{,}9$ ergeben (bei `n_neighbors` $= 15$). Jeder Punkt ist also **gleich stark** verbunden, egal wie dicht seine Umgebung ist.
  Gemessen wird nur, welcher Nachbar **relativ** näher liegt.
- **Folge für den Normalized Cut:** Bei UMAP haben vor dem Symmetrisieren alle Punkte fast denselben Grad. Das Volumen eines Clusters ist dann ungefähr
  proportional zu seiner **Zahl von Punkten**, nicht zur Dichte. Dünne Tumortypen werden nicht mehr benachteiligt; große Typen wiegen dafür entsprechend ihrer Größe.

**Schritt 3, Symmetrisieren:** Beide Regeln behalten jede Kante, die in mindestens einer Richtung besteht. $a + b - ab = 1 - (1 - a)(1 - b)$ liest UMAP als
Wahrscheinlichkeit, dass mindestens eine der beiden Richtungen die Kante trägt. Sie ist nie kleiner als $\max(a, b)$ und verstärkt **gegenseitige** Nachbarschaften.

**Schritte 4 und 5 sind dieselbe Rechnung.** Beide minimieren $\sum w_{ij} (y_i - y_j)^2$ unter einer Normierung, also die Relaxation des Normalized Cut
(`01_verfahren.md`, Abschnitt 4). UMAP behält davon nur zwei Eigenvektoren, weil es ein Bild in der Ebene will. Für 29 Gruppen reichen zwei Koordinaten nicht;
die anschließende Optimierung trennt die Gruppen im Bild deshalb mit Abstoßung, und dabei werden Abstände verzerrt.

**Folgerung:** Spektrales Clustering auf dem UMAP-Graphen heißt: UMAP bis einschließlich Schritt 3 übernehmen, ab Schritt 4 wie in den Folien weiterrechnen
($k$ Eigenvektoren, Rückrechnung, k-Means). Gegenüber dem PCA-Weg ändern sich damit nur **Eingabe** und **Gewichte**.

## Fragen und Entscheidungen

| Frage | Entscheidung (Vorschlag) | Begründung |
|---|---|---|
| Was von UMAP verwenden? | **den Graphen aus Schritt 1**, nicht das Bild | im Bild sind nur 27 % der Nachbarn erhalten, und zwischen Zufallsstartwerten stimmen nur 51 % bis 54 % der Bild-Nachbarn überein |
| Eingabe? | **alle 9.089 Gene** | wie im UMAP-Notebook; trennt die Tumortypen am besten (86 % eigener Typ). Unterscheidet sich klar vom PCA-Weg |
| Nachbarzahl? | **`n_neighbors` = 16**, also 15 echte Nachbarn | UMAP zählt den Punkt selbst mit; so sind es wie im PCA-Weg und in `nachbarn_eingabe.npy` 15 echte Nachbarn |
| Nachbarsuche? | **exakt**, über `fuzzy_simplicial_set` mit `knn_indices` und `knn_dists` | UMAP sucht ab etwa 4.000 Proben nur näherungsweise und zufallsabhängig; die exakten 15 Nachbarn liegen schon vor (`nachbarn_eingabe.npy`). Vorn den Punkt selbst mit Abstand 0 ergänzen, Abstände neu berechnen |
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
