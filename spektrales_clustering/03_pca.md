# Spektrales Clustering nach der Hauptkomponentenanalyse

Umsetzung: `notebooks/spektrales_clustering.ipynb`. Eingabe sind die Scores aus `notebooks/pca.ipynb` (`pca_scores.npy`, $9.720 \times 100$).

## Warum auf Hauptkomponenten?

- **Weniger Rauschen:** Späte Komponenten enthalten vor allem Schwankungen einzelner Proben; auf wenigen Achsen sind die nächsten Nachbarn deutlicher.
- **Schneller:** Die Nachbarsuche kostet $O(n^2 m)$ statt $O(n^2 p)$, mit $m = 50$ statt $p = 9.089$ rund 180-mal weniger.
- **Aber weniger Signal:** Anteil der Nachbarn aus dem eigenen Tumortyp 81 % mit 20, 84 % mit 50, 86 % mit allen Genen (`notebooks/umap.ipynb`, 5.2).

## Fragen und Entscheidungen

| Frage | Entscheidung | Begründung |
|---|---|---|
| Wie viele Hauptkomponenten $m$? | **50** | kein klarer Knick in der erklärten Varianz; 50 erklären 71 %. 20 und 100 noch nicht verglichen |
| Standardisieren? | **nein** | die unterschiedliche Varianz der Achsen ist die Information, welche Richtung wichtig ist |
| Abstandsmaß? | **euklidisch** | wie in PCA- und UMAP-Notebook |
| Welcher Graph? | **Union-$q$-NN-Graph** | Mutual-Graph unbrauchbar: 126 Proben ohne gegenseitigen Nachbarn |
| Nachbarzahl $q$? | **15** | ab $q = 5$ zusammenhängend bis auf die Leukämie; 15 wie bei UMAP. $q = 10$ und 30 ändern kaum etwas (ARI 0,96 und 0,97) |
| Gewichte? | **Gauß, feste Bandbreite** $\sigma$ = Median der Abstände zum 15. Nachbarn ($\sigma \approx 65$) | Faustregel der Folien; lokale Bandbreite als Vergleich (ARI 0,96) |
| Wie viele Eigenvektoren berechnen? | **60** mit `eigsh` | genug, um die Eigenlücke bis $k = 50$ anzusehen |
| Clusterzahl $k$? | **29** | größte Eigenlücke ($\lambda_{29} \approx 0{,}029$, $\lambda_{30} \approx 0{,}042$) und eine der stabilsten Lösungen (ARI 0,965 über Teilstichproben) |
| Zuordnung? | **k-Means** auf den Zeilen von $U$, 20 Startversuche | Algorithmus der Folien; Startwerte ändern nichts (ARI 1,00) |

## Ergebnis (Kurzfassung)

- **Getrennte Komponente:** Die akute myeloische Leukämie (173 Proben) ist mit keiner anderen Probe verbunden, auch nicht mit $q = 30$.
- **Sechs gemischte Cluster:** Dick- und Mastdarm; Magen, Bauchspeicheldrüse und Speiseröhren-Adenokarzinom; die Plattenepithelkarzinome (Kopf-Hals, Lunge, Speiseröhre, Gebärmutterhals, ein Drittel der Harnblase);
  Leber mit intrahepatischem Gallengang; Glioblastom mit einem Teil der niedriggradigen Gliome; Endometrium mit Karzinosarkom.
- **Rangfolge (Ko-Clustering):** Dick- mit Mastdarm und Magen mit Speiseröhre (genauer: deren Adenokarzinome) bleiben auch bei 45 Clustern zusammen.
- **Geteilte Tumortypen:** Brustkrebs (Östrogenrezeptor), Schilddrüse, Sarkom, Speiseröhre folgen Untertypen; Magen, Harnblase und niedriggradiges Gliom bleiben unerklärt. Keine Teilung folgt einem Batch-Effekt.
- **Nicht als Ähnlichkeit deuten:** Hodentumoren und Karzinosarkome im Plattenepithel-Cluster haben kaum Plattenepithel-Nachbarn (0,7 % bzw. 2,3 %).
- **Rechenaufwand:** Graph 1,7 statt 756 Megabyte; Eigenvektoren etwa 0,1 statt etwa 20 Sekunden.

## Offene Fragen

1. Ändern sich die gemischten Cluster mit **20 oder 100** Hauptkomponenten? Bleibt die Bauchspeicheldrüse beim Magen?
2. **Gruppengrößen:** Ist die Teilung des Brustkrebses und das Zuschlagen kleiner Typen ein Effekt von Normalized Cut? Vergleich mit `max_pro_typ` (Aufbereitung mit höchstens gleich vielen Proben je Typ).
3. Bekommen Hodentumoren und Karzinosarkom mit **mehr Eigenvektoren** oder `cluster_qr` eigene Cluster?
4. Passen die unerklärten Teilungen (Magen, Harnblase, niedriggradiges Gliom) zu **molekularen Untertypen**? Dafür fehlen Angaben in unseren Metadaten.
