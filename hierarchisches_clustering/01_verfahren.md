# Hierarchisches Clustering: das Verfahren

Allgemeine Erklärung, unabhängig von unseren Daten. Grundlage sind die Folien des Kurses (Kapitel 6).
Die Datenpunkte heißen $x_1, \dots, x_n$, ihr Abstand $d(x_i, x_j)$ (meist euklidisch), die Zahl der Cluster $k$.

## 1. Die Idee

k-Means und spektrales Clustering liefern **eine** Einteilung für ein vorgegebenes $k$.
Hierarchisches Clustering liefert eine **ganze Folge** von Einteilungen, von $n$ einzelnen Punkten bis zu einer einzigen Gruppe,
und zwar **verschachtelt**: Die Einteilung in $k$ Cluster entsteht aus der in $k + 1$ Clustern durch genau eine Verschmelzung.

Meist rechnet man **agglomerativ** (von unten nach oben, „zusammenfügend“). Die umgekehrte, **divisive** Richtung (eine Gruppe schrittweise teilen) ist seltener, weil es für jede Teilung sehr viele Möglichkeiten gibt.

## 2. Der Algorithmus

1. **Start:** Jeder Punkt ist ein eigenes Cluster.
2. **Verschmelzen:** Suche die zwei Cluster $A$ und $B$ mit dem kleinsten Abstand $D(A, B)$ und fasse sie zusammen.
3. **Aktualisieren:** Berechne die Abstände des neuen Clusters $A \cup B$ zu allen übrigen Clustern.
4. Wiederhole 2 und 3, bis nur noch ein Cluster übrig ist: insgesamt $n - 1$ Verschmelzungen.

Jede Verschmelzung wird mit ihrer **Höhe** $D(A, B)$ gespeichert. Daraus entsteht ein Baum, das **Dendrogramm**:
Die Blätter sind die Punkte, jede Verzweigung ist eine Verschmelzung, ihre Höhe sagt, wie unähnlich die beiden Teile waren.

**$k$ Cluster** erhält man, indem man den Baum auf einer Höhe waagerecht durchschneidet; jeder Ast unterhalb des Schnitts ist ein Cluster.

## 3. Die Linkage: der Abstand zweier Cluster

Der Abstand zwischen **Punkten** ist gegeben. Für **Cluster** muss man festlegen, was „Abstand“ heißt. Diese Regel heißt **Linkage** und bestimmt das Ergebnis stark.

| Linkage | $D(A, B)$ | Wirkung |
|---|---|---|
| **Single** | $\min_{a \in A, b \in B} d(a, b)$ | ein einziges nahes Paar genügt. Findet langgezogene Formen, neigt aber zu **Ketten**: Über Brücken aus wenigen Punkten verschmilzt alles |
| **Complete** | $\max_{a \in A, b \in B} d(a, b)$ | alle Paare müssen nah sein. Kompakte Gruppen mit ähnlichem Durchmesser |
| **Average** | $\frac{1}{\lvert A \rvert \lvert B \rvert} \sum_{a \in A} \sum_{b \in B} d(a, b)$ | mittlerer Abstand aller Paare. Kompromiss; funktioniert mit jedem Abstandsmaß |
| **Ward** | $\frac{\lvert A \rvert \lvert B \rvert}{\lvert A \rvert + \lvert B \rvert} \lVert \mu_A - \mu_B \rVert^2$ | Zuwachs der Fehlerquadratsumme beim Verschmelzen (Abschnitt 4). Kompakte, eher gleich große Gruppen |

Dabei ist $\mu_A$ der Mittelpunkt von $A$ und $\lvert A \rvert$ die Zahl seiner Punkte.

**Aktualisieren ohne Neuberechnung:** Alle vier Regeln lassen sich aus den alten Abständen fortschreiben (Formel von Lance und Williams). Für einen Cluster $C$ gilt zum Beispiel

$$
D_{\text{single}}(A \cup B, C) = \min\left(D(A, C), D(B, C)\right), \qquad
D_{\text{average}}(A \cup B, C) = \frac{\lvert A \rvert D(A, C) + \lvert B \rvert D(B, C)}{\lvert A \rvert + \lvert B \rvert} .
$$

## 4. Ward im Detail

Die **Fehlerquadratsumme** (SSE, *Sum of Squared Errors*) einer Einteilung misst, wie weit die Punkte von ihren Cluster-Mittelpunkten entfernt sind:

$$
\mathrm{SSE} = \sum_{\text{Cluster } C} \sum_{x \in C} \lVert x - \mu_C \rVert^2 .
$$

Am Anfang (jeder Punkt allein) ist sie 0, und jede Verschmelzung erhöht sie. Verschmilzt man $A$ und $B$, wächst sie um genau

$$
\Delta(A, B) = \frac{\lvert A \rvert \lvert B \rvert}{\lvert A \rvert + \lvert B \rvert} \lVert \mu_A - \mu_B \rVert^2 .
$$

Ward verschmilzt immer das Paar mit dem **kleinsten Zuwachs**. Es verfolgt also schrittweise dasselbe Ziel wie k-Means und hat dieselben Eigenschaften:
kompakte, runde Gruppen und eine Neigung zu **ähnlich großen** Clustern (der Faktor $\lvert A \rvert \lvert B \rvert / (\lvert A \rvert + \lvert B \rvert)$ macht das Verschmelzen zweier großer Gruppen teuer, das Anhängen kleiner Gruppen billig).
Ward braucht **euklidische** Abstände, weil Mittelpunkte und SSE nur dort zusammenpassen.

## 5. Ein kleines Beispiel

Fünf Punkte auf einer Linie: $0, 1, 3, 7, 8$. Single Linkage:

| Schritt | verschmolzen | Höhe | Cluster danach |
|---|---|---|---|
| 1 | $\lbrace 0 \rbrace$, $\lbrace 1 \rbrace$ | 1 | $\lbrace 0, 1 \rbrace$, $\lbrace 3 \rbrace$, $\lbrace 7 \rbrace$, $\lbrace 8 \rbrace$ |
| 2 | $\lbrace 7 \rbrace$, $\lbrace 8 \rbrace$ | 1 | $\lbrace 0, 1 \rbrace$, $\lbrace 3 \rbrace$, $\lbrace 7, 8 \rbrace$ |
| 3 | $\lbrace 0, 1 \rbrace$, $\lbrace 3 \rbrace$ | 2 | $\lbrace 0, 1, 3 \rbrace$, $\lbrace 7, 8 \rbrace$ |
| 4 | $\lbrace 0, 1, 3 \rbrace$, $\lbrace 7, 8 \rbrace$ | 4 | ein Cluster |

Der große Sprung der Höhe von 2 auf 4 vor dem letzten Schritt zeigt: **zwei** Gruppen. Mit Complete Linkage wäre Schritt 3 erst bei Höhe 3 (Abstand von 0 zu 3), der letzte bei Höhe 8.

## 6. Wie viele Cluster?

- **Höhensprung:** Steigt die Verschmelzungshöhe beim Schritt von $k$ auf $k - 1$ Cluster deutlich an, wurden zwei klar getrennte Gruppen vereinigt; $k$ ist dann ein guter Schnitt.
  Das entspricht der Eigenlücke beim spektralen Clustering. Bei echten Daten ist der Sprung oft unscharf.
- **Stabilität** (Kapitel 6): Baum auf zwei zufälligen Teilstichproben (je 80 %) berechnen, beide bei $k$ schneiden und auf den gemeinsamen Punkten mit dem bereinigten Rand-Index (ARI, *Adjusted Rand Index*) vergleichen.
- **Kophenetische Korrelation:** Korrelation zwischen den ursprünglichen Abständen $d(x_i, x_j)$ und der Höhe, auf der $x_i$ und $x_j$ im Baum zusammenkommen.
  Sie misst, wie gut der Baum die Abstände wiedergibt (1 = perfekt), und hilft beim Vergleich von Linkage-Regeln.

Wie bei jedem unüberwachten Verfahren gilt: $k$ und die Linkage nicht mit den Klassen einstellen, mit denen man das Ergebnis danach bewertet.

## 7. Eigenschaften

- **Keine Rücknahme:** Eine Verschmelzung bleibt bestehen. Ein früher Fehler zieht sich durch den ganzen Baum; anders als k-Means verbessert das Verfahren nichts nachträglich.
- **Kein Zufall:** Gleiche Daten ergeben denselben Baum (bis auf Gleichstände).
- **Alle $k$ auf einmal:** Ein Lauf liefert die Einteilungen für jedes $k$, und sie sind verschachtelt.
- **Ausreißer:** Average und Complete Linkage hängen einzelne, weit entfernte Punkte erst ganz spät an. Schneidet man bei mittlerem $k$, werden sie zu eigenen Mini-Clustern.

## 8. Rechenaufwand

$n$ Punkte, $p$ Merkmale.

| | Zeit | Speicher |
|---|---|---|
| Abstandsmatrix | $O(n^2 p)$ | $O(n^2)$, alle $n(n-1)/2$ Paare |
| naiv: in jedem der $n - 1$ Schritte das nächste Paar suchen | $O(n^3)$ | $O(n^2)$ |
| Nächste-Nachbarn-Kette (Ward, Average, Complete) | $O(n^2)$ | $O(n^2)$ |
| Single Linkage über einen minimalen Spannbaum | $O(n^2)$ | $O(n)$ möglich |

Der **Speicher** für die Abstandsmatrix ist die eigentliche Grenze: Er wächst quadratisch mit $n$. Bei $n = 10.000$ sind es rund 50 Millionen Paare, als 64-Bit-Zahlen etwa 400 Megabyte;
bei $n = 100.000$ wären es 40 Gigabyte. Verfahren auf einem dünn besetzten Nachbarschaftsgraphen (wie spektrales Clustering) kommen dagegen mit $O(nq)$ Speicher aus.

## Literatur

- J. H. Ward (1963): *Hierarchical Grouping to Optimize an Objective Function.* Journal of the American Statistical Association 58, 236–244.
- G. N. Lance, W. T. Williams (1967): *A General Theory of Classificatory Sorting Strategies.* The Computer Journal 9, 373–380.
- D. Müllner (2011): *Modern Hierarchical, Agglomerative Clustering Algorithms.* arXiv:1109.2378.
