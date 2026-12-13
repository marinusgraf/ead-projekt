# Spektrales Clustering: Wie das Verfahren funktioniert und wie wir es einsetzen

Dieses Dokument erklärt spektrales Clustering zuerst **allgemein** (Teil 1) und dann, **wie wir es auf unsere Daten anwenden**:
nach der Hauptkomponentenanalyse (PCA, *Principal Component Analysis*) und mit UMAP (*Uniform Manifold Approximation and Projection*) (Teil 2).
Die Daten sind die aufbereitete Matrix aus `notebook_aufbereitung.ipynb`: 9.720 Primärtumoren × 9.089 Gene, logarithmiert und zentriert.
**Forschungsfrage:** Welche Tumortypen ähneln sich in ihrer Genexpression?

Wie die spektrale Einbettung funktioniert, erklärt `umap_erklaerung.md`, Abschnitt 3, mit einem Zahlenbeispiel. Hier wird darauf aufgebaut.

---

# Teil 1: Das Verfahren allgemein

## 1. Die Idee

Ein **Clustering** teilt die Proben in Gruppen auf, sodass Proben innerhalb einer Gruppe ähnlich und Proben verschiedener Gruppen unähnlich sind.
Dabei kommt keine Angabe über die Tumortypen zum Einsatz; die Gruppen entstehen nur aus den Daten. Erst danach vergleichen wir sie mit den Tumortypen.

Das bekannteste Verfahren, **k-Means**, sucht $k$ Mittelpunkte und ordnet jede Probe dem nächsten zu. Es findet dadurch nur **runde, ähnlich große Gruppen**,
die durch gerade Grenzen getrennt sind. Langgezogene, gebogene oder ineinander verschachtelte Gruppen trennt es falsch.

Spektrales Clustering geht anders vor. Es fragt nicht „Wo liegt der Mittelpunkt?“, sondern **„Wer ist mit wem verbunden?“**:

1. Aus den Daten wird ein **Ähnlichkeitsgraph** gebaut: Jede Probe ist ein Knoten, ähnliche Proben sind durch Kanten verbunden (Abschnitt 2).
2. Der Graph wird so in $k$ Teile **geschnitten**, dass möglichst wenig Kantengewicht durchtrennt wird (Abschnitt 3).
3. Dieses Schnittproblem ist exakt nicht effizient lösbar. Eine **Näherung** führt auf die Eigenvektoren der Laplace-Matrix (Abschnitt 4).
4. In den Koordinaten dieser Eigenvektoren liegen die Gruppen so deutlich getrennt, dass **k-Means** sie dort leicht findet (Abschnitt 5).

| | k-Means | spektrales Clustering |
|---|---|---|
| Grundlage | Abstände zu Mittelpunkten | Nachbarschaftsgraph |
| Form der Gruppen | rund (konvex), ähnlich groß | beliebig, solange sie innen zusammenhängen |
| zusätzliche Parameter | Clusterzahl $k$ | Clusterzahl $k$, Aufbau des Graphen (Nachbarzahl, Gewichte) |
| Rechenaufwand | gering | Graph und Eigenvektoren (Abschnitt 7) |

Der Name kommt vom **Spektrum** einer Matrix, der Menge ihrer Eigenwerte.

## 2. Schritt 1: Der Ähnlichkeitsgraph

Gegeben sind $n$ Proben $x_1, \dots, x_n$ und ein Abstandsmaß $d_{ij}$ (bei uns euklidisch). Gesucht ist eine symmetrische **Gewichtsmatrix** $W$ ($n \times n$)
mit $w_{ij} \ge 0$: groß für ähnliche Proben, 0 ohne Kante. Drei übliche Varianten:

| Graph | Kanten | Vorteil | Nachteil |
|---|---|---|---|
| **vollständiger Graph** mit Gauß-Gewichten | alle Paare, $w_{ij} = \exp\!\left(-d_{ij}^2 / (2\sigma^2)\right)$ | einfach | $n^2$ Einträge; Ergebnis hängt stark von der Bandbreite $\sigma$ ab |
| **$\varepsilon$-Graph** | Paare mit $d_{ij} < \varepsilon$ | dünn besetzt | ein $\varepsilon$ passt nicht für dichte und dünne Gruppen zugleich |
| **$k$-Nächste-Nachbarn-Graph** ($k$-NN) | jede Probe mit ihren $k$ nächsten Nachbarn | dünn besetzt, passt sich der Dichte an | Wahl von $k$; muss symmetrisiert werden |

In der Praxis ist der **$k$-NN-Graph** der Standard. Zwei Details:

- **Gewichte:** Entweder alle Kanten mit Gewicht 1 (*connectivity*) oder Gauß-Gewichte mit **lokaler Bandbreite**
  $w_{ij} = \exp\!\left(-d_{ij}^2 / (\sigma_i \sigma_j)\right)$, wobei $\sigma_i$ der Abstand von Probe $i$ zu ihrem 7. Nachbarn ist (*self-tuning*, Zelnik-Manor und Perona, 2004).
  Wie bei UMAP (`umap_erklaerung.md`, Abschnitt 2.3) gleicht das Dichteunterschiede zwischen Gruppen aus.
- **Symmetrisieren:** A kann B als Nachbarn haben, ohne dass B auch A hat. Üblich ist $W = \tfrac{1}{2}(A + A^\top)$ (scikit-learn),
  $\max(A, A^\top)$ oder die unscharfe Vereinigung von UMAP, $a + b - ab$.

Der Graph ist der wichtigste Teil des Verfahrens: **Was im Graphen nicht verbunden ist, kann nicht im selben Cluster landen**, und was stark verbunden ist, kaum getrennt.

## 3. Schritt 2: Clustering als Graphschnitt

Teilt man die Knoten in Gruppen $A_1, \dots, A_k$, so ist das durchtrennte Kantengewicht

$$
\operatorname{cut}(A, \bar A) = \sum_{i \in A,\ j \notin A} w_{ij}.
$$

Den Schnitt einfach zu minimieren, funktioniert nicht: Am billigsten ist es meist, **eine einzelne Probe** abzuschneiden.
Deshalb wird der Schnitt ins Verhältnis zur Größe der Gruppe gesetzt. Am verbreitetsten ist der **normalisierte Schnitt** (*Normalized Cut*, Shi und Malik, 2000):

$$
\operatorname{Ncut}(A_1, \dots, A_k) = \sum_{l=1}^{k} \frac{\operatorname{cut}(A_l, \bar A_l)}{\operatorname{vol}(A_l)}, \qquad \operatorname{vol}(A) = \sum_{i \in A} d_i ,
$$

mit dem **Grad** $d_i = \sum_j w_{ij}$ (Summe der Kantengewichte von Probe $i$). Ein Cluster ist gut, wenn wenig Gewicht **hinaus** und viel Gewicht **innerhalb** liegt.

Das Problem hat einen Haken: Die beste Aufteilung nach Ncut zu finden ist **NP-schwer**. Man müsste im Prinzip alle $k^n$ Zuordnungen durchprobieren.

## 4. Schritt 3: Die Näherung über Eigenvektoren

### 4.1 Die Laplace-Matrix

Mit der Gradmatrix $D = \operatorname{diag}(d_1, \dots, d_n)$ ist die **Laplace-Matrix** $L = D - W$. Für jeden Vektor $y$ gilt (Herleitung in `umap_erklaerung.md`, 3.2)

$$
y^\top L \, y = \frac{1}{2} \sum_{i,j} w_{ij} (y_i - y_j)^2 .
$$

Ist $y$ ein **Indikatorvektor** einer Gruppe (konstant innerhalb, anderer Wert außerhalb), zählt die Summe genau die durchtrennten Kanten.
Mit passender Skalierung ist $y^\top L y / y^\top D y$ gleich dem Ncut-Wert.

### 4.2 Die Relaxation

Der Trick: Man erlaubt $y$ statt weniger fester Werte **beliebige reelle Zahlen** („Relaxation“). Dann ist das Problem leicht:
Unter den Nebenbedingungen aus `umap_erklaerung.md`, 3.3, wird $y^\top L y$ von den Eigenvektoren des verallgemeinerten Eigenwertproblems

$$
L \, u = \lambda \, D \, u
$$

zu den **kleinsten Eigenwerten** minimiert. Für $k$ Cluster nimmt man die $k$ Eigenvektoren $u_1, \dots, u_k$ zu den $k$ kleinsten Eigenwerten.

Je nach Normierung gibt es drei Varianten der Laplace-Matrix; sie liefern dieselbe Information, unterscheiden sich aber im Detail:

| Laplace-Matrix | Formel | Verfahren |
|---|---|---|
| unnormalisiert | $L = D - W$ | entspricht *RatioCut* (Größe = Anzahl Knoten); bei ungleichen Gruppen schlechter |
| Random-Walk | $L_{\mathrm{rw}} = D^{-1} L = I - D^{-1} W$ | Shi und Malik (2000); gleiche Eigenvektoren wie $L u = \lambda D u$ |
| symmetrisch | $L_{\mathrm{sym}} = D^{-1/2} L D^{-1/2} = I - D^{-1/2} W D^{-1/2}$ | Ng, Jordan und Weiss (2002); symmetrisch, deshalb numerisch angenehm |

Empfohlen sind die **normalisierten** Varianten (von Luxburg, 2007), weil sie wie Ncut die Größe der Gruppen über das Kantengewicht messen.

### 4.3 Was die Eigenwerte verraten

- Der kleinste Eigenwert ist immer $\lambda_1 = 0$ (Eigenvektor konstant).
- **Zerfällt der Graph in $c$ getrennte Teile**, ist der Eigenwert 0 genau $c$-fach, und die Eigenvektoren sind die Indikatorvektoren dieser Teile.
  Dann ist das Clustering exakt.
- Sind Gruppen nur **schwach** miteinander verbunden, liegen die Eigenwerte nahe 0, und die Eigenvektoren sind innerhalb jeder Gruppe **fast** konstant.

### 4.4 Ein kleines Beispiel

Sechs Proben in zwei Dreiecken: A, B, C untereinander verbunden (Gewicht 1), ebenso D, E, F; dazu eine schwache Brücke C–D (Gewicht 0,1).

| | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Grad $d_i$ | 2 | 2 | 2,1 | 2,1 | 2 | 2 |
| Eigenvektor 1 ($\lambda_1 = 0$) | −0,29 | −0,29 | −0,29 | −0,29 | −0,29 | −0,29 |
| Eigenvektor 2 ($\lambda_2 = 0{,}031$) | 0,29 | 0,29 | 0,27 | −0,27 | −0,29 | −0,29 |
| Eigenvektor 3 ($\lambda_3 = 1{,}45$) | −0,21 | −0,21 | 0,40 | 0,40 | −0,21 | −0,21 |

- Eigenvektor 2 (der **Fiedler-Vektor**) ist im einen Dreieck positiv, im anderen negativ: Er schneidet genau die schwache Brücke durch.
- $\lambda_2 = 0{,}031$ liegt nahe am Ncut-Wert dieses Schnitts, $0{,}1/6{,}1 + 0{,}1/6{,}1 \approx 0{,}033$.
- Zwischen $\lambda_2 = 0{,}031$ und $\lambda_3 = 1{,}45$ liegt eine große **Lücke**: Der Graph hat zwei Gruppen (siehe Abschnitt 6).
- Eigenvektor 3 trennt nichts Sinnvolles mehr; er hebt nur die Brückenknoten C und D hervor.

## 5. Schritt 4: Von den Eigenvektoren zu Clustern

Die $k$ Eigenvektoren bilden eine Matrix $U$ ($n \times k$). **Jede Zeile** ist eine neue Koordinate der Probe im $\mathbb{R}^k$, die **spektrale Einbettung**.
Dort liegen die Proben einer Gruppe fast auf einem Punkt; die Gruppen zu finden ist leicht:

- **k-Means auf den Zeilen von $U$** (Standard). Bei $L_{\mathrm{sym}}$ werden die Zeilen vorher auf Länge 1 normiert (Ng, Jordan und Weiss).
- Alternativen ohne Zufall: `discretize` (Yu und Shi, 2003) oder `cluster_qr` (Damle und andere, 2019), beide in scikit-learn.

**Gesamtablauf:**

1. $k$-NN-Graph mit Gewichten bauen, symmetrisieren → $W$
2. Grade $d_i$ und normalisierte Laplace-Matrix berechnen
3. die $k$ Eigenvektoren zu den kleinsten Eigenwerten berechnen → $U$
4. Zeilen von $U$ normieren, k-Means mit $k$ Clustern → Cluster

## 6. Wie viele Cluster?

Die Clusterzahl $k$ muss vorgegeben werden. Anhaltspunkte:

- **Eigenlücke** (*eigengap*): Man sortiert die Eigenwerte $\lambda_1 \le \lambda_2 \le \dots$ und sucht den ersten großen Sprung. Liegt er zwischen $\lambda_k$ und $\lambda_{k+1}$,
  hat der Graph etwa $k$ gut getrennte Gruppen (im Beispiel: Sprung nach $\lambda_2$, also $k = 2$). Bei echten Daten ist die Lücke oft unscharf.
- **Vorwissen:** Bei uns gibt es 33 Tumortypen. Wir erwarten aber **weniger** trennbare Gruppen, weil sich manche Typen kaum unterscheiden (Dick- und Mastdarm), und **mehr**, weil manche Typen in Untertypen zerfallen (Speiseröhre, Gebärmutterhals, Brust).
- **Stabilität:** Ein $k$, bei dem sich die Cluster über verschiedene Zufallsstartwerte und Teilstichproben kaum ändern, ist glaubwürdiger.

## 7. Rechenaufwand

Für den Kurs *Effiziente Algorithmen* ist das der wichtigste Abschnitt: Naiv umgesetzt ist spektrales Clustering teuer, mit dünn besetzten Matrizen nicht.
$n$ ist die Zahl der Proben, $p$ die Zahl der Merkmale (Gene oder Hauptkomponenten), $k_{\mathrm{NN}}$ die Zahl der Nachbarn, $k$ die Zahl der Cluster.

| Schritt | naiv | effizient |
|---|---|---|
| Abstände / Nachbarsuche | alle Paare: $O(n^2 p)$ Zeit, $O(n^2)$ Speicher | blockweise (Speicher $O(n \cdot \text{Block})$), Ergebnis nur $n \cdot k_{\mathrm{NN}}$ Einträge; näherungsweise Suche (NN-Descent, `pynndescent`) etwa $O(n^{1{,}14})$ |
| Graph $W$ | dicht, $n^2$ Einträge | dünn besetzt, höchstens $2 n k_{\mathrm{NN}}$ Einträge |
| Eigenvektoren | volle Eigenzerlegung, $O(n^3)$ | nur die $k$ gesuchten, iterativ (Lanczos-Verfahren, `scipy.sparse.linalg.eigsh`): pro Schritt eine Matrix-Vektor-Multiplikation, $O(n k_{\mathrm{NN}})$ |
| k-Means | $O(n k^2)$ pro Iteration | – |

**Ein Trick für die Eigenvektoren:** Die kleinsten Eigenwerte von $L_{\mathrm{sym}} = I - M$ mit $M = D^{-1/2} W D^{-1/2}$ gehören zu den **größten** Eigenwerten von $M$.
Iterative Löser finden große Eigenwerte schnell und kleine nur langsam; man rechnet deshalb mit `eigsh(M, k, which="LA")` statt mit $L_{\mathrm{sym}}$.

**Bei uns** ($n = 9.720$): Eine dichte Matrix aller Paare hätte 94,5 Millionen Einträge (380 Megabyte als 32-Bit-Gleitkommazahlen), eine volle Eigenzerlegung bräuchte Minuten.
Ein $k$-NN-Graph mit 15 Nachbarn hat höchstens 291.600 Einträge, die 40 kleinsten Eigenvektoren sind in Sekunden berechnet.
Am teuersten ist die exakte Nachbarsuche in allen 9.089 Genen (etwa $n^2 p \approx 8{,}6 \cdot 10^{11}$ Rechenoperationen); auf 50 Hauptkomponenten ist sie rund 180-mal billiger.

## 8. Fallstricke

- **Getrennte Teile im Graphen:** Ist eine Gruppe mit nichts anderem verbunden, bildet sie automatisch einen eigenen Cluster und „verbraucht“ einen der $k$ Eigenvektoren.
  Bei uns ist das für sehr eigenständige Tumortypen wie die akute myeloische Leukämie (LAML) gut möglich. Vorher die Zusammenhangskomponenten zählen (`scipy.sparse.csgraph.connected_components`).
- **Ungleiche Gruppengrößen:** Ncut bevorzugt Schnitte mit ähnlichem Volumen. Große Tumortypen (Brustkrebs, über 1.000 Proben) können geteilt, kleine (Gallengang, Lymphom, unter 50) einem Nachbarn zugeschlagen werden.
- **Nachbarzahl $k_{\mathrm{NN}}$:** Zu klein → der Graph zerfällt in viele kleine Teile. Zu groß → Kanten zwischen Gruppen, Gruppen verschmelzen.
- **Zufall:** Der k-Means-Schritt und die näherungsweise Nachbarsuche hängen vom Zufallsstartwert ab; immer `random_state` setzen und mit mehreren Startwerten vergleichen.
- **Kein Bezug zu Genen:** Die Eigenvektoren sind Koordinaten der Proben, keine Gen-Achsen. Was ein Cluster biologisch bedeutet, muss man danach eigens prüfen (zum Beispiel mittlere Expression je Cluster).

---

# Teil 2: Anwendung auf unsere Daten

## 9. Ausgangslage

Spektrales Clustering braucht nur einen **Graphen**. Die Dimensionsreduktion entscheidet, **in welchem Raum** wir die Nachbarn suchen und wie die Kanten gewichtet werden.
Zur Verfügung stehen (alle in `data/pancanatlas/`, Zeilen in der Reihenfolge von `aufbereitet_proben.csv`):

| Datei | Inhalt | von |
|---|---|---|
| `aufbereitet_matrix.npy` | 9.720 × 9.089, alle ausgewählten Gene | `notebook_aufbereitung.ipynb` |
| `pca_scores.npy` | 9.720 × 100, Hauptkomponenten | `notebook_pca.ipynb` |
| `umap_2d.npy` | 9.720 × 2, UMAP-Bild | `notebook_umap.ipynb` |
| `nachbarn_eingabe.npy` | 15 nächste Nachbarn jeder Probe in allen Genen (exakt) | `notebook_umap.ipynb` |

**Was wir wissen wollen:** Stimmen die Cluster mit den Tumortypen überein? Landen die ähnlichen Paare aus `notebook_umap.ipynb` (Dick- und Mastdarm, die beiden Hirntumoren,
die Plattenepithelkarzinome, Gallengang und Leber, …) in gemeinsamen Clustern? Findet das Verfahren die Untertypen (Speiseröhre, Gebärmutterhals, Brust) von selbst?

**Wie wir messen** (für beide Wege gleich):

- **Kreuztabelle** Cluster × Tumortyp: welcher Tumortyp in welchem Cluster landet; die eigentliche Antwort auf die Forschungsfrage.
- **Bereinigter Rand-Index** (ARI, *Adjusted Rand Index*): Anteil der Probenpaare, die Clustering und Tumortyp gleich behandeln (beide im selben oder beide in verschiedenen Gruppen),
  so korrigiert, dass eine zufällige Aufteilung 0 ergibt; 1 heißt identisch.
- **Normalisierte Transinformation** (NMI, *Normalized Mutual Information*): wie viel die Clusterzuordnung über den Tumortyp verrät, zwischen 0 und 1; weniger empfindlich gegen ungleiche Clustergrößen als der ARI.
- **Kontrolle der Störgrößen:** Cluster, die quer zu den Tumortypen liegen oder einen Tumortyp teilen, zuerst nach Platte, Sequenzierzentrum und Sequenziergerät einfärben (`notebook_aufbereitung.ipynb`, Abschnitte 7 und 8).

## 10. Spektrales Clustering nach der Hauptkomponentenanalyse

### 10.1 Warum auf Hauptkomponenten?

Die Hauptkomponenten sind eine **Drehung** der Daten; die ersten $m$ behalten die Richtungen mit der größten Varianz. Für den Graphen hat das drei Folgen:

1. **Weniger Rauschen:** Die späten Komponenten enthalten vor allem Schwankungen einzelner Proben. In sehr vielen Dimensionen werden außerdem alle Abstände ähnlich groß
   („Fluch der Dimensionalität“); auf wenigen Komponenten sind die nächsten Nachbarn deutlicher.
2. **Schneller:** Die Nachbarsuche kostet $O(n^2 m)$ statt $O(n^2 p)$; mit $m = 50$ statt $p = 9.089$ rund 180-mal weniger.
3. **Weniger Batch-Effekt, aber auch weniger Signal:** Ab etwa Hauptkomponente 7 tragen die Achsen einen kleinen Plattenanteil (`notebook_aufbereitung.ipynb`, Abschnitt 7).
   Allerdings trennen in unseren Daten mehr Dimensionen die Tumortypen etwas besser: 81 % Nachbarn vom gleichen Tumortyp mit 20 Hauptkomponenten, 84 % mit 50, 86 % mit allen Genen
   (`notebook_umap.ipynb`, Abschnitt 5.2). Die Wahl von $m$ ist also ein Abwägen und sollte verglichen werden.

Die euklidischen Abstände auf **allen** Hauptkomponenten sind genau die Abstände in allen Genen (Drehung). Mit $m = 50$ bleiben 71 % der Varianz,
mit $m = 100$ entsprechend mehr; die Nachbarschaften ändern sich dabei nur wenig.

### 10.2 Ablauf

1. **Eingabe:** `Z = np.load("data/pancanatlas/pca_scores.npy")[:, :m]` mit $m = 50$ als Standard, 20 und 100 als Vergleich.
   Nicht standardisieren: Die Varianz der Komponenten ist gerade die Information, welche Richtung wichtig ist.
2. **Graph:** $k$-NN-Graph mit $k_{\mathrm{NN}} = 15$ (wie im UMAP-Notebook), euklidisch, Gauß-Gewichte mit lokaler Bandbreite (Abschnitt 2), symmetrisiert.
   Bei $n = 9.720$ und $m = 50$ wäre auch der **vollständige** Graph mit Gauß-Gewichten machbar (380 Megabyte) und ein lehrreicher Vergleich für den Rechenaufwand.
3. **Eigenvektoren:** normalisierte Laplace-Matrix, die kleinsten 40 bis 60 Eigenwerte berechnen und die Eigenlücke ansehen.
4. **Cluster:** k-Means auf den normierten Eigenvektoren, $k$ aus der Eigenlücke und $k = 33$ (Zahl der Tumortypen) zum Vergleich.

Eigene Umsetzung, durchgehend mit dünn besetzten Matrizen:

```python
import numpy as np
from scipy.sparse import csgraph, diags
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import KMeans

Z = np.load(DATA_DIR / "pca_scores.npy")[:, :50]

# Graph: 15 nächste Nachbarn, Gauß-Gewichte mit lokaler Bandbreite (Abstand zum 7. Nachbarn)
A = kneighbors_graph(Z, n_neighbors=15, mode="distance").tocoo()
abst = A.data.reshape(len(Z), 15)                                    # Abstände je Probe (eine Zeile pro Probe)
sigma = np.sort(abst, axis=1)[:, 6]                                  # Abstand zum 7. Nachbarn
A.data = np.exp(-A.data**2 / (sigma[A.row] * sigma[A.col]))
W = A.maximum(A.T).tocsr()                                           # symmetrisieren

print("Zusammenhangskomponenten:", csgraph.connected_components(W)[0])

d = np.asarray(W.sum(axis=1)).ravel()
M = diags(1 / np.sqrt(d)) @ W @ diags(1 / np.sqrt(d))               # L_sym = I − M
ew, U = eigsh(M, k=60, which="LA")                                   # größte Eigenwerte von M = kleinste von L_sym
ew, U = 1 - ew[::-1], U[:, ::-1]                                     # aufsteigend als Eigenwerte von L_sym

k = 33
T = U[:, :k] / np.linalg.norm(U[:, :k], axis=1, keepdims=True)      # Zeilen auf Länge 1 (Ng, Jordan, Weiss)
cluster = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(T)
```

Kürzer, aber mit weniger Einblick, geht es mit scikit-learn:

```python
from sklearn.cluster import SpectralClustering
cluster = SpectralClustering(n_clusters=33, affinity="nearest_neighbors", n_neighbors=15,
                             assign_labels="cluster_qr", random_state=0).fit_predict(Z)
```

(`affinity="nearest_neighbors"` verwendet Kantengewicht 1 und symmetrisiert mit $\tfrac12(A + A^\top)$; eigene Gewichte gehen über `affinity="precomputed"` und `fit_predict(W)`.)

### 10.3 Was wir erwarten und prüfen

- Tumortypen, die schon in den ersten vier Hauptkomponenten abseits liegen (Hirntumoren, Leber, akute myeloische Leukämie, Niere, Melanome, Prostata), sollten **eigene Cluster** bilden;
  die Hirntumoren (GBM, LGG) eher einen gemeinsamen.
- Die **Karzinom-Wolke** ist auf wenigen Achsen schlecht getrennt. Mit 50 Komponenten sollte das Clustering sie trotzdem in Plattenepithelkarzinome, Verdauungstrakt, Brust und gynäkologische Tumoren aufteilen.
- Dick- und Mastdarm (COAD, READ) landen vermutlich in **einem** Cluster, Speiseröhre und Gebärmutterhals werden vermutlich **geteilt**.
- **Robustheit:** $m \in \{20, 50, 100\}$, $k_{\mathrm{NN}} \in \{10, 15, 30\}$, mehrere Zufallsstartwerte; jeweils eine Sache ändern und ARI zwischen den Varianten messen.

## 11. Spektrales Clustering mit UMAP

### 11.1 Drei Möglichkeiten

UMAP liefert zwei verschiedene Dinge, die man für spektrales Clustering verwenden kann: den **Nachbarschaftsgraphen** aus Schritt 1 und die **Koordinaten** der Einbettung.
Daraus ergeben sich drei Wege:

| Weg | Graph für das spektrale Clustering | Bewertung |
|---|---|---|
| **a) UMAP-Graph** | der gewichtete Graph aus UMAP-Schritt 1 (`umap_erklaerung.md`, Abschnitt 2) direkt als $W$ | **empfohlen**: hängt nicht von der 2D-Anordnung ab, nutzt die Dichteanpassung von UMAP |
| **b) UMAP-Bild** | $k$-NN-Graph auf den Koordinaten `umap_2d.npy` | nur zur Anschauung: Abstände im Bild sind nicht verlässlich |
| **c) UMAP mit mehr Dimensionen** | $k$-NN-Graph auf einer UMAP-Einbettung mit z. B. 10 Dimensionen und `min_dist = 0` | Mittelweg; die Einbettung ist auf Clustering ausgelegt, aber zufallsabhängig |

### 11.2 Weg a: Der UMAP-Graph (empfohlen)

**Zusammenhang:** UMAP berechnet seinen Start bereits als **spektrale Einbettung** genau dieses Graphen, mit den Eigenvektoren 2 und 3 (`umap_erklaerung.md`, Abschnitte 3 und 7).
Spektrales Clustering macht dieselbe Rechnung mit $k$ statt 2 Eigenvektoren und setzt k-Means statt des Gradientenabstiegs dahinter.
Weg a ist also „UMAP ohne die Optimierung in der Ebene“: Er übernimmt, was an UMAP gut ist (Nachbarschaften, lokale Bandbreite $\sigma_i$, unscharfe Vereinigung),
und lässt weg, was für Messungen unzuverlässig ist (Abstände und Lage im Bild).

Unterschiede zum $k$-NN-Graph aus Abschnitt 10:

- **Eingabe:** wie im UMAP-Notebook alle 9.089 Gene (oder als Vergleich 50 Hauptkomponenten).
- **Gewichte:** $w_{i \to j} = \exp(-(d_{ij} - \rho_i)/\sigma_i)$ mit dem Abstand $\rho_i$ zum nächsten Nachbarn; jede Probe hat dieselbe Gewichtssumme $\log_2 k_{\mathrm{NN}}$.
  Dünne Tumortypen (zum Beispiel Nebennierenrinde) sind dadurch genauso fest verbunden wie dichte.
- **Symmetrisieren:** $a + b - ab$ statt Mittelwert.
- **Nachbarsuche:** ab etwa 4.000 Proben **näherungsweise** (NN-Descent) und damit leicht zufallsabhängig.

```python
import umap
from sklearn.cluster import SpectralClustering

X = np.load(DATA_DIR / "aufbereitet_matrix.npy")
modell = umap.UMAP(n_neighbors=15, metric="euclidean", random_state=0).fit(X)
W = modell.graph_                                                    # dünn besetzte, symmetrische Gewichtsmatrix (9.720 × 9.720)

cluster = SpectralClustering(n_clusters=33, affinity="precomputed",
                             assign_labels="cluster_qr", random_state=0).fit_predict(W)
```

`fit` berechnet zusätzlich das 2D-Bild, das wir hier nicht brauchen. Wer nur den Graphen will, kann `umap.umap_.fuzzy_simplicial_set` direkt aufrufen.
Statt scikit-learn lässt sich auch die eigene Rechnung aus Abschnitt 10.2 ab `connected_components` verwenden; dann sieht man die Eigenwerte und die Eigenlücke.

**Vergleich mit Abschnitt 10:** Der wesentliche Unterschied sind die **Gewichte** (lokale Bandbreite nach UMAP gegen Gauß mit $\sigma_i$) und die **Eingabe** (alle Gene gegen 50 Hauptkomponenten).
Beides lässt sich getrennt prüfen: UMAP-Graph auf 50 Hauptkomponenten gegen $k$-NN-Graph auf 50 Hauptkomponenten.

### 11.3 Weg b: Das UMAP-Bild

Man könnte den $k$-NN-Graphen auch auf den zwei Koordinaten in `umap_2d.npy` bauen. Die Cluster sähen im Bild überzeugend aus, wären aber wenig belastbar:

- Die klar getrennten Inseln entstehen **teilweise erst durch UMAP selbst** (Abstoßung, `min_dist`); das Clustering fände dann vor allem diese Inseln wieder.
- Nur **27 %** der 15 nächsten Nachbarn aus allen Genen sind auch im Bild Nachbarn, und zwischen Zufallsstartwerten stimmen nur **51 bis 54 %** der Bild-Nachbarn überein (`notebook_umap.ipynb`, Abschnitte 4 und 5.3).
  Das Clustering würde also stark vom Startwert abhängen.
- In zwei Dimensionen ist spektrales Clustering kaum nötig; dort leistet auch ein einfaches Verfahren dasselbe.

Weg b ist deshalb nur als **Vergleich** sinnvoll: Wie stark weicht ein Clustering auf dem Bild von dem auf dem Graphen (Weg a) ab?
Die zwei Koordinaten eignen sich aber gut, um die Cluster aus Weg a und aus Abschnitt 10 **darzustellen** (Bild nach Cluster statt nach Tumortyp einfärben).

### 11.4 Weg c: UMAP mit mehr Dimensionen

Die Entwickler von UMAP empfehlen für Clustering eine Einbettung mit **mehr als zwei Dimensionen** (etwa 10) und `min_dist = 0`, damit Proben einer Gruppe dicht zusammenrücken dürfen.
Auf diesen Koordinaten baut man dann einen $k$-NN-Graphen wie in Abschnitt 10.

- Vorteil: In 10 Dimensionen bleiben mehr Nachbarschaften erhalten als in 2; die Gruppen sind deutlich ausgeprägt.
- Nachteil: Die Einbettung hängt vom Zufallsstartwert ab, und die Verdichtung durch `min_dist = 0` kann Gruppen künstlich trennen. Der Vergleich mehrerer Startwerte ist Pflicht.

Weg c ist eine Option, wenn Weg a zu viele kleine oder zu viele verschmolzene Cluster liefert.

## 12. Vergleich und Plan für das Clustering-Notebook

| | PCA (Abschnitt 10) | UMAP-Graph (11.2) | UMAP-Bild (11.3) |
|---|---|---|---|
| Raum der Nachbarsuche | erste 50 Hauptkomponenten | alle 9.089 Gene | 2 Dimensionen |
| Nachbarsuche | exakt | näherungsweise | exakt |
| Gewichte | Gauß, lokale Bandbreite | UMAP ($\rho_i$, $\sigma_i$) | Gauß, lokale Bandbreite |
| linear / nichtlinear | linear (Drehung, Abschneiden) | nichtlinear nur über die Gewichte | nichtlinear |
| Zufall | nur k-Means | Nachbarsuche und k-Means | ganze Einbettung und k-Means |
| Rolle | Hauptergebnis | Hauptergebnis | Vergleich und Darstellung |

**Vorschlag für den Aufbau** von `notebook_clustering.ipynb`:

1. Daten laden (Hauptkomponenten, aufbereitete Matrix, Metadaten)
2. Spektrales Clustering nach PCA: Graph, Eigenwerte und Eigenlücke, Cluster mit $k$ aus der Eigenlücke und $k = 33$
3. Spektrales Clustering auf dem UMAP-Graphen: ebenso
4. Auswertung: Kreuztabellen, ARI und NMI gegen die Tumortypen, ähnliche Paare, Untertypen (Histologie, ESR1), Kontrolle nach Platte, Zentrum, Gerät
5. Zweites Clustering-Verfahren auf derselben Eingabe zum Vergleich
6. Rechenaufwand: Laufzeit und Speicher von dichtem und dünnem Graphen, voller und abgeschnittener Eigenzerlegung
7. Robustheit: $m$, $k_{\mathrm{NN}}$, Zufallsstartwert, Clusterzahl
8. Zusammenfassung zur Forschungsfrage

## Literatur

- U. von Luxburg (2007): *A Tutorial on Spectral Clustering.* Statistics and Computing 17, 395–416. Die Standardeinführung; Abschnitte 1 bis 5 dieses Dokuments folgen ihr.
- J. Shi, J. Malik (2000): *Normalized Cuts and Image Segmentation.* IEEE Transactions on Pattern Analysis and Machine Intelligence 22(8).
- A. Ng, M. Jordan, Y. Weiss (2002): *On Spectral Clustering: Analysis and an Algorithm.* Advances in Neural Information Processing Systems 14.
- L. Zelnik-Manor, P. Perona (2004): *Self-Tuning Spectral Clustering.* Advances in Neural Information Processing Systems 17.
- L. McInnes, J. Healy, J. Melville (2018): *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.* arXiv:1802.03426.
