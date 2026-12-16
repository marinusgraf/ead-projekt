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
| **$q$-Nächste-Nachbarn-Graph** ($q$-NN) | jede Probe mit ihren $q$ nächsten Nachbarn | dünn besetzt, passt sich der Dichte an | Wahl von $q$; muss symmetrisiert werden |

Wie in den Folien (Kapitel 7) heißt die Nachbarzahl $q$; der Buchstabe $k$ bleibt der Clusterzahl vorbehalten.
In der Praxis ist der **$q$-NN-Graph** der Standard. Zwei Details:

- **Symmetrisieren:** A kann B als Nachbarn haben, ohne dass B auch A hat. Die Folien unterscheiden zwei Graphen:
  - **Union-$q$-NN-Graph:** Kante $\{i, j\}$, falls $j \in N_q(i)$ **oder** $i \in N_q(j)$. Das ist unser Standard; als Matrix ist es das elementweise Maximum $\max(A, A^\top)$.
  - **Mutual-$q$-NN-Graph:** Kante nur, falls $j \in N_q(i)$ **und** $i \in N_q(j)$. Dünner, zerfällt aber leichter in getrennte Teile.

  Andere Bibliotheken symmetrisieren anders: scikit-learn mittelt, $W = \tfrac{1}{2}(A + A^\top)$, UMAP nimmt die unscharfe Vereinigung $a + b - ab$.
- **Gewichte:** Wie in den Folien bekommt jede Kante des Union-Graphen ein **Gauß-Gewicht mit fester Bandbreite** $\sigma$,
  $w_{ij} = \exp\!\left(-d_{ij}^2 / (2\sigma^2)\right)$, und ohne Kante gilt $w_{ij} = 0$.
  Faustregel aus den Folien: **$\sigma$ = Median der Abstände zum $q$-ten Nachbarn.**

  *Erweiterung, nicht aus den Folien:* Gauß-Gewichte mit **lokaler Bandbreite** $w_{ij} = \exp\!\left(-d_{ij}^2 / (\sigma_i \sigma_j)\right)$,
  wobei $\sigma_i$ der Abstand von Probe $i$ zu ihrem 7. Nachbarn ist (*self-tuning*, Zelnik-Manor und Perona, 2004).
  Wie bei UMAP (`umap_erklaerung.md`, Abschnitt 2.3) gleicht das Dichteunterschiede zwischen Gruppen aus. Wir verwenden sie nur als Vergleich zur festen Bandbreite.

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
L \, z = \lambda \, D \, z
$$

zu den **kleinsten Eigenwerten** minimiert (Folien, Satz 7.4). Für $k$ Cluster nimmt man die $k$ Eigenvektoren $z_1, \dots, z_k$ zu den $k$ kleinsten Eigenwerten.

Je nach Normierung gibt es drei Varianten der Laplace-Matrix; sie liefern dieselbe Information, unterscheiden sich aber im Detail:

| Laplace-Matrix | Formel | Verfahren |
|---|---|---|
| unnormalisiert | $L = D - W$ | entspricht *RatioCut* (Größe = Anzahl Knoten); bei ungleichen Gruppen schlechter |
| Random-Walk | $L_{\mathrm{rw}} = D^{-1} L = I - D^{-1} W$ | Shi und Malik (2000); gleiche Eigenvektoren wie $L z = \lambda D z$ |
| symmetrisch | $L_{\mathrm{sym}} = D^{-1/2} L D^{-1/2} = I - D^{-1/2} W D^{-1/2}$ | symmetrisch, deshalb numerisch angenehm; Grundlage des Verfahrens von Ng, Jordan und Weiss (2002) |

Empfohlen sind die **normalisierten** Varianten (von Luxburg, 2007), weil sie wie Ncut die Größe der Gruppen über das Kantengewicht messen.

**Wie in den Folien** (Satz 7.5) haben $L z = \lambda D z$, $L_{\mathrm{rw}}$ und $L_{\mathrm{sym}}$ dieselben Eigenwerte.
Einen Eigenvektor $u$ von $L_{\mathrm{sym}}$ rechnet man mit $z = D^{-1/2} u$ in einen Eigenvektor von $L z = \lambda D z$ zurück.
Wir **rechnen** deshalb mit der symmetrischen Matrix $L_{\mathrm{sym}}$, **clustern** aber wie die Folien auf den zurückgerechneten Vektoren $z$.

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

Die $k$ Eigenvektoren $z_1, \dots, z_k$ von $L z = \lambda D z$ bilden eine Matrix $U = [z_1 \cdots z_k]$ ($n \times k$), normiert mit $U^\top D U = I_k$.
**Jede Zeile** ist eine neue Koordinate der Probe im $\mathbb{R}^k$, die **spektrale Einbettung**.
Dort liegen die Proben einer Gruppe fast auf einem Punkt; die Gruppen zu finden ist leicht:

- **k-Means auf den Zeilen von $U$**, ohne weitere Normierung. So steht es im Algorithmus der Folien (Shi und Malik, 2000; von Luxburg, 2007).
- *Variante, nicht aus den Folien:* Ng, Jordan und Weiss nehmen die Eigenvektoren $u$ von $L_{\mathrm{sym}}$ direkt, ohne Rückrechnung,
  und normieren jede Zeile vor k-Means auf Länge 1. Wir verwenden das nur als Vergleich.
- Alternativen zu k-Means ohne Zufall: `discretize` (Yu und Shi, 2003) oder `cluster_qr` (Damle und andere, 2019), beide in scikit-learn.

**Gesamtablauf** (normalisiertes spektrales Clustering wie in den Folien):

1. Union-$q$-NN-Graph mit Gauß-Gewichten bauen → $W$
2. Grade $d_i$, $D = \operatorname{diag}(d_1, \dots, d_n)$ und $L = D - W$ berechnen
3. die Eigenvektoren von $L z = \lambda D z$ zu den $k$ kleinsten Eigenwerten berechnen, mit $U^\top D U = I_k$ → $U$
   (in der Praxis über $L_{\mathrm{sym}}$ und $z = D^{-1/2} u$, Abschnitt 4.2)
4. k-Means mit $k$ Clustern auf den $n$ Zeilen von $U$ → Cluster

## 6. Wie viele Cluster?

Die Clusterzahl $k$ muss vorgegeben werden. Anhaltspunkte:

- **Eigenlücke** (*eigengap*): Man sortiert die Eigenwerte $\lambda_1 \le \lambda_2 \le \dots$ und sucht den ersten großen Sprung. Liegt er zwischen $\lambda_k$ und $\lambda_{k+1}$,
  hat der Graph etwa $k$ gut getrennte Gruppen (im Beispiel: Sprung nach $\lambda_2$, also $k = 2$). Bei echten Daten ist die Lücke oft unscharf.
- **Stabilität** (Folien Kapitel 6): Ein $k$, bei dem sich die Cluster über verschiedene Zufallsstartwerte und Teilstichproben kaum ändern, ist glaubwürdiger.
  Gemessen wird das wie in den Folien als mittlerer ARI zwischen den Lösungen auf zwei zufälligen Teilstichproben mit je 80 % der Proben, über viele Wiederholungen.
  Stabil heißt allerdings noch nicht richtig.

Eigenlücke und Stabilität kommen **ohne die Tumortypen** aus. Nur sie wählen bei uns $k$.

**Nicht mit den Tumortypen einstellen.** Die Folien (Kapitel 6) warnen ausdrücklich davor, $k$ oder andere Parameter mit denselben Labels einzustellen,
mit denen man danach bewertet; sonst wird aus dem unüberwachten Verfahren ein überwachtes. Bei uns gibt es 33 Tumortypen, und wir vergleichen die Cluster am Ende mit ihnen.
$k = 33$ ist deshalb **kein Kandidat für die Wahl von $k$**, sondern nur ein zusätzlicher Vergleichslauf, der als solcher gekennzeichnet wird.
Dasselbe gilt für $q$, $\sigma$ und die Zahl der Hauptkomponenten: Sie werden nicht nach dem ARI gegen die Tumortypen ausgesucht.
Wir erwarten ohnehin nicht genau 33 Gruppen: **weniger**, weil sich manche Typen kaum unterscheiden (Dick- und Mastdarm), und **mehr**, weil manche Typen in Untertypen zerfallen (Speiseröhre, Gebärmutterhals, Brust).

## 7. Rechenaufwand

Für den Kurs *Effiziente Algorithmen* ist das der wichtigste Abschnitt: Naiv umgesetzt ist spektrales Clustering teuer, mit dünn besetzten Matrizen nicht.
$n$ ist die Zahl der Proben, $p$ die Zahl der Merkmale (Gene oder Hauptkomponenten), $q$ die Zahl der Nachbarn, $k$ die Zahl der Cluster.

| Schritt | naiv | effizient |
|---|---|---|
| Abstände / Nachbarsuche | alle Paare: $O(n^2 p)$ Zeit, $O(n^2)$ Speicher | blockweise (Speicher $O(n \cdot \text{Block})$), Ergebnis nur $n \cdot q$ Einträge; näherungsweise Suche (NN-Descent, `pynndescent`) etwa $O(n^{1{,}14})$ |
| Graph $W$ | dicht, $n^2$ Einträge | dünn besetzt, höchstens $2 n q$ Einträge |
| Eigenvektoren | volle Eigenzerlegung, $O(n^3)$ | nur die $k$ gesuchten, iterativ (Lanczos-Verfahren, `scipy.sparse.linalg.eigsh`): pro Schritt eine Matrix-Vektor-Multiplikation, $O(n q)$ |
| k-Means | $O(n k^2)$ pro Iteration | – |

**Ein Trick für die Eigenvektoren:** Die kleinsten Eigenwerte von $L_{\mathrm{sym}} = I - M$ mit $M = D^{-1/2} W D^{-1/2}$ gehören zu den **größten** Eigenwerten von $M$.
Iterative Löser finden große Eigenwerte schnell und kleine nur langsam; man rechnet deshalb mit `eigsh(M, k, which="LA")` statt mit $L_{\mathrm{sym}}$.

**Bei uns** ($n = 9.720$): Eine dichte Matrix aller Paare hätte 94,5 Millionen Einträge (380 Megabyte als 32-Bit-Gleitkommazahlen), eine volle Eigenzerlegung bräuchte Minuten.
Ein $q$-NN-Graph mit 15 Nachbarn hat höchstens 291.600 Einträge, die 40 kleinsten Eigenvektoren sind in Sekunden berechnet.
Am teuersten ist die exakte Nachbarsuche in allen 9.089 Genen (etwa $n^2 p \approx 8{,}6 \cdot 10^{11}$ Rechenoperationen); auf 50 Hauptkomponenten ist sie rund 180-mal billiger.

## 8. Fallstricke

- **Getrennte Teile im Graphen:** Ist eine Gruppe mit nichts anderem verbunden, bildet sie automatisch einen eigenen Cluster und „verbraucht“ einen der $k$ Eigenvektoren.
  Bei uns ist das für sehr eigenständige Tumortypen wie die akute myeloische Leukämie (LAML) gut möglich. Vorher die Zusammenhangskomponenten zählen (`scipy.sparse.csgraph.connected_components`).
- **Ungleiche Gruppengrößen:** Ncut bevorzugt Schnitte mit ähnlichem Volumen. Große Tumortypen (Brustkrebs, über 1.000 Proben) können geteilt, kleine (Gallengang, Lymphom, unter 50) einem Nachbarn zugeschlagen werden.
- **Nachbarzahl $q$:** Zu klein → der Graph zerfällt in viele kleine Teile. Zu groß → Kanten zwischen Gruppen, Gruppen verschmelzen.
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

1. **Eingabe:** die ersten $m$ Spalten von `pca_scores.npy`, mit $m = 50$ als Standard, 20 und 100 als Vergleich.
   Nicht standardisieren: Die Varianz der Komponenten ist gerade die Information, welche Richtung wichtig ist.
2. **Graph:** Union-$q$-NN-Graph mit $q = 15$ (wie im UMAP-Notebook), euklidisch, Gauß-Gewichte mit fester Bandbreite $\sigma$ = Median der Abstände zum $q$-ten Nachbarn (Abschnitt 2).
   Als Vergleich: lokale Bandbreite $\sigma_i \sigma_j$ und Mutual-$q$-NN-Graph.
   Bei $n = 9.720$ und $m = 50$ wäre auch der **vollständige** Graph mit Gauß-Gewichten machbar (380 Megabyte) und ein lehrreicher Vergleich für den Rechenaufwand.
3. **Eigenvektoren:** die kleinsten 40 bis 60 Eigenwerte von $L z = \lambda D z$ (über $L_{\mathrm{sym}}$) berechnen und die Eigenlücke ansehen.
4. **Cluster:** k-Means auf den Zeilen von $U$ wie in den Folien. $k$ kommt aus Eigenlücke und Stabilität (Abschnitt 6), **nicht** aus den Tumortypen.
   Ein zusätzlicher Lauf mit $k = 33$ ist nur ein gekennzeichneter Vergleich.

Umgesetzt wird das durchgehend mit dünn besetzten Matrizen: Nachbarsuche (`kneighbors_graph`), Zusammenhangskomponenten zählen (`connected_components`),
Eigenvektoren mit `eigsh` (Abschnitt 7), Rückrechnung $z = D^{-1/2} u$, danach k-Means.
scikit-learn (`SpectralClustering` mit `affinity="precomputed"` und `assign_labels="kmeans"`) rechnet intern genauso und eignet sich als Gegenprobe.
Mit `affinity="nearest_neighbors"` verwendet es dagegen Kantengewicht 1 und symmetrisiert mit $\tfrac12(A + A^\top)$, weicht also von den Folien ab.

### 10.3 Was wir erwarten und prüfen

- Tumortypen, die schon in den ersten vier Hauptkomponenten abseits liegen (Hirntumoren, Leber, akute myeloische Leukämie, Niere, Melanome, Prostata), sollten **eigene Cluster** bilden;
  die Hirntumoren (GBM, LGG) eher einen gemeinsamen.
- Die **Karzinom-Wolke** ist auf wenigen Achsen schlecht getrennt. Mit 50 Komponenten sollte das Clustering sie trotzdem in Plattenepithelkarzinome, Verdauungstrakt, Brust und gynäkologische Tumoren aufteilen.
- Dick- und Mastdarm (COAD, READ) landen vermutlich in **einem** Cluster, Speiseröhre und Gebärmutterhals werden vermutlich **geteilt**.
- **Robustheit:** $m \in \{20, 50, 100\}$, $q \in \{10, 15, 30\}$, feste gegen lokale Bandbreite, Union- gegen Mutual-Graph, mehrere Zufallsstartwerte;
  jeweils eine Sache ändern und den ARI **zwischen den Varianten** messen, nicht gegen die Tumortypen (Abschnitt 6).

## 11. Spektrales Clustering mit UMAP

### 11.1 Drei Möglichkeiten

UMAP liefert zwei verschiedene Dinge, die man für spektrales Clustering verwenden kann: den **Nachbarschaftsgraphen** aus Schritt 1 und die **Koordinaten** der Einbettung.
Daraus ergeben sich drei Wege:

| Weg | Graph für das spektrale Clustering | Bewertung |
|---|---|---|
| **a) UMAP-Graph** | der gewichtete Graph aus UMAP-Schritt 1 (`umap_erklaerung.md`, Abschnitt 2) direkt als $W$ | **empfohlen**: hängt nicht von der 2D-Anordnung ab, nutzt die Dichteanpassung von UMAP |
| **b) UMAP-Bild** | $q$-NN-Graph auf den Koordinaten `umap_2d.npy` | nur zur Anschauung: Abstände im Bild sind nicht verlässlich |
| **c) UMAP mit mehr Dimensionen** | $q$-NN-Graph auf einer UMAP-Einbettung mit zum Beispiel 10 Dimensionen und `min_dist = 0` | Mittelweg; die Einbettung ist auf Clustering ausgelegt, aber zufallsabhängig |

### 11.2 Weg a: Der UMAP-Graph (empfohlen)

**Zusammenhang:** UMAP berechnet seinen Start bereits als **spektrale Einbettung** genau dieses Graphen, mit den Eigenvektoren 2 und 3 (`umap_erklaerung.md`, Abschnitte 3 und 7).
Spektrales Clustering macht dieselbe Rechnung mit $k$ statt 2 Eigenvektoren und setzt k-Means statt des Gradientenabstiegs dahinter.
Weg a ist also „UMAP ohne die Optimierung in der Ebene“: Er übernimmt, was an UMAP gut ist (Nachbarschaften, lokale Bandbreite $\sigma_i$, unscharfe Vereinigung),
und lässt weg, was für Messungen unzuverlässig ist (Abstände und Lage im Bild).

Unterschiede zum $q$-NN-Graph aus Abschnitt 10:

- **Eingabe:** wie im UMAP-Notebook alle 9.089 Gene (oder als Vergleich 50 Hauptkomponenten).
- **Gewichte:** $w_{i \to j} = \exp(-(d_{ij} - \rho_i)/\sigma_i)$ mit dem Abstand $\rho_i$ zum nächsten Nachbarn; jede Probe hat dieselbe Gewichtssumme $\log_2 q$.
  Dünne Tumortypen (zum Beispiel Nebennierenrinde) sind dadurch genauso fest verbunden wie dichte.
- **Symmetrisieren:** unscharfe Vereinigung $a + b - ab$ statt Union-Graph mit Maximum.
- **Nachbarsuche:** ab etwa 4.000 Proben **näherungsweise** (NN-Descent) und damit leicht zufallsabhängig.

Den Graphen liefert UMAP als `graph_` nach `fit`, oder ohne das 2D-Bild direkt über `umap.umap_.fuzzy_simplicial_set`.
Danach folgen dieselben Schritte wie in Abschnitt 10.2 (Zusammenhangskomponenten, Eigenwerte und Eigenlücke, k-Means); $k$ kommt auch hier aus Eigenlücke und Stabilität.

**Vergleich mit Abschnitt 10:** Der wesentliche Unterschied sind die **Gewichte** (lokale Bandbreite nach UMAP gegen Gauß mit fester Bandbreite $\sigma$) und die **Eingabe** (alle Gene gegen 50 Hauptkomponenten).
Beides lässt sich getrennt prüfen: UMAP-Graph auf 50 Hauptkomponenten gegen $q$-NN-Graph auf 50 Hauptkomponenten.

### 11.3 Weg b: Das UMAP-Bild

Man könnte den $q$-NN-Graphen auch auf den zwei Koordinaten in `umap_2d.npy` bauen. Die Cluster sähen im Bild überzeugend aus, wären aber wenig belastbar:

- Die klar getrennten Inseln entstehen **teilweise erst durch UMAP selbst** (Abstoßung, `min_dist`); das Clustering fände dann vor allem diese Inseln wieder.
- Nur **27 %** der 15 nächsten Nachbarn aus allen Genen sind auch im Bild Nachbarn, und zwischen Zufallsstartwerten stimmen nur **51 bis 54 %** der Bild-Nachbarn überein (`notebook_umap.ipynb`, Abschnitte 4 und 5.3).
  Das Clustering würde also stark vom Startwert abhängen.
- In zwei Dimensionen ist spektrales Clustering kaum nötig; dort leistet auch ein einfaches Verfahren dasselbe.

Weg b ist deshalb nur als **Vergleich** sinnvoll: Wie stark weicht ein Clustering auf dem Bild von dem auf dem Graphen (Weg a) ab?
Die zwei Koordinaten eignen sich aber gut, um die Cluster aus Weg a und aus Abschnitt 10 **darzustellen** (Bild nach Cluster statt nach Tumortyp einfärben).

### 11.4 Weg c: UMAP mit mehr Dimensionen

Die Entwickler von UMAP empfehlen für Clustering eine Einbettung mit **mehr als zwei Dimensionen** (etwa 10) und `min_dist = 0`, damit Proben einer Gruppe dicht zusammenrücken dürfen.
Auf diesen Koordinaten baut man dann einen $q$-NN-Graphen wie in Abschnitt 10.

- Vorteil: In 10 Dimensionen bleiben mehr Nachbarschaften erhalten als in 2; die Gruppen sind deutlich ausgeprägt.
- Nachteil: Die Einbettung hängt vom Zufallsstartwert ab, und die Verdichtung durch `min_dist = 0` kann Gruppen künstlich trennen. Der Vergleich mehrerer Startwerte ist Pflicht.

Weg c ist eine Option, wenn Weg a zu viele kleine oder zu viele verschmolzene Cluster liefert.

## 12. Vergleich und Plan für das Clustering-Notebook

| | PCA (Abschnitt 10) | UMAP-Graph (11.2) | UMAP-Bild (11.3) |
|---|---|---|---|
| Raum der Nachbarsuche | erste 50 Hauptkomponenten | alle 9.089 Gene | 2 Dimensionen |
| Nachbarsuche | exakt | näherungsweise | exakt |
| Gewichte | Gauß, feste Bandbreite | UMAP ($\rho_i$, $\sigma_i$) | Gauß, feste Bandbreite |
| linear / nichtlinear | linear (Drehung, Abschneiden) | nichtlinear nur über die Gewichte | nichtlinear |
| Zufall | nur k-Means | Nachbarsuche und k-Means | ganze Einbettung und k-Means |
| Rolle | Hauptergebnis | Hauptergebnis | Vergleich und Darstellung |

**Vorschlag für den Aufbau** von `notebook_clustering.ipynb`:

1. Daten laden (Hauptkomponenten, aufbereitete Matrix, Metadaten)
2. Spektrales Clustering nach PCA: Graph, Eigenwerte und Eigenlücke, Stabilität über Teilstichproben, Cluster mit dem so gewählten $k$;
   ein gekennzeichneter Vergleichslauf mit $k = 33$
3. Spektrales Clustering auf dem UMAP-Graphen: ebenso
4. Auswertung: Kreuztabellen, ARI und NMI gegen die Tumortypen, ähnliche Paare, Untertypen (Histologie, ESR1), Kontrolle nach Platte, Zentrum, Gerät
5. Zweites Clustering-Verfahren auf derselben Eingabe zum Vergleich
6. Rechenaufwand: Laufzeit und Speicher von dichtem und dünnem Graphen, voller und abgeschnittener Eigenzerlegung
7. Robustheit: $m$, $q$, Bandbreite, Union- gegen Mutual-Graph, Zufallsstartwert, Clusterzahl (ARI zwischen den Varianten)
8. Zusammenfassung zur Forschungsfrage

## Literatur

- U. von Luxburg (2007): *A Tutorial on Spectral Clustering.* Statistics and Computing 17, 395–416. Die Standardeinführung; Abschnitte 1 bis 5 dieses Dokuments folgen ihr.
- J. Shi, J. Malik (2000): *Normalized Cuts and Image Segmentation.* IEEE Transactions on Pattern Analysis and Machine Intelligence 22(8).
- A. Ng, M. Jordan, Y. Weiss (2002): *On Spectral Clustering: Analysis and an Algorithm.* Advances in Neural Information Processing Systems 14.
- L. Zelnik-Manor, P. Perona (2004): *Self-Tuning Spectral Clustering.* Advances in Neural Information Processing Systems 17.
- L. McInnes, J. Healy, J. Melville (2018): *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.* arXiv:1802.03426.
