# Spektrales Clustering: das Verfahren

Allgemeine Erklärung, unabhängig von unseren Daten. Grundlage sind die Folien des Kurses (Kapitel 7) und von Luxburg (2007).
Die Datenpunkte heißen $x_1, \dots, x_n$, die Zahl der Cluster $k$, die Zahl der Nachbarn $q$.

## 1. Die Idee

**k-Means** beschreibt jede Gruppe durch einen Mittelpunkt und ordnet jeden Punkt dem nächsten Mittelpunkt zu.
Die Grenze zwischen zwei Clustern liegt dadurch genau in der Mitte zwischen ihren Mittelpunkten (eine Gerade bzw. Ebene).
k-Means geht deshalb von **kompakten, runden Gruppen mit ähnlicher Ausdehnung** aus. Langgezogene, gebogene oder ineinanderliegende Gruppen (zum Beispiel zwei Ringe) trennt es falsch.

**Spektrales Clustering** fragt nicht „Wo liegt der Mittelpunkt?“, sondern **„Wer ist mit wem verbunden?“**:

1. Aus den Daten wird ein **Ähnlichkeitsgraph** gebaut (Abschnitt 2).
2. Der Graph wird so in $k$ Teile **geschnitten**, dass möglichst wenig Kantengewicht durchtrennt wird (Abschnitt 3).
3. Das Schnittproblem ist exakt nicht effizient lösbar; eine **Relaxation** führt auf Eigenvektoren der Laplace-Matrix (Abschnitt 4).
4. In den Koordinaten dieser Eigenvektoren findet **k-Means** die Gruppen leicht (Abschnitt 5).

Der Name kommt vom **Spektrum** einer Matrix, der Menge ihrer Eigenwerte.

## 2. Der Ähnlichkeitsgraph

Jeder Datenpunkt ist ein Knoten. Gesucht ist eine symmetrische **Gewichtsmatrix** $W$ ($n \times n$) mit $w_{ij} \ge 0$: groß für ähnliche Punkte, 0 ohne Kante.

| Graph | Kanten | Vorteil | Nachteil |
|---|---|---|---|
| vollständiger Graph | alle Paare | einfach | $n^2$ Einträge; viele schwache Kanten zu fernen Punkten verwischen die Gruppen |
| $\varepsilon$-Graph | Paare mit Abstand $\le \varepsilon$ | dünn besetzt | ein fester Radius passt nicht für dichte und dünne Gruppen zugleich |
| **$q$-Nächste-Nachbarn-Graph** ($q$-NN) | jeder Punkt mit seinen $q$ nächsten Nachbarn | dünn besetzt, passt sich der Dichte an | Wahl von $q$; muss symmetrisiert werden |

Standard ist der **$q$-NN-Graph**: Er verwendet nur die kleinen Abstände, die in vielen Dimensionen verlässlich sind, und hat höchstens $2nq$ Einträge.

- **Symmetrisieren:** $j$ kann Nachbar von $i$ sein, ohne dass $i$ Nachbar von $j$ ist.
  - **Union-Graph:** Kante, falls $j \in N_q(i)$ **oder** $i \in N_q(j)$ (Standard).
  - **Mutual-Graph:** Kante nur, falls beides gilt. Dünner, zerfällt aber leicht in getrennte Teile oder lässt Punkte ohne Kante.
- **Gewichte:** Gauß-Gewicht auf jeder Kante, $w_{ij} = \exp\!\left(-d_{ij}^2 / (2\sigma^2)\right)$ mit dem Abstand $d_{ij}$.
  Die **Bandbreite** $\sigma$ legt fest, was als nah gilt. Faustregel: $\sigma$ = Median der Abstände zum $q$-ten Nachbarn.
  *Erweiterung:* lokale Bandbreite $w_{ij} = \exp\!\left(-d_{ij}^2 / (\sigma_i \sigma_j)\right)$ mit $\sigma_i$ = Abstand von $i$ zu seinem 7. Nachbarn (Zelnik-Manor und Perona, 2004).

**Was im Graphen nicht verbunden ist, kann nicht im selben Cluster landen.** Der Graph ist deshalb die wichtigste Entscheidung des Verfahrens.

## 3. Clustering als Graphschnitt

Für eine Gruppe $A$ ist der **Schnitt** das Gewicht der Kanten, die aus $A$ hinausführen, und das **Volumen** die Summe der gewichteten Grade:

$$
\operatorname{cut}(A, \bar A) = \sum_{i \in A,\ j \notin A} w_{ij}, \qquad \operatorname{vol}(A) = \sum_{i \in A} d_i, \qquad d_i = \sum_j w_{ij}.
$$

- **Minimum Cut** (kleinster Schnitt) ist effizient lösbar, schneidet aber meist nur einen einzelnen, schwach verbundenen Punkt ab.
- **Minimum Bisection** (zwei gleich große Hälften) verhindert das, ist aber NP-schwer und erzwingt gleich große Gruppen.
- **Normalized Cut** (Shi und Malik, 2000) misst stattdessen den Anteil des Gewichts, der nach außen führt:

$$
\operatorname{Ncut}(A_1, \dots, A_k) = \sum_{l=1}^{k} \frac{\operatorname{cut}(A_l, \bar A_l)}{\operatorname{vol}(A_l)}.
$$

Ein Cluster ist gut, wenn wenig Gewicht hinaus- und viel innerhalb führt. Auch das Minimum von Ncut zu finden ist NP-schwer.

## 4. Die Näherung über Eigenvektoren

### 4.1 Laplace-Matrix

Mit $D = \operatorname{diag}(d_1, \dots, d_n)$ ist $L = D - W$. Für jeden Vektor $z$ gilt

$$
z^\top L z = \sum_{\{i,j\} \in E} w_{ij} (z_i - z_j)^2 .
$$

Nur Kanten, deren Enden verschiedene Werte haben, tragen bei. Wegen $L \mathbf{1} = 0$ ist immer $\lambda_1 = 0$ mit konstantem Eigenvektor.

### 4.2 Normalized Cut in Matrixform

Eine Aufteilung $A_1, \dots, A_k$ schreiben wir als Matrix $H \in \mathbb{R}^{n \times k}$, eine Spalte pro Cluster:

$$
h_{il} = \begin{cases} 1/\sqrt{\operatorname{vol}(A_l)}, & i \in A_l \\ 0, & \text{sonst.} \end{cases}
$$

Für jede Spalte tragen in $h_l^\top L h_l$ nur die Kanten bei, die aus $A_l$ hinausführen, jede mit $w_{ij}/\operatorname{vol}(A_l)$.
Außerdem ist $h_l^\top D h_l = 1$, und verschiedene Spalten haben keine gemeinsamen Knoten. Zusammen:

$$
\operatorname{Ncut}(A_1, \dots, A_k) = \sum_{l=1}^{k} h_l^\top L h_l = \operatorname{tr}\!\left(H^\top L H\right), \qquad H^\top D H = I .
$$

Ncut zu minimieren heißt also: $\operatorname{tr}(H^\top L H)$ über alle Matrizen in **Indikatorform** minimieren. Das ist NP-schwer.
(Für $k = 2$ ist das die Form der Folien, Satz 7.3, mit einem Vektor statt einer Matrix.)

### 4.3 Die Relaxation

Man lässt die Indikatorform fallen und erlaubt **jede** reelle Matrix mit $H^\top D H = I$:

$$
\min_{H \in \mathbb{R}^{n \times k},\; H^\top D H = I} \operatorname{tr}\!\left(H^\top L H\right) = \lambda_1 + \dots + \lambda_k .
$$

Das Minimum nimmt $U = [z_1 \cdots z_k]$ an, die Eigenvektoren des verallgemeinerten Eigenwertproblems

$$
L z = \lambda D z
$$

zu den $k$ kleinsten Eigenwerten (Satz von Ky Fan; für einen Vektor ist das der Rayleigh-Quotient, Folien, Satz 7.4).

- **Untere Schranke:** Jede echte Aufteilung ist auch in der Relaxation zulässig. Ein Minimum über eine größere Menge ist höchstens so groß, also
  $\lambda_1 + \dots + \lambda_k \le \min \operatorname{Ncut}$. Gleichheit gilt, wenn das Minimum der Relaxation selbst schon Indikatorform hat.
- **Zurück zur Aufteilung:** $U$ hat im Allgemeinen keine Indikatorform. k-Means auf den Zeilen von $U$ macht daraus wieder eine Zuordnung (Abschnitt 5).
  Wie gut deren Ncut ist, ist nicht garantiert; bei deutlich getrennten Gruppen funktioniert es gut (Abschnitt 4.4).
- **Rechnen über die symmetrische Form:** $L_{\mathrm{sym}} = D^{-1/2} L D^{-1/2} = I - D^{-1/2} W D^{-1/2}$ hat dieselben Eigenwerte (Satz 7.5).
  Ihre Eigenvektoren $u$ rechnet man mit $z = D^{-1/2} u$ zurück. Symmetrische Matrizen lassen sich numerisch stabiler und schneller zerlegen.

### 4.4 Warum die Eigenvektoren die Cluster anzeigen

**Idealfall: $k$ getrennte Teile.** Zerfällt der Graph in $k$ Zusammenhangskomponenten, ist $z^\top L z = 0$ genau dann, wenn $z$ auf jeder Komponente konstant ist.
Der Eigenwert 0 ist dann $k$-fach (Satz 7.1), und sein Eigenraum wird von den Indikatorspalten $h_1, \dots, h_k$ aufgespannt.
Der Eigenlöser liefert nicht $h_1, \dots, h_k$ selbst, sondern irgendeine Basis dieses Raums, also eine **Drehung**: $U = H R$ mit einer orthogonalen Matrix $R$.
Trotzdem haben alle Knoten einer Komponente **dieselbe Zeile** in $U$. Deshalb findet k-Means die Gruppen auf den Zeilen, obwohl die einzelnen Eigenvektoren keine 0-1-Indikatoren sind.

**Schwach verbundene Gruppen.** Kommen wenige, schwache Kanten zwischen den Gruppen hinzu, ändert sich $L$ nur wenig.
Eigenwerte und Eigenvektoren hängen stetig von der Matrix ab (Störungstheorie, Satz von Davis und Kahan): $\lambda_2, \dots, \lambda_k$ werden etwas größer als 0,
und $U$ bleibt nahe an einer gedrehten Indikatormatrix. Die Zeilen einer Gruppe liegen dann **fast** auf einem Punkt.

**Intuition über die Zielfunktion.** Ein Eigenvektor zu einem kleinen Eigenwert minimiert $\sum w_{ij}(z_i - z_j)^2$, darf aber nicht konstant sein ($z^\top D \mathbf{1} = 0$).
Irgendwo muss er also springen. Ein Sprung über starke Kanten ist teuer, über schwache billig: Er springt zwischen den Gruppen und bleibt innerhalb fast konstant.

**Die Eigenlücke.** $z_{k+1}$ muss $D$-orthogonal zu $z_1, \dots, z_k$ sein. Mit Werten, die auf jeder Gruppe fast konstant sind, ist das nicht mehr möglich,
denn dieser Raum ist ausgeschöpft. $z_{k+1}$ muss also **innerhalb** einer Gruppe variieren und starke Kanten kreuzen, deshalb ist $\lambda_{k+1}$ deutlich größer.
Diese Lücke zwischen $\lambda_k$ und $\lambda_{k+1}$ zeigt die Zahl der Gruppen an (Abschnitt 6).

### 4.5 Beispiel

Zwei Dreiecke A–B–C und D–E–F (Gewicht 1), verbunden durch eine schwache Brücke C–D (Gewicht 0,1). Beide Dreiecke haben das Volumen $6{,}1$.

| | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| $z_1$ ($\lambda_1 = 0$) | $-0{,}29$ | $-0{,}29$ | $-0{,}29$ | $-0{,}29$ | $-0{,}29$ | $-0{,}29$ |
| $z_2$ ($\lambda_2 = 0{,}031$) | $0{,}29$ | $0{,}29$ | $0{,}27$ | $-0{,}27$ | $-0{,}29$ | $-0{,}29$ |
| $z_3$ ($\lambda_3 = 1{,}45$) | $-0{,}21$ | $-0{,}21$ | $0{,}40$ | $0{,}40$ | $-0{,}21$ | $-0{,}21$ |

- **Gedrehte Indikatoren:** Mit $h_1 = (1,1,1,0,0,0)^\top/\sqrt{6{,}1}$ und $h_2 = (0,0,0,1,1,1)^\top/\sqrt{6{,}1}$ ist
  $z_1 \approx -\tfrac{1}{\sqrt 2}(h_1 + h_2)$ und $z_2 \approx \tfrac{1}{\sqrt 2}(h_1 - h_2)$, also $\pm 1/\sqrt{12{,}2} \approx \pm 0{,}29$.
  Die Zeilen $(z_1, z_2)$ von A, B, C liegen fast auf einem Punkt, die von D, E, F auf einem anderen.
- **Störung durch die Brücke:** Nur die Brückenknoten C und D weichen leicht ab ($0{,}27$ statt $0{,}29$), weil die Brückenkante an ihnen zieht.
- **Fiedler-Vektor:** $z_2$ springt genau an der schwachen Brücke, weil ein Sprung dort am wenigsten kostet.
- **Untere Schranke:** $\lambda_1 + \lambda_2 = 0{,}031 \le \operatorname{Ncut} = 0{,}1/6{,}1 + 0{,}1/6{,}1 \approx 0{,}033$.
- **Eigenlücke:** $z_3$ muss innerhalb der Dreiecke variieren (C und D gegen den Rest) und kreuzt starke Kanten; deshalb $\lambda_3 = 1{,}45$. Die Lücke nach $\lambda_2$ zeigt zwei Gruppen.

## 5. Der Algorithmus

1. $q$-NN-Graph (Union) mit Gauß-Gewichten bauen $\to W$
2. $D$ und $L = D - W$ berechnen
3. Eigenvektoren von $L z = \lambda D z$ zu den $k$ kleinsten Eigenwerten, normiert mit $U^\top D U = I$ $\to U = [z_1 \cdots z_k]$ ($n \times k$)
4. k-Means mit $k$ Clustern auf den $n$ **Zeilen** von $U$; Punkt $x_i$ bekommt das Cluster der $i$-ten Zeile

Die Zeilen von $U$ heißen **spektrale Einbettung**: In diesen Koordinaten liegen die Punkte einer Gruppe fast auf einem Punkt, deshalb genügt dort k-Means.
*Varianten:* Ng, Jordan und Weiss (2002) verwenden $u$ ohne Rückrechnung und normieren jede Zeile auf Länge 1; statt k-Means gibt es zufallsfreie Zuordnungen (`discretize`, `cluster_qr`).

## 6. Wie viele Cluster?

$k$ muss vorgegeben werden. Zwei Kriterien, die ohne bekannte Klassen auskommen:

- **Eigenlücke:** eine deutliche Lücke nach $k$ kleinen Eigenwerten spricht für $k$ Gruppen. Bei echten Daten ist sie oft unscharf.
- **Stabilität** (Kapitel 6): Zwei zufällige Teilstichproben (je 80 %) clustern und auf den gemeinsamen Punkten mit dem bereinigten Rand-Index (ARI, *Adjusted Rand Index*) vergleichen;
  über viele Wiederholungen mitteln. Stabil heißt aber noch nicht richtig.

Kennt man Klassen, mit denen man das Ergebnis später bewertet, darf man $k$ und die übrigen Parameter **nicht** damit einstellen; sonst wird das Verfahren überwacht.

## 7. Rechenaufwand

$n$ Punkte, $p$ Merkmale, $q$ Nachbarn, $k$ Cluster.

| Schritt | naiv | effizient |
|---|---|---|
| Nachbarsuche | alle Abstände auf einmal: $O(n^2 p)$ Zeit, $O(n^2)$ Speicher | blockweise: $O(n^2 p)$ Zeit, kleiner Speicher; näherungsweise Suche (NN-Descent) deutlich schneller |
| Graph $W$ | dicht, $n^2$ Einträge | dünn besetzt, höchstens $2nq$ Einträge |
| Eigenvektoren | volle Eigenzerlegung, $O(n^3)$ | nur die gesuchten mit dem Lanczos-Verfahren (`eigsh`); pro Schritt eine Matrix-Vektor-Multiplikation, $O(nq)$ |
| k-Means | $O(nk^2)$ pro Runde | – |

**Trick:** Die kleinsten Eigenwerte von $L_{\mathrm{sym}} = I - M$ mit $M = D^{-1/2} W D^{-1/2}$ sind die **größten** von $M$, und große Eigenwerte findet `eigsh` schnell (`which="LA"`).

## 8. Fallstricke

- **Getrennte Komponenten** werden automatisch eigene Cluster und verbrauchen je einen Eigenvektor; vorher zählen.
- **Ungleiche Gruppengrößen:** Ncut bevorzugt Teile mit ähnlichem Volumen. Große Gruppen können geteilt, kleine einer Nachbargruppe zugeschlagen werden.
- **Nachbarzahl $q$:** zu klein $\to$ der Graph zerfällt; zu groß $\to$ Kanten zwischen Gruppen, Gruppen verschmelzen.
- **Kleine, uneinheitliche Gruppen** bekommen bei wenigen Eigenvektoren keine eigene Richtung; k-Means schlägt sie dann einem großen Cluster zu.
- **Zufall:** k-Means hängt vom Startwert ab; Startwert festlegen und mehrere vergleichen.

## Literatur

- U. von Luxburg (2007): *A Tutorial on Spectral Clustering.* Statistics and Computing 17, 395–416.
- J. Shi, J. Malik (2000): *Normalized Cuts and Image Segmentation.* IEEE Transactions on Pattern Analysis and Machine Intelligence 22(8).
- A. Ng, M. Jordan, Y. Weiss (2002): *On Spectral Clustering: Analysis and an Algorithm.* Advances in Neural Information Processing Systems 14.
- L. Zelnik-Manor, P. Perona (2004): *Self-Tuning Spectral Clustering.* Advances in Neural Information Processing Systems 17.
