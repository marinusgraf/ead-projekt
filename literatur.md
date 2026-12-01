# Literatur: Wer hat den Datensatz schon untersucht, und wie?

Dieses Dokument sammelt wissenschaftliche Paper, die den TCGA PanCanAtlas (*The Cancer Genome Atlas*, Pan-Cancer Atlas) oder fast dieselben Daten verwenden,
beschreibt ihre Fragen und Verfahren und vergleicht sie mit unserem Projekt. Teil 4 und 5 leiten daraus Vorschläge für die Abschlusspräsentation ab
(Teil 1: spektrales Clustering und ein zweites Verfahren; Teil 2: Paper zu einer Weiterentwicklung des spektralen Clusterings oder zu einem neuen Verfahren).

Stand der Recherche: 1. Dezember 2026. Angaben, die wir nur aus Zusammenfassungen und nicht aus dem Volltext haben, sind mit „(nicht im Volltext geprüft)“ markiert.

## Kurzfassung

- **Unsere Forschungsfrage ist im Kern die Frage des Hauptpapers zum Datensatz** (Hoadley et al. 2018): Wie ordnen sich 33 Tumortypen molekular an?
  Deren Antwort: Das **Herkunftsgewebe** (*cell of origin*) dominiert. Das deckt sich mit unseren Ergebnissen aus der Hauptkomponentenanalyse und UMAP.
- **Dieselbe Kombination von Verfahren wie wir** (Hauptkomponentenanalyse, UMAP und spektrales Clustering nur auf der Genexpression aller 33 Tumortypen) haben wir **in keinem Paper gefunden**.
  Verwandt sind: TumorMap (Nachbarschaftsgraph plus Layout, im Hauptpaper verwendet), t-SNE-Karten (Taskesen et al. 2016, Xiao et al. 2023) und Konsens-, k-Means- und modellbasiertes Clustering (Hoadley, Chen, Thorsson).
- **Spektrales Clustering über alle 33 Tumortypen** haben wir nicht gefunden. Es taucht nur als Vergleichsverfahren in Methodenvergleichen innerhalb einzelner Tumortypen auf (Rappoport und Shamir 2018) und als letzter Schritt von Similarity Network Fusion (Wang et al. 2014).
- **Empfehlung:** für Teil 1 als zweites Verfahren **agglomeratives Clustering mit Ward-Linkage** auf den ersten Hauptkomponenten (Dendrogramm beantwortet die Forschungsfrage direkt, TCGA-üblich).
  Für Teil 2 **Self-Tuning Spectral Clustering** (Zelnik-Manor und Perona 2004); Alternativen: Leiden-Algorithmus, HDBSCAN.

---

## 1. Die Paper des PanCanAtlas-Konsortiums (2018)

Der Datensatz wurde 2018 zusammen mit rund 27 Papern veröffentlicht (Cell, Cancer Cell, Cell Reports, Immunity). Für uns wichtig sind die, die die Genexpression aller Tumortypen auswerten.

### 1.1 Hoadley et al. 2018: *Cell-of-Origin Patterns Dominate the Molecular Classification of 10,000 Tumors from 33 Types of Cancer* (Cell 173:291)

**Frage:** Wie ordnen sich rund 10.000 Tumoren aus 33 Tumortypen an, wenn man sie nur nach molekularen Daten gruppiert und nicht nach Organ und Histologie? Würde eine molekulare Einteilung Patienten anders einordnen?

**Daten:** 11.286 Proben mit mindestens einer von fünf Datenarten: Aneuploidie (Chromosomenarm-Veränderungen), DNA-Methylierung, mRNA (*messenger RNA*, Boten-RNA), miRNA (*microRNA*), Proteine (RPPA, *Reverse Phase Protein Array*).
Für die mRNA 10.165 Tumoren. Die Genexpression ist die mit EB++ batch-korrigierte RNA-Sequenzierung, also unsere Datei (laut Methodenteil; nicht im Volltext geprüft).

**Verfahren:**

| Schritt | Verfahren |
|---|---|
| Clustering je Datenart | unüberwachtes **Konsens-Clustering** (wiederholtes Clustering auf Teilstichproben, Paare von Proben, die oft zusammen landen, bilden die Gruppen); für die mRNA auf variabel exprimierten Genen, Ergebnis **25 Gruppen** (je mindestens 40 Proben). Genaue Genauswahl und Basisalgorithmus nicht im Volltext geprüft (vermutlich `ConsensusClusterPlus`, hierarchisch). |
| Vergleich der Datenarten | **COCA** (*Cluster-of-Cluster Assignments*): Clustering der Gruppenzugehörigkeiten aus allen Datenarten |
| Integration | **iCluster** (gemeinsames latentes Modell für Kopienzahl, Methylierung, mRNA, miRNA) auf 9.759 Proben, Ergebnis **28 iCluster**. Beitrag: Kopienzahl 47 %, Transkriptom 42 %, Methylierung 11 %. |
| Darstellung | **TumorMap** (Newton et al. 2017): Nachbarschaftsgraph auf euklidischen Abständen der latenten iCluster-Variablen, kraftbasiertes Layout auf einem Sechseckgitter. Keine Hauptkomponentenanalyse, kein t-SNE, kein UMAP. |

**Ergebnisse (für uns relevant):**

- Alle Datenarten außer der Aneuploidie gruppieren die Tumoren vor allem nach **Histologie, Gewebe oder anatomischer Herkunft**.
- Bei **16 der 33 Tumortypen** liegen über 80 % der Proben in einem einzigen iCluster.
- **Verteilt** (unter 50 % in einem iCluster) sind Blase (BLCA), Karzinosarkom der Gebärmutter (UCS), Kopf-Hals (HNSC), Speiseröhre (ESCA), Magen (STAD) und Gallengang (CHOL).
- Tumortyp-übergreifende Gruppen: **Plattenepithel** (drei iCluster; Lunge LUSC, Gebärmutterhals CESC, Kopf-Hals), **Magen-Darm** (drei iCluster, vor allem durch Methylierung), **Niere** (KIRC und KIRP zusammen; KICH zusammen mit der Nebennierenrinde ACC),
  **Gehirn** (LGG mit IDH1-Mutation getrennt von GBM/LGG ohne IDH1-Mutation), dazu gemischte Gruppen wie ein Immun-/Stroma-Cluster aus vielen Tumortypen und ein HER2-amplifiziertes Cluster (Brust, Blase, Magen).
- Die Autoren schätzen, dass mindestens einer von zehn Patienten molekular anders eingeordnet würde als histologisch.

### 1.2 Thorsson et al. 2018: *The Immune Landscape of Cancer* (Immunity 48:812)

**Frage:** Gibt es Immun-Zustände des Tumors, die **quer über die Tumortypen** hinweg vorkommen, und hängen sie mit dem Überleben zusammen?

**Verfahren:** 160 Immun-Gensignaturen (Scores aus der Genexpression), Konsens-Clustering der Korrelationsmatrix der Signaturen zu Modulen, dann Clustering der Proben auf fünf repräsentativen Signaturen
(genauer Basisalgorithmus nicht im Volltext geprüft, laut Zusammenfassung Gauß-Mischmodell mit `mclust`). Zusätzlich Zelltyp-Anteile durch Dekonvolution (CIBERSORT).

**Ergebnis:** sechs **Immunsubtypen** C1 bis C6 (Wundheilung, IFN-γ-dominant, entzündlich, lymphozytenarm, immunologisch ruhig, TGF-β-dominant), die über viele Tumortypen verteilt sind und mit dem Überleben zusammenhängen.

**Bezug zu uns:** zeigt, dass man **gewebeunabhängige** Struktur findet, wenn man gezielt nur Immun-Gene anschaut. Mit allen Genen dominiert dagegen das Gewebe.

### 1.3 Malta et al. 2018: *Machine Learning Identifies Stemness Features Associated with Oncogenic Dedifferentiation* (Cell 173:338)

**Frage:** Wie stammzellähnlich (entdifferenziert) ist jeder Tumor?

**Verfahren:** **überwacht**: einklassige logistische Regression (OCLR, *One-Class Logistic Regression*), trainiert auf Stammzellen und ihren differenzierten Nachkommen, dann auf die TCGA-Proben angewendet → Stammzell-Index mRNAsi (0 bis 1).

**Bezug zu uns:** anderes Ziel (ein Index statt Gruppen), aber eine mögliche Farbe für unsere Bilder.

### 1.4 Liu et al. 2018: *An Integrated TCGA Pan-Cancer Clinical Data Resource to Drive High-Quality Survival Outcome Analytics* (Cell 173:400)

Beschreibt die klinische Tabelle, die wir verwenden (`TCGA-CDR-SupplementalTableS1.xlsx`), und empfiehlt pro Tumortyp, welche Überlebensendpunkte verlässlich sind. Kein Clustering. Wichtig, falls wir Cluster mit dem Überleben vergleichen.

### 1.5 Paper zu Gruppen verwandter Tumortypen (2018)

Das Konsortium hat die Gruppen aus 1.1 jeweils in eigenen Papern genauer untersucht. Diese Paper prüfen genau die Ähnlichkeiten, die wir in UMAP sehen (Methoden nicht im Einzelnen geprüft):

| Paper | Tumortypen |
|---|---|
| Campbell et al., Cell Reports 23:194 | Plattenepithelkarzinome (Kopf-Hals, Lunge, Speiseröhre, Gebärmutterhals, Blase) |
| Liu Y. et al., Cancer Cell 33:721 | Adenokarzinome des Magen-Darm-Trakts (Speiseröhre, Magen, Dick- und Mastdarm) |
| Berger et al., Cancer Cell 33:690 | gynäkologische Tumoren und Brust |
| Ricketts et al., Cell Reports 23:313 | Nierenkarzinome (KIRC, KIRP, KICH) |

---

## 2. Weitere Paper mit (fast) denselben Daten

### 2.1 Chen et al. 2018: *Pan-cancer Molecular Classes Transcending Tumor Lineage Across 32 Cancer Types, Multiple Data Platforms, and over 10,000 Cases* (Clinical Cancer Research 24:2182)

**Frage:** die **Gegenfrage** zu unserer: Was verbindet Tumoren, **wenn man den Gewebe-Effekt herausrechnet**?

**Verfahren:**
- log2-Expression **innerhalb jedes Tumortyps** auf den Median zentriert und durch die Standardabweichung geteilt. Damit verschwinden die Unterschiede zwischen den Tumortypen.
- die 2.000 variabelsten Gene, ohne X- und Y-Chromosom
- **k-Means** mit $k = 10$ (25 Zufallsstarts); $k$ gewählt, weil ab zehn Gruppen der Konsens kaum noch steigt
- Bewertung: Signaturen (Hypoxie, EMT, Wnt, Notch, NRF2 und andere), Überleben (Log-Rank-Test, nach Tumortyp geschichtet), Vergleich mit bekannten Subtypen, externer Datensatz

**Ergebnis:** zehn Klassen aus 10.224 Tumoren, fast alle über viele Tumortypen verteilt (zum Beispiel eine Immun-Klasse mit 13 %, eine neuroendokrine mit 4 %). Einzige Ausnahme: basal-artiger Brustkrebs bildet eine eigene Klasse.

**Bezug zu uns:** Wir clustern **ohne** diese Normierung und werden deshalb vor allem das Gewebe wiederfinden. Chen et al. zeigen, was man mit derselben Datenmenge **zusätzlich** sehen könnte (möglicher Ausblick).

### 2.2 Way et al. 2020: *Compressing gene expression data using multiple latent space dimensionalities learns complementary biological representations* („BioBombe“, Genome Biology 21:109)

**Frage:** Welches Verfahren zur Dimensionsreduktion und welche Dimension eignet sich für Genexpressionsdaten?

**Verfahren:** PanCanAtlas-Genexpression (dazu GTEx und TARGET), Hauptkomponentenanalyse, ICA (*Independent Component Analysis*), NMF (*Non-negative Matrix Factorization*), entrauschender Autoencoder und variationaler Autoencoder, jeweils mit 2 bis 200 Dimensionen.

**Ergebnis:** Es gibt **kein bestes Verfahren und keine beste Dimension**; verschiedene Dimensionen erfassen verschiedene Biologie. Die Hauptkomponentenanalyse ist sehr stabil.

**Bezug zu uns:** stützt, dass wir die Eingabe variieren (20, 50 Hauptkomponenten, alle Gene). Vorläufer: Way und Greene 2018 („Tybalt“, variationaler Autoencoder auf Pan-Cancer-Expression).

### 2.3 Taskesen et al. 2016: *Pan-cancer subtyping in a 2D-map shows substructures that are driven by specific combinations of molecular characteristics* (Scientific Reports 6:24949)

**Frage:** Welche Untergruppen zeigen sich, wenn man Tumoren vieler Typen auf einer zweidimensionalen Karte anordnet?

**Verfahren:** 4.434 Proben aus 19 Tumortypen (älterer TCGA-Stand, mehrere Datenarten kombiniert), **t-SNE** (Barnes-Hut), danach Clusteranalyse auf der Karte. Begründung gegen die Hauptkomponentenanalyse: Sie betont Unterschiede statt Nachbarschaften.

**Ergebnis:** 18 Cluster; drei davon mischen Tumortypen: Plattenepithelkarzinome, Dick- und Mastdarm, Nierenkarzinome.

**Bezug zu uns:** am nächsten an unserem UMAP-Ansatz (Nachbarschaftskarte), aber älterer Datenstand, weniger Tumortypen, mehrere Datenarten, und **Clustering auf der Karte**, wovor unsere `umap_erklaerung.md` warnt.

### 2.4 Xiao et al. 2023: *Transcriptional profiles reveal histologic origin and prognosis across 33 The Cancer Genome Atlas tumor types* (Translational Cancer Research 12)

**Frage:** Spiegelt ein kleines Gen-Set die histologische Herkunft wider, und hängt es mit Prognose und Stammzellähnlichkeit zusammen?

**Verfahren:** 33 Tumortypen aus dem GDC (*Genomic Data Commons*, FPKM-Werte, **nicht** die EB++-Datei), etwa 9.500 Primärtumoren, nur 200 ausgewählte Gene, z-standardisiert; **t-SNE** (Perplexität 30 bis 80); Hauptkomponentenanalyse nur zum Vergleich (trennt schlecht);
**k-nächste-Nachbarn-Klassifikation** ($k = 3$, überwacht). Kein unüberwachtes Clustering, Gruppen nur mit dem Auge abgelesen.

**Ergebnis:** Plattenepithelkarzinome liegen zusammen; Magen/Speiseröhre und Dick-/Mastdarm überlappen; basal-artiger Brustkrebs liegt nahe der Lunge, getrennt von den übrigen Brustkrebsen; LGG liegt nahe GBM.

**Bezug zu uns:** gleiche Frage, sehr ähnliche Beobachtungen, aber weniger sorgfältige Aufbereitung (keine Batch-Korrektur, kein Logarithmus, beste t-SNE-Darstellung aus mehreren Läufen ausgewählt).

### 2.5 Überwachte Klassifikation der Tumortypen

Mehrere Paper sagen aus der Genexpression den Tumortyp vorher (überwacht, andere Frage als unsere):

| Paper | Daten | Verfahren | Ergebnis |
|---|---|---|---|
| Li et al. 2017, BMC Genomics 18:508 | 9.096 Tumoren, 31 Typen | genetischer Algorithmus plus k-nächste Nachbarn | viele Sätze aus nur 20 Genen klassifizieren über 90 % richtig |
| Lyu und Haque 2018, bioRxiv/ACM-BCB | PanCanAtlas, 33 Typen, 20.531 Gene | Gene als 2D-Bild, Faltungsnetz (CNN) | über 95 % Genauigkeit |
| Mostavi et al. 2020, BMC Medical Genomics 13:44 | 10.340 Tumoren, 33 Typen | 1D- und 2D-Faltungsnetze | ähnlich hohe Genauigkeit |

**Bezug zu uns:** bestätigt, dass die Tumortypen in der Genexpression fast vollständig trennbar sind (bei uns: 86 % der Nachbarn aus dem eigenen Typ). Die Fehler konzentrieren sich auf dieselben Paare wie bei uns (Dick-/Mastdarm, Magen/Speiseröhre, Plattenepithel).

### 2.6 Methodenvergleiche und Werkzeuge

- **Rappoport und Shamir 2018**, *Multi-omic and multi-view clustering algorithms: review and cancer benchmark* (Nucleic Acids Research 46:10546): Vergleich von neun Verfahren für mehrere Datenarten auf zehn TCGA-Tumortypen, mit **k-Means und spektralem Clustering** auf einzelnen Datenarten als Referenz.
  Bewertet wird über Überleben und klinische Merkmale, **innerhalb** einzelner Tumortypen. Zeigt, wie man Cluster ohne „wahre“ Gruppen bewertet.
- **Wang et al. 2014**, *Similarity network fusion for aggregating data types on a genomic scale* (Nature Methods 11:333): verschmilzt Ähnlichkeitsgraphen mehrerer Datenarten und teilt den gemeinsamen Graphen mit **spektralem Clustering**.
- **Newton et al. 2017**, *TumorMap* (Cancer Research 77:e111): das Darstellungswerkzeug des Hauptpapers, Prinzip wie UMAP (Nachbarschaftsgraph, dann Layout).
- *Visual Clustering of Transcriptomic Data from Primary and Metastatic Tumors – Dependencies and Novel Pitfalls* (Genes 13:1335, 2022): t-SNE und UMAP auf TCGA-Daten liefern je nach Transformation sichtbar verschiedene Gruppen. Stützt unsere Robustheitsprüfungen.
- Laut einem Suchtreffer clustert eine neuere Arbeit TCGA-Proben auf einer Karte von Tumor-Zelltypen mit **HDBSCAN** (Mindestgröße 20) und findet 50 Cluster, davon 35 mit mindestens zwei Tumortypen (Volltext nicht abrufbar, nicht geprüft).

---

## 3. Vergleich mit unserem Projekt

| | **wir** | Hoadley 2018 | Chen 2018 | Taskesen 2016 | Xiao 2023 |
|---|---|---|---|---|---|
| Frage | Wie ähneln sich Tumortypen in der Genexpression? | Wie ordnen sich Tumoren molekular an? | Was verbindet Tumoren jenseits des Gewebes? | Untergruppen auf einer 2D-Karte | Gen-Set spiegelt Herkunft und Prognose? |
| Daten | nur mRNA, EB++ | 5 Datenarten, mRNA mit EB++ | mRNA | mehrere Datenarten, älterer Stand | mRNA, FPKM aus dem GDC |
| Proben | 9.720 Primärtumoren, 33 Typen | 10.165 (mRNA), 9.759 (integriert) | 10.224, 32 Typen | 4.434, 19 Typen | etwa 9.500, 33 Typen |
| Gene | 9.089 (exprimiert, ohne Geschlechtsgene) | variabel exprimierte Gene | 2.000 variabelste | | 200 |
| Gewebe-Effekt | bleibt drin (ist die Frage) | bleibt drin | **herausgerechnet** | bleibt drin | bleibt drin |
| Dimensionsreduktion | Hauptkomponentenanalyse, UMAP | iCluster (latente Variablen) | keine | t-SNE | t-SNE |
| Clustering | spektral + zweites Verfahren (geplant) | Konsens-Clustering, iCluster | k-Means | auf der t-SNE-Karte | keins (kNN überwacht) |
| Darstellung | Hauptkomponenten, UMAP | TumorMap | Heatmaps | t-SNE | t-SNE |
| Bewertung | Nachbarschaftsanteile, Histologie, Robustheit | Überleben, Mutationen, Histologie | Signaturen, Überleben | Merkmale der Cluster | kNN-Genauigkeit, Überleben |

**Wo wir dasselbe finden:** Die Tumortypen, die bei uns am wenigsten eigenständig sind (Mastdarm 34 %, Speiseröhre 46 %, Karzinosarkom der Gebärmutter 50 %, Gallengang 58 % Nachbarn aus dem eigenen Typ),
sind bei Hoadley et al. ebenfalls auf mehrere iCluster verteilt (Speiseröhre, Karzinosarkom, Gallengang; Mastdarm geht dort im Darm-Cluster auf).
Die Gruppen Plattenepithel, Magen-Darm, Niere und Gehirn finden alle Paper. Unsere Aufteilungen in histologische Untertypen (Speiseröhre, Gebärmutterhals, Brust nach Östrogenrezeptor) passen zu Xiao et al. (basal-artiger Brustkrebs abseits) und zu den Paper aus Abschnitt 1.5.

**Was bei uns anders ist:**

1. **Nur Genexpression, aber alle 33 Tumortypen und sorgfältige Aufbereitung** (Batch-Korrektur, Probenauswahl, Geschlechtsgene, Prüfung von Platten- und Geräteeffekten). Hoadley et al. mischen Datenarten, deshalb sind ihre 28 iCluster stark von der Kopienzahl geprägt (47 %).
2. **Nachbarschaft als Maß der Ähnlichkeit** (Anteile der 15 nächsten Nachbarn) statt nur eines Bildes. Das finden wir so in keinem Paper.
3. **Spektrales Clustering über alle Tumortypen** ist in der Literatur nicht belegt; die Paper nutzen Konsens-Clustering, iCluster und k-Means.
4. **Robustheit gegenüber Parametern und Zufallsstartwert** wird in den t-SNE-Papern kaum geprüft.

---

## 4. Teil 1: Clustering – was die Literatur nahelegt

### 4.1 Spektrales Clustering

- **Graph:** Wir haben den Nachbarschaftsgraph schon (`nachbarn_eingabe.npy`, 15 nächste Nachbarn in allen Genen). Er ist dünn besetzt und lässt sich direkt als Ähnlichkeitsgraph verwenden; das passt zur Erklärung in `umap_erklaerung.md`, Abschnitt 7.
- **Anzahl der Cluster:** Eigenwertlücke (*eigengap*) anschauen; die Literatur findet je nach Verfahren 10 bis 28 Gruppen, nicht 33.
- **Nicht auf UMAP-Koordinaten clustern** (Taskesen et al. tun das; unsere Erklärung begründet, warum das heikel ist).

### 4.2 Das zweite Verfahren

| Kandidat | passt zu unseren Daten? |
|---|---|
| **agglomerativ mit Ward-Linkage** auf den ersten 20 bis 50 Hauptkomponenten | **Empfohlen.** Das Dendrogramm zeigt, *welche Tumortypen in welcher Reihenfolge* zusammenwachsen, also direkt unsere Frage. Deterministisch, für 9.720 Proben schnell genug, in TCGA-Arbeiten verbreitet. Gegenstück zum spektralen Verfahren (geometrisch statt Graph). |
| agglomerativ mit Average- oder Complete-Linkage | möglich, Ergebnisse empfindlicher gegenüber Ausreißern; Single-Linkage verkettet Gruppen (Kettenbildung) |
| DBSCAN | **eher ungeeignet:** ein einziger Radius $\varepsilon$ für alle Gruppen, die Tumortypen sind aber sehr verschieden groß (36 bis rund 1.080 Proben) und verschieden dicht; im hochdimensionalen Raum werden Abstände ähnlich, viele Proben würden Rauschen |
| k-Means | wie bei Chen et al.; als Basis zu einfach, steckt aber ohnehin im letzten Schritt des spektralen Clusterings |

### 4.3 Bewertung und Vergleich (aus den Papern übernommen)

- **Kontingenztabelle Cluster × Tumortyp** und **ARI/NMI** (*Adjusted Rand Index*, *Normalized Mutual Information*) gegen den Tumortyp: Welche Tumortypen werden zusammengelegt, welche geteilt?
- **Vergleich mit den mRNA-Gruppen von Hoadley et al.**: Die Zuordnungen pro Probe stehen vermutlich in den Zusatztabellen auf der GDC-Seite des Papers (<https://gdc.cancer.gov/about-data/publications/PanCan-CellOfOrigin>, noch prüfen). Damit lässt sich direkt messen, wie nah unser Ergebnis an der Referenz liegt.
- **Untertypen** wie in unserem UMAP-Notebook gegen die Histologie prüfen.
- **Stabilität** über Zufallsstartwerte und Teilstichproben (Idee des Konsens-Clusterings).
- **Ausblick:** wie Chen et al. die Daten innerhalb jedes Tumortyps zentrieren und erneut clustern. Dann sollten gewebeunabhängige Gruppen (Immun, Hypoxie, Proliferation) entstehen.

---

## 5. Teil 2: Kandidaten für das Paper

Grundfrage der Aufgabe: *Welches Problem löst die Methode, und warum passt sie zu unseren Daten?*

### Empfehlung: Self-Tuning Spectral Clustering

**Zelnik-Manor und Perona 2004**, *Self-Tuning Spectral Clustering* (Advances in Neural Information Processing Systems 17).

- **Problem:** Das klassische spektrale Clustering hat einen globalen Maßstab $\sigma$ im Gauß-Kern. Liegen Gruppen unterschiedlich dicht, passt kein einzelnes $\sigma$. Außerdem muss man die Clusterzahl vorgeben.
- **Idee:** 1. **lokaler Maßstab**: $\sigma_i$ = Abstand von Probe $i$ zu ihrem $K$-ten Nachbarn (im Paper $K = 7$), Gewicht $\exp(-d_{ij}^2 / (\sigma_i \sigma_j))$.
  2. **Clusterzahl automatisch**: Die Eigenvektoren werden so rotiert, dass jede Probe möglichst nur auf einer Achse liegt; die Clusterzahl mit den geringsten Kosten wird gewählt.
- **Warum es zu unseren Daten passt:** Die Tumortypen sind verschieden groß und verschieden kompakt (Brustkrebs breit gestreut mit Untertypen, Prostata oder Schilddrüse eng), und die richtige Gruppenzahl ist offen (33 Typen, aber verwandte Typen verschmelzen und andere zerfallen in Untertypen).
  Außerdem ist der lokale Maßstab **dieselbe Idee wie $\sigma_i$ in UMAP** (Abschnitt 2.3 in `umap_erklaerung.md`): Das ergibt eine durchgehende Geschichte in der Präsentation.
- **Implementierung:** gut machbar: lokaler Maßstab in wenigen Zeilen, Rotation über Gradientenabstieg (im Paper beschrieben). Direkter Vergleich mit dem normalen spektralen Clustering aus Teil 1, weil sich nur Ähnlichkeit und Wahl der Clusterzahl ändern.

### Alternativen

| Paper | löst welches Problem | passt zu unseren Daten, weil | Aufwand |
|---|---|---|---|
| **Traag, Waltman, van Eck 2019**, *From Louvain to Leiden: guaranteeing well-connected communities* (Scientific Reports 9:5233) | Louvain liefert schlecht oder gar nicht zusammenhängende Gruppen; Leiden garantiert verbundene Gruppen | arbeitet direkt auf unserem Nachbarschaftsgraph, keine Clusterzahl nötig, Auflösungsparameter ergibt gröbere oder feinere Gruppen (Gewebefamilien gegen Untertypen); Standard bei Einzelzell-Daten | mittel bis hoch (Verfeinerungsphase) |
| **Campello, Moulavi, Sander 2013**, *Density-Based Clustering Based on Hierarchical Density Estimates* (HDBSCAN, PAKDD) | DBSCAN braucht einen festen Radius; HDBSCAN findet Gruppen verschiedener Dichte und markiert Ausreißer | Tumortypen verschieden dicht; auffällige Proben werden als Rauschen markiert statt erzwungen zugeordnet | mittel (minimaler Spannbaum, verdichteter Baum); auf Hauptkomponenten statt allen Genen rechnen |
| **Chen und Cai 2011**, *Large Scale Spectral Clustering with Landmark-Based Representation* (AAAI) | spektrales Clustering braucht $O(n^2)$ Speicher und eine teure Eigenzerlegung; Landmarken machen es fast linear | passt zum Kurstitel (effiziente Algorithmen); bei 9.720 Proben aber nicht zwingend nötig, eher als Vergleich Laufzeit gegen Genauigkeit | gering bis mittel |
| **Monti et al. 2003**, *Consensus Clustering* (Machine Learning 52:91) | Stabilität und Wahl der Clusterzahl | genau das Verfahren der TCGA-Paper, also direkter Vergleich mit Hoadley et al.; ist aber eher ein Rahmen um ein Verfahren als ein neues Verfahren (mit Betreuer klären) | gering |

---

## Quellen

- Hoadley et al. 2018, Cell: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5957518/>, GDC-Seite mit Zusatzdaten: <https://gdc.cancer.gov/about-data/publications/PanCan-CellOfOrigin>
- Thorsson et al. 2018, Immunity: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5982584/>
- Malta et al. 2018, Cell: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5902191/>
- Liu et al. 2018, Cell (TCGA-CDR): <https://doi.org/10.1016/j.cell.2018.02.052>
- Chen et al. 2018, Clinical Cancer Research: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5932236/>
- Way et al. 2020, Genome Biology (BioBombe): <https://pmc.ncbi.nlm.nih.gov/articles/PMC7212571/>, Code: <https://github.com/greenelab/biobombe>
- Way und Greene 2018 (Tybalt): <https://arxiv.org/abs/1711.04828>
- Taskesen et al. 2016, Scientific Reports: <https://pmc.ncbi.nlm.nih.gov/articles/PMC4842960/>
- Xiao et al. 2023, Translational Cancer Research: <https://tcr.amegroups.org/article/view/78870/html>
- Li et al. 2017, BMC Genomics: <https://doi.org/10.1186/s12864-017-3906-0>
- Lyu und Haque 2018: <https://www.biorxiv.org/content/10.1101/364323>
- Mostavi et al. 2020, BMC Medical Genomics: <https://pmc.ncbi.nlm.nih.gov/articles/PMC7119277/>
- Rappoport und Shamir 2018, Nucleic Acids Research: <https://pmc.ncbi.nlm.nih.gov/articles/PMC6237755/>
- Newton et al. 2017, TumorMap: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5751940/>
- Genes 2022, Visual Clustering of Transcriptomic Data: <https://doi.org/10.3390/genes13081335>
- Wang et al. 2014, Similarity Network Fusion: <https://doi.org/10.1038/nmeth.2810>
- Zelnik-Manor und Perona 2004, Self-Tuning Spectral Clustering: NIPS 17, <https://papers.nips.cc/paper/2619-self-tuning-spectral-clustering>
- Traag, Waltman, van Eck 2019, Leiden: <https://doi.org/10.1038/s41598-019-41695-z>
- Campello, Moulavi, Sander 2013, HDBSCAN: <https://doi.org/10.1007/978-3-642-37456-2_14>
- Chen und Cai 2011, Landmark-based Spectral Clustering: AAAI 2011
- Monti et al. 2003, Consensus Clustering: <https://doi.org/10.1023/A:1023949509487>
