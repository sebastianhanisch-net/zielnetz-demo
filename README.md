# Das Zielnetz – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-zielnetz-demo.streamlit.app/)**

Demo der Reihe „Lernen mit Merkmalen“ in den Konzepte-Demos für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Reihe fragt, was mit dem Lernen passiert, wenn statt
eines Tabellenfachs je Zustand Gewichte über Merkmalen gelernt werden. Vorher geht es darum, dass die Werte mit Näherung, Bootstrapping und fremden Daten davonlaufen können („Drei Zutaten“); diese
Demo prüft ein Gegenmittel: das **Zielnetz**, also eine eingefrorene Kopie der Gewichte, aus der das Lernziel kommt und die nur alle k Schritte erneuert wird.

Vehikel sind das Baird-Gegenbeispiel und zwei Lagerwege zur Packstation mit stark ungleich verteilten Trainingsdaten („Schnelldreher“).

## Warum dieses Problem

Das Zielnetz ist aus dem Deep-Q-Learning als Stabilisierer bekannt. Ohne Netz und mit linearer Näherung lässt sich genau sagen, was es kann: Es verändert, **ob** das Lernen ankommt, nicht **wo** es ankäme.

## Modell

- **Bewerten einer festen Politik** (kein Maximum, kein Steuern) mit linearer Näherung: Werte = Φ·w.
- **Erwartete Aktualisierung**: jeder Schritt berücksichtigt alle Zustände mit ihrer Datenverteilung d; gewürfelt wird nur in der Stichproben-Gegenprobe und beim Replay-Puffer.
- **Zielkopie** z, alle k Schritte erneuert: w ← w + α(b + B·z − C·w) mit C = Φ'DΦ, B = γΦ'DPΦ, b = Φ'Dr, A = C − B. Eine Periode ist w_neu = M_k·z + S_k·b mit S_k = α·Σ(I − αC)^i und M_k = I − S_k·A.
- **Stabil** heißt: größter Betrag der Eigenwerte (Spektralradius) von M_k unter 1. Für k → ∞ wird M_k zu C⁻¹B, der angepassten Iteration.
- **Baird** (Gegenbeispiel nach Sutton und Barto, hier mit Belohnung −1 je Schritt statt 0, also wahrem Wert −100 statt 0): 7 Zustände, 8 Gewichte, γ = 0,99, Daten gleichverteilt; der wahre Wert
  ist mit den Merkmalen exakt darstellbar.
- **Lager 3×2 und 5×2**: kürzester Weg zur Packstation, je Schritt −1, γ = 1. Daten: Mischgewicht 0,9, also 90 % der Updates gezielt an drei Plätzen, der Rest gleich auf alle (tatsächlicher Anteil an den drei
  Plätzen 96 % im Lager 3×2 und 93 % im Lager 5×2). Merkmale 3×2: je Gang und je Tiefe ein Gewicht; 5×2: Konstante, Gang (auf 0 bis 1 skaliert), Tiefe. Die Lager sind ausgesucht.
- **Schrittmaß** in Vielfachen von 1/λmax (größter Eigenwert von C); die Befunde unten nennen 0,5/λmax, wenn nichts anderes steht.

## Methodik

Die Periodenabbildung wird über die Eigenwerte von C geschlossen ausgewertet. Die stabilen Perioden gelten für jedes k von 1 bis 20 000: einzeln gerechnet bis zu der Periode, bei der (1 − αλ)^k für
alle Eigenwerte unter 1e-13 liegt, danach gilt das Urteil des Grenzwerts (gegen die vollständige Rechnung geprüft). Die Häufigkeit über alle Lagerfälle, die Puffer und die Stichprobenläufe liegen vorgerechnet in `zin_tabelle.json` (`python tools/zin_erzeugen.py`,
Prüfen mit `--check`).

## Befunde (gemessen, keine Behauptungen)

### Die Periode in den drei Beispielen

Schrittmaß 0,5/λmax, sofern nichts anderes steht.

| Frage | Befund |
|---|---|
| Läuft die angepasste Iteration (k → ∞) zusammen? | Baird: ja (Radius 0,990). Lager 3×2: ja (Radius 0,686). Lager 5×2: nein (Radius 1,565). |
| Welche Perioden sind stabil? | Baird: k = 4 bis 20 000. Lager 3×2: k = 12 bis 20 000. Lager 5×2: keine von 1 bis 20 000, auch bei den sechs anderen Schrittmaßen (0,025 bis 1,9/λmax) keine. |
| Hängt die untere Grenze am Schrittmaß? | Ja. Baird: 58, 15, 7, 4, 2 bei 0,025, 0,1, 0,25, 0,5, ab 1,0/λmax. Lager 3×2: 218, 55, 23, 12, 6, 4 bei 0,025 bis 1,5/λmax. |
| Sind die stabilen Perioden zusammenhängend? | Nicht immer: Lager 3×2 bei 1,9/λmax ist k = 2 stabil, k = 3 nicht, ab k = 4 wieder. |
| Sind längere Perioden besser? | Nicht beliebig: knapp über der Grenze kann länger schneller sein, sehr lange Perioden bremsen. Nach 30 000 Schritten: Lager 3×2 Fehler 0,0065 bei k = 12 und 0 (bis auf Rundung) bei k = 20; Baird (Start-Fehler 104) 0 bei k = 10, 5,49 bei k = 100, 82,80 bei k = 1 000. Bei langen Perioden (geprüft k = 100 bis 20 000) liegt der Baird-Fehler nach n Perioden bei 112 · 0,99^n: 30 000 Schritte sind bei k = 100 dreihundert Perioden, bei k = 1 000 dreißig. |
| Sieht Lager 5×2 nur geheilt aus? | Mit k = 3 000 (Start 1,73): Fehler 0,907 nach 3 000 Schritten, 115 nach 30 000, 3,8·10¹⁹ nach 300 000. Die 0,907 sind kein Lernerfolg: Die erste Periode schätzt an allen neun Plätzen −1, nach zwei Perioden ist der Fehler 1,18, nach drei 2,81. |
| Wo käme das Lernen an? | Am TD-Punkt, bei jedem k derselbe (S_k ist für 0 < α < 2/λmax regulär). Baird und Lager 3×2: Fehler 0 (bis auf Rundung). Lager 5×2: Fehler 2,62, schlechter als nichts zu lernen (1,73); bei den sieben geprüften Schrittmaßen erreicht ihn keine Periode von 1 bis 20 000. |

### Wie oft hilft ein Zielnetz?

Alle Drei-Platz-Mengen der Lager mit 2 bis 6 Gängen und 2 bis 6 Plätzen je Gang, soweit höchstens 24 Zustände, mit jeder Station vom ersten bis zum letzten Gang, Mischgewicht
0,9 und 0,99, zwei Merkmalsarten; gezählt sind die Fälle, die ohne Zielnetz bei kleinem Schrittmaß davonlaufen.

| Merkmale | Mischgewicht | instabil ohne Zielnetz | volle Anpassung läuft zusammen | nur endliche Perioden | keine Periode 1 bis 20 000 |
|---|---|---|---|---|---|
| Konstante, Gang, Tiefe | 0,9 | 2 480 | 2 065 | 14 | 401 |
| Konstante, Gang, Tiefe | 0,99 | 3 470 | 2 754 | 23 | 693 |
| je Gang und je Tiefe ein Gewicht | 0,9 | 582 | 574 | 2 | 6 |
| je Gang und je Tiefe ein Gewicht | 0,99 | 630 | 618 | 4 | 8 |
| **Zusammen** | | **7 162** | **6 011** | **43** | **1 108** |

- In allen 6 011 Fällen, in denen die volle Anpassung zusammenläuft, gibt es beim Schrittmaß 0,5/λmax eine stabile Periode bis 20 000 (kleinste im Median 96, höchstens 8 078).
- Die 43 Ausnahmen (nur endliche Perioden helfen) liegen knapp über der Grenze: Radius der vollen Anpassung 1,0001 bis 1,0224.
- In den 1 108 Fällen ohne stabile Periode wächst der Abstand bei k = 3 000 auf lange Sicht je Schritt in allen 1 108 langsamer als bei k = 1: die Periode bremst, ohne zu heilen.
- Von diesen 1 108 Fällen hatten bei 0,1/λmax keiner, bei 1,0/λmax keiner und bei 1,9/λmax 117 eine stabile Periode.
- Gespiegelte Lager zählen eigens. Beim Merkmal „Gang“ als Zahl ändert die Spiegelung die Merkmalskoordinaten, und daran hängt Semi-Gradient-TD: Mit der Station links der Mitte (nahe Gang 1) sind bei\n  Mischgewicht 0,9 nur 120 Mengen instabil, rechts der Mitte 2 313 (bei 0,99: 214 und 3 200). Mit je einem Gewicht je Gang und Tiefe sind beide Seiten gleich (282 bzw. 305), weil die Spiegelung dort nur\n  Gewichte vertauscht.

### Zwei Zustände (w und 2w)

Sutton und Barto, Beispiel 11.1 (nach Tsitsiklis und Van Roy): Bei voller Anpassung und **gleicher Gewichtung beider Zustände** wächst w je Periode um den Faktor γ(6 − 4ε)/5. Bei γ = 0,99 sind das 1,1088 für ε = 0,1
(läuft davon) und 0,9504 für ε = 0,3 (läuft zusammen). Mit α = 0,2 liegt der Faktor jeder Periode k zwischen 1 und diesem Wert, das Zielnetz bremst also, dreht aber nichts um. Bei Gewichtung nach den Besuchen
(Start im ersten Zustand) wäre der Faktor γ(4 − 2ε)/(4 + ε) und damit unter 1.

### Replay

Zieht man gleichverteilt aus einem Puffer, lernt man die Verteilung seines Inhalts. Je Fall 1 000 zufällig gefüllte Puffer, Zufalls-Seed 9 (Anteil mit instabiler Zusammensetzung in %; „Anteil“ ist der
tatsächliche Anteil der gezielten Plätze bzw. von Zustand 7 an den Daten). Ein zweiter Zufalls-Seed (10) liegt im Diagramm daneben. Als instabil zählt ein Puffer erst, wenn
der kleinste Realteil unter −0,000001 liegt: Viele kleine Puffer haben einen Eigenwert genau null, den die Rechnung je nach Rechner um etwa 0,00000001 daneben ausgibt.

| Fall | Verteilung selbst | N = 10 | N = 30 | N = 100 | N = 1 000 |
|---|---|---|---|---|---|
| Lager 5×2, Anteil 67 % | stabil | 29,0 | 14,5 | 2,2 | 0,0 |
| Lager 5×2, Anteil 77 % | stabil | 48,7 | 38,7 | 30,0 | 3,5 |
| Lager 5×2, Anteil 83 % | instabil | 61,4 | 66,1 | 76,2 | 98,6 |
| Lager 5×2, Anteil 93 % | instabil | 81,8 | 94,6 | 100,0 | 100,0 |
| Lager 3×2, Anteil 92 % | stabil | 44,9 | 31,5 | 18,7 | 0,1 |
| Lager 3×2, Anteil 96 % | instabil | 66,1 | 63,9 | 73,6 | 97,7 |
| Baird, Anteil 83 % in Zustand 7 | instabil | 0,2 | 6,9 | 31,6 | 98,9 |
| Baird, Anteil 91 % in Zustand 7 | stabil | 0,0 | 0,2 | 0,3 | 0,0 |
| Baird, gleichverteilt | instabil | 60,6 | 100,0 | 100,0 | 100,0 |

Ein kleiner Puffer streut: er kann eine stabile Verteilung instabil machen (Lager 5×2 mit Anteil 67 %, N = 10: 29,0 % der Puffer) und eine instabile zufällig stabil (Anteil 83 %, N = 10: 38,6 %). Je größer
der Puffer in diesen Fällen, desto näher kommt er am Ende an das Urteil der Verteilung, aber nicht Schritt für Schritt (Lager 3×2 mit Anteil 96 %: bei N = 30 etwas seltener instabil als bei N = 10). Bei
N = 1 000 sind aus den stabilen Verteilungen nur wenige Puffer instabil, aus den instabilen fast alle (Zufalls-Seeds 9 bis 28: höchstens rund 6 % bzw. mindestens 96 %; Messung dieser README, nicht im
Test).

**Alte Daten.** Bewertet man die Zielpolitik selbst (stabil), liegen aber noch Übergänge aus den Schnelldreher-Daten (Mischgewicht 0,9) im Puffer, kippt das Lager 5×2 ab 85,8 % alten Daten, das Lager 3×2
erst ab 98,0 %.

**Jeden Platz nur einmal behalten** (gleichverteilt statt nach Häufigkeit): der kleinste Realteil geht im Lager 5×2 von −0,0459 auf +0,0322, im Lager 3×2 von −0,0106 auf +0,2000 (beide stabil), bei Baird
bleibt er bei −0,2393 (schon gleichverteilt, läuft trotzdem davon). Keine allgemeine Heilung.

### Stichproben

Gegenprobe mit Zufall: je Schritt ein Zustand aus der Datenverteilung, 100 Läufe zu 30 000 Schritten, Schrittmaß 0,5/λmax, Zufalls-Seed 4. „Median“ ist der Fehler nach 30 000 Schritten, „über Start“
die Zahl der Läufe, die schlechter dastehen als am Anfang (Start-Fehler Baird 104, Lager 3×2 1,70, Lager 5×2 1,73).

| Beispiel | k | Median | Läufe über Start |
|---|---|---|---|
| Baird | 1 | läuft über | 100 |
| Baird | 10 | unter 1e-12 | 0 |
| Baird | 100 | 5,49 | 0 |
| Baird | 1 000 | 82,8 | 0 |
| Baird | 3 000 | 101,3 | 0 |
| Lager 3×2 | 1 | läuft über | 100 |
| Lager 3×2 | 10 | 3,6·10⁹² | 100 |
| Lager 3×2 | 100 | unter 1e-12 | 0 |
| Lager 3×2 | 1 000 | 1,4·10⁻⁵ | 0 |
| Lager 3×2 | 3 000 | 0,022 | 0 |
| Lager 5×2 | 1 | 1,0·10¹⁵⁴ | 100 |
| Lager 5×2 | 10 | 1,3·10¹²² | 100 |
| Lager 5×2 | 100 | 2,3·10⁴⁵ | 100 |
| Lager 5×2 | 1 000 | 7,7·10⁵ | 100 |
| Lager 5×2 | 3 000 | 113 | 100 |

Die Stichproben zeigen qualitativ dasselbe Bild wie die erwarteten Aktualisierungen: In jeder Zeile laufen beide davon oder beide nicht. Die Größen weichen teils stark ab (Lager 3×2, k = 10: Median
3,6·10⁹², erwartet 1,2·10⁶). Belegt ist das nur für diese drei Beispiele, dieses Schrittmaß und diese Lauflänge.

## Ehrliche Grenzen

- Erwartete Aktualisierungen mit bekanntem Modell; mit Stichproben nur die oben genannte Gegenprobe.
- Die weiche Kopie (Polyak-Mittelung) ist nicht gemessen.
- Nur lineare Näherung und nur Bewerten; über neuronale Netze und das Steuern sagt die Demo nichts.
- Die Lagerbeispiele sind ausgesucht; die Häufigkeitszählung gilt nur für diese Lager, Merkmale und Datenverteilungen.
- Zhang, Yao und Whiteson (2021) erreichen Konvergenz mit Zielnetz **plus** zwei Projektionen und Ridge-Term, zu einem regularisierten, also verzerrten Ruhepunkt (in Teilen gelesen, nicht nachgerechnet).
- Die Originalarbeiten von Baird (1995) sowie Tsitsiklis und Van Roy (1997) wurden nicht gelesen; Sutton und Barto aus einer Textfassung.

## Befunde und Korrekturen

Gegenüber einer ersten, gröberen Messung:

- Lager 3×2 beim Schrittmaß 0,025/λmax ist ab k = 218 stabil, nicht erst ab 220 (dort war nur ein grobes Raster der Perioden geprüft).
- Die Grenze für alte Daten im Puffer liegt nicht allgemein bei 85 bis 90 %: Lager 5×2 kippt ab 85,8 %, Lager 3×2 erst ab 98,0 %.
- „Keine Periode“ gilt mit dem Schrittmaß: unter den 1 108 Fällen ohne stabile Periode bei 0,5/λmax fand sich bei 1,9/λmax in 117 Fällen doch eine.
- Die erste Häufigkeitszählung ließ die Stationen rechts der Mitte als Spiegelbilder weg. Beim Merkmal „Gang“ als Zahl sind das andere Fälle; jetzt zählen alle Stationen.

## Tests

229 Tests (`pytest tests`).

- **Orakel:** die geschlossene Periodenabbildung gegen eine in reinem Python ausgeschriebene Schleife (mit und ohne Zielkopie), der Spektralradius gegen die Wachstumsrate der Schleife und gegen die
  Gelfand-Formel, k = 1 gegen gewöhnliches TD, sehr großes k gegen die direkte angepasste Iteration (Kleinste Quadrate), der TD-Punkt in Bruchrechnung, die Instabilitätszählung über die volle Matrix.
- **Handwerte:** w und 2w (693/625), Lagerwerte, Baird.
- **Verdikte, Presets, Layout, AppTest:** jeder Regler an seinen Grenzen, jeder Replay-Fall, Permalink, PDF.
- **Zahlen:** die Zahlen dieser README werden nachgerechnet oder gegen die vorgerechnete Tabelle geprüft, sofern nichts anderes dabeisteht. Die Tests rechnen die Tabelle nur in Teilen neu (Puffer und
  Stichproben mit Toleranzband, weil Eigenwerte nahe null an der Rechenbibliothek hängen), `python tools/zin_erzeugen.py --check` vollständig.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `zin_welt.py` | Lager, Baird, Merkmale, Datenverteilungen |
| `zin_ziel.py` | Kern: Periodenabbildung, Spektralradius, stabile Perioden, Verlauf |
| `zin_evaluation.py` | Beispiele, Kennzahlen, Verdikte |
| `zin_messung.py` | Häufigkeit, Puffer, Stichproben (vorgerechnet) |
| `zin_tabelle.py`, `zin_tabelle.json` | vorgerechnete Zahlen |
| `tools/zin_erzeugen.py` | erzeugt und prüft `zin_tabelle.json` |
| `zin_rng.py` | SplitMix64, wortgleich aus dem Messkern der Reihe |
| `zin_constants.py`, `zin_presets.py`, `zin_layout.py`, `zin_visualization.py`, `zin_pdf_export.py` | Regler, Presets, Kopf, Diagramme, PDF |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `tests/` | Handwerte, Orakel, Verdikte, Presets, Layout, AppTest, Zahlen der README |

## Bewusst nicht enthalten

- Weiche Zielkopie (Polyak), Zielnetz beim Steuern (Q-Learning), neuronale Netze.
- Projektionen und Ridge-Term nach Zhang, Yao und Whiteson.
- Gradientenverfahren und Emphatic-TD (dafür steht in der Reihe die Demo „Richtige Gradienten“).
- Mehrschritt-Ziele und Eligibility Traces.

## Abgrenzung

- `dqn-demo`: Netz mit Zufall; Zielnetz und Replay sind dort einzeln und zusammen verglichen, das Ergebnis ist aber stark seed-abhängig und ohne saubere Rangfolge.
- `abdeckungsluecke-demo`: Fitted Q aus Logdaten mit nie gefahrenen Paaren. Das Zielnetz mit sehr großem k ist eine angepasste Iteration derselben Familie, hier aber nur zum Bewerten und in den drei Beispielen ohne Datenlücke.
- In der Reihe: „Drei Zutaten: wenn Werte davonlaufen“ zeigt das Davonlaufen, „Richtige Gradienten“ ein anderes Gegenmittel.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 9713
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
