"""Das Zielnetz – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Lineares TD-Lernen, bei dem das Lernziel aus einer eingefrorenen Kopie der Gewichte kommt, die nur alle k Schritte erneuert wird. Wann hilft das gegen das
Davonlaufen der Werte? Gerechnet wird mit erwarteten Aktualisierungen (ohne Würfeln); die teureren Zählungen liegen vorgerechnet in `zin_tabelle.json`
(Neuberechnung: `tools/zin_erzeugen.py`).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import zin_constants as C
import zin_evaluation as ev
import zin_tabelle as T
import zin_ziel as Z
from zin_evaluation import bereichstext, fehlertext, ganz, komma
from zin_layout import dunkles_design, kopf_css
from zin_welt import anteil_an_plaetzen, baird_verteilung
from zin_pdf_export import bericht
from zin_presets import init_session_state_defaults, load_permalink_settings, sidebar_presets, sync_query_params
from zin_visualization import figur_alt, figur_perioden, figur_puffer, figur_radius, figur_verlauf, figur_w2w

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Das Zielnetz – Sebastian Hanisch", layout="wide")

PUNKTE = np.unique(np.round(10 ** np.linspace(0, np.log10(300000), 90)).astype(int))     # Zeitachse der Fehlerkurven
KS_BILD = np.unique(np.concatenate([np.arange(1, 201), np.round(10 ** np.linspace(np.log10(200), np.log10(Z.K_GRENZE), 160)), np.array(C.K_WERTE)])).astype(int)


@st.cache_data(show_spinner=False)
def _analyse(name, k, faktor):
    return ev.analysiere(name, k, faktor)


@st.cache_data(show_spinner=False)
def _radien(name, faktor):
    a = ev.aufgabe(name)
    return Z.radien(a, faktor / a.lambda_max, KS_BILD)


@st.cache_data(show_spinner=False)
def _verlauf(name, k, faktor, punkte):
    a = ev.aufgabe(name)
    return Z.verlauf(a, faktor / a.lambda_max, k, punkte)


@st.cache_data(show_spinner=False)
def _periodentabelle(name, faktor):
    a = ev.aufgabe(name)
    alpha = faktor / a.lambda_max
    return [{"Periode k": ganz(k), **{f"nach {ganz(n)} Schritten": fehlertext(Z.fehler(a, Z.zustand(a, alpha, k, n)[0])) for n in (3000, 30000, 300000)}}
            for k in (1, 3, 10, 30, 100, 300, 1000, 3000)]


@st.cache_data(show_spinner=False)
def _alt_daten():
    anteile = [round(float(x), 2) for x in np.arange(0, 1.0001, 0.02)]
    return anteile, [ev.alt_re_min("lager52", x) for x in anteile], [ev.alt_re_min("lager32", x) for x in anteile], ev.alt_schwelle("lager52"), ev.alt_schwelle("lager32")


def _radius_text(rho):
    return komma(rho, 4) if rho < 100 else fehlertext(rho)


def _fall_name(name, p):
    """Beschriftung eines Replay-Falls mit dem tatsächlichen Anteil (nicht dem Mischgewicht p)."""
    if name == "baird":
        if p == 0:
            return "Baird, gleichverteilt"
        return f"Baird, {komma(100 * baird_verteilung(p)[6], 0)} % in Zustand 7"
    l, plaetze = ev.lager_von(name)
    return f"{C.BEISPIEL_NAMEN[name].split(' (')[0]}, {komma(100 * anteil_an_plaetzen(l, plaetze, p), 0)} % an den drei Plätzen"


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in zin_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧊 Das Zielnetz")

summe = T.haeufig_summe()
st.markdown(
    f"""
Ein Lerner soll für jeden Zustand den **Wert** schätzen, also die erwartete Summe der Belohnungen bis zum Ende. Statt eines Fachs je Zustand lernt er **Gewichte** über wenigen
**Merkmalen**. Mit dieser Näherung kann das Lernen **davonlaufen**: Die Werte wachsen ohne Grenze. Ein bekanntes Gegenmittel ist das **Zielnetz**, eine eingefrorene Kopie der Gewichte, die
das Lernziel liefert und nur alle **k Schritte** erneuert wird. Diese Demo prüft, wann das hilft.

**Ergebnis in einem Satz:** In den geprüften Lagerfällen hilft ein Zielnetz fast nur, wenn das Lernen auch bei voll angepasstem Ziel zusammenläuft (jedes Ziel wird fertig gelernt, bevor das nächste entsteht).
Läuft es dabei davon, verzögert eine lange Periode das meist nur: in {ganz(summe['nie'])} von {ganz(summe['nur_endlich'] + summe['nie'])} solchen Lagerfällen machte keine Periode von 1 bis 20 000 das Lernen
stabil (Schrittmaß 0,5/λmax).

Weiter unten: **das Beispiel Periode für Periode**, **Hilft die Periode?**, **Wie oft hilft ein Zielnetz?**, **Was heißt k → ∞?**, **Sieht es nur geheilt aus?**, **Replay**, **Wo die Annahmen
enden** und die **Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert Das Zielnetz", expanded=True):
    st.markdown(
        """
1. **Merkmale und Gewichte:** Jeder Zustand wird durch ein paar Zahlen beschrieben, die Merkmale (zum Beispiel: welcher Gang, welche Tiefe). Der geschätzte Wert ist die Summe „Merkmal mal
Gewicht“. Gelernt werden die Gewichte, nicht eine Zahl je Zustand; so teilen sich Zustände das Gelernte.
2. **TD-Lernen:** Nach einem Schritt vergleicht der Lerner seinen Wert mit dem **Ziel** „Belohnung + γ · geschätzter Wert des nächsten Zustands“ und schiebt die Gewichte ein wenig in seine
Richtung. Das Ziel stammt selbst aus der Schätzung (Bootstrapping). γ (höchstens 1) ist der Abzinsungsfaktor, das **Schrittmaß** α bestimmt, wie weit die Gewichte dabei verschoben werden.
3. **Erwartete Aktualisierung:** Außer in der Stichproben-Gegenprobe und beim Replay-Puffer wird nicht gewürfelt: Jeder Schritt berücksichtigt alle Zustände mit dem Anteil, mit dem sie in den
Daten vorkommen. So sieht man das Verfahren ohne Zufall. Ein „Schritt“ unten ist eine solche erwartete Aktualisierung.
4. **Zielnetz** (der Name kommt aus dem Deep-Q-Learning; hier ist nichts ein neuronales Netz): Das Ziel wird aus einer **Kopie** der Gewichte gebildet, die k Schritte lang unverändert bleibt.
Danach wird sie erneuert. k Schritte mit einer Kopie heißen eine **Periode**.
5. **Die beiden Ränder:** k = 1 ist gewöhnliches TD ohne Zielnetz. Bei sehr großem k wird jedes Ziel vollständig angepasst, bevor das nächste entsteht (**angepasste Iteration**).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Beispiel und Periode")
    bsp = st.selectbox("Beispiel", options=C.BEISPIELE, key="bsp_wahl", format_func=C.BEISPIEL_NAMEN.get,
                       help="Baird: das bekannte Gegenbeispiel. Lager: Wege zur Packstation mit stark ungleich verteilten Daten.")
    k = st.select_slider("Periode k (Schritte je Zielkopie)", options=C.K_WERTE, key="k_wahl", format_func=ganz,
                         help="k = 1 ist TD ohne Zielnetz.")
    faktor = st.select_slider("Schrittmaß α (Vielfaches von 1/λmax)", options=C.ALPHA_WERTE, key="alpha_wahl", format_func=lambda x: komma(x, 3).rstrip("0").rstrip(","),
                              help="λmax ist der größte Eigenwert der Merkmals-Kovarianz Φ'DΦ. Unter 2 läuft das Anpassen an ein festes Ziel zusammen.")
    st.header("⚙️ Kurz und lang")
    n_kurz = st.select_slider("Kurzer Lauf: Schritte", options=C.N_KURZ_WERTE, key="nkurz_wahl", format_func=ganz,
                              help="Der lange Lauf ist hundertmal so lang. Gilt für das Experiment „Sieht es nur geheilt aus?“.")
    st.header("⚙️ Zwei Zustände (w und 2w)")
    gamma = st.slider("Abzinsung γ", C.GAMMA_MIN, C.GAMMA_MAX, key="gamma_slider", step=0.01, help="Gilt nur für das Experiment „Was heißt k → ∞?“.")
    eps = st.slider("Ende mit Wahrscheinlichkeit ε", C.EPS_MIN, C.EPS_MAX, key="eps_slider", step=0.01, help="Wie oft der zweite Zustand die Fahrt beendet.")
    st.header("⚙️ Replay")
    fall = st.selectbox("Fall (Verteilung, aus der der Puffer gefüllt wird)", options=range(len(C.PUFFER_FAELLE)), key="fall_wahl",
                        format_func=lambda i: _fall_name(*C.PUFFER_FAELLE[i]))
    n_puffer = st.select_slider("Puffergröße N", options=C.PUFFER_GROESSEN, key="puffer_wahl", format_func=ganz)
    alt = st.slider("Anteil alter Daten im Puffer", C.ALT_MIN, C.ALT_MAX, key="alt_slider", step=C.ALT_STEP, format="%.2f",
                    help="Für die Lager: wie viel des Pufferinhalts noch von den Schnelldreher-Daten stammt, während die Zielpolitik bewertet wird.")

sync_query_params({"bsp_wahl": bsp, "k_wahl": k, "alpha_wahl": faktor, "nkurz_wahl": n_kurz, "gamma_slider": gamma, "eps_slider": eps,
                   "fall_wahl": fall, "puffer_wahl": n_puffer, "alt_slider": alt})

a = ev.aufgabe(bsp)
an = _analyse(bsp, int(k), float(faktor))
namen = ev.zustandsnamen(bsp)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric(f"Radius je Periode (k = {ganz(k)})", _radius_text(an.rho), delta="unter 1: läuft zusammen", delta_color="off")
m2.metric("Radius bei voller Anpassung (k → ∞)", _radius_text(an.rho_angepasst), delta="hängt nicht am Schrittmaß", delta_color="off")
m3.metric(f"Fehler nach {ganz(C.N_REF)} Schritten", fehlertext(an.fehler_ref), delta=f"Start: {fehlertext(an.fehler_start)}", delta_color="off")
st.caption(
    f"{C.BEISPIEL_NAMEN[bsp]}, k = {ganz(k)}, α = {komma(an.alpha, 4)} (= {komma(float(faktor), 3).rstrip('0').rstrip(',')}/λmax). **Radius** heißt hier: Faktor, um den sich der Abstand zum "
    "Ruhepunkt je Periode auf lange Sicht ändert (größter Betrag der Eigenwerte); unter 1 schrumpft er. **Fehler**: Wurzel des mittleren quadratischen Unterschieds zwischen geschätztem und "
    + ("wahrem Wert, alle 7 Zustände gleich gewichtet." if bsp == "baird" else "wahrem Wert, gewichtet mit den Besuchen der Zielpolitik (nicht mit den Trainingsdaten).")
)

st.markdown("## ❓ Kernfrage: Läuft es auch zusammen, wenn jedes Ziel voll angepasst wird?")
kind, text = ev.verdict_angepasst(an.rho_angepasst)
getattr(st, kind)(text)

zeilen_pdf = [("Beispiel", C.BEISPIEL_NAMEN[bsp]), ("Periode k", ganz(k)), ("Schrittmaß alpha", komma(an.alpha, 4)),
              ("Radius je Periode", _radius_text(an.rho)), ("Radius bei voller Anpassung", _radius_text(an.rho_angepasst)),
              ("Stabile Perioden (1 bis 20 000)", bereichstext(an.bereiche)), (f"Fehler nach {ganz(C.N_REF)} Schritten", fehlertext(an.fehler_ref)),
              ("Fehler am Start", fehlertext(an.fehler_start)), ("Fehler am Ruhepunkt (TD-Punkt)", fehlertext(an.fehler_td_punkt))]
verdikte_pdf = [ev.verdict_angepasst(an.rho_angepasst)[1], ev.verdict_periode(an.k, an.stabil, an.bereiche, an.fehler_ref, an.fehler_start, an.rho_angepasst)[1]]
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    st.session_state["pdf"] = (bericht("Das Zielnetz", zeilen_pdf, verdikte_pdf), (bsp, k, faktor))
if st.session_state.get("pdf", (None, None))[1] == (bsp, k, faktor):
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="zielnetz.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")

# --- Wachsendes Beispiel --------------------------------------------------------------------------------------------------------------------

st.subheader("🧩 Das Beispiel Periode für Periode")
if bsp == "baird":
    st.caption(
        "**Baird-Gegenbeispiel** nach Sutton und Barto: 7 Zustände, 8 Gewichte, γ = 0,99. Die bewertete Politik springt immer in Zustand 7, die Daten sind gleich über alle Zustände verteilt. "
        "Anders als im Buch kostet hier jeder Schritt −1 statt 0; der wahre Wert ist damit überall −100 statt 0 und mit den 8 Merkmalen genau darstellbar. Start: alle Gewichte 1, nur das siebte 10."
    )
elif bsp == "lager32":
    st.caption(
        "**Lager 3×2:** drei Gänge mit je zwei Plätzen, vorn eine Querfahrt, Packstation vorn in Gang 1. Bewertet wird der kürzeste Weg zur Station (je Schritt −1, γ = 1). Merkmale: je Gang und je Tiefe "
        "ein Gewicht. **Schnelldreher-Daten:** 90 % der Updates gehen gezielt an drei Plätze, der Rest gleich auf alle fünf (tatsächlich 96 % an den drei). Das sind einzelne Übergänge ohne die folgende Fahrt "
        "(wie ein Scan am Entnahmeplatz); wer ganze Fahrten trainiert, hat die Verteilung der bewerteten Politik und läuft nicht davon. Die wahren Werte sind hier exakt darstellbar."
    )
else:
    st.caption(
        "**Lager 5×2:** fünf Gänge mit je zwei Plätzen, vorn eine Querfahrt, Packstation vorn in Gang 3. Bewertet wird der kürzeste Weg zur Station (je Schritt −1, γ = 1). Merkmale: eine Konstante, der Gang "
        "(auf 0 bis 1 skaliert) und die Tiefe. **Schnelldreher-Daten:** 90 % der Updates gehen gezielt an drei Plätze (Gang 1 vorn, Gang 3 hinten, Gang 5 hinten), der Rest gleich auf alle neun (tatsächlich 93 %). "
        "Das sind einzelne Übergänge ohne die folgende Fahrt (wie ein Scan am Entnahmeplatz); wer ganze Fahrten trainiert, hat die Verteilung der bewerteten Politik und läuft nicht davon. Die Lage ist ausgesucht."
    )
m_schau = st.select_slider("Perioden anzeigen", options=C.PERIODEN_SCHAU, value=C.DEFAULT_SCHAU, key="schau_wahl",
                           help="0 ist der Start. Eine Periode sind k Schritte mit derselben Zielkopie.")
w_m, z_m = Z.zustand(a, an.alpha, int(k), int(m_schau) * int(k))
st.plotly_chart(figur_perioden(namen, a.v, Z.werte(a, z_m), Z.werte(a, w_m), int(m_schau)), width="stretch", key="bild_perioden")
st.caption(
    f"Nach {m_schau} Perioden (= {ganz(int(m_schau) * int(k))} Schritte) liegt der Fehler bei **{fehlertext(Z.fehler(a, w_m))}** (Start {fehlertext(an.fehler_start)}). „Zielkopie“ ist die Kopie, "
    "aus der die Ziele der gerade abgeschlossenen Periode gebildet wurden. Sehr große Werte werden im Bild bei 10¹² abgeschnitten."
)

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Hilft die Periode?")
st.caption("Regler: Beispiel, Periode k, Schrittmaß α. Die stabilen Perioden gelten für jedes k von 1 bis 20 000 (ab großem k über den Grenzwert).")
st.plotly_chart(figur_radius(KS_BILD, _radien(bsp, float(faktor)), an.rho_angepasst, int(k)), width="stretch", key="bild_radius")
kind, text = ev.verdict_periode(an.k, an.stabil, an.bereiche, an.fehler_ref, an.fehler_start, an.rho_angepasst)
getattr(st, kind)(text)
st.markdown(f"**Stabile Perioden bei α = {komma(an.alpha, 4)}:** {bereichstext(an.bereiche)} (für k von 1 bis 20 000).")
st.caption(
    "Ein Radius über 1 bei großem k wird je Schritt trotzdem fast 1 (ein Radius von 1,5 über 1 000 Schritte sind je Schritt rund 1,0004): das Davonlaufen wird langsam, hört aber nicht auf. "
    "Die stabilen Perioden müssen nicht zusammenhängen (Lager 3×2 bei α = 1,9/λmax: 2 ja, 3 nicht), darum steht hier eine Liste und kein „ab k“."
)
verl = {f"mit Zielnetz, k = {ganz(k)}": (_verlauf(bsp, int(k), float(faktor), PUNKTE), C.FARBE_LERNER), "ohne Zielnetz (k = 1)": (_verlauf(bsp, 1, float(faktor), PUNKTE), C.FARBE_REF)}
st.plotly_chart(figur_verlauf(PUNKTE, verl, an.fehler_start), width="stretch", key="bild_verlauf")
td_satz = (f"**Wo das Lernen ankäme, ändert die Periode nicht:** Der Ruhepunkt (A·w = b, der **TD-Punkt**) ist bei jedem k derselbe. Sein Fehler ist hier **{fehlertext(an.fehler_td_punkt)}** "
           f"(Start {fehlertext(an.fehler_start)}).")
if an.fehler_td_punkt > an.fehler_start:
    td_satz += " Er ist also schlechter als gar nicht zu lernen."
if not an.bereiche:
    td_satz += " Mit diesem Schrittmaß erreicht ihn das Lernen bei keiner Periode von 1 bis 20 000."
st.markdown(td_satz)
with st.expander("Fehler je Periode und Laufzeit (dieses Beispiel, dieses Schrittmaß)"):
    st.table(_periodentabelle(bsp, float(faktor)))
with st.expander("Gegenprobe mit Stichproben (100 Läufe, vorgerechnet)"):
    st.markdown(
        f"Statt der Erwartung zieht jeder Lauf je Schritt einen Zustand aus den Daten (30 000 Übergänge, Schrittmaß fest {komma(C.STICH_ALPHA, 1)}/λmax, unabhängig vom Regler; Zufalls-Seed {C.STICH_SEED})."
    )
    st.table([{"Periode k": ganz(z["k"]),
               "Fehler (Median)": "über 10³⁰⁰" if z["median"] is None else fehlertext(z["median"]),
               "Fehler (90 % der Läufe höchstens)": "über 10³⁰⁰" if z["q90"] is None else fehlertext(z["q90"]),
               "Läufe schlechter als der Start": f"{z['ueber_start']} von {C.STICH_LAEUFE}"} for z in T.stich_zeilen(bsp)])

st.markdown("---")

# --- Häufigkeit -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie oft hilft ein Zielnetz?")
h = T.laden()["haeufigkeit"]
st.markdown(
    f"Alle Drei-Platz-Mengen der Lager mit 2 bis 6 Gängen und 2 bis 6 Plätzen je Gang, soweit höchstens 24 Zustände, mit jeder Station vom ersten bis zum letzten Gang "
    f"({ganz(h['drei_platz_mengen'])} Mengen je Merkmalsart und Mischgewicht). Das "
    "Mischgewicht p (90 % oder 99 %) ist der Anteil der Updates, die gezielt an diese drei Plätze gehen; der Rest verteilt sich gleich auf alle. Gezählt sind nur die Fälle, die ohne "
    "Zielnetz bei kleinem Schrittmaß davonlaufen. Vorgerechnet, Schrittmaß 0,5/λmax."
)
ART_TEXT = {"linear": "Konstante, Gang, Tiefe", "gang+tiefe": "je Gang und je Tiefe ein Gewicht"}
st.table([{"Merkmale": ART_TEXT[z["art"]], "Mischgewicht": f"{komma(100 * z['anteil'], 0)} %", "instabil ohne Zielnetz": z["instabil"],
           "volle Anpassung läuft zusammen": z["angepasst_stabil"], "nur endliche Perioden helfen": z["nur_endlich"], "keine Periode 1 bis 20 000": z["nie"]} for z in h["zeilen"]])
st.markdown(
    f"**Zusammen:** {ganz(summe['instabil'])} instabile Fälle. Bei {ganz(summe['angepasst_stabil'])} läuft die volle Anpassung zusammen, und bei jedem davon gibt es eine stabile Periode bis 20 000 "
    f"(die kleinste ist im Median {ganz(h['erste_stabile_median'])}, höchstens {ganz(h['erste_stabile_max'])}). Von den übrigen {ganz(summe['nur_endlich'] + summe['nie'])} läuft bei {summe['nur_endlich']} "
    f"ein endliches k stabil (die seltene Ausnahme, die volle Anpassung läuft dort davon), bei {ganz(summe['nie'])} keine Periode. In {ganz(summe['nie_bremst'])} dieser {ganz(summe['nie'])} Fälle wächst der Abstand auf lange Sicht je "
    "Schritt bei k = 3 000 langsamer als bei k = 1: die Periode bremst, ohne zu heilen."
)
st.caption(
    f"Mit anderem Schrittmaß: Von den {ganz(summe['nie'])} Fällen ohne stabile Periode bei 0,5/λmax hatten eine stabile Periode "
    + ", ".join(f"bei {komma(float(c), 1)}/λmax {v}" for c, v in summe["nie_mit_anderem_alpha"].items())
    + ". Die Zählung gilt nur für diese Lager, diese Merkmale und diese Datenverteilungen; sie sagt nichts darüber, wie oft so etwas in einem echten System vorkommt. "
    "Gespiegelte Lager zählen eigens: Beim Merkmal „Gang“ als Zahl hängt das Davonlaufen daran, von welcher Seite die Gänge gezählt werden."
)

st.markdown("---")

# --- Experiment 2: w und 2w -----------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was heißt k → ∞?")
st.markdown(
    "Das kleinste Beispiel (Sutton und Barto, Beispiel 11.1, nach Tsitsiklis und Van Roy): zwei Zustände mit den Werten **w** und **2w**, also ein Gewicht. Aus dem ersten geht es in den zweiten, aus dem "
    "zweiten mit Wahrscheinlichkeit 1 − ε wieder in sich selbst, sonst ist Schluss. Alle Belohnungen sind 0, der wahre Wert ist überall 0. Beide Zustände werden gleich oft aktualisiert. "
    "Passt man jedes Ziel voll an, gilt je Periode w_neu = γ(6 − 4ε)/5 · w."
)
kind, text = ev.verdict_w2w(float(gamma), float(eps))
getattr(st, kind)(text)
f_voll = ev.w2w_faktor(float(gamma), float(eps))
st.table([{"Periode k": ganz(kk), "Faktor je Periode (α = 0,2)": komma(ev.w2w_faktor_periode(float(gamma), float(eps), kk), 4)} for kk in C.W2W_PERIODEN]
         + [{"Periode k": "∞ (volle Anpassung)", "Faktor je Periode (α = 0,2)": komma(f_voll, 4)}])
perioden = np.arange(0, 41)
reihen = {(f"k = {kk}", farbe): ev.w2w_faktor_periode(float(gamma), float(eps), kk) ** perioden for kk, farbe in ((1, C.FARBE_REF), (10, C.FARBE_ALT))}
reihen[("k → ∞", C.FARBE_LERNER)] = f_voll ** perioden
st.plotly_chart(figur_w2w(perioden, reihen), width="stretch", key="bild_w2w")
st.markdown(
    f"Hier entscheidet allein der Faktor der vollen Anpassung: bei α = 0,2 liegt der Faktor jeder Periode zwischen 1 und diesem Faktor, also auf derselben Seite von 1; das Zielnetz bremst, kehrt aber nichts um. "
    f"Gewichtet man die Zustände stattdessen nach den Besuchen (Start im ersten Zustand), wäre der Faktor γ(4 − 2ε)/(4 + ε) = **{komma(ev.w2w_faktor_onpolicy(float(gamma), float(eps)), 4)}** und damit unter 1."
)

st.markdown("---")

# --- Experiment 3: kurz und lang --------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Sieht es nur geheilt aus?")
a3 = ev.aufgabe(bsp)
alpha3 = C.DEFAULT_ALPHA / a3.lambda_max
n_lang = int(n_kurz) * C.LANG_FAKTOR
punkte3 = np.unique(np.round(10 ** np.linspace(0, np.log10(n_lang), 90)).astype(int))
e_kurz, e_lang = _verlauf(bsp, int(k), C.DEFAULT_ALPHA, np.array([int(n_kurz), n_lang]))
st.caption(f"Regler: Beispiel, Periode k, Länge des kurzen Laufs. Schrittmaß hier fest 0,5/λmax (α = {komma(alpha3, 4)}). Der lange Lauf ist hundertmal so lang wie der kurze.")
stabil3 = bool(Z.stabil(Z.spektralradius(Z.periodenmatrix(a3, alpha3, int(k))[0])))
kind, text = ev.verdict_kurz_lang(stabil3, an.fehler_start, float(e_kurz), float(e_lang), int(n_kurz), n_lang)
getattr(st, kind)(text)
st.plotly_chart(figur_verlauf(punkte3, {f"k = {ganz(k)}": (_verlauf(bsp, int(k), C.DEFAULT_ALPHA, punkte3), C.FARBE_LERNER)}, an.fehler_start, marke=int(n_kurz)),
                width="stretch", key="bild_kurzlang")
st.caption(
    f"Die senkrechte Linie markiert das Ende des kurzen Laufs. In den {ganz(n_kurz)} Schritten ist die Zielkopie {ganz((int(n_kurz) - 1) // int(k))} Mal erneuert worden."
    + ("" if stabil3 else " Läuft die Periode davon, wächst der Abstand auf lange Sicht je Erneuerung um den Radius.")
)

st.markdown("---")

# --- Experiment 4: Replay ----------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Replay: hilft oder schadet der Puffer?")
st.markdown(
    "Ein **Replay-Puffer** hält die letzten N Übergänge; gelernt wird aus zufällig gezogenen davon. Zieht man gleichverteilt, lernt man die Verteilung des **Inhalts**: Ein großer Puffer hat fast die "
    "Verteilung, aus der er gefüllt wurde, ein kleiner eine zufällig verzerrte. Ob das Lernen davonläuft, hängt dann an dieser Zusammensetzung (hier: ohne Zielnetz, kleines Schrittmaß)."
)


name_f, p_f = C.PUFFER_FAELLE[int(fall)]
zeile = T.puffer_zeile(name_f, p_f)
wahr_instabil = zeile["re_min"] < 0
anteil_instabil = zeile["anteil"][str(int(n_puffer))] / C.PUFFER_ANZAHL
st.markdown(f"**Kleine Puffer.** Fall: {_fall_name(name_f, p_f)}; die Verteilung selbst ist **{'instabil' if wahr_instabil else 'stabil'}**. Regler: Fall und Puffergröße.")
kind, text = ev.verdict_puffer(wahr_instabil, anteil_instabil, int(n_puffer))
getattr(st, kind)(text)
st.plotly_chart(figur_puffer(C.PUFFER_GROESSEN, [zeile["anteil"][str(n)] / C.PUFFER_ANZAHL for n in C.PUFFER_GROESSEN],
                             [zeile["anteil_zweit"][str(n)] / C.PUFFER_ANZAHL for n in C.PUFFER_GROESSEN], int(n_puffer)), width="stretch", key="bild_puffer")
st.caption(f"Je Balken {ganz(C.PUFFER_ANZAHL)} zufällig gefüllte Puffer. „Instabil“ heißt: A, gebildet mit den Häufigkeiten im Puffer, hat einen Eigenwert mit negativem Realteil.")
with st.expander("Alle Fälle (Anteil instabiler Puffer in %, Zufalls-Seed 9)"):
    st.table([{"Fall": _fall_name(z["name"], z["p"]), "Verteilung selbst": "instabil" if z["re_min"] < 0 else "stabil",
               **{f"N = {ganz(n)}": komma(100 * z["anteil"][str(n)] / C.PUFFER_ANZAHL, 1) for n in C.PUFFER_GROESSEN}} for z in T.laden()["puffer"]])

anteile, re_52, re_32, s52, s32 = _alt_daten()
st.markdown(
    "**Alte Daten im Puffer.** Jetzt wird die Zielpolitik selbst bewertet, was stabil ist. Liegen im Puffer aber noch Übergänge aus den alten Schnelldreher-Daten (Mischgewicht 0,9), mischen sich die beiden "
    "Verteilungen. Regler: Anteil alter Daten."
)
kind, text = ev.verdict_alt(float(alt), ev.alt_re_min("lager52", float(alt)), ev.alt_re_min("lager32", float(alt)))
getattr(st, kind)(text)
st.plotly_chart(figur_alt(anteile, re_52, re_32, float(alt)), width="stretch", key="bild_alt")
st.markdown(
    f"Lager 5×2 kippt ab **{komma(100 * s52, 1)} %** alten Daten, Lager 3×2 erst ab **{komma(100 * s32, 1)} %**. Die Grenze ist in beiden Lagern verschieden."
)
st.markdown("**Jeden Platz nur einmal behalten** (statt nach Häufigkeit: gleichverteilt über die Zustände):")
namen_d = {"lager52": "Lager 5×2", "lager32": "Lager 3×2", "baird": "Baird"}
st.table([{"Beispiel": namen_d[z["name"]], "kleinster Realteil vorher": komma(z["re_vorher"], 4), "gleichverteilt": komma(z["re_gleich"], 4)} for z in T.laden()["dubletten"]])
st.caption("Negativ heißt: läuft davon. Gleichverteilt sind beide Lager stabil, Baird nicht: Baird ist schon im Ausgangsfall gleichverteilt und läuft trotzdem davon. Das ist also keine allgemeine Heilung.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Erwartete Aktualisierung** mit bekanntem Modell | Mit Stichproben kommt Rauschen dazu. Die Gegenprobe oben (100 Läufe) zeigt das Bild für diese drei Beispiele und ein Schrittmaß; darüber hinaus ist nichts gemessen. |
| **Harte Kopie** alle k Schritte | Die weiche Kopie (die Kopie folgt den Gewichten langsam nach, Polyak-Mittelung) ist nicht gemessen. |
| **Lineare Näherung** | Über neuronale Netze sagt diese Demo nichts; dort lösen Zielnetz und Replay andere Fragen mit (siehe die Demo „DQN“). |
| **Nur Bewerten** einer festen Politik | Beim Steuern kommt die Maximumsbildung über Aktionen dazu; nicht gemessen. |
| **Zielnetz allein** | Zhang, Yao und Whiteson (2021) beweisen Konvergenz mit Zielnetz **plus** zwei Projektionen und Ridge-Term, zu einem regularisierten, also verzerrten Ruhepunkt (nur in Teilen gelesen). |
| **Der Ruhepunkt ist gut** | Nicht unbedingt: im Lager 5×2 ist der Ruhepunkt (Fehler 2,62) schlechter als gar nicht zu lernen (1,73), und bei 0,5/λmax erreicht ihn keine Periode bis 20 000. |
| **Ausgesuchte Beispiele** | Die Lager mit Schnelldreher-Daten sind gewählt, damit etwas passiert. Die Zählung oben gilt nur für diese Familie. |
"""
)

st.markdown("---")

# --- Mathematik -----------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: Zustände mit Merkmalsvektoren (Zeilen der Matrix $\Phi$), Übergänge $P$ der bewerteten Politik (im Ende bricht die Zeilensumme ab), Belohnungen $r$, Abzinsung $\gamma$ und die
Datenverteilung $d$, also wie oft jeder Zustand aktualisiert wird. Gesucht: Gewichte $w$, so dass $\Phi w$ die Werte $v = (I - \gamma P)^{-1} r$ annähert.

| Symbol | Bedeutung |
|---|---|
| $\Phi$ | Merkmale (Zustände × Gewichte) |
| $D$ | Diagonalmatrix der Datenverteilung $d$ |
| $w, z$ | Gewichte; eingefrorene Zielkopie |
| $\alpha$ | Schrittmaß |
| $k$ | Periode: so viele Schritte bleibt $z$ fest |
| $C, B, b$ | $C = \Phi^\top D\,\Phi$, $B = \gamma\,\Phi^\top D P \Phi$, $b = \Phi^\top D r$ |
| $A$ | $A = C - B$ |
| $\lambda_{\max}$ | größter Eigenwert von $C$ |
| $\rho$ | Spektralradius (größter Betrag der Eigenwerte) |

**Ein Schritt** (erwartete Semi-Gradient-Aktualisierung mit festem Ziel): $w \leftarrow w + \alpha\,(b + B z - C w)$.

**Eine Periode** (k Schritte aus $w = z$):
$$w_{\text{neu}} = M_k z + S_k b, \qquad S_k = \alpha \sum_{i=0}^{k-1} (I - \alpha C)^i, \qquad M_k = I - S_k A .$$

**Ränder.** $k = 1$: $M_1 = I - \alpha A$, gewöhnliches TD. $k \to \infty$ (bei $0 < \alpha < 2/\lambda_{\max}$): $S_k \to C^{-1}$, $M_k \to C^{-1} B$, also die angepasste Iteration; $\alpha$ fällt heraus.

**Stabil** heißt $\rho(M_k) < 1$. **Ruhepunkt:** aus $w = M_k w + S_k b$ folgt $S_k (A w - b) = 0$, und $S_k$ ist für $0 < \alpha < 2/\lambda_{\max}$ regulär: $A w = b$ bei jedem $k$.

**Gerechnet** wird auf dem Zeilenraum von $\sqrt{D}\,\Phi$ (Richtungen, die keine Daten sehen, ändern sich durch kein Update). Der Fehler gewichtet mit den Besuchen der bewerteten Politik (Lager) bzw. alle Zustände gleich (Baird).

**Literatur.** R. S. Sutton, A. G. Barto: *Reinforcement Learning: An Introduction*, 2. Auflage, MIT Press 2018, Beispiel 11.1 (w und 2w) und Abschnitt 11.2 (Baird-Gegenbeispiel), aus einer Textfassung gelesen.
S. Zhang, H. Yao, S. Whiteson: *Breaking the Deadly Triad with a Target Network*, 2021, arXiv 2101.08862 (in Teilen gelesen). Die Originalarbeiten von Baird (1995) sowie Tsitsiklis und Van Roy (1997) wurden nicht gelesen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
