"""Beispiele, Kennzahlen und Verdikte (reine Funktionen, von der App und den Tests benutzt)."""

from dataclasses import dataclass

import numpy as np

import zin_constants as C
import zin_welt as W
import zin_ziel as Z


# ---------------------------------------------------------------- Beispiele
def aufgabe(name: str, p: float | None = None) -> Z.Aufgabe:
    """Die drei Beispiele. Bei den Lagern ist p das Mischgewicht der gezielten Updates (Standard 0,9), bei Baird der Anteil on-policy (Standard 0: gleichverteilt).
    Lager: gamma = 1, Start w = 0, Fehler gewichtet mit den Besuchen der Zielpolitik. Baird: Belohnung -1 je Schritt statt 0 wie bei Sutton und Barto (wahrer Wert -100 statt 0), Fehler gleich gewichtet."""
    if name == "lager52":
        l = W.lager(5, 2, 2)
        d = W.lager_verteilung(l, W.PLAETZE_52, 0.9 if p is None else p)
        return Z.Aufgabe(W.merkmale_linear(l), l.P, l.r, 1.0, d, np.zeros(3), W.onpolicy(l.P))
    if name == "lager32":
        l = W.lager(3, 2, 0)
        d = W.lager_verteilung(l, W.PLAETZE_32, 0.9 if p is None else p)
        return Z.Aufgabe(W.merkmale_gang_tiefe(l), l.P, l.r, 1.0, d, np.zeros(5), W.onpolicy(l.P))
    if name == "baird":
        phi, P = W.baird()
        d = W.baird_verteilung(0.0 if p is None else p)
        return Z.Aufgabe(phi, P, -np.ones(7), W.BAIRD_GAMMA, d, W.BAIRD_W0.copy(), np.full(7, 1.0 / 7.0))
    raise ValueError(name)


def lager_von(name: str):
    """Lager und ausgezeichnete Plätze zu einem Lager-Beispiel."""
    if name == "lager52":
        return W.lager(5, 2, 2), W.PLAETZE_52
    if name == "lager32":
        return W.lager(3, 2, 0), W.PLAETZE_32
    raise ValueError(name)


def zustandsnamen(name: str) -> list:
    if name == "baird":
        return [f"Zustand {i}" for i in range(1, 8)]
    l, _ = lager_von(name)
    return [f"Gang {g + 1}, Platz {t + 1}" for g, t in l.zellen]


# ---------------------------------------------------------------- Zahlenausgabe
def komma(x, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def ganz(n) -> str:
    """Ganze Zahl mit Leerzeichen als Tausendertrennung („20 000“)."""
    return f"{int(n):,}".replace(",", " ")


HOCH = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fehlertext(e: float) -> str:
    """Fehlerwert lesbar: 0 bei Rundungsresten, Zehnerpotenz bei sehr großen und sehr kleinen Werten."""
    if not np.isfinite(e):
        return "über 10³⁰⁰ (Überlauf)"
    if e < 1e-9:
        return "0 (bis auf Rundung)"
    if e >= 1e5 or e < 1e-3:
        exp = int(np.floor(np.log10(e)))
        return f"{komma(e / 10.0 ** exp, 1)}·10{str(exp).translate(HOCH)}"
    if e >= 100:
        return ganz(round(e))
    return komma(e, 3 if e < 1 else 2)


def bereichstext(bereiche, grenze: int = Z.K_GRENZE) -> str:
    """„keine“, „4 bis 20 000“ oder „2 und 4 bis 20 000“."""
    if not bereiche:
        return "keine"
    teile = [ganz(a) if a == b else f"{ganz(a)} bis {ganz(b)}" for a, b in bereiche]
    return teile[0] if len(teile) == 1 else ", ".join(teile[:-1]) + " und " + teile[-1]


# ---------------------------------------------------------------- Kennzahlen
@dataclass(frozen=True)
class Analyse:
    """Alles, was die App zu (Beispiel, Periode, Schrittmaß) zeigt und woraus die Verdikte entstehen."""
    name: str
    k: int
    faktor: float                  # Schrittmaß als Vielfaches von 1/lambda_max
    alpha: float
    rho: float                     # Radius je Periode bei diesem k
    rho_angepasst: float
    bereiche: tuple                # stabile Perioden 1..20 000
    fehler_start: float
    fehler_ref: float              # nach N_REF Schritten
    fehler_td_punkt: float
    re_min: float

    @property
    def stabil(self) -> bool:
        return bool(Z.stabil(self.rho))


def analysiere(name: str, k: int, faktor: float) -> Analyse:
    a = aufgabe(name)
    alpha = faktor / a.lambda_max
    return Analyse(
        name=name, k=int(k), faktor=float(faktor), alpha=alpha,
        rho=Z.spektralradius(Z.periodenmatrix(a, alpha, int(k))[0]), rho_angepasst=Z.radius_angepasst(a),
        bereiche=tuple(Z.stabile_perioden(a, alpha)), fehler_start=Z.fehler(a, a.w0),
        fehler_ref=float(Z.verlauf(a, alpha, int(k), [C.N_REF])[0]), fehler_td_punkt=Z.fehler(a, Z.td_punkt(a)), re_min=Z.kleinster_realteil(a))


# ---------------------------------------------------------------- Verdikte (reine Funktionen: (Art, Text))
def verdict_angepasst(rho_angepasst: float):
    """Die Frage, von der die Antwort fast immer abhängt: Läuft die angepasste Iteration (Ziel für Ziel voll anpassen) zusammen?"""
    if Z.stabil(rho_angepasst):
        return "success", (f"**Ziel für Ziel läuft zusammen** (Radius {komma(rho_angepasst, 3)} < 1). Dann hilft ein Zielnetz mit genügend langer Periode; wie lang, "
                           "steht im Experiment darunter.")
    return "error", (f"**Ziel für Ziel läuft selbst davon** (Radius {komma(rho_angepasst, 3)} > 1). Dann verzögert eine lange Periode das Davonlaufen meist nur.")


def verdict_periode(k: int, ist_stabil: bool, bereiche, fehler_ref: float, fehler_start: float, rho_angepasst: float):
    """Hilft die gewählte Periode k?"""
    if ist_stabil:
        zusatz = ""
        if not Z.stabil(rho_angepasst):
            zusatz = " Das ist die seltene Ausnahme: Ziel für Ziel läuft hier davon, eine endliche Periode aber nicht."
        if fehler_ref <= C.LANGSAM_ANTEIL * fehler_start:
            return "success", (f"**Hilft:** bei k = {ganz(k)} läuft nichts davon; nach {ganz(C.N_REF)} Schritten ist der Fehler auf {fehlertext(fehler_ref)} "
                               f"gefallen (Start {fehlertext(fehler_start)}).{zusatz}")
        return "info", (f"**Stabil, aber langsam:** bei k = {ganz(k)} läuft nichts davon, der Fehler ist nach {ganz(C.N_REF)} Schritten aber noch "
                        f"{fehlertext(fehler_ref)} (Start {fehlertext(fehler_start)}).{zusatz}")
    if bereiche:
        return "warning", (f"**Bei k = {ganz(k)} läuft es davon.** Stabil sind bei diesem Schrittmaß die Perioden {bereichstext(bereiche)} "
                           "(gilt für jedes k von 1 bis 20 000, ab großem k über den Grenzwert).")
    if not Z.stabil(rho_angepasst):
        return "error", (f"**Keine Periode von 1 bis {ganz(Z.K_GRENZE)} ist bei diesem Schrittmaß stabil.** Die angepasste Iteration (Radius {komma(rho_angepasst, 3)}) "
                         "läuft selbst davon; das Zielnetz kann es hier nicht heilen.")
    return "warning", (f"**Keine Periode bis {ganz(Z.K_GRENZE)} ist bei diesem Schrittmaß stabil,** obwohl Ziel für Ziel zusammenläuft: dafür bräuchte es noch längere Perioden.")


def w2w_faktor(gamma: float, eps: float) -> float:
    """Faktor je voll angepasster Periode im w/2w-Beispiel bei gleicher Gewichtung beider Zustände: gamma (6 - 4 eps) / 5."""
    return gamma * (6.0 - 4.0 * eps) / 5.0


def w2w_faktor_onpolicy(gamma: float, eps: float) -> float:
    """Faktor bei Gewichtung nach den Besuchen (Start in Zustand 1): gamma (4 - 2 eps) / (4 + eps)."""
    return gamma * (4.0 - 2.0 * eps) / (4.0 + eps)


def w2w_faktor_periode(gamma: float, eps: float, k: int, alpha: float = C.W2W_ALPHA) -> float:
    """Faktor je Periode von k Schritten: q^k + (1 - q^k) f mit q = 1 - alpha * 2,5 und f dem Faktor der vollen Anpassung."""
    q = 1.0 - alpha * 2.5
    f = w2w_faktor(gamma, eps)
    return q ** k + (1.0 - q ** k) * f


def verdict_w2w(gamma: float, eps: float):
    f = w2w_faktor(gamma, eps)
    grenze = 5.0 / (6.0 - 4.0 * eps)
    if f > 1.0 + 1e-12:
        return "error", (f"**Läuft davon, bei jeder Periode:** je voll angepasster Periode wächst w um den Faktor {komma(f, 4)}. "
                         f"Bedingung: γ > 5/(6 − 4ε) = {komma(grenze, 4)}.")
    if f < 1.0 - 1e-12:
        return "success", (f"**Läuft zusammen:** je voll angepasster Periode schrumpft w um den Faktor {komma(f, 4)}. "
                           f"Die Grenze liegt bei γ = 5/(6 − 4ε) = {komma(grenze, 4)}.")
    return "info", f"**Genau an der Grenze:** Faktor {komma(f, 4)}, w bleibt, wie es ist."


def verdict_kurz_lang(ist_stabil: bool, fehler_start: float, fehler_kurz: float, fehler_lang: float, n_kurz: int, n_lang: int):
    """Sieht ein kurzer Lauf nur geheilt aus?"""
    if not ist_stabil:
        if fehler_lang < fehler_start:
            return "error", (f"**Davonlaufen noch nicht sichtbar:** die Periode ist nicht stabil, aber auch nach {ganz(n_lang)} Schritten liegt der Fehler bei "
                             f"{fehlertext(fehler_lang)}, noch unter dem Start ({fehlertext(fehler_start)}); nach {ganz(n_kurz)} Schritten sind es {fehlertext(fehler_kurz)}.")
        if fehler_kurz < fehler_start:
            return "error", (f"**Sieht nur geheilt aus:** nach {ganz(n_kurz)} Schritten liegt der Fehler bei {fehlertext(fehler_kurz)}, also unter dem Start "
                             f"({fehlertext(fehler_start)}); nach {ganz(n_lang)} Schritten sind es {fehlertext(fehler_lang)}.")
        return "warning", (f"**Läuft schon beim kurzen Lauf davon:** nach {ganz(n_kurz)} Schritten {fehlertext(fehler_kurz)} (Start {fehlertext(fehler_start)}), "
                           f"nach {ganz(n_lang)} Schritten {fehlertext(fehler_lang)}.")
    if fehler_lang <= C.LANGSAM_ANTEIL * fehler_start:
        return "success", (f"**Wirklich stabil:** vom Start {fehlertext(fehler_start)} steht der Fehler nach {ganz(n_kurz)} Schritten bei {fehlertext(fehler_kurz)} "
                           f"und nach {ganz(n_lang)} Schritten bei {fehlertext(fehler_lang)}.")
    return "info", (f"**Stabil, aber sehr langsam:** auch nach {ganz(n_lang)} Schritten ist der Fehler noch {fehlertext(fehler_lang)} (Start {fehlertext(fehler_start)}).")


def verdict_puffer(wahr_instabil: bool, anteil_instabil: float, n: int):
    """Hilft, schadet oder ändert ein Puffer der Größe n nichts (gegenüber der Verteilung, aus der er gefüllt wird)?"""
    p = f"{komma(100 * anteil_instabil, 1)} %"
    q = f"{komma(100 * (1 - anteil_instabil), 1)} %"
    if not wahr_instabil:
        if anteil_instabil == 0:
            return "success", f"**Ändert nichts:** die Verteilung ist stabil, und bei N = {ganz(n)} war kein geprüfter Puffer instabil."
        return "warning", (f"**Schadet in {p} der Puffer:** die Verteilung, aus der er gefüllt wird, ist stabil, der Inhalt eines Puffers mit N = {ganz(n)} "
                           "ist es aber in diesem Anteil nicht.")
    if anteil_instabil == 1:
        return "error", f"**Ändert nichts:** die Verteilung ist instabil, und jeder geprüfte Puffer mit N = {ganz(n)} ist es auch."
    return "info", (f"**Hilft nur durch Zufall:** die Verteilung ist instabil, aber {q} der Puffer mit N = {ganz(n)} haben eine stabile Zusammensetzung.")


def alt_verteilung(name: str, anteil_alt: float, p: float = C.ALT_P) -> np.ndarray:
    """Mischung: (1 - anteil_alt) Besuche der Zielpolitik + anteil_alt alte Schnelldreher-Daten."""
    l, plaetze = lager_von(name)
    return (1.0 - anteil_alt) * W.onpolicy(l.P) + anteil_alt * W.lager_verteilung(l, plaetze, p)


def alt_re_min(name: str, anteil_alt: float) -> float:
    """Kleinster Realteil von A für die gemischte Verteilung."""
    l, _ = lager_von(name)
    phi = W.merkmale_linear(l) if name == "lager52" else W.merkmale_gang_tiefe(l)
    a = Z.Aufgabe(phi, l.P, l.r, 1.0, alt_verteilung(name, anteil_alt), np.zeros(phi.shape[1]), W.onpolicy(l.P))
    return Z.kleinster_realteil(a)


def alt_schwelle(name: str) -> float | None:
    """Anteil alter Daten, ab dem das Vorzeichen kippt (Bisektion; None, falls auch bei 100 % stabil)."""
    if alt_re_min(name, 1.0) > 0:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(50):
        m = 0.5 * (lo + hi)
        if alt_re_min(name, m) > 0:
            lo = m
        else:
            hi = m
    return hi


def verdict_alt(anteil_alt: float, re_52: float, re_32: float):
    """Alte Daten im Puffer bei einer on-policy-Aufgabe."""
    kippt = [n for n, r in (("Lager 5×2", re_52), ("Lager 3×2", re_32)) if r < 0]
    prozent = f"{komma(100 * anteil_alt, 0)} %"
    if anteil_alt == 0:
        return "success", "**Ohne alte Daten** ist das Bewerten der Zielpolitik in beiden Lagern stabil."
    if not kippt:
        return "success", f"**Noch stabil:** bei {prozent} alten Daten läuft in keinem der beiden Lager etwas davon."
    return "error", f"**Der Puffer schadet:** bei {prozent} alten Daten kippt {' und '.join(kippt)}, obwohl die Zielpolitik allein stabil ist."
