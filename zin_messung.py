"""Die teureren Messungen, die vorgerechnet in `zin_tabelle.json` liegen: Häufigkeit über alle instabilen Lagerfälle, Puffer, Stichproben.

Neu rechnen: `python tools/zin_erzeugen.py` (Prüfen ohne Schreiben: `--check`)."""

import itertools

import numpy as np

import zin_constants as C
import zin_evaluation as ev
import zin_rng
import zin_welt as W
import zin_ziel as Z

K_ZWOELF = (2, 3, 5, 10, 20, 30, 50, 100, 200, 500, 1000, 3000)
MERKMALE = (("linear", W.merkmale_linear), ("gang+tiefe", W.merkmale_gang_tiefe))
ANTEILE = (0.9, 0.99)
WEITERE_ALPHA = (0.1, 1.0, 1.9)


# ---------------------------------------------------------------- alle instabilen Lagerfälle
def lagergroessen():
    """Lager mit 2 bis 6 Gängen und 2 bis 6 Plätzen, höchstens 24 Zustände, jede Station vom ersten bis zum letzten Gang.

    Gespiegelte Lager zählen eigens: mit dem Gang als einem Zahlenmerkmal ändert die Spiegelung die Merkmalskoordinaten, und daran hängt Semi-Gradient-TD."""
    for gaenge in range(2, 7):
        for tiefe in range(2, 7):
            for station in range(gaenge):
                if gaenge * tiefe - 1 <= 24:
                    yield gaenge, tiefe, station


def instabile_faelle():
    """Alle Drei-Platz-Mengen, die bei 90 % oder 99 % Mischgewicht instabil sind (kleinster Realteil von A unter 0). Liefert (Merkmalsart, Anteil, Lage, Aufgabe)
    mit Lage = (Gänge, Tiefe, Station, Indizes der drei Plätze)."""
    for art, merkmale in MERKMALE:
        for anteil in ANTEILE:
            for gaenge, tiefe, station in lagergroessen():
                l = W.lager(gaenge, tiefe, station)
                phi = merkmale(l)
                pphi = l.P @ phi
                mu = W.onpolicy(l.P)
                for c in itertools.combinations(range(l.n), 3):
                    d = np.full(l.n, (1.0 - anteil) / l.n)
                    d[list(c)] += anteil / 3.0
                    V = Z.zeilenraum(phi, d)
                    A = V.T @ (phi.T @ (d[:, None] * (phi - pphi))) @ V
                    if np.linalg.eigvals(A).real.min() < -1e-10:
                        yield art, anteil, (gaenge, tiefe, station, list(c)), Z.Aufgabe(phi, l.P, l.r, 1.0, d, np.zeros(phi.shape[1]), mu)


def zahl_drei_platz_mengen() -> int:
    """Wie viele Drei-Platz-Mengen je Merkmalsart und Anteil geprüft werden (Summe über alle Lagergrößen)."""
    return sum(sum(1 for _ in itertools.combinations(range(g * t - 1), 3)) for g, t, _ in lagergroessen())


def pruefe_fall(a: Z.Aufgabe) -> dict:
    """Für eine instabile Aufgabe: angepasste Iteration, stabile Perioden bei 0,5/lambda_max (alle k bis 20 000) und, falls sie davonläuft, weitere Schrittmaße."""
    rho = Z.radius_angepasst(a)
    aus = {"rho": rho, "angepasst_stabil": bool(Z.stabil(rho))}
    alpha = 0.5 / a.lambda_max
    if aus["angepasst_stabil"]:
        ber = Z.stabile_perioden(a, alpha)
        aus["erste_stabile"] = ber[0][0] if ber else 0
        return aus
    aus["bereiche"] = Z.stabile_perioden(a, alpha)
    aus["zwoelf"] = bool(Z.stabil(Z.radien(a, alpha, K_ZWOELF)).any())
    aus["weitere"] = {str(c): bool(Z.stabile_perioden(a, c / a.lambda_max)) for c in WEITERE_ALPHA}
    r1, r3 = Z.radien(a, alpha, [1, 3000])
    aus["bremst"] = bool(r3 ** (1.0 / 3000) < r1)
    return aus


def haeufigkeit(fortschritt=None) -> dict:
    zeilen = {}
    ausnahmen = []
    erste = []
    for i, (art, anteil, lage, a) in enumerate(instabile_faelle()):
        e = pruefe_fall(a)
        z = zeilen.setdefault(f"{art}|{anteil}", {"art": art, "anteil": anteil, "instabil": 0, "angepasst_stabil": 0, "nur_endlich": 0, "nie": 0, "nur_zwoelf": 0,
                                                  "nie_mit_anderem_alpha": {str(c): 0 for c in WEITERE_ALPHA}, "nie_bremst": 0, "angepasst_ohne_k": 0})
        z["instabil"] += 1
        if e["angepasst_stabil"]:
            z["angepasst_stabil"] += 1
            z["angepasst_ohne_k"] += int(e["erste_stabile"] == 0)
            erste.append(e["erste_stabile"])
        else:
            z["nur_zwoelf"] += int(e["zwoelf"])
            if e["bereiche"]:
                z["nur_endlich"] += 1
                ausnahmen.append({"art": art, "anteil": anteil, "gaenge": lage[0], "tiefe": lage[1], "station": lage[2], "plaetze": lage[3],
                                  "rho": round(e["rho"], 4), "bereiche": [list(b) for b in e["bereiche"]]})
            else:
                z["nie"] += 1
                z["nie_bremst"] += int(e["bremst"])
                for c, gut in e["weitere"].items():
                    z["nie_mit_anderem_alpha"][c] += int(gut)
        if fortschritt and i % 100 == 0:
            fortschritt(i)
    return {"zeilen": list(zeilen.values()), "ausnahmen": ausnahmen, "drei_platz_mengen": zahl_drei_platz_mengen(),
            "erste_stabile_max": max(erste), "erste_stabile_median": float(np.median(erste))}


# ---------------------------------------------------------------- Puffer
def puffer_anteil(name: str, p: float, n: int, seed: int, anzahl: int = C.PUFFER_ANZAHL) -> int:
    """Wie viele von `anzahl` Puffern mit n Übergängen (aus der Verteilung des Falls gezogen) eine instabile Zusammensetzung haben."""
    a = ev.aufgabe(name, p)
    cum = np.cumsum(a.d)
    pphi = a.gamma * a.P @ a.phi
    treffer = 0
    for i in range(anzahl):
        u = zin_rng.uniform(seed, W.STROM_REPLAY, i, np.arange(n)) * cum[-1]
        s = np.minimum((cum[None, :] <= u[:, None]).sum(axis=1), len(cum) - 1)
        d = np.bincount(s, minlength=len(cum)) / n
        V = Z.zeilenraum(a.phi, d)
        A = V.T @ (a.phi.T @ (d[:, None] * (a.phi - pphi))) @ V
        treffer += int(np.linalg.eigvals(A).real.min() < -C.PUFFER_SCHWELLE)
    return treffer


def puffer_tabelle() -> list:
    aus = []
    for name, p in C.PUFFER_FAELLE:
        a = ev.aufgabe(name, p)
        aus.append({"name": name, "p": p, "re_min": Z.kleinster_realteil(a),
                    "anteil": {str(n): puffer_anteil(name, p, n, C.PUFFER_SEED) for n in C.PUFFER_GROESSEN},
                    "anteil_zweit": {str(n): puffer_anteil(name, p, n, C.PUFFER_SEED_ZWEIT) for n in C.PUFFER_GROESSEN}})
    return aus


def dubletten_tabelle() -> list:
    """„Gleich über verschiedene Plätze“: jede Zustandsart einmal (gleichverteilt) statt nach Häufigkeit gezogen."""
    aus = []
    for name in ("lager52", "lager32", "baird"):
        a = ev.aufgabe(name)
        n = len(a.d)
        gleich = Z.Aufgabe(a.phi, a.P, a.r, a.gamma, np.full(n, 1.0 / n), a.w0, a.mu)
        aus.append({"name": name, "re_vorher": Z.kleinster_realteil(a), "re_gleich": Z.kleinster_realteil(gleich)})
    return aus


# ---------------------------------------------------------------- Stichproben
def stichproben(name: str, k: int, laeufe: int = C.STICH_LAEUFE, schritte: int = C.STICH_SCHRITTE, seed: int = C.STICH_SEED, block: int = 2000) -> np.ndarray:
    """Semi-Gradient-TD mit Zielkopie alle k Übergänge: je Schritt ein Zustand aus d gezogen, der Folgezustand folgt der Zielpolitik
    (alle Beispiele sind deterministisch). Rückgabe: Fehler je Lauf nach `schritte` Übergängen (inf bei Überlauf)."""
    a = ev.aufgabe(name)
    n, m = a.phi.shape
    alpha = C.STICH_ALPHA / a.lambda_max
    folge = np.where(a.P.sum(axis=1) > 0.5, a.P.argmax(axis=1), n)
    phi_e = np.vstack([a.phi, np.zeros(m)])
    cum = np.cumsum(a.d)
    lauf = np.arange(laeufe)
    w = np.tile(a.w0, (laeufe, 1))
    z = w.copy()
    s_block = None
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(schritte):
            if t % block == 0:
                u = zin_rng.uniform(seed, W.STROM_STICHPROBE, lauf[:, None], np.arange(t, min(t + block, schritte))[None, :]) * cum[-1]
                s_block = np.minimum(np.searchsorted(cum, u, side="right"), n - 1)
            if t % k == 0:
                z = w.copy()
            s = s_block[:, t % block]
            f = a.phi[s]
            delta = a.r[s] + a.gamma * np.einsum("ij,ij->i", phi_e[folge[s]], z) - np.einsum("ij,ij->i", f, w)
            w += alpha * delta[:, None] * f
        diff = w @ a.phi.T - a.v
    return Z.fehlerwurzel(diff, a.mu)


def stichproben_tabelle() -> list:
    aus = []
    for name in C.BEISPIELE:
        for k in C.STICH_PERIODEN:
            e = stichproben(name, k)
            median, q90 = float(np.median(e)), float(np.quantile(e, 0.9, method="higher"))
            start = Z.fehler(ev.aufgabe(name), ev.aufgabe(name).w0)
            aus.append({"name": name, "k": k, "median": median if np.isfinite(median) else None, "q90": q90 if np.isfinite(q90) else None,
                        "ueber_start": int((e > start).sum())})
    return aus


def alles(fortschritt=None) -> dict:
    return {"haeufigkeit": haeufigkeit(fortschritt), "puffer": puffer_tabelle(), "dubletten": dubletten_tabelle(), "stichproben": stichproben_tabelle()}
