"""Vehikel der Demo: Lagerwege (5×2 und 3×2 mit Schnelldreher-Daten) und das Baird-Gegenbeispiel.

Übernommen aus dem gemeinsamen Messkern der Linie (`fa_welt.py`), nur was diese Demo braucht; ergänzt um die additiven Gang-und-Tiefe-Merkmale des Lagers 3×2.
Alles nur numpy; Zufall ausschließlich aus zin_rng (SplitMix64)."""

from dataclasses import dataclass

import numpy as np

# Ströme dieser Demo (über 30, getrennt von den Strömen in zin_rng)
STROM_REPLAY = 37        # Pufferinhalt
STROM_STICHPROBE = 38    # Stichproben-Lernen: gezogener Zustand

# ---------------------------------------------------------------- Lager
@dataclass(frozen=True)
class Lager:
    """`gaenge` Gänge mit je `tiefe` Plätzen, vorn eine Querfahrt (Tiefe 0). Die Packstation ist die Zelle (station, 0).
    Zielpolitik: kürzester Weg zur Station (Gleichstand: kleinere Tiefe, dann kleinerer Gang), je Schritt -1, an der
    Station endet die Fahrt; mit Wahrscheinlichkeit `rutschen` bleibt der Roboter stehen. Zustände = alle Zellen außer
    der Station, geordnet nach (Gang, Tiefe)."""
    gaenge: int
    tiefe: int
    station: int
    zellen: tuple          # ((gang, tiefe), ...)
    P: np.ndarray          # (n, n); Zeilensumme < 1 dort, wo die Station erreicht wird
    r: np.ndarray          # (n,)
    v: np.ndarray          # (n,) exakter Wert unter der Zielpolitik
    weg: np.ndarray        # (n,) Weglänge zur Station

    @property
    def n(self) -> int:
        return len(self.r)


def lager(gaenge: int = 5, tiefe: int = 2, station: int = 2, rutschen: float = 0.0) -> Lager:
    ziel = (station, 0)
    zellen = tuple((g, t) for g in range(gaenge) for t in range(tiefe) if (g, t) != ziel)
    alle = set(zellen) | {ziel}

    def nachbarn(z):
        g, t = z
        kandidaten = [(g, t - 1), (g, t + 1)] + ([(g - 1, t), (g + 1, t)] if t == 0 else [])
        return [y for y in kandidaten if y in alle]

    weg = {ziel: 0}
    front = [ziel]
    while front:
        neu = []
        for z in front:
            for y in nachbarn(z):
                if y not in weg:
                    weg[y] = weg[z] + 1
                    neu.append(y)
        front = neu
    idx = {z: i for i, z in enumerate(zellen)}
    n = len(zellen)
    P = np.zeros((n, n))
    for i, z in enumerate(zellen):
        y = min(nachbarn(z), key=lambda a: (weg[a], a[1], a[0]))
        P[i, i] += rutschen
        if y != ziel:
            P[i, idx[y]] += 1.0 - rutschen
    r = np.full(n, -1.0)
    v = np.linalg.solve(np.eye(n) - P, r)
    return Lager(gaenge, tiefe, station, zellen, P, r, v, np.array([weg[z] for z in zellen], dtype=float))


def merkmale_linear(l: Lager) -> np.ndarray:
    """[1, Gang / (gaenge - 1), Tiefe / (tiefe - 1)]."""
    g = np.array([z[0] for z in l.zellen], dtype=float) / max(1, l.gaenge - 1)
    t = np.array([z[1] for z in l.zellen], dtype=float) / max(1, l.tiefe - 1)
    return np.column_stack([np.ones(l.n), g, t])


def merkmale_gang_tiefe(l: Lager) -> np.ndarray:
    """Je Gang ein Gewicht und je Tiefe ein Gewicht (additiv): zwei Einsen je Platz."""
    phi = np.zeros((l.n, l.gaenge + l.tiefe))
    for i, (g, t) in enumerate(l.zellen):
        phi[i, g] = 1.0
        phi[i, l.gaenge + t] = 1.0
    return phi


def onpolicy(P, start=None) -> np.ndarray:
    """Besuchsverteilung der Zielpolitik in Episoden (Start gleichverteilt, falls nichts angegeben)."""
    n = len(P)
    e = np.full(n, 1.0 / n) if start is None else np.asarray(start, dtype=float) / np.sum(start)
    d = np.linalg.solve((np.eye(n) - P).T, e)
    return d / d.sum()


# Die drei stark belasteten Plätze („Schnelldreher“): Lager 5×2 (Station Gang 2 ab 0 gezählt) und Lager 3×2 (Station Gang 0)
PLAETZE_52 = ((0, 0), (2, 1), (4, 1))
PLAETZE_32 = ((0, 1), (1, 1), (2, 0))


def lager_verteilung(l: Lager, plaetze, p: float) -> np.ndarray:
    """Anteil p der Aktualisierungen gezielt an `plaetze` (gleich verteilt), der Rest gleich auf alle Plätze."""
    d = np.full(l.n, (1.0 - p) / l.n)
    for z in plaetze:
        d[l.zellen.index(z)] += p / len(plaetze)
    return d


def anteil_an_plaetzen(l: Lager, plaetze, p: float) -> float:
    """Tatsächlicher Anteil aller Aktualisierungen an den ausgewählten Plätzen: p + (1 - p) * Anzahl / n."""
    return p + (1.0 - p) * len(plaetze) / l.n


# ---------------------------------------------------------------- Baird
BAIRD_GAMMA = 0.99
BAIRD_W0 = np.array([1.0, 1, 1, 1, 1, 1, 10, 1])


def baird():
    """Sutton und Barto, Abschnitt 11.2: Phi (7, 8), P der Zielpolitik (immer Zustand 7)."""
    phi = np.zeros((7, 8))
    for i in range(6):
        phi[i, i], phi[i, 7] = 2.0, 1.0
    phi[6, 6], phi[6, 7] = 1.0, 2.0
    P = np.zeros((7, 7))
    P[:, 6] = 1.0
    return phi, P


def baird_verteilung(anteil_onpolicy: float) -> np.ndarray:
    """(1 - m) gleichverteilt + m alles in Zustand 7 (die Verteilung der Zielpolitik)."""
    d = np.full(7, (1.0 - anteil_onpolicy) / 7.0)
    d[6] += anteil_onpolicy
    return d
