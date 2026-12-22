"""Gemeinsames: Pfad zur Demo und die Orakel-Schleife (reines Python, Zustand für Zustand), die mehrere Testdateien benutzen."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def schleife(a, alpha, k, schritte, w0=None, ziel_kopie=True, ohne_belohnung=False, start_t=0):
    """Erwartetes Semi-Gradient-TD mit harter Zielkopie, ausgeschrieben: je Schritt über alle Zustände s und Folgezustände s'.

    Anderer Rechenweg als der Kern (keine Matrizen, keine Eigenwerte, keine geschlossene Periodenformel). Liefert die Gewichte nach `schritte` Schritten."""
    phi = [[float(x) for x in zeile] for zeile in a.phi]
    P = [[float(x) for x in zeile] for zeile in a.P]
    r = [0.0 if ohne_belohnung else float(x) for x in a.r]
    d = [float(x) for x in a.d]
    n, m = len(phi), len(phi[0])
    w = [float(x) for x in (a.w0 if w0 is None else w0)]
    z = list(w)
    for t in range(start_t, start_t + schritte):
        if ziel_kopie and t % k == 0:
            z = list(w)
        quelle = z if ziel_kopie else list(w)
        grad = [0.0] * m
        for s in range(n):
            ziel = r[s]
            for s2 in range(n):
                if P[s][s2]:
                    ziel += a.gamma * P[s][s2] * sum(f * g for f, g in zip(phi[s2], quelle))
            delta = ziel - sum(f * g for f, g in zip(phi[s], w))
            for i in range(m):
                grad[i] += d[s] * delta * phi[s][i]
        w = [x + alpha * g for x, g in zip(w, grad)]
    return w
