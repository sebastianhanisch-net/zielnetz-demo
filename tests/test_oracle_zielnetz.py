"""Orakel: die Periodenrechnung des Kerns (Eigenwerte, geschlossene Formel) gegen andere Rechenwege.

1. ausgeschriebene Schleife Schritt für Schritt (`conftest.schleife`),
2. Wachstumsrate der Schleife ohne Belohnung gegen den Spektralradius,
3. k = 1 gegen gewöhnliches TD ohne Zielkopie,
4. großes k gegen direkte angepasste Iteration (kleinste Quadrate je Periode),
5. der Ruhepunkt in Brüchen (Gauß) gegen den TD-Punkt des Kerns."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import zin_evaluation as ev
import zin_welt as W
import zin_ziel as Z
from conftest import schleife


def _alpha(a, faktor):
    return faktor / a.lambda_max


@pytest.mark.parametrize("name,k,faktor", [("baird", 10, 0.5), ("baird", 1, 0.5), ("lager32", 30, 0.5), ("lager32", 7, 1.9), ("lager52", 100, 0.5), ("lager52", 3, 0.25)])
def test_kern_gegen_ausgeschriebene_schleife(name, k, faktor):
    a = ev.aufgabe(name)
    alpha = _alpha(a, faktor)
    for t in (1, k, k + 1, 3 * k + 2, 137):
        w_kern, _ = Z.zustand(a, alpha, k, t)
        w_schleife = np.array(schleife(a, alpha, k, t))
        assert np.allclose(Z.werte(a, w_kern), Z.werte(a, w_schleife), rtol=1e-9, atol=1e-9), (name, k, faktor, t)


def test_zielkopie_des_kerns_ist_die_der_schleife():
    a = ev.aufgabe("lager32")
    alpha = _alpha(a, 0.5)
    k = 12
    for t in (k, 2 * k, 2 * k + 5):
        _, z = Z.zustand(a, alpha, k, t)
        start_der_periode = k * ((t - 1) // k)
        assert np.allclose(Z.werte(a, z), Z.werte(a, np.array(schleife(a, alpha, k, start_der_periode))) , rtol=1e-9)


def _wachstum(a, alpha, k, perioden=250, warm=50):
    """Mittlerer Faktor je Periode der homogenen Iteration (ohne Belohnung), gemessen an der Norm der Werte; renormiert nach jeder Periode."""
    w = [1.0 + 0.37 * i for i in range(a.phi.shape[1])]
    summe, n = 0.0, 0
    norm_vorher = float(np.linalg.norm(a.phi @ np.array(w)))
    for i in range(warm + perioden):
        w = schleife(a, alpha, k, k, w0=w, ohne_belohnung=True)
        norm = float(np.linalg.norm(a.phi @ np.array(w)))
        if i >= warm:
            summe += math.log(norm / norm_vorher)
            n += 1
        # Null-Anteil der Gewichte (ohne Wirkung auf die Werte) wird mitskaliert: unschädlich, weil er konstant wäre
        w = [x / norm for x in w]
        norm_vorher = float(np.linalg.norm(a.phi @ np.array(w)))
    return math.exp(summe / n)


@pytest.mark.parametrize("name,k,faktor", [("lager52", 5, 0.5), ("lager52", 40, 0.5), ("lager32", 3, 0.5), ("lager32", 20, 0.5), ("baird", 1, 0.5), ("baird", 6, 0.5)])
def test_radius_gegen_wachstum_der_schleife(name, k, faktor):
    a = ev.aufgabe(name)
    # Baird hat eine Richtung ohne Wirkung auf die Werte; sie ändert sich nicht und stört die Norm der Werte nicht.
    alpha = _alpha(a, faktor)
    rho = Z.spektralradius(Z.periodenmatrix(a, alpha, k)[0])
    assert _wachstum(a, alpha, k) == pytest.approx(rho, rel=2e-2)


def test_radius_gegen_matrixaufbau_spaltenweise_aus_der_schleife():
    """M wird Spalte für Spalte aus der Schleife gebaut (Einheitsgewichte, k Schritte ohne Belohnung); Spektralradius über hohe Matrixpotenz (Gelfand), nicht über eigvals."""
    for name, k, faktor in [("lager52", 17, 1.0), ("lager32", 12, 0.5)]:
        a = ev.aufgabe(name)
        alpha = _alpha(a, faktor)
        m = a.phi.shape[1]
        spalten = [schleife(a, alpha, k, k, w0=[1.0 if j == i else 0.0 for j in range(m)], ohne_belohnung=True) for i in range(m)]
        M = a.basis.T @ np.array(spalten).T @ a.basis
        P, exponent = M.copy(), 0.0
        for _ in range(14):
            norm = np.linalg.norm(P)
            exponent = 2 * exponent + math.log(norm)
            P = (P / norm) @ (P / norm)
        exponent = 2 * exponent + math.log(np.linalg.norm(P))
        assert math.exp(exponent / 2 ** 14) == pytest.approx(Z.spektralradius(Z.periodenmatrix(a, alpha, k)[0]), rel=1e-3)


@pytest.mark.parametrize("name", ["baird", "lager32", "lager52"])
def test_periode_eins_ist_gewoehnliches_td(name):
    a = ev.aufgabe(name)
    alpha = _alpha(a, 0.5)
    ohne_kopie = schleife(a, alpha, 1, 60, ziel_kopie=False)
    assert np.allclose(Z.werte(a, Z.zustand(a, alpha, 1, 60)[0]), Z.werte(a, np.array(ohne_kopie)), rtol=1e-9)
    M, c = Z.periodenmatrix(a, alpha, 1)
    assert np.allclose(M, np.eye(a.rang) - alpha * a.A)
    assert np.allclose(c, alpha * a.b)


def _angepasste_iteration(a, perioden):
    """Je Periode die gewichtete kleinste Quadrate auf die Ziele r + gamma P Phi z (lstsq), ohne Schrittmaß und ohne C^-1 B."""
    wurzel = np.sqrt(a.d)
    w = a.w0.copy()
    for _ in range(perioden):
        ziel = a.r + a.gamma * a.P @ (a.phi @ w)
        w = np.linalg.lstsq(a.phi * wurzel[:, None], ziel * wurzel, rcond=1e-10)[0]
    return a.phi @ w


@pytest.mark.parametrize("name,perioden", [("lager32", 8), ("lager52", 4), ("baird", 5)])
def test_grosses_k_ist_angepasste_iteration(name, perioden):
    a = ev.aufgabe(name)
    alpha = _alpha(a, 1.0)
    k = 20000
    w, _ = Z.zustand(a, alpha, k, perioden * k)
    assert np.allclose(Z.werte(a, w), _angepasste_iteration(a, perioden), rtol=1e-6, atol=1e-6)


def _gauss(A, b):
    n = len(b)
    M = [list(z) + [b[i]] for i, z in enumerate(A)]
    for k in range(n):
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        M[k] = [x / M[k][k] for x in M[k]]
        for i in range(n):
            if i != k:
                M[i] = [a - M[i][k] * c for a, c in zip(M[i], M[k])]
    return [M[i][n] for i in range(n)]


def test_td_punkt_lager52_in_bruechen():
    """Ruhepunkt A w = b in exakten Brüchen (Mischgewicht 9/10, Station Gang 3): Fehler 2,618 gegen Start 1,732."""
    l = W.lager(5, 2, 2)
    n = l.n
    phi = [[F(1), F(g, 4), F(t)] for g, t in l.zellen]
    heiss = [l.zellen.index(z) for z in W.PLAETZE_52]
    d = [F(1, 10) / n + (F(9, 10) / 3 if i in heiss else 0) for i in range(n)]
    P = [[F(int(round(x))) for x in zeile] for zeile in l.P]
    A = [[sum(d[s] * phi[s][i] * (phi[s][j] - sum(P[s][t] * phi[t][j] for t in range(n))) for s in range(n)) for j in range(3)] for i in range(3)]
    b = [sum(d[s] * phi[s][i] * F(-1) for s in range(n)) for i in range(3)]
    w = _gauss(A, b)
    a = ev.aufgabe("lager52")
    assert np.allclose(Z.td_punkt(a), [float(x) for x in w], rtol=1e-9)
    # Besuche der Zielpolitik in Brüchen: d = e (I - P)^-1, hier für die Fehlergewichte
    mu = _gauss([[F(int(i == j)) - P[j][i] for j in range(n)] for i in range(n)], [F(1, n)] * n)
    mu = [x / sum(mu) for x in mu]
    v = [F(-int(x)) for x in l.weg]
    mse = sum(mu[s] * (sum(phi[s][i] * w[i] for i in range(3)) - v[s]) ** 2 for s in range(n))
    assert math.sqrt(float(mse)) == pytest.approx(Z.fehler(a, Z.td_punkt(a)), rel=1e-9)
    assert math.sqrt(float(mse)) == pytest.approx(2.618, abs=1e-3)


@pytest.mark.parametrize("name,faktor,ks", [("lager32", 1.9, range(1, 31)), ("lager52", 0.5, range(1, 41)), ("baird", 0.5, range(1, 13))])
def test_stabil_je_k_gegen_das_verhalten_der_schleife(name, faktor, ks):
    """Für jedes k: läuft die ausgeschriebene Schleife (ohne Belohnung) auf lange Sicht zusammen oder davon? Gegen die Radien des Kerns."""
    a = ev.aufgabe(name)
    alpha = _alpha(a, faktor)
    maske = Z.stabil(Z.radien(a, alpha, list(ks)))
    for k, erwartet in zip(ks, maske):
        rho = _wachstum(a, alpha, k, perioden=max(40, 400 // k), warm=max(10, 100 // k))
        if abs(rho - 1) < 0.01:
            continue                                      # zu knapp für eine Messung an wenigen Perioden
        assert (rho < 1) == bool(erwartet), (name, k, rho)


def test_abkuerzung_der_stabilen_perioden_gegen_die_volle_rechnung():
    """`stabile_perioden` rechnet nur bis k0 und setzt dann den Grenzwert ein; Vergleich mit den Radien für jedes k bis 6 000."""
    for name in ("baird", "lager32", "lager52"):
        a = ev.aufgabe(name)
        for faktor in (0.025, 0.5, 1.9):
            alpha = _alpha(a, faktor)
            ks = np.arange(1, 6001)
            assert Z.stabile_perioden(a, alpha, 6000) == Z.bereiche(ks, Z.stabil(Z.radien(a, alpha, ks))), (name, faktor)


def test_ruhepunkt_haengt_nicht_an_der_periode():
    """Lange genug gelaufen, landet jede stabile Periode am selben TD-Punkt (Schleife), und der ist bei Baird und Lager 3×2 der wahre Wert.

    Perioden mit Abstand von der Stabilitätsgrenze: direkt an der Grenze (Lager 3×2 ab k = 12) bräuchte die Schleife Hunderttausende Schritte."""
    for name, ks, schritte in [("lager32", (100, 200), 30000), ("baird", (10, 15), 30000)]:
        a = ev.aufgabe(name)
        alpha = _alpha(a, 0.5)
        assert np.allclose(Z.werte(a, Z.td_punkt(a)), a.v, atol=1e-8)
        for k in ks:
            w = np.array(schleife(a, alpha, k, schritte))
            assert np.allclose(Z.werte(a, w), a.v, atol=1e-4), (name, k)
