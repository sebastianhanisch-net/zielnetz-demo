"""Kern und Welt gegen Handrechnung: w/2w in Brüchen (Handbeispiel der Planung), Lagerwerte, Baird, Hilfsfunktionen."""

from fractions import Fraction as F

import numpy as np
import pytest

import zin_evaluation as ev
import zin_welt as W
import zin_ziel as Z


def w2w_aufgabe(gamma, eps):
    """Sutton und Barto, Beispiel 11.1, als Aufgabe des Kerns: Merkmale 1 und 2, gleiche Gewichtung."""
    phi = np.array([[1.0], [2.0]])
    P = np.array([[0.0, 1.0], [0.0, 1.0 - eps]])
    return Z.Aufgabe(phi, P, np.zeros(2), gamma, np.array([0.5, 0.5]), np.array([1.0]), np.array([0.5, 0.5]))


@pytest.mark.parametrize("gamma,eps", [(F(99, 100), F(1, 10)), (F(99, 100), F(3, 10))])
def test_handbeispiel_w2w_volle_anpassung(gamma, eps):
    w = F(1)
    ziel1, ziel2 = 2 * gamma * w, (1 - eps) * 2 * gamma * w
    neu = (ziel1 + 2 * ziel2) / 5                     # Projektion auf (w, 2w) = (1·z1 + 2·z2) / 5
    assert neu == gamma * (6 - 4 * eps) / 5 * w
    assert (neu > w) == (gamma > 5 / (6 - 4 * eps))
    a = w2w_aufgabe(float(gamma), float(eps))
    assert Z.radius_angepasst(a) == pytest.approx(float(neu), rel=1e-12)
    assert ev.w2w_faktor(float(gamma), float(eps)) == pytest.approx(float(neu), rel=1e-12)


def test_handbeispiel_faktor_bei_eps_0_1():
    assert F(99, 100) * (6 - 4 * F(1, 10)) / 5 == F(693, 625)
    assert ev.w2w_faktor(0.99, 0.1) == pytest.approx(693 / 625, rel=1e-12)


@pytest.mark.parametrize("gamma,eps,k", [(0.99, 0.1, 1), (0.99, 0.1, 7), (0.99, 0.3, 5), (0.8, 0.5, 50)])
def test_w2w_periode_gegen_kern(gamma, eps, k):
    a = w2w_aufgabe(gamma, eps)
    alpha = 0.2
    assert a.lambda_max == pytest.approx(2.5)
    M, _ = Z.periodenmatrix(a, alpha, k)
    assert float(M[0, 0]) == pytest.approx(ev.w2w_faktor_periode(gamma, eps, k), rel=1e-12)


def test_w2w_faktor_jeder_periode_liegt_auf_derselben_seite_wie_die_volle_anpassung():
    for gamma in np.arange(0.80, 1.001, 0.01):
        for eps in np.arange(0.02, 0.501, 0.02):
            f = ev.w2w_faktor(gamma, eps)
            for k in (1, 2, 3, 5, 10, 50):
                m = ev.w2w_faktor_periode(gamma, eps, k)
                assert min(1.0, f) - 1e-12 <= m <= max(1.0, f) + 1e-12


def test_w2w_onpolicy_gewichtung_ist_immer_unter_eins():
    for gamma in (0.8, 0.99, 1.0):
        for eps in np.arange(0.02, 0.501, 0.02):
            # Besuche je Fahrt: Zustand 1 einmal, Zustand 2 im Mittel 1/eps Mal
            d1, d2 = eps, 1.0
            f = (d1 * 1 * 2 * gamma + d2 * 2 * (1 - eps) * 2 * gamma) / (d1 * 1 + d2 * 4)
            assert f == pytest.approx(ev.w2w_faktor_onpolicy(gamma, eps), rel=1e-12)
            assert f < 1


def test_lagerwerte_sind_minus_die_weglaengen():
    l = W.lager(5, 2, 2)
    assert l.n == 9
    assert np.allclose(l.v, -l.weg)
    assert [int(x) for x in -l.v] == [2, 3, 1, 2, 1, 1, 2, 2, 3]
    l3 = W.lager(3, 2, 0)
    assert l3.n == 5
    assert [int(x) for x in -l3.v] == [1, 1, 2, 2, 3]


def test_lagerrutschen_streckt_die_werte():
    assert np.allclose(W.lager(rutschen=0.2).v, W.lager().v / 0.8)


def test_merkmale_gang_und_tiefe_sind_additiv():
    phi = W.merkmale_gang_tiefe(W.lager(3, 2, 0))
    assert phi.shape == (5, 5)
    assert np.all(phi.sum(axis=1) == 2)
    assert np.linalg.matrix_rank(phi) == 4            # je Gang eins und je Tiefe eins: eine Summe ist doppelt


def test_werte_im_lager32_sind_exakt_darstellbar():
    a = ev.aufgabe("lager32")
    w = np.linalg.lstsq(a.phi, a.v, rcond=None)[0]
    assert np.allclose(a.phi @ w, a.v)


def test_anteil_an_den_plaetzen():
    l = W.lager(5, 2, 2)
    d = W.lager_verteilung(l, W.PLAETZE_52, 0.9)
    assert d.sum() == pytest.approx(1.0)
    assert sum(d[l.zellen.index(z)] for z in W.PLAETZE_52) == pytest.approx(0.9 + 0.1 / 3)
    assert W.anteil_an_plaetzen(l, W.PLAETZE_52, 0.9) == pytest.approx(14 / 15)
    assert W.anteil_an_plaetzen(W.lager(3, 2, 0), W.PLAETZE_32, 0.9) == pytest.approx(0.96)


def test_baird_ist_mit_belohnung_minus_eins_exakt_darstellbar():
    a = ev.aufgabe("baird")
    assert np.allclose(a.v, -100.0)
    assert np.linalg.matrix_rank(a.phi) == 7
    w = np.linalg.lstsq(a.phi, a.v, rcond=None)[0]
    assert np.allclose(a.phi @ w, -100.0)
    assert a.rang == 7


def test_bereiche_fasst_laeufe_zusammen():
    ks = range(1, 10)
    assert Z.bereiche(ks, [0, 1, 0, 1, 1, 1, 0, 0, 1]) == [(2, 2), (4, 6), (9, 9)]
    assert Z.bereiche(ks, [False] * 9) == []
    assert Z.bereiche(ks, [True] * 9) == [(1, 9)]


def test_stabil_verlangt_radius_unter_eins_mit_abstand():
    assert bool(Z.stabil(0.999))
    assert not Z.stabil(1.0)
    assert not Z.stabil(1.0 - 1e-12)
    assert not Z.stabil(np.inf)


def test_spektralradius_nicht_endlicher_matrix_ist_unendlich():
    assert Z.spektralradius(np.array([[np.inf, 0.0], [0.0, 1.0]])) == np.inf
    assert Z.spektralradius(np.array([[0.0, 2.0], [-2.0, 0.0]])) == pytest.approx(2.0)


def test_verlauf_am_start_und_bei_ueberlauf():
    a = ev.aufgabe("lager52")
    alpha = 0.5 / a.lambda_max
    assert Z.verlauf(a, alpha, 100, [0])[0] == pytest.approx(np.sqrt(3.0))
    assert Z.verlauf(a, alpha, 1, [10 ** 7])[0] == float("inf")


def test_zustand_am_periodenende_und_mitten_in_der_periode():
    a = ev.aufgabe("lager32")
    alpha = 0.5 / a.lambda_max
    w0, z0 = Z.zustand(a, alpha, 10, 0)
    assert np.allclose(w0, a.w0) and np.allclose(z0, a.w0)
    w10, z10 = Z.zustand(a, alpha, 10, 10)
    assert np.allclose(z10, a.w0)                              # erste Periode: Ziel ist der Start
    w15, z15 = Z.zustand(a, alpha, 10, 15)
    assert np.allclose(Z.werte(a, z15), Z.werte(a, w10))       # zweite Periode: Ziel sind die Gewichte nach der ersten


def test_aufgaben_unbekannter_name():
    with pytest.raises(ValueError):
        ev.aufgabe("nix")
