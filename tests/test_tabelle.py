"""Die vorgerechneten Zahlen in `zin_tabelle.json` gegen Neurechnung und gegen andere Rechenwege."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import zin_constants as C
import zin_evaluation as ev
import zin_messung as M
import zin_tabelle as T
import zin_welt as W
import zin_ziel as Z
from conftest import schleife

ROOT = Path(__file__).resolve().parent.parent


def test_struktur():
    t = T.laden()
    assert set(t) == {"haeufigkeit", "puffer", "dubletten", "stichproben"}
    assert [(z["name"], z["p"]) for z in t["puffer"]] == [(n, p) for n, p in C.PUFFER_FAELLE]
    assert len(t["stichproben"]) == len(C.BEISPIELE) * len(C.STICH_PERIODEN)
    assert len(t["haeufigkeit"]["zeilen"]) == 4


def _nichtnull_realteile(A):
    ev_ = np.linalg.eigvals(A)
    return ev_[np.abs(ev_) > 1e-10].real


def test_haeufigkeit_instabile_faelle_und_volle_anpassung_auf_anderem_weg():
    """Instabilität über die Eigenwerte der vollen (nicht reduzierten) Matrix A ohne die Null-Eigenwerte; volle Anpassung über pinv(C) B."""
    zaehlung = {}
    for art, merkmale in M.MERKMALE:
        for anteil in M.ANTEILE:
            instabil = stabil_voll = 0
            for gaenge, tiefe, station in M.lagergroessen():
                l = W.lager(gaenge, tiefe, station)
                phi = merkmale(l)
                pphi = l.P @ phi
                for c in itertools.combinations(range(l.n), 3):
                    d = np.full(l.n, (1.0 - anteil) / l.n)
                    d[list(c)] += anteil / 3.0
                    Phi_D = phi.T * d
                    if (_nichtnull_realteile(Phi_D @ (phi - pphi)) < -1e-10).any():
                        instabil += 1
                        rho = np.abs(np.linalg.eigvals(np.linalg.pinv(Phi_D @ phi, rcond=1e-9) @ (Phi_D @ pphi))).max()
                        stabil_voll += int(rho < 1 - 1e-9)
            zaehlung[(art, anteil)] = (instabil, stabil_voll)
    for z in T.laden()["haeufigkeit"]["zeilen"]:
        assert (z["instabil"], z["angepasst_stabil"]) == zaehlung[(z["art"], z["anteil"])], z["art"]
    assert M.zahl_drei_platz_mengen() == T.laden()["haeufigkeit"]["drei_platz_mengen"]


def test_haeufigkeit_zeilen_gehen_auf():
    for z in T.laden()["haeufigkeit"]["zeilen"]:
        assert z["instabil"] == z["angepasst_stabil"] + z["nur_endlich"] + z["nie"]
        assert z["angepasst_ohne_k"] == 0
        assert z["nie_bremst"] <= z["nie"]


def _ausnahme_aufgabe(x):
    merkmale = dict(M.MERKMALE)[x["art"]]
    l = W.lager(x["gaenge"], x["tiefe"], x["station"])
    d = np.full(l.n, (1.0 - x["anteil"]) / l.n)
    d[x["plaetze"]] += x["anteil"] / 3.0
    phi = merkmale(l)
    return Z.Aufgabe(phi, l.P, l.r, 1.0, d, np.zeros(phi.shape[1]), W.onpolicy(l.P))


def test_jede_ausnahme_hat_ein_stabiles_k_obwohl_die_volle_anpassung_davonlaeuft():
    ausnahmen = T.laden()["haeufigkeit"]["ausnahmen"]
    assert len(ausnahmen) == T.haeufig_summe()["nur_endlich"]
    for x in ausnahmen:
        a = _ausnahme_aufgabe(x)
        assert Z.radius_angepasst(a) >= 1.0
        k = x["bereiche"][0][0]
        alpha = 0.5 / a.lambda_max
        # anderer Weg: die Periodenabbildung Spalte für Spalte aus der ausgeschriebenen Schleife
        m = a.phi.shape[1]
        spalten = [schleife(a, alpha, k, k, w0=[1.0 if j == i else 0.0 for j in range(m)], ohne_belohnung=True) for i in range(m)]
        A_k = a.basis.T @ np.array(spalten).T @ a.basis
        assert np.abs(np.linalg.eigvals(A_k)).max() < 1.0


@pytest.mark.parametrize("art", ["linear", "gang+tiefe"])
def test_pruefe_fall_gegen_jedes_k_einzeln(monkeypatch, art):
    """Stichprobe aus den instabilen Fällen: die Abkürzung in `stabile_perioden` liefert dasselbe wie die Radien für jedes k bis 20 000."""
    monkeypatch.setattr(M, "MERKMALE", tuple(x for x in M.MERKMALE if x[0] == art))
    monkeypatch.setattr(M, "ANTEILE", (0.99,))
    ks = np.arange(1, Z.K_GRENZE + 1)
    faelle = list(itertools.islice(M.instabile_faelle(), 0, 100, 33))
    assert len(faelle) >= 3
    for _, anteil, lage, a in faelle:
        alpha = 0.5 / a.lambda_max
        assert Z.stabile_perioden(a, alpha) == Z.bereiche(ks, Z.stabil(Z.radien(a, alpha, ks))), (art, anteil, lage)


@pytest.mark.parametrize("name,p", C.PUFFER_FAELLE)
def test_puffer_zeile_neu_gerechnet(name, p):
    """Alle README-Zahlen (Zufalls-Seed 9, jede Puffergröße) neu; der zweite Zufalls-Seed nur bei N = 10. Band: Eigenwerte nahe 0 hängen an der BLAS."""
    alt = T.puffer_zeile(name, p)
    assert Z.kleinster_realteil(ev.aufgabe(name, p)) == pytest.approx(alt["re_min"], rel=1e-6)
    for n in C.PUFFER_GROESSEN:
        assert abs(M.puffer_anteil(name, p, n, C.PUFFER_SEED) - alt["anteil"][str(n)]) <= 5, n
    assert abs(M.puffer_anteil(name, p, 10, C.PUFFER_SEED_ZWEIT) - alt["anteil_zweit"]["10"]) <= 5


def _splitmix_python(seed, i):
    m = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def _uniform_python(seed, strom, lauf, t):
    return (_splitmix_python(seed, (strom << 48) | (lauf << 32) | t) >> 11) * (1.0 / float(1 << 53))


def _ziehe(cum, u):
    ziel = u * cum[-1]
    return min(sum(c <= ziel for c in cum), len(cum) - 1)


def test_puffer_ziehung_und_stabilitaet_auf_anderem_weg():
    """Lager 5×2, Mischgewicht 0,5, N = 10: Puffer aus reiner Python-SplitMix64-Ziehung, Stabilität über die volle Matrix A ohne Null-Eigenwerte."""
    a = ev.aufgabe("lager52", 0.5)
    cum = list(np.cumsum(a.d))
    treffer = 0
    for i in range(C.PUFFER_ANZAHL):
        d = np.zeros(len(cum))
        for t in range(10):
            d[_ziehe(cum, _uniform_python(C.PUFFER_SEED, W.STROM_REPLAY, i, t))] += 0.1
        A = (a.phi.T * d) @ (a.phi - a.P @ a.phi)
        treffer += int((_nichtnull_realteile(A) < -C.PUFFER_SCHWELLE).any())
    assert abs(treffer - T.puffer_zeile("lager52", 0.5)["anteil"]["10"]) <= 5


def test_stichproben_vektorisiert_gegen_schleife_eines_laufs():
    a = ev.aufgabe("lager32")
    alpha = C.STICH_ALPHA / a.lambda_max
    k, schritte, lauf = 25, 1500, 3
    cum = list(np.cumsum(a.d))
    n = len(cum)
    folge = [int(np.argmax(a.P[s])) if a.P[s].sum() > 0.5 else None for s in range(n)]
    w = [0.0] * a.phi.shape[1]
    z = list(w)
    for t in range(schritte):
        if t % k == 0:
            z = list(w)
        s = _ziehe(cum, _uniform_python(C.STICH_SEED, W.STROM_STICHPROBE, lauf, t))
        ziel = a.r[s] + (0.0 if folge[s] is None else a.gamma * sum(f * g for f, g in zip(a.phi[folge[s]], z)))
        delta = ziel - sum(f * g for f, g in zip(a.phi[s], w))
        w = [x + alpha * delta * f for x, f in zip(w, a.phi[s])]
    erwartet = Z.fehler(a, np.array(w))
    ergebnis = M.stichproben("lager32", k, laeufe=lauf + 1, schritte=schritte, block=700)[lauf]
    assert ergebnis == pytest.approx(erwartet, rel=1e-9)


@pytest.mark.parametrize("name,k", [("lager52", 3000), ("baird", 10), ("lager32", 100), ("lager32", 10)])
def test_stichproben_zeile_neu_gerechnet(name, k):
    z = next(x for x in T.stich_zeilen(name) if x["k"] == k)
    e = M.stichproben(name, k)
    median = float(np.median(e))
    if z["median"] is None:
        assert not np.isfinite(median)
    else:
        assert median == pytest.approx(z["median"], rel=0.05, abs=1e-9)
    assert abs(int((e > Z.fehler(ev.aufgabe(name), ev.aufgabe(name).w0)).sum()) - z["ueber_start"]) <= 3


def test_dubletten_neu_gerechnet():
    for alt, neu in zip(T.laden()["dubletten"], M.dubletten_tabelle()):
        assert alt["name"] == neu["name"]
        assert neu["re_vorher"] == pytest.approx(alt["re_vorher"], rel=1e-6)
        assert neu["re_gleich"] == pytest.approx(alt["re_gleich"], rel=1e-6)


def test_vergleich_des_erzeugerskripts_meldet_unterschiede():
    sys.path.insert(0, str(ROOT / "tools"))
    from zin_erzeugen import vergleiche
    assert vergleiche({"a": [1.0, 2]}, {"a": [1.0 + 1e-12, 2]}) == []
    assert len(vergleiche({"a": [1.0, 2]}, {"a": [1.1, 3]})) == 2
    assert vergleiche({"a": 1}, {"b": 1})
    assert json.loads((ROOT / "zin_tabelle.json").read_text(encoding="utf-8")) == T.laden()
