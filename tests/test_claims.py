"""Jede Zahl der README wird hier nachgerechnet (über dieselben Funktionen wie in der App, bzw. aus der vorgerechneten Tabelle, die test_tabelle.py absichert)."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

import zin_constants as C
import zin_evaluation as ev
import zin_tabelle as T
import zin_welt as W
import zin_ziel as Z

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _al(a, faktor=0.5):
    return faktor / a.lambda_max


def _fehler(name, k, n, faktor=0.5):
    a = ev.aufgabe(name)
    return Z.fehler(a, Z.zustand(a, _al(a, faktor), k, n)[0])


@pytest.mark.parametrize("name,radius", [("baird", 0.990), ("lager32", 0.686), ("lager52", 1.565)])
def test_radius_der_angepassten_iteration(name, radius):
    assert Z.radius_angepasst(ev.aufgabe(name)) == pytest.approx(radius, abs=5e-4)
    assert f"Radius {ev.komma(radius, 3)}" in README


def _stabil_ab(name, faktor):
    a = ev.aufgabe(name)
    return Z.stabile_perioden(a, _al(a, faktor))


@pytest.mark.parametrize("name,faktor,erste", [("baird", 0.025, 58), ("baird", 0.1, 15), ("baird", 0.25, 7), ("baird", 0.5, 4), ("baird", 1.0, 2), ("baird", 1.5, 2), ("baird", 1.9, 2),
                                               ("lager32", 0.025, 218), ("lager32", 0.1, 55), ("lager32", 0.25, 23), ("lager32", 0.5, 12), ("lager32", 1.0, 6), ("lager32", 1.5, 4)])
def test_stabile_perioden_ab(name, faktor, erste):
    assert _stabil_ab(name, faktor) == [(erste, 20000)]


def test_stabile_perioden_nicht_zusammenhaengend():
    assert _stabil_ab("lager32", 1.9) == [(2, 2), (4, 20000)]


@pytest.mark.parametrize("faktor", [0.025, 0.1, 0.25, 0.5, 1.0, 1.5, 1.9])
def test_lager52_keine_stabile_periode_bei_keinem_schrittmass(faktor):
    assert _stabil_ab("lager52", faktor) == []


def test_baird_laengere_periode_ist_nicht_besser():
    a = ev.aufgabe("baird")
    assert round(Z.fehler(a, a.w0)) == 104
    assert _fehler("baird", 10, 30000) < 1e-9
    assert _fehler("baird", 100, 30000) == pytest.approx(5.49, abs=0.005)
    assert _fehler("baird", 1000, 30000) == pytest.approx(82.8, abs=0.05)


def test_laengere_periode_knapp_ueber_der_grenze_ist_schneller():
    assert _fehler("lager32", 12, 30000) == pytest.approx(0.0065, abs=5e-5)
    assert _fehler("lager32", 20, 30000) < 1e-9
    assert "Fehler 0,0065 bei k = 12" in README


def test_stichproben_und_erwartung_laufen_in_jeder_zeile_gleich_davon():
    for z in T.laden()["stichproben"]:
        a = ev.aufgabe(z["name"])
        davon = _fehler(z["name"], z["k"], C.STICH_SCHRITTE) > Z.fehler(a, a.w0)
        assert z["ueber_start"] == (C.STICH_LAEUFE if davon else 0), (z["name"], z["k"])
    assert _fehler("lager32", 10, 30000) == pytest.approx(1.2e6, rel=0.05)
    assert "erwartet 1,2·10⁶" in README


def test_haeufigkeit_zaehlt_alle_stationen():
    """„mit jeder Station vom ersten bis zum letzten Gang“, „höchstens 24 Zustände“."""
    import zin_messung as M

    lagen = list(M.lagergroessen())
    for g, t in {(g, t) for g, t, _ in lagen}:
        assert [s for gg, tt, s in lagen if (gg, tt) == (g, t)] == list(range(g))
        assert g * t - 1 <= 24
    assert "mit jeder Station vom ersten bis zum letzten Gang" in README


def test_gespiegelte_lager_sind_beim_gang_als_zahl_nicht_derselbe_fall():
    import zin_messung as M

    seiten = {}
    for art, anteil, (g, _, s, _), _ in M.instabile_faelle():
        if 2 * s != g - 1:
            seiten.setdefault((art, anteil), [0, 0])[int(2 * s > g - 1)] += 1
    assert seiten == {("linear", 0.9): [120, 2313], ("linear", 0.99): [214, 3200], ("gang+tiefe", 0.9): [282, 282], ("gang+tiefe", 0.99): [305, 305]}
    assert "nur 120 Mengen instabil, rechts der Mitte 2 313 (bei 0,99: 214 und 3 200)" in README.replace("\n  ", " ")
    assert "(282 bzw. 305)" in README


def test_lager52_sieht_nur_geheilt_aus():
    a = ev.aufgabe("lager52")
    assert Z.fehler(a, a.w0) == pytest.approx(math.sqrt(3), rel=1e-12)
    assert _fehler("lager52", 3000, 3000) == pytest.approx(0.907, abs=0.002)
    assert _fehler("lager52", 3000, 30000) == pytest.approx(115, rel=0.01)
    assert _fehler("lager52", 3000, 300000) == pytest.approx(3.8e19, rel=0.03)


def test_baird_fehler_nach_n_langen_perioden_ist_112_mal_099_hoch_n():
    for k in (100, 1000, 3000, 20000):
        for n in (1, 2, 10, 30, 300):
            assert _fehler("baird", k, n * k) == pytest.approx(112 * 0.99 ** n, rel=1e-3), (k, n)
    assert "nach n Perioden bei 112 · 0,99^n" in README


def test_lager52_erste_periode_schaetzt_ueberall_minus_eins():
    a = ev.aufgabe("lager52")
    alpha = 0.5 / a.lambda_max
    w = Z.zustand(a, alpha, 3000, 3000)[0]
    assert len(a.r) == 9 and a.phi @ w == pytest.approx([-1.0] * 9, abs=1e-3)
    assert _fehler("lager52", 3000, 6000) == pytest.approx(1.18, abs=0.005)
    assert _fehler("lager52", 3000, 9000) == pytest.approx(2.81, abs=0.005)
    assert "an allen neun Plätzen −1" in README


def test_td_punkt_je_beispiel():
    for name in ("baird", "lager32"):
        a = ev.aufgabe(name)
        assert Z.fehler(a, Z.td_punkt(a)) < 1e-8
    a = ev.aufgabe("lager52")
    assert Z.fehler(a, Z.td_punkt(a)) == pytest.approx(2.62, abs=0.005)


def test_anteile_der_lager_und_werte_von_baird():
    assert W.anteil_an_plaetzen(W.lager(3, 2, 0), W.PLAETZE_32, 0.9) == pytest.approx(0.96)
    assert W.anteil_an_plaetzen(W.lager(5, 2, 2), W.PLAETZE_52, 0.9) == pytest.approx(0.9333, abs=1e-3)
    assert np.allclose(ev.aufgabe("baird").v, -100)


def test_w2w_zahlen():
    assert ev.w2w_faktor(0.99, 0.1) == pytest.approx(1.1088, abs=1e-12)
    assert ev.w2w_faktor(0.99, 0.3) == pytest.approx(0.9504, abs=1e-12)
    for k in (1, 2, 5, 10, 50):
        m = ev.w2w_faktor_periode(0.99, 0.1, k)
        assert 1 < m <= 1.1088 + 1e-12
    assert "1,1088" in README and "0,9504" in README


def _zeilen(*zellen):
    return "| " + " | ".join(str(z) for z in zellen) + " |"


def _zahl(x, stellen=1):
    return ev.komma(x, stellen)


def test_haeufigkeit_tabelle_der_readme_ist_die_der_daten():
    h = T.laden()["haeufigkeit"]
    name = {"linear": "Konstante, Gang, Tiefe", "gang+tiefe": "je Gang und je Tiefe ein Gewicht"}
    for z in h["zeilen"]:
        zahlen = [ev.ganz(z[k]) for k in ("instabil", "angepasst_stabil", "nur_endlich", "nie")]
        assert _zeilen(name[z["art"]], ev.komma(z["anteil"], 1 if z["anteil"] == 0.9 else 2), *zahlen) in README
    s = T.haeufig_summe()
    assert (s["instabil"], s["angepasst_stabil"], s["nur_endlich"], s["nie"]) == (7162, 6011, 43, 1108)
    assert "| **Zusammen** | | **7 162** | **6 011** | **43** | **1 108** |" in README
    assert (h["erste_stabile_median"], h["erste_stabile_max"]) == (96, 8078) and "im Median 96, höchstens 8 078" in README
    rhos = [x["rho"] for x in h["ausnahmen"]]
    assert (min(rhos), max(rhos)) == (1.0001, 1.0224) and "1,0001 bis 1,0224" in README
    assert s["nie_bremst"] == s["nie"]
    assert s["nie_mit_anderem_alpha"] == {"0.1": 0, "1.0": 0, "1.9": 117} and "bei 1,9/λmax 117 eine stabile Periode" in README


def test_puffer_tabelle_der_readme_ist_die_der_daten():
    namen = {"lager52": "Lager 5×2", "lager32": "Lager 3×2", "baird": "Baird"}
    for z in T.laden()["puffer"]:
        werte = [_zahl(100 * z["anteil"][str(n)] / 1000) for n in (10, 30, 100, 1000)]
        if z["name"] == "baird":
            fall = "Baird, gleichverteilt" if z["p"] == 0.0 else f"Baird, Anteil {round(100 * W.baird_verteilung(z['p'])[6])} % in Zustand 7"
        else:
            l, plaetze = ev.lager_von(z["name"])
            fall = f"{namen[z['name']]}, Anteil {round(100 * W.anteil_an_plaetzen(l, plaetze, z['p']))} %"
        assert _zeilen(fall, "instabil" if z["re_min"] < 0 else "stabil", *werte) in README, fall
    assert "38,6 %" in README and T.puffer_zeile("lager52", 0.75)["anteil"]["10"] == 614
    zeile = T.puffer_zeile("lager32", 0.9)["anteil"]
    assert zeile["30"] < zeile["10"] and "bei N = 30 etwas seltener instabil als bei N = 10" in README
    # die Zahlen über die Zufalls-Seeds 9 bis 28 stehen als „nicht im Test“ in der README; hier nur die beiden eingefrorenen Seeds gegen diese Schranken
    for feld in ("anteil", "anteil_zweit"):
        bei_1000 = [(z["re_min"] < 0, z[feld]["1000"]) for z in T.laden()["puffer"]]
        assert max(a for instabil, a in bei_1000 if not instabil) <= 63 and min(a for instabil, a in bei_1000 if instabil) >= 960


def test_alte_daten_und_dubletten_der_readme():
    assert round(100 * ev.alt_schwelle("lager52"), 1) == 85.8 and "85,8 %" in README
    assert round(100 * ev.alt_schwelle("lager32"), 1) == 98.0 and "98,0 %" in README
    d = {z["name"]: z for z in T.laden()["dubletten"]}
    for name, vorher, gleich in (("lager52", "−0,0459", "+0,0322"), ("lager32", "−0,0106", "+0,2000")):
        assert f"von {vorher} auf {gleich}" in README
        assert ev.komma(d[name]["re_vorher"], 4).replace("-", "−") == vorher and "+" + ev.komma(d[name]["re_gleich"], 4) == gleich
    assert d["baird"]["re_vorher"] == d["baird"]["re_gleich"] and ev.komma(d["baird"]["re_vorher"], 4).replace("-", "−") == "−0,2393" and "−0,2393" in README


def test_stichproben_tabelle_der_readme_ist_die_der_daten():
    namen = {"lager52": "Lager 5×2", "lager32": "Lager 3×2", "baird": "Baird"}
    erwartet = {("baird", 1): "läuft über", ("baird", 10): "unter 1e-12", ("baird", 100): "5,49", ("baird", 1000): "82,8", ("baird", 3000): "101,3",
                ("lager32", 1): "läuft über", ("lager32", 10): "3,6·10⁹²", ("lager32", 100): "unter 1e-12", ("lager32", 1000): "1,4·10⁻⁵", ("lager32", 3000): "0,022",
                ("lager52", 1): "1,0·10¹⁵⁴", ("lager52", 10): "1,3·10¹²²", ("lager52", 100): "2,3·10⁴⁵", ("lager52", 1000): "7,7·10⁵", ("lager52", 3000): "113"}
    hoch = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    for z in T.laden()["stichproben"]:
        m = z["median"]
        if m is None:
            text = "läuft über"
        elif m < 1e-12:
            text = "unter 1e-12"
        elif m >= 1e5 or m < 1e-3:
            mantisse, exponent = f"{m:.1e}".split("e")
            text = f"{mantisse.replace('.', ',')}·10{str(int(exponent)).translate(hoch)}"
        else:
            text = {100: _zahl(m, 2), 1000: _zahl(m, 1), 3000: _zahl(m, 1)}[z["k"]] if z["name"] == "baird" else (_zahl(m, 3) if m < 1 else _zahl(m, 0))
        assert text == erwartet[(z["name"], z["k"])], (z["name"], z["k"])
        assert _zeilen(namen[z["name"]], ev.ganz(z["k"]), text, z["ueber_start"]) in README
    for name, start in (("baird", "104"), ("lager32", "1,70"), ("lager52", "1,73")):
        a = ev.aufgabe(name)
        assert _zahl(Z.fehler(a, a.w0), 0 if name == "baird" else 2) == start and start in README


def test_text_nennt_die_voraussetzungen_der_zahlen():
    """Zahlen stehen mit ihrer Voraussetzung: Schrittmaß, Mischgewicht, Lagergrößen."""
    assert re.search(r"0,5/λmax", README) and "Mischgewicht 0,9" in README and "höchstens 24 Zustände" in README
    assert (C.PUFFER_ANZAHL, C.PUFFER_SEED, C.PUFFER_SEED_ZWEIT, C.STICH_LAEUFE, C.STICH_SCHRITTE, C.STICH_ALPHA, C.STICH_SEED) == (1000, 9, 10, 100, 30000, 0.5, 4)
    assert "1 000 zufällig gefüllte Puffer, Zufalls-Seed 9" in README and "100 Läufe zu 30 000 Schritten, Schrittmaß 0,5/λmax, Zufalls-Seed 4" in README


def test_keine_planungswoerter():
    for datei in [ROOT / "README.md", ROOT / "app.py"]:
        text = datei.read_text(encoding="utf-8")
        assert not re.search(r"\b(Stück|Stücke|Phase 0|Saatwert)\b", text), datei.name


def test_testzahl_der_readme():
    """Die Zahl im Abschnitt „Tests“ entspricht der gesammelten Suite (pytest --collect-only)."""
    import subprocess
    import sys

    aus = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    zahl = int(re.search(r"(\d+) tests? collected", aus.stdout).group(1))
    assert f"{zahl} Tests" in README
