"""Verdikte als reine Funktionen: jeder Zweig mit handgesetzten Werten, Zahlen im Text; Formatierung."""

import pytest

import zin_constants as C
import zin_evaluation as ev


def test_angepasst_zwei_zweige():
    art, text = ev.verdict_angepasst(0.686)
    assert art == "success" and "0,686" in text
    art, text = ev.verdict_angepasst(1.565)
    assert art == "error" and "1,565" in text and "verzögert" in text and "meist" in text
    assert ev.verdict_angepasst(1.0)[0] == "error"


def test_periode_hilft():
    art, text = ev.verdict_periode(10, True, [(4, 20000)], 0.0, 100.0, 0.99)
    assert art == "success" and "k = 10" in text and "Ausnahme" not in text


def test_periode_stabil_aber_langsam_mit_schwelle():
    grenze = C.LANGSAM_ANTEIL * 100.0
    assert ev.verdict_periode(10, True, [(4, 20000)], grenze, 100.0, 0.99)[0] == "success"        # genau 1 % zählt noch als schnell
    art, text = ev.verdict_periode(1000, True, [(4, 20000)], 82.8, 100.0, 0.99)
    assert art == "info" and "langsam" in text and "82,80" in text


def test_periode_ausnahme_endliches_k_trotz_divergierender_voller_anpassung():
    art, text = ev.verdict_periode(20, True, [(5, 40)], 0.0, 100.0, 1.005)
    assert art == "success" and "Ausnahme" in text


def test_periode_laeuft_davon_nennt_die_stabilen():
    art, text = ev.verdict_periode(3, False, [(2, 2), (4, 20000)], 5.0, 1.0, 0.69)
    assert art == "warning" and "2 und 4 bis 20 000" in text


def test_periode_nie_stabil():
    art, text = ev.verdict_periode(100, False, [], 5.0, 1.0, 1.565)
    assert art == "error" and "1,565" in text and "20 000" in text


def test_periode_keine_stabile_trotz_voller_anpassung():
    assert ev.verdict_periode(100, False, [], 5.0, 1.0, 0.9)[0] == "warning"


def test_w2w_drei_zweige():
    art, text = ev.verdict_w2w(0.99, 0.1)
    assert art == "error" and "1,1088" in text
    art, text = ev.verdict_w2w(0.99, 0.3)
    assert art == "success" and "0,9504" in text
    assert ev.verdict_w2w(1.0, 0.25)[0] == "info"                        # 1 = 5/(6 - 4·0,25)


def test_kurz_lang_vier_zweige():
    assert ev.verdict_kurz_lang(False, 1.73, 0.91, 3.8e19, 3000, 300000)[0] == "error"
    art, text = ev.verdict_kurz_lang(False, 1.73, 0.91, 3.8e19, 3000, 300000)
    assert "Sieht nur geheilt aus" in text and "3,8·10¹⁹" in text
    assert ev.verdict_kurz_lang(False, 1.73, 5.0, 100.0, 3000, 300000)[0] == "warning"
    art, text = ev.verdict_kurz_lang(False, 1.73, 0.91, 1.18, 300, 30000)                 # nicht stabil, aber auch der lange Lauf noch unter dem Start
    assert art == "error" and "noch nicht sichtbar" in text and "1,18" in text and "geheilt" not in text
    assert ev.verdict_kurz_lang(True, 100.0, 5.0, 0.5, 3000, 300000)[0] == "success"
    assert ev.verdict_kurz_lang(True, 100.0, 90.0, 50.0, 3000, 300000)[0] == "info"


def test_kurz_lang_stabil_behauptet_kein_sinken_wenn_der_fehler_erst_steigt():
    art, text = ev.verdict_kurz_lang(True, 104.3, 105.6, 0.259, 300, 30000)
    assert art == "success" and "sinkt" not in text and "105,6" not in text and "106" in text and "0,259" in text


def test_grosse_darstellbare_fehler_sind_kein_ueberlauf():
    """Lager 5×2, k = 1, 0,5/lambda_max, 30 000 Schritte: etwa 1,4e162. Früher meldete das Quadrieren „über 10^300“."""
    import zin_messung as M
    import zin_ziel as Z

    a = ev.aufgabe("lager52")
    e = Z.fehler(a, Z.zustand(a, 0.5 / a.lambda_max, 1, 30000)[0])
    assert e == pytest.approx(1.4e162, rel=0.05) and ev.fehlertext(e) == "1,4·10¹⁶²"
    assert all(1e150 < x < 1e160 for x in M.stichproben("lager52", 1, laeufe=3))
    b = ev.aufgabe("baird")
    assert Z.fehler(b, Z.zustand(b, 0.5 / b.lambda_max, 1, 30000)[0]) == float("inf")          # das läuft wirklich über


def test_puffer_vier_zweige():
    assert ev.verdict_puffer(False, 0.0, 1000)[0] == "success"
    art, text = ev.verdict_puffer(False, 0.3, 10)
    assert art == "warning" and "30,0 %" in text
    assert ev.verdict_puffer(True, 1.0, 100)[0] == "error"
    art, text = ev.verdict_puffer(True, 0.83, 10)
    assert art == "info" and "17,0 %" in text


def test_alte_daten_drei_zweige():
    assert ev.verdict_alt(0.0, 0.046, 0.1)[0] == "success"
    assert ev.verdict_alt(0.5, 0.039, 0.2)[0] == "success"
    art, text = ev.verdict_alt(0.9, -0.012, 0.04)
    assert art == "error" and "Lager 5×2" in text and "Lager 3×2" not in text and "90 %" in text
    assert "Lager 5×2 und Lager 3×2" in ev.verdict_alt(1.0, -0.04, -0.01)[1]


@pytest.mark.parametrize("wert,erwartet", [(float("inf"), "über 10³⁰⁰ (Überlauf)"), (0.0, "0 (bis auf Rundung)"), (5e-12, "0 (bis auf Rundung)"), (0.000442, "4,4·10⁻⁴"),
                                           (0.907, "0,907"), (5.49, "5,49"), (115.3, "115"), (3.78e19, "3,8·10¹⁹"), (25000.0, "25 000")])
def test_fehlertext(wert, erwartet):
    assert ev.fehlertext(wert) == erwartet


def test_bereichstext():
    assert ev.bereichstext([]) == "keine"
    assert ev.bereichstext([(4, 20000)]) == "4 bis 20 000"
    assert ev.bereichstext([(2, 2), (4, 20000)]) == "2 und 4 bis 20 000"
    assert ev.bereichstext([(2, 2), (4, 4), (6, 9)]) == "2, 4 und 6 bis 9"
