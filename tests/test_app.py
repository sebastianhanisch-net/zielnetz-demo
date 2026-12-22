"""AppTest: Start, jedes Preset, Permalink, jeder Regler an seinen Grenzen, jede Auswahl, PDF-Knopf."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import zin_constants as C
import zin_presets as P

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in ("slider", "select_slider", "selectbox"):
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def test_app_loads_with_standard_values():
    at = _fresh_app()
    assert at.title[0].value == "🧊 Das Zielnetz"
    assert [s.value for s in at.subheader][:3] == ["🧩 Das Beispiel Periode für Periode", "🔬 Hilft die Periode?", "🔬 Wie oft hilft ein Zielnetz?"]
    assert len(at.metric) == 3


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
@pytest.mark.parametrize("rand", ["lo", "hi"])
def test_jeder_regler_an_beiden_grenzen(state_key, rand):
    at = _fresh_app()
    spec = P.SETTING_SPECS[state_key]
    _regler(at, state_key).set_value(spec.lo if rand == "lo" else spec.hi).run()
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("bsp", C.BEISPIELE)
def test_alle_beispiele_mit_extremen_perioden_und_schrittmassen(bsp):
    at = _fresh_app()
    _regler(at, "bsp_wahl").set_value(bsp)
    for k, a in [(1, C.ALPHA_WERTE[-1]), (C.K_WERTE[-1], C.ALPHA_WERTE[0])]:
        _regler(at, "k_wahl").set_value(k)
        _regler(at, "alpha_wahl").set_value(a)
        at.run()
        assert not at.exception, (bsp, k, a, [str(e) for e in at.exception])


@pytest.mark.parametrize("perioden", [C.PERIODEN_SCHAU[0], C.PERIODEN_SCHAU[-1]])
def test_wachsendes_beispiel_am_anfang_und_nach_vielen_perioden(perioden):
    at = _fresh_app()
    at.select_slider(key="schau_wahl").set_value(perioden).run()
    assert not at.exception


@pytest.mark.parametrize("fall", range(len(C.PUFFER_FAELLE)))
def test_jeder_replay_fall(fall):
    at = _fresh_app()
    _regler(at, "fall_wahl").set_value(fall).run()
    assert not at.exception, [str(e) for e in at.exception]


def test_permalink_stellt_die_einstellung_her():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["bsp"] = "lager52"
    at.query_params["k"] = "3000"
    at.query_params["a"] = "1.0"
    at.query_params["n"] = "1000"
    at.run()
    assert not at.exception
    assert _regler(at, "bsp_wahl").value == "lager52"
    assert _regler(at, "k_wahl").value == 3000
    assert _regler(at, "alpha_wahl").value == 1.0
    assert _regler(at, "nkurz_wahl").value == 1000


def test_permalink_mit_unsinn_stuerzt_nicht():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["k"] = "abc"
    at.query_params["g"] = "nan"
    at.query_params["fall"] = "99"
    at.run()
    assert not at.exception
    assert _regler(at, "k_wahl").value == C.DEFAULT_K
    assert _regler(at, "fall_wahl").value == len(C.PUFFER_FAELLE) - 1


def test_pdf_erst_auf_klick():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run()
    assert not at.exception
    assert len(at.get("download_button")) == 1


def test_pdf_bericht_ist_ein_pdf():
    from zin_pdf_export import bericht, latin1
    daten = bericht("Das Zielnetz", [("Radius", "0,99"), ("Stabil", "4 bis 20 000 · ρ → ∞ 10³⁰⁰")], ["**Hilft:** γ, ε, α"])
    assert daten.startswith(b"%PDF") and len(daten) > 800
    assert latin1("ρ → ∞ 3,8·10¹⁹ und 10⁻³") == "rho -> unendlich 3,8·10^19 und 10^-3"
