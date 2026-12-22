"""Presets: vollständig und gültig, und je Preset die erwartete Verdikt-Zeile in der App."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import zin_constants as C
import zin_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")

# je Preset: Anfang der Verdikt-Zeile „Hilft die Periode?“ und weitere Zeilen, die erscheinen müssen
ERWARTET = {
    "Baird: das Zielnetz hilft": [("success", "**Ziel für Ziel läuft zusammen**"), ("success", "**Hilft:** bei k = 10")],
    "Baird: lange Periode, nur langsam": [("info", "**Stabil, aber langsam:** bei k = 1 000")],
    "Lager 3×2: Periode zu kurz": [("success", "**Ziel für Ziel läuft zusammen**"), ("warning", "**Bei k = 10 läuft es davon.**")],
    "Lager 5×2: keine Periode hilft": [("error", "**Ziel für Ziel läuft selbst davon**"), ("error", "**Keine Periode von 1 bis 20 000"), ("error", "**Sieht nur geheilt aus:**")],
}


def test_every_preset_has_help_and_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP) == set(ERWARTET)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_allowed():
    for name, preset in C.PRESETS.items():
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert wert in spec.optionen if spec.optionen is not None else spec.lo <= wert <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    erstes = next(iter(C.PRESETS))
    for key, state_key in P.PRESET_KEYS.items():
        assert C.PRESETS[erstes].get(key, P.SETTING_SPECS[state_key].default) == P.SETTING_SPECS[state_key].default


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_je_preset_die_erwarteten_verdikte(name):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    gezeigt = {"success": [e.value for e in at.success], "info": [e.value for e in at.info], "warning": [e.value for e in at.warning], "error": [e.value for e in at.error]}
    for art, anfang in ERWARTET[name]:
        assert any(t.startswith(anfang) for t in gezeigt[art]), (name, art, anfang, gezeigt)


@pytest.mark.parametrize("roh,erwartet", [("17", 15), ("999999", 20000), ("-3", 1), ("abc", None), ("", None)])
def test_permalink_rastet_perioden_ein(roh, erwartet):
    assert P.begrenze(P.SETTING_SPECS["k_wahl"], roh) == erwartet


def test_permalink_begrenzt_und_verwirft():
    assert P.begrenze(P.SETTING_SPECS["gamma_slider"], "7") == C.GAMMA_MAX
    assert P.begrenze(P.SETTING_SPECS["eps_slider"], "nan") is None
    assert P.begrenze(P.SETTING_SPECS["bsp_wahl"], "nix") is None
    assert P.begrenze(P.SETTING_SPECS["bsp_wahl"], "lager52") == "lager52"
    assert P.begrenze(P.SETTING_SPECS["alpha_wahl"], "0.6") == 0.5
