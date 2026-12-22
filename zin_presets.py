"""Permalink (Begrenzen und Einrasten), Presets und Zurücksetzen (Standardmuster aus dem Demo-Portfolio)."""

from dataclasses import dataclass

import streamlit as st

import zin_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object
    hi: object
    optionen: tuple | None = None      # bei Auswahlreglern: nur diese Werte sind erlaubt


def _auswahl(url_param, caster, default, optionen):
    return SettingSpec(url_param, caster, default, optionen[0], optionen[-1], tuple(optionen))


SETTING_SPECS = {
    "bsp_wahl": _auswahl("bsp", str, "baird", C.BEISPIELE),
    "k_wahl": _auswahl("k", int, C.DEFAULT_K, C.K_WERTE),
    "alpha_wahl": _auswahl("a", float, C.DEFAULT_ALPHA, C.ALPHA_WERTE),
    "nkurz_wahl": _auswahl("n", int, C.DEFAULT_N_KURZ, C.N_KURZ_WERTE),
    "gamma_slider": SettingSpec("g", float, C.DEFAULT_GAMMA, C.GAMMA_MIN, C.GAMMA_MAX),
    "eps_slider": SettingSpec("eps", float, C.DEFAULT_EPS, C.EPS_MIN, C.EPS_MAX),
    "fall_wahl": _auswahl("fall", int, C.DEFAULT_FALL, tuple(range(len(C.PUFFER_FAELLE)))),
    "puffer_wahl": _auswahl("puf", int, C.DEFAULT_PUFFER, C.PUFFER_GROESSEN),
    "alt_slider": SettingSpec("alt", float, C.DEFAULT_ALT, C.ALT_MIN, C.ALT_MAX),
}
PRESET_KEYS = {"bsp": "bsp_wahl", "k": "k_wahl", "a": "alpha_wahl", "nkurz": "nkurz_wahl", "gamma": "gamma_slider", "eps": "eps_slider",
               "fall": "fall_wahl", "puffer": "puffer_wahl", "alt": "alt_slider"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def begrenze(spec: SettingSpec, roh):
    """Wert aus der Adresszeile: in den Typ wandeln, Zahlen auf die nächste erlaubte Stufe bzw. die Grenzen setzen; None, wenn unbrauchbar."""
    try:
        wert = spec.caster(roh)
    except (ValueError, TypeError):
        return None
    if spec.caster is float and wert != wert:
        return None
    if spec.optionen is not None:
        if spec.caster is str:
            return wert if wert in spec.optionen else None
        return min(spec.optionen, key=lambda o: abs(o - wert))
    return min(spec.hi, max(spec.lo, wert))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglerstufen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = begrenze(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )
