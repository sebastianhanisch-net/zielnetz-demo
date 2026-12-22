"""Plotly-Abbildungen. Alle Achsen fest (`fixedrange`), damit Touch-Scrollen nicht am Diagramm hängen bleibt."""

import numpy as np
import plotly.graph_objects as go

import zin_constants as C

ANZEIGE_MAX = 1e12          # größere Werte werden im Diagramm an diesem Wert abgeschnitten (die Zahlen im Text stehen ungekürzt)


def _fest(fig, hoehe=340):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22))
    return fig


def _gekappt(y):
    y = np.asarray(y, dtype=float)
    return [None if np.isnan(v) else float(min(v, ANZEIGE_MAX)) for v in y]


def figur_perioden(namen, wahr, ziel, lerner, m: int):
    """Werte je Zustand: wahr, Zielkopie der laufenden Periode, Lerner nach m Perioden."""
    fig = go.Figure()
    for text, y, farbe in (("wahrer Wert", wahr, C.FARBE_WAHR), ("Zielkopie (eingefroren)", ziel, C.FARBE_ZIEL), (f"Lerner nach {m} Perioden", lerner, C.FARBE_LERNER)):
        y = np.clip(np.asarray(y, dtype=float), -ANZEIGE_MAX, ANZEIGE_MAX)
        fig.add_bar(x=namen, y=[None if np.isnan(v) else float(v) for v in y], name=text, marker_color=farbe)
    fig.update_layout(barmode="group", yaxis_title="Wert")
    return _fest(fig, 360)


def figur_radius(ks, radius, rho_angepasst: float, k_wahl: int):
    """Radius je Periode (logarithmisch) gegen k, mit der Linie 1 (stabil darunter) und dem Grenzwert für k gegen unendlich."""
    fig = go.Figure()
    fig.add_scatter(x=[int(k) for k in ks], y=_gekappt(radius), mode="lines", name="Radius je Periode", line=dict(color=C.FARBE_LERNER, width=2))
    fig.add_scatter(x=[1, int(ks[-1])], y=[1.0, 1.0], mode="lines", name="Grenze 1 (darunter stabil)", line=dict(color=C.FARBE_REF, dash="dash"))
    fig.add_scatter(x=[1, int(ks[-1])], y=[rho_angepasst, rho_angepasst], mode="lines", name="volle Anpassung je Periode (k → ∞)",
                    line=dict(color=C.FARBE_ALT, dash="dot"))
    r_k = radius[list(ks).index(k_wahl)] if k_wahl in ks else None
    if r_k is not None:
        fig.add_scatter(x=[k_wahl], y=[float(min(r_k, ANZEIGE_MAX))], mode="markers", name=f"gewähltes k = {k_wahl}", marker=dict(size=11, color=C.FARBE_ZIEL))
    fig.update_xaxes(type="log", title="Periode k (Schritte je Zielkopie)")
    fig.update_yaxes(type="log", title="Radius (logarithmisch)")
    return _fest(fig)


def figur_verlauf(punkte, verlaeufe: dict, fehler_start: float, marke: int | None = None):
    """Fehler über die Zahl der Schritte (beide Achsen logarithmisch). `verlaeufe`: {Beschriftung: (Werte, Farbe)}."""
    fig = go.Figure()
    for text, (y, farbe) in verlaeufe.items():
        fig.add_scatter(x=[int(p) for p in punkte], y=_gekappt(np.maximum(np.asarray(y, dtype=float), 1e-12)), mode="lines", name=text, line=dict(color=farbe, width=2))
    fig.add_scatter(x=[int(punkte[0]), int(punkte[-1])], y=[fehler_start, fehler_start], mode="lines", name="Start (gar nicht gelernt)", line=dict(color=C.FARBE_WAHR, dash="dash"))
    if marke:
        fig.add_vline(x=marke, line=dict(color=C.FARBE_ZIEL, dash="dot"))
    fig.update_xaxes(type="log", title="Schritte (erwartete Aktualisierungen)")
    fig.update_yaxes(type="log", title="Fehler (logarithmisch)")
    return _fest(fig)


def figur_w2w(perioden, reihen: dict):
    """w je Periode für mehrere k (logarithmisch)."""
    fig = go.Figure()
    for (text, farbe), y in reihen.items():
        fig.add_scatter(x=list(perioden), y=_gekappt(y), mode="lines+markers", name=text, line=dict(color=farbe))
    fig.update_xaxes(title="Perioden")
    fig.update_yaxes(type="log", title="Gewicht w (Start 1)")
    return _fest(fig, 320)


def figur_puffer(groessen, anteile, anteile_zweit, n_wahl):
    """Anteil instabiler Puffer je Puffergröße (zwei Zufalls-Seeds)."""
    fig = go.Figure()
    x = [f"N = {n}" for n in groessen]
    fig.add_bar(x=x, y=[100 * v for v in anteile], name=f"Zufalls-Seed {C.PUFFER_SEED}", marker_color=[C.FARBE_ZIEL if n == n_wahl else C.FARBE_LERNER for n in groessen])
    fig.add_bar(x=x, y=[100 * v for v in anteile_zweit], name=f"Zufalls-Seed {C.PUFFER_SEED_ZWEIT} (Gegenprobe)", marker_color=C.FARBE_WAHR)
    fig.update_layout(barmode="group", yaxis_title="instabile Puffer in %")
    fig.update_yaxes(range=[0, 105])
    return _fest(fig, 320)


def figur_alt(anteile, re_52, re_32, wahl: float):
    """Kleinster Realteil von A über dem Anteil alter Daten; unter 0 läuft das Lernen davon."""
    fig = go.Figure()
    fig.add_scatter(x=list(anteile), y=list(re_52), mode="lines", name="Lager 5×2", line=dict(color=C.FARBE_LERNER, width=2))
    fig.add_scatter(x=list(anteile), y=list(re_32), mode="lines", name="Lager 3×2", line=dict(color=C.FARBE_ALT, width=2))
    fig.add_scatter(x=[0, 1], y=[0, 0], mode="lines", name="Null-Linie (darunter läuft es davon)", line=dict(color=C.FARBE_REF, dash="dash"))
    fig.add_vline(x=wahl, line=dict(color=C.FARBE_ZIEL, dash="dot"))
    fig.update_xaxes(title="Anteil alter Daten im Puffer", tickformat=".0%")
    fig.update_yaxes(title="kleinster Realteil")
    return _fest(fig, 320)
