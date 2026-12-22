"""Konstanten: Reglerstufen, feste Annahmen, Farben und Presets."""

# Beispiele
BEISPIELE = ("baird", "lager32", "lager52")
BEISPIEL_NAMEN = {"baird": "Baird-Gegenbeispiel", "lager32": "Lager 3×2 (Schnelldreher)", "lager52": "Lager 5×2 (Schnelldreher)"}

# Periode k (Zielkopie alle k Schritte)
K_WERTE = (1, 2, 3, 4, 5, 7, 10, 12, 15, 20, 30, 50, 58, 100, 200, 218, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000)
DEFAULT_K = 10
# Schrittmaß als Vielfaches von 1/lambda_max (lambda_max: größter Eigenwert von Phi' D Phi); unter 2 läuft die einzelne Anpassung zusammen
ALPHA_WERTE = (0.025, 0.1, 0.25, 0.5, 1.0, 1.5, 1.9)
DEFAULT_ALPHA = 0.5
# „Kurz und lang“: kurze Laufzeit in Schritten, die lange ist das LANG_FAKTOR-Fache
N_KURZ_WERTE = (300, 1000, 3000, 10000, 30000)
DEFAULT_N_KURZ = 3000
LANG_FAKTOR = 100
N_REF = 30000                       # Vergleichspunkt für „schnell genug“ im Verdikt der Periode
LANGSAM_ANTEIL = 0.01               # Fehler nach N_REF Schritten über diesem Anteil des Startfehlers gilt als langsam
PERIODEN_SCHAU = (0, 1, 2, 3, 5, 10, 20, 50, 100)
DEFAULT_SCHAU = 5

# w/2w (zwei Zustände, ein Gewicht)
GAMMA_MIN, GAMMA_MAX, DEFAULT_GAMMA = 0.80, 1.00, 0.99
EPS_MIN, EPS_MAX, DEFAULT_EPS = 0.02, 0.50, 0.10
W2W_PERIODEN = (1, 2, 5, 10, 50)    # Perioden k, deren Faktor angezeigt wird
W2W_ALPHA = 0.2                     # 0,5 / lambda_max mit lambda_max = 2,5

# Replay: vorgerechnete Fälle (Beispiel, Mischgewicht p bzw. Anteil on-policy m bei Baird) und Puffergrößen
PUFFER_FAELLE = (("lager52", 0.5), ("lager52", 0.65), ("lager52", 0.75), ("lager52", 0.9), ("lager32", 0.8), ("lager32", 0.9),
                 ("baird", 0.8), ("baird", 0.9), ("baird", 0.0))
DEFAULT_FALL = 0
PUFFER_GROESSEN = (10, 30, 100, 1000)
DEFAULT_PUFFER = 10
PUFFER_ANZAHL = 1000                # so viele Puffer je Fall
PUFFER_SCHWELLE = 1e-6              # „instabil“ = Realteil unter -PUFFER_SCHWELLE: Puffer mit Null-Eigenwert streuen je nach BLAS um etwa 1e-8, echte negative liegen darunter
PUFFER_SEED = 9
PUFFER_SEED_ZWEIT = 10              # Gegenprobe mit anderem Zufalls-Seed

# Alte Daten im Puffer: Anteil der alten Schnelldreher-Mischung (p = 0,9) neben der Verteilung der Zielpolitik
ALT_MIN, ALT_MAX, DEFAULT_ALT, ALT_STEP = 0.0, 1.0, 0.0, 0.05
ALT_P = 0.9

# Stichproben-Gegenprobe (vorgerechnet)
STICH_PERIODEN = (1, 10, 100, 1000, 3000)
STICH_LAEUFE = 100
STICH_SCHRITTE = 30000
STICH_ALPHA = 0.5
STICH_SEED = 4

FARBE_WAHR = "rgba(120,120,120,0.55)"
FARBE_ZIEL = "#e9a13b"
FARBE_LERNER = "#2F6B65"
FARBE_REF = "#c0392b"
FARBE_ALT = "#4c78a8"

PRESETS = {
    "Baird: das Zielnetz hilft": {"bsp": "baird", "k": 10},
    "Baird: lange Periode, nur langsam": {"bsp": "baird", "k": 1000},
    "Lager 3×2: Periode zu kurz": {"bsp": "lager32", "k": 10},
    "Lager 5×2: keine Periode hilft": {"bsp": "lager52", "k": 3000, "nkurz": 3000},
}
PRESET_HELP = {
    "Baird: das Zielnetz hilft": "Ohne Zielkopie läuft das Lernen davon; mit k = 10 läuft es zusammen.",
    "Baird: lange Periode, nur langsam": "Stabil, aber nach 30 000 Schritten ist der Fehler noch groß: eine lange Periode kostet Zeit.",
    "Lager 3×2: Periode zu kurz": "Die angepasste Iteration läuft zusammen, aber k = 10 ist bei diesem Schrittmaß noch zu kurz.",
    "Lager 5×2: keine Periode hilft": "Die angepasste Iteration läuft selbst davon; eine lange Periode sieht nur eine Weile gut aus.",
}
