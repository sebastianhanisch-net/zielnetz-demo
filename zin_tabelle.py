"""Lesezugriff auf die vorgerechneten Messungen in `zin_tabelle.json` (erzeugt von `tools/zin_erzeugen.py`)."""

import json
from functools import lru_cache
from pathlib import Path

DATEI = Path(__file__).resolve().parent / "zin_tabelle.json"


@lru_cache(maxsize=1)
def laden() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def haeufig_summe() -> dict:
    """Summen über alle Zeilen der Häufigkeitszählung."""
    zeilen = laden()["haeufigkeit"]["zeilen"]
    aus = {k: sum(z[k] for z in zeilen) for k in ("instabil", "angepasst_stabil", "nur_endlich", "nie", "nur_zwoelf", "nie_bremst", "angepasst_ohne_k")}
    aus["nie_mit_anderem_alpha"] = {c: sum(z["nie_mit_anderem_alpha"][c] for z in zeilen) for c in zeilen[0]["nie_mit_anderem_alpha"]}
    return aus


def puffer_zeile(name: str, p: float) -> dict:
    return next(z for z in laden()["puffer"] if z["name"] == name and z["p"] == p)


def stich_zeilen(name: str) -> list:
    return [z for z in laden()["stichproben"] if z["name"] == name]
