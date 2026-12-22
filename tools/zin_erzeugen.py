"""Erzeugt `zin_tabelle.json` (vorgerechnete Messungen).

    python tools/zin_erzeugen.py            # rechnen und schreiben
    python tools/zin_erzeugen.py --check    # rechnen und mit der Datei vergleichen (schreibt nichts)

Rechenzeit: einige Minuten (jede instabile Lageraufgabe bekommt ein Urteil für jede Periode von 1 bis 20 000)."""

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import zin_messung as M  # noqa: E402

DATEI = ROOT / "zin_tabelle.json"


def vergleiche(a, b, pfad="", rel=1e-6):
    """Unterschiede zweier verschachtelter Werte (Zahlen mit relativer Toleranz)."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [u for k in a for u in vergleiche(a[k], b[k], f"{pfad}/{k}", rel)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [u for i, (x, y) in enumerate(zip(a, b)) for u in vergleiche(x, y, f"{pfad}/{i}", rel)]
    if isinstance(a, float) or isinstance(b, float):
        if a is not None and b is not None and math.isclose(a, b, rel_tol=rel, abs_tol=1e-9):
            return []
    elif a == b:
        return []
    return [f"{pfad}: Datei {a!r}, neu {b!r}"]


def main():
    neu = json.loads(json.dumps(M.alles(lambda i: print(f"  Fall {i}", flush=True))))
    if "--check" in sys.argv:
        unterschiede = vergleiche(json.loads(DATEI.read_text(encoding="utf-8")), neu)
        for u in unterschiede[:40]:
            print(u)
        print(f"GESAMT: {len(unterschiede)} Unterschiede")
        raise SystemExit(1 if unterschiede else 0)
    DATEI.write_text(json.dumps(neu, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"geschrieben: {DATEI}")


if __name__ == "__main__":
    main()
