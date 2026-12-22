"""Die Zufallsquelle ist die wortgleiche Kopie aus dem Messkern der Linie (Prüfsumme) und liefert die festen SplitMix64-Werte."""

import hashlib
from pathlib import Path

import numpy as np

import zin_rng as rng

ROOT = Path(__file__).resolve().parent.parent
SHA_RNG = "18f67b654f56a105ffcd357bd8de0a56ba9dbd60170c48e5ce3a8fa1c818fc63"


def test_rng_ist_wortgleich_kopiert():
    text = (ROOT / "zin_rng.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SHA_RNG


def _splitmix_python(seed: int, i: int) -> int:
    """SplitMix64 in reiner Python-Ganzzahlrechnung (anderer Rechenweg als die numpy-Fassung)."""
    m = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def test_splitmix64_referenzwerte_und_reine_python_rechnung():
    assert tuple(int(x) for x in rng.splitmix_u64(0, [0, 1, 2])) == rng.REFERENZ_SEED0
    for seed in (0, 9, 1234567):
        for i in (0, 1, 17, (37 << 48) | (5 << 32) | 3, (38 << 48) | 99):
            assert int(rng.splitmix_u64(seed, i)) == _splitmix_python(seed, i)


def test_uniform_liegt_im_intervall_und_haengt_nur_am_zaehler():
    a = rng.uniform(9, 37, 3, np.arange(100))
    b = rng.uniform(9, 37, 3, np.arange(50, 100))
    assert np.all((a >= 0) & (a < 1)) and np.array_equal(a[50:], b)
