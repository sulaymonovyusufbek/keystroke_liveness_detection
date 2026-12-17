"""CP4: age bands, neuroQWERTY keysym mapping, Tappy chain rule (synthetic rows; no dataset needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from adapters import nqmitcsxpd, tappy
from core.demographics import age_band, band_counts, clean_age
from core.keymap import hand_of_keycode


def test_clean_age_and_bands():
    a = clean_age([0, 9, 10, 19.5, 20, 59, 60, 90, 91, 120, np.nan])
    assert np.isnan(a[[0, 1, 8, 9, 10]]).all() and a[2] == 10 and a[7] == 90
    b = age_band([10, 19.5, 20, 45, 59, 60, 90, 120]).tolist()
    assert b == ["10-19", "10-19", "20-29", "40-49", "50-59", "60+", "60+", "unknown"]
    assert age_band([55, 65], merge_50plus=True).tolist() == ["50+", "50+"]
    c = band_counts([15, 55, 65, 70, 0])
    assert c["50+"] == 3 and c["60+"] == 2 and c["unknown"] == 1


def test_nq_keysym_mapping_and_hands():
    k = nqmitcsxpd.keysym_to_keycode
    assert [k("a"), k("A"), k("1"), k("space"), k("BackSpace"), k("Shift_L")] == [65, 65, 49, 32, 8, 16]
    assert k("P_Enter") == 0 and k("[269025200]") == 0 and k("") == 0 and k("mouse_left") == 0
    hands = hand_of_keycode(np.array([k("ntilde"), k("exclamdown"), k("q"), k("b"), k("6"), k("space")]))
    assert list(hands) == ["R", "R", "L", "L", "R", "S"]


def _tappy_rows(rows):
    d = pd.DataFrame(rows, columns=["date", "t", "hand", "hold", "dir", "lat", "fl"])
    d["ok"] = True
    return d


def test_tappy_chain_flags():
    # key 1 (L, hold 100) released at t=1000; key 2 (R, hold 80) pressed 200 ms after key 1's press -> released at
    # 900 + 200 + 80 = 1180; key 3 has Latency/Flight of a missing previous key -> new stream; key 4 wrong Direction.
    d = _tappy_rows([
        ("160101", 1000.0, "L", 100.0, "LL", 300.0, 250.0),
        ("160101", 1180.0, "R", 80.0, "LR", 200.0, 100.0),
        ("160101", 1500.0, "R", 90.0, "RR", 300.0, 150.0),
        ("160101", 1700.0, "L", 90.0, "LL", 200.0, 110.0),
    ])
    assert tappy.chain_flags(d).tolist() == [False, True, False, False]
