"""CP6: fixed-length windows (core.windows) and clock tools (core.clock), on synthetic data."""
import numpy as np
import pandas as pd

from core.clock import TAPPY_GRID_MS, last_digit_shares, on_grid_share, smallest_steps, snap
from core.paths import ensure_kl_importable
from core.windows import cut_seqset, fixed_rule, make_windows

ensure_kl_importable()
from kl.phase3b.sequences import SeqSet  # noqa: E402


def _seqset(lengths):
    off = np.r_[0, np.cumsum(lengths)].astype("int64")
    n = int(off[-1])
    pp = np.arange(n, dtype="float64") + 100.0
    pp[off[1:] - 1] = np.nan
    return SeqSet("t", "val", "human", None, np.array([f"s{i}" for i in range(len(lengths))]), np.arange(len(lengths), dtype="int64") + 7,
                  off, np.arange(n, dtype="int32"), np.full(n, 90.0), pp)


def test_cut_seqset_exact_windows_and_remainders():
    s = _seqset([23, 9, 10])
    w, parent = cut_seqset(s, 10)
    assert w.n_sessions == 3 and list(parent) == [0, 0, 2]
    assert (w.lengths == 10).all()
    assert list(w.keycode[:10]) == list(range(10)) and list(w.keycode[10:20]) == list(range(10, 20))
    assert list(w.keycode[20:]) == list(range(32, 42))          # session 2 starts after 23 + 9 keys
    assert np.isnan(w.pp[9::10]).all() and np.isfinite(np.delete(w.pp, np.arange(9, 30, 10))).all()
    assert list(w.user_ids) == [7, 7, 9] and w.session_ids[1] == "s0#L10.1"


def test_fixed_rule_windows_exactly_L():
    n = 57
    ev = pd.DataFrame({"dataset": "x", "user_id": "u", "session_id": "a", "stream_id": "a", "event_id": np.arange(n),
                       "press_ms": np.arange(n) * 200.0, "release_ms": np.arange(n) * 200.0 + 90, "keycode": 65, "hand": pd.NA})
    ev.loc[30, "press_ms"] += 6000      # gap > 5 s before key 30 -> segments of 30 and 27 keys
    ev.loc[30:, "press_ms"] += 6000
    ev["release_ms"] = ev["press_ms"] + 90
    _, win, _ = make_windows(ev, fixed_rule(10))
    assert (win["n_keys"] == 10).all() and len(win) == 5        # 3 + 2 windows, remainders 0 and 7 dropped


def test_snap_floor_and_order():
    t = np.array([0.0, 15.0, 15.625, 31.3, 46.874, np.nan])
    s = snap(t, TAPPY_GRID_MS)
    assert np.allclose(s[:5], [0, 0, 15.625, 31.25, 31.25]) and np.isnan(s[5])
    press, rel = np.array([10.0, 40.0]), np.array([12.0, 100.0])
    assert (snap(rel, TAPPY_GRID_MS) - snap(press, TAPPY_GRID_MS) >= 0).all()


def test_on_grid_share_and_digits():
    rng = np.random.default_rng(0)
    on = rng.integers(1, 30, 5000) * TAPPY_GRID_MS
    share, chance = on_grid_share(np.round(on, 1), TAPPY_GRID_MS, 0.1, 0.1)
    assert share > 0.99 and chance < 0.02
    flat = np.round(rng.uniform(50, 500, 20000), 1)
    share, chance = on_grid_share(flat, 1.0, 0.1, 0.1)
    assert abs(share - chance) < 0.02 and abs(chance - 0.3) < 1e-9
    assert max(abs(x - 0.1) for x in last_digit_shares(flat, 0.1)) < 0.02


def test_smallest_steps_per_stream():
    st = smallest_steps(np.array([0.0, 5.0, 5.0, 12.0, 0.0, 2.5]), np.array(["a", "a", "a", "a", "b", "b"]))
    assert list(st) == [5.0, 2.5]
