"""Cut free-typing keystroke streams into scoring windows of at most ``max_len`` keys (D4's 94).

Rules (the frozen Aalto cleaning thresholds of config.yaml, applied as SPLIT points instead of dropping a whole
session, because a free-typing stream is not a session):
  1. a keystroke is REMOVED if ``drop`` is set (e.g. mouse event, corrupt row) or its hold is missing, < min_hold_ms
     (0) or > max_hold_ms (2000); a removed keystroke also breaks the stream;
  2. the stream breaks where the press-to-press gap exceeds max_gap_ms (5000) and at every change of ``stream_id``;
  3. each unbroken segment is cut into consecutive non-overlapping windows of ``max_len`` keys (the last may be
     shorter); windows with fewer than ``min_len`` (10) keys are dropped.
Input: EVENTS (core/schema.py) plus ``stream_id`` (str) and optionally ``drop`` (bool). Output: the kept EVENTS with
``session_id`` = "<stream_id>#<segment>.<window>" and a per-window table.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.paths import load_yaml


@dataclass(frozen=True)
class WindowRule:
    max_len: int = 94
    min_len: int = 10
    max_gap_ms: float = 5000.0
    min_hold_ms: float = 0.0
    max_hold_ms: float = 2000.0

    @classmethod
    def from_frozen_configs(cls) -> "WindowRule":
        """Thresholds read from the frozen config.yaml (cleaning) and the frozen encoder's max_len (94)."""
        c = load_yaml("config.yaml")["cleaning"]
        return cls(94, int(c["min_keystrokes"]), float(c["max_press_gap_ms"]), float(c["min_hold_ms"]), float(c["max_hold_ms"]))


def make_windows(ev: pd.DataFrame, rule: WindowRule = WindowRule()) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """``(events, windows, counts)``; events sorted by stream, press time, event_id."""
    tie = ev["event_id"].astype("float64").fillna(np.inf).to_numpy()
    sid = ev["stream_id"].astype(str).to_numpy()
    order = np.lexsort((tie, ev["press_ms"].to_numpy(dtype="float64"), sid))
    e = ev.iloc[order].reset_index(drop=True)
    sid = sid[order]
    press = e["press_ms"].to_numpy(dtype="float64")
    hold = (e["release_ms"] - e["press_ms"]).to_numpy(dtype="float64")
    drop = e["drop"].to_numpy(dtype=bool) if "drop" in e else np.zeros(len(e), bool)
    bad_hold = ~np.isfinite(hold) | (hold < rule.min_hold_ms) | (hold > rule.max_hold_ms)
    removed = drop | bad_hold
    new_stream = np.r_[True, sid[1:] != sid[:-1]]
    # break before keystroke i if: new stream, previous keystroke removed, or gap from the previous keystroke too long
    gap = np.r_[np.inf, np.diff(press)]
    brk = new_stream | np.r_[False, removed[:-1]] | (gap > rule.max_gap_ms)
    seg = np.cumsum(brk) - 1
    keep = ~removed
    e, seg, sid = e[keep].reset_index(drop=True), seg[keep], sid[keep]
    # position inside the (kept part of the) segment
    seg_start = np.r_[True, seg[1:] != seg[:-1]]
    first_idx = np.maximum.accumulate(np.where(seg_start, np.arange(len(seg)), 0))
    pos = np.arange(len(seg)) - first_idx
    win = pos // rule.max_len
    key = pd.Series(sid).astype(str) + "#" + pd.Series(seg).astype(str) + "." + pd.Series(win).astype(str)
    sizes = key.map(key.value_counts())
    ok = (sizes >= rule.min_len).to_numpy()
    e = e[ok].reset_index(drop=True)
    e["session_id"] = key[ok].to_numpy()
    windows = e.groupby("session_id", sort=True).agg(user_id=("user_id", "first"), stream_id=("stream_id", "first"),
                                                     n_keys=("press_ms", "size")).reset_index()
    counts = {"events_in": int(len(ev)), "removed_drop": int(drop.sum()), "removed_hold": int((bad_hold & ~drop).sum()),
              "segments": int(seg_start.sum()), "events_in_short_windows": int((~ok).sum()), "events_out": int(len(e)),
              "windows": int(len(windows))}
    return e.drop(columns=[c for c in ("drop",) if c in e]), windows, counts


def fixed_rule(length: int) -> WindowRule:
    """CP6 length-matched rule: windows of EXACTLY ``length`` keys (remainders dropped), frozen cleaning thresholds."""
    base = WindowRule.from_frozen_configs()
    return WindowRule(length, length, base.max_gap_ms, base.min_hold_ms, base.max_hold_ms)


def cut_seqset(s, length: int, name: str | None = None):
    """Cut every session of a frozen-format SeqSet into non-overlapping windows of exactly ``length`` keys, from the
    first key on; the remainder (< length keys) is dropped. Used for Aalto sentences (already cleaned by Phase 1).

    Window id = "<session_id>#L<length>.<k>"; user ids are kept; ``pp`` is NaN at every window's last key (the frozen
    convention for a session's last key). Returns ``(windows, parent)`` with ``parent[i]`` = index of the source
    session of window ``i``."""
    from dataclasses import replace
    n_win = (s.lengths // length).astype("int64")
    parent = np.repeat(np.arange(s.n_sessions), n_win)
    k = np.arange(len(parent)) - np.repeat(np.cumsum(n_win) - n_win, n_win)
    start = s.offsets[:-1][parent] + k * length
    rows = (start[:, None] + np.arange(length)[None, :]).ravel()
    pp = s.pp[rows].copy()
    pp[length - 1::length] = np.nan
    sids = np.char.add(np.char.add(s.session_ids[parent].astype("U"), f"#L{length}."), k.astype("U"))
    out = replace(s, name=name or f"{s.name}[L{length}]", session_ids=sids, user_ids=s.user_ids[parent],
                  offsets=np.arange(len(parent) + 1, dtype="int64") * length, keycode=s.keycode[rows], hold=s.hold[rows], pp=pp)
    return out, parent
