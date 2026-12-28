"""Timer-resolution tools for the fairness audit (CP6): effective timing resolution and grid snapping.

* :func:`snap` puts times on a coarser clock grid: ``floor(t / g) * g`` (a tick-based timer reports the last tick).
  Press and release are snapped INDEPENDENTLY, so holds and press-to-press intervals become differences of two
  snapped times (as on a real coarse timer). Floor keeps ``release >= press`` whenever it held before.
* :func:`smallest_steps` = the smallest non-zero differences between distinct recorded times of one stream
  (press and release pooled): the finest step the recording clock ever shows.
* :func:`grid_residuals` = (interval mod g) / g in [0, 1) for a candidate grid ``g``. On a clock with period ``g``
  every interval is a whole number of ticks, so the residuals pile up at 0 (and at 1 when the printed values are
  rounded); without such a clock they are roughly uniform.

TAPPY_GRID_MS = 1000 / 64 = 15.625 ms (the Windows default timer tick; CP4 found 38 % of Tappy holds on it). The user's
"15.6 ms" refers to this tick.
"""
from __future__ import annotations

import numpy as np

TAPPY_GRID_MS: float = 1000.0 / 64.0
CANDIDATE_GRIDS_MS: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 4.0, 5.0, 8.0, 10.0, 1000.0 / 64.0, 1000.0 / 60.0)


def snap(t: np.ndarray, grid_ms: float) -> np.ndarray:
    """Times on a ``grid_ms`` clock (floor to the previous tick); NaN stays NaN."""
    t = np.asarray(t, dtype="float64")
    return np.floor(t / grid_ms + 1e-9) * grid_ms


def smallest_steps(times: np.ndarray, stream: np.ndarray, decimals: int = 6) -> np.ndarray:
    """Per stream: the smallest positive difference between its distinct (rounded) times. NaN if < 2 distinct."""
    t = np.round(np.asarray(times, dtype="float64"), decimals)
    s = np.asarray(stream)
    order = np.lexsort((t, s))
    t, s = t[order], s[order]
    d = np.diff(t)
    same = s[1:] == s[:-1]
    pos = same & (d > 10 ** -decimals / 2)
    codes, uniq = np.unique(s, return_inverse=True)
    out = np.full(len(codes), np.inf)
    np.minimum.at(out, uniq[1:][pos], d[pos])
    out[~np.isfinite(out)] = np.nan
    return np.round(out, decimals)


def grid_residuals(intervals_ms: np.ndarray, grid_ms: float) -> np.ndarray:
    """(interval mod grid) / grid in [0, 1) for finite intervals."""
    x = np.asarray(intervals_ms, dtype="float64")
    x = x[np.isfinite(x)]
    return np.mod(x, grid_ms) / grid_ms


def on_grid_share(intervals_ms: np.ndarray, grid_ms: float, tol_ms: float, res_ms: float | None = None) -> tuple[float, float]:
    """(share of intervals within ``tol_ms`` of a multiple of ``grid_ms``, share expected without such a clock).

    Chance: continuous data 2 tol / grid; data recorded on a ``res_ms`` lattice (e.g. 0.1 ms or 1 ms printed values):
    the share of lattice points within ``tol_ms`` of a grid multiple, counted over a long uniform lattice range."""
    r = grid_residuals(intervals_ms, grid_ms) * grid_ms
    if len(r) == 0:
        return float("nan"), float("nan")
    near = np.minimum(r, grid_ms - r) <= tol_ms + 1e-9
    if res_ms is None:
        chance = min(1.0, 2 * tol_ms / grid_ms)
    else:
        lat = np.mod(np.arange(int(round(1000 * grid_ms / res_ms))) * res_ms, grid_ms)
        chance = float((np.minimum(lat, grid_ms - lat) <= tol_ms + 1e-9).mean())
    return float(near.mean()), float(chance)


def last_digit_shares(times_ms: np.ndarray, res_ms: float) -> list[float]:
    """Share of each last printed digit (0-9) of times in units of ``res_ms``; uniform (0.1 each) = no coarser clock."""
    t = np.asarray(times_ms, dtype="float64")
    u = np.round(t[np.isfinite(t)] / res_ms).astype("int64")
    return (np.bincount(np.mod(u, 10), minlength=10) / max(len(u), 1)).round(4).tolist()
