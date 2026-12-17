"""A6: population-statistics mimicry bot fitted on a target population's windows (docs/E3_E4_ANALYSIS_PLAN.md).

The TIMING model of the frozen A3 / A4 attackers (``kl.attacks``), re-implemented on tokens (keycode or hand label)
because the target datasets have no prompt sentences / characters (A4 needs them). No typo or Shift modelling: the
bot types the token sequence of a real window (same text), with its own timing.

Fit (windows = SeqSet-like arrays: ``tokens``, ``hold``, ``pp`` flat; ``offsets``; pp NaN at a window's last key):
  * pause = pp > ``pause_ms`` (500, config.yaml); non-pause log pp: mean mu(prev, cur) with backoff
    digraph (>= ``min_n``) -> current token (>= ``min_n``) -> global;
  * per-window speed offset s = mean residual (windows with >= ``min_n`` non-pause pp);
  * AR(1): r = residual - s; phi = sum(r_t r_{t-1}) / sum(r_{t-1}^2) over consecutive non-pause pairs, sigma = sd of
    r_t - phi r_{t-1};
  * per-window pause share (pauses / finite pp), pool of pause pp values;
  * holds: per-token empirical values (>= ``min_n``; else all holds), scaled by exp(b (s - mean s)), b = OLS slope of
    the window mean log hold on s.
Generate (per window): s and pause share jointly from one random training window with s defined; each transition is
a pause (prob. = pause share; pp from the pause pool; AR state reset as in A4) or exp(mu + s + r) with
r = phi r + N(0, sigma); pp clipped to [1, max training pp], holds to [1, max_hold]; times rounded to 0.1 ms.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class A6Stats:
    mu_global: float
    mu_cur: dict
    mu_di: dict
    s_pool: np.ndarray
    pause_share_pool: np.ndarray
    pause_pp: np.ndarray
    phi: float
    sigma: float
    hold_tok: dict
    hold_all: np.ndarray
    b: float
    s_mean: float
    max_pp: float
    max_hold: float = 2000.0

    def mu(self, prev: int, cur: int) -> float:
        v = self.mu_di.get((prev, cur))
        if v is None:
            v = self.mu_cur.get(cur, self.mu_global)
        return v

    def describe(self) -> dict:
        return {"n_windows_speed": int(len(self.s_pool)), "mu_global_ms": float(np.exp(self.mu_global)), "n_digraphs": len(self.mu_di),
                "n_tokens_mu": len(self.mu_cur), "phi": self.phi, "sigma": self.sigma, "pause_share_mean": float(self.pause_share_pool.mean()),
                "n_pause_pp": int(len(self.pause_pp)), "hold_median_ms": float(np.median(self.hold_all)), "b": self.b, "max_pp": self.max_pp}


def fit(tokens: np.ndarray, hold: np.ndarray, pp: np.ndarray, offsets: np.ndarray, pause_ms: float = 500.0, min_n: int = 5) -> A6Stats:
    tokens, hold, pp = np.asarray(tokens, "int64"), np.asarray(hold, "float64"), np.asarray(pp, "float64")
    n = len(tokens)
    win = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    nxt = np.r_[tokens[1:], -1]
    fin = np.isfinite(pp) & (pp > 0)
    normal = fin & (pp <= pause_ms)
    lp = np.where(normal, np.log(np.where(normal, pp, 1.0)), np.nan)
    mu_global = float(np.nanmean(lp))
    cur = nxt[normal]
    prev = tokens[normal]
    v = lp[normal]
    mu_cur, mu_di = {}, {}
    for t in np.unique(cur):
        m = cur == t
        if m.sum() >= min_n:
            mu_cur[int(t)] = float(v[m].mean())
    key = prev * 100003 + cur
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=v)
    for k, c, sm in zip(uk, cnt, sums):
        if c >= min_n:
            mu_di[(int(k // 100003), int(k % 100003))] = float(sm / c)
    mu_hat = np.full(n, np.nan)
    idx = np.flatnonzero(normal)
    mu_hat[idx] = [mu_di.get((int(a), int(b_)), mu_cur.get(int(b_), mu_global)) for a, b_ in zip(tokens[idx], nxt[idx])]
    e = lp - mu_hat
    nw = len(offsets) - 1
    cnt_w = np.bincount(win[normal], minlength=nw)
    sum_w = np.bincount(win[normal], weights=e[normal], minlength=nw)
    ok_w = cnt_w >= min_n
    s_w = np.where(ok_w, sum_w / np.maximum(cnt_w, 1), np.nan)
    r = e - s_w[win]
    pair = normal[1:] & normal[:-1] & (win[1:] == win[:-1]) & ok_w[win[1:]]
    r1, r0 = r[1:][pair], r[:-1][pair]
    phi = float(np.sum(r1 * r0) / np.sum(r0 * r0))
    sigma = float(np.std(r1 - phi * r0))
    fin_w = np.bincount(win[fin], minlength=nw)
    pau_w = np.bincount(win[fin & ~normal], minlength=nw)
    share = np.where(fin_w > 0, pau_w / np.maximum(fin_w, 1), 0.0)
    hpos = np.isfinite(hold) & (hold > 0)
    hold_tok = {int(t): hold[hpos & (tokens == t)] for t in np.unique(tokens[hpos]) if (hpos & (tokens == t)).sum() >= min_n}
    lh_w = np.bincount(win[hpos], weights=np.log(hold[hpos]), minlength=nw) / np.maximum(np.bincount(win[hpos], minlength=nw), 1)
    sw, lw = s_w[ok_w], lh_w[ok_w]
    b = float(np.polyfit(sw, lw, 1)[0])
    return A6Stats(mu_global, mu_cur, mu_di, s_pool=sw, pause_share_pool=share[ok_w], pause_pp=pp[fin & ~normal], phi=phi, sigma=sigma,
                   hold_tok=hold_tok, hold_all=hold[hpos], b=b, s_mean=float(sw.mean()), max_pp=float(np.nanmax(pp[fin])))


def generate(st: A6Stats, tokens: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(hold, pp) for one window typing ``tokens``; pp[-1] = NaN."""
    L = len(tokens)
    j = rng.integers(len(st.s_pool))
    s, p_pause = float(st.s_pool[j]), float(st.pause_share_pool[j])
    scale = float(np.exp(st.b * (s - st.s_mean)))
    hold = np.empty(L)
    pp = np.full(L, np.nan)
    r = 0.0
    for i in range(L):
        pool = st.hold_tok.get(int(tokens[i]), st.hold_all)
        hold[i] = min(max(pool[rng.integers(len(pool))] * scale, 1.0), st.max_hold)
        if i < L - 1:
            if len(st.pause_pp) and rng.random() < p_pause:
                pp[i] = st.pause_pp[rng.integers(len(st.pause_pp))]
                r = 0.0
            else:
                r = st.phi * r + rng.normal(0.0, st.sigma)
                pp[i] = min(max(float(np.exp(st.mu(int(tokens[i]), int(tokens[i + 1])) + s + r)), 1.0), st.max_pp)
    return np.round(hold, 1), np.round(pp, 1)
