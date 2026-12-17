#!/usr/bin/env python3
"""CP6 (a): effective timing resolution of Aalto (val + test), neuroQWERTY and Tappy.

    python experiments/cp6_timing_resolution.py [--mode full|quick]

Per dataset, on the intervals the detectors use (hold = release - press, pp = next press - press):
  * printed resolution (decimals of the raw values) and the smallest non-zero step between distinct recorded times
    of one stream (press and release pooled; Tappy: the rebuilt times, see adapters/tappy.py);
  * for every candidate grid g (core.clock.CANDIDATE_GRIDS_MS): share of intervals within tol of a multiple of g
    (tol = printed resolution) vs the share expected by chance (2 tol / g), and a 20-bin histogram of
    (interval mod g) / g;
  * last printed digit of press times and holds (uniform = the clock is as fine as the printed values);
  * per user: share of intervals on the 15.625 ms and 16.667 ms grids (users with >= 90 % on a grid = coarse clock).
Writes outputs_fairness/<mode>/cp6/timing_resolution.json + timing_residual_hist.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from core.clock import CANDIDATE_GRIDS_MS, TAPPY_GRID_MS, grid_residuals, last_digit_shares, on_grid_share, smallest_steps  # noqa: E402
from core.paths import OUTPUTS_FAIRNESS  # noqa: E402

COARSE = {"15.625": TAPPY_GRID_MS, "16.667": 1000.0 / 60.0}


def intervals(ev: pd.DataFrame, stream: str) -> pd.DataFrame:
    """hold and pp (within a stream) of EVENTS sorted by stream, press time, event_id."""
    e = ev.sort_values([stream, "press_ms", "event_id"], kind="mergesort")
    hold = (e["release_ms"] - e["press_ms"]).to_numpy()
    p = e["press_ms"].to_numpy()
    s = e[stream].to_numpy()
    pp = np.r_[np.diff(p), np.nan]
    pp[np.r_[s[1:] != s[:-1], True]] = np.nan
    return pd.DataFrame({"user_id": e["user_id"].to_numpy(), "stream": s, "hold": hold, "pp": pp})


def analyse(name: str, ev: pd.DataFrame, stream: str, printed_res_ms: float, hist_rows: list) -> dict:
    iv = intervals(ev, stream)
    x = np.r_[iv["hold"].to_numpy(), iv["pp"].to_numpy()]
    x = x[np.isfinite(x) & (x > 0)]
    steps = smallest_steps(np.r_[ev["press_ms"].to_numpy(), ev["release_ms"].to_numpy()],
                           np.r_[ev[stream].to_numpy(), ev[stream].to_numpy()], 3)
    steps = steps[np.isfinite(steps)]
    grids = {}
    for g in CANDIDATE_GRIDS_MS:
        if g < printed_res_ms:
            continue
        share, chance = on_grid_share(x, g, printed_res_ms, printed_res_ms)
        grids[f"{g:.3f}"] = {"on_grid": round(share, 4), "chance": round(chance, 4), "ratio": round(share / chance, 2) if chance else None}
        h, _ = np.histogram(grid_residuals(x, g), bins=20, range=(0, 1))
        hist_rows += [{"dataset": name, "grid_ms": round(g, 3), "bin_lo": i / 20, "bin_hi": (i + 1) / 20, "count": int(c),
                       "share": float(c / max(h.sum(), 1))} for i, c in enumerate(h)]
    per_user = {}
    for lab, g in COARSE.items():
        r = iv.melt(id_vars=["user_id"], value_vars=["hold", "pp"])["value"]
        u = iv.melt(id_vars=["user_id"], value_vars=["hold", "pp"])["user_id"]
        ok = np.isfinite(r.to_numpy()) & (r.to_numpy() > 0)
        rr = r.to_numpy()[ok] % g
        near = np.minimum(rr, g - rr) <= printed_res_ms + 1e-9
        share = pd.Series(near).groupby(u.to_numpy()[ok]).mean()
        per_user[lab] = {"users": int(len(share)), "users_ge_90pct_on_grid": int((share >= 0.9).sum()),
                         "users_ge_50pct_on_grid": int((share >= 0.5).sum()),
                         "median_user_share": round(float(share.median()), 4)}
    vals, cnt = np.unique(steps, return_counts=True)
    top = sorted(zip(cnt, vals), reverse=True)[:5]
    return {"printed_resolution_ms": printed_res_ms, "n_intervals": int(len(x)), "n_streams": int(iv["stream"].nunique()),
            "smallest_step_ms": {"min": float(steps.min()) if len(steps) else None,
                                 "median_over_streams": float(np.median(steps)) if len(steps) else None,
                                 "most_common_per_stream": {f"{v:g}": int(c) for c, v in top}},
            "last_digit_share_press": last_digit_shares(ev["press_ms"].to_numpy(), printed_res_ms),
            "last_digit_share_hold": last_digit_shares(iv["hold"].to_numpy(), printed_res_ms),
            "grids": grids, "per_user_coarse_clock": per_user}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    a = ap.parse_args()
    out = OUTPUTS_FAIRNESS / a.mode / "cp6"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res, hist = {}, []
    from adapters import aalto
    ev = pd.concat([aalto.load_split(a.mode, s)[0] for s in ("val", "test")], ignore_index=True)
    res["aalto"] = analyse("aalto", ev, "session_id", 1.0, hist)
    print(f"[1/3] aalto {res['aalto']['n_intervals']:,} intervals {time.time() - t0:.0f}s", flush=True)
    from adapters import nqmitcsxpd
    ev = nqmitcsxpd.load_events()
    ev = ev[~ev["drop"]]
    res["nqmitcsxpd"] = analyse("nqmitcsxpd", ev, "stream_id", 0.1, hist)
    print(f"[2/3] nqmitcsxpd {res['nqmitcsxpd']['n_intervals']:,} intervals {time.time() - t0:.0f}s", flush=True)
    from adapters import tappy
    ev = pd.concat([tappy.file_streams(f, 2)[0] for f in tappy.data_files()], ignore_index=True)
    res["tappy"] = analyse("tappy", ev, "stream_id", 0.1, hist)
    print(f"[3/3] tappy {res['tappy']['n_intervals']:,} intervals {time.time() - t0:.0f}s", flush=True)
    (out / "timing_resolution.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame(hist).to_csv(out / "timing_residual_hist.csv", index=False)
    for k, r in res.items():
        g = r["grids"]
        print(f"{k:11s} smallest step min {r['smallest_step_ms']['min']} ms, median/stream {r['smallest_step_ms']['median_over_streams']} ms; "
              f"on-grid share (chance): 1ms {g.get('1.000', {}).get('on_grid')} ({g.get('1.000', {}).get('chance')}), "
              f"15.625 {g['15.625']['on_grid']} ({g['15.625']['chance']}), 16.667 {g['16.667']['on_grid']} ({g['16.667']['chance']}); "
              f"users >=90% / >=50% on 15.625: {r['per_user_coarse_clock']['15.625']['users_ge_90pct_on_grid']} / "
              f"{r['per_user_coarse_clock']['15.625']['users_ge_50pct_on_grid']} of {r['per_user_coarse_clock']['15.625']['users']}; "
              f"hold last-digit shares {min(r['last_digit_share_hold'])}-{max(r['last_digit_share_hold'])}")
    print(f"done {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
