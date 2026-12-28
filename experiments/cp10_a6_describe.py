#!/usr/bin/env python3
"""CP10 item 1 (docs/DEVIATIONS_AND_ROBUSTNESS.md): descriptive timing check, real held-out PD windows vs A6 windows.

    python experiments/cp10_a6_describe.py [--mode full|quick]

ROBUSTNESS (CP10, added after results). A6 timings are regenerated with the unchanged E3 / E4 code path
(experiments/e3e4_score.py: same split, fit, rng(42) stream and window order); NOTHING is scored and no ledger is
touched. Determinism is checked by generating twice. Per window (raw ms): hold-flight Pearson r (hold_i vs
pp_i - hold_i, i = 1..14) and lag-1 autocorrelation of pp (pp_i vs pp_{i+1}, i = 1..13).
Writes outputs_fairness/<mode>/cp10/a6_describe.csv and a6_describe_meta.json (regeneration checks).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.paths import OUTPUTS_FAIRNESS, ensure_kl_importable, load_yaml  # noqa: E402

ensure_kl_importable()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from core import a6  # noqa: E402
from core.keymap import hand_pseudo_codes  # noqa: E402
from core.schema import to_seqset  # noqa: E402

DEV_SHA = "61b7b0cc53b7fe429d435af564b17861aad9fab3f2667a1ff9afd23362e22181"
L = 15


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson r; NaN where either row has zero variance."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(1) / den, np.nan)


def window_stats(hold: np.ndarray, pp: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H = np.stack([hold[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)])
    P = np.stack([pp[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)])
    assert H.shape[1] == L and np.isnan(P[:, -1]).all() and np.isfinite(P[:, :-1]).all()
    h, p = H[:, :-1], P[:, :-1]
    return corr_rows(h, p - h), corr_rows(p[:, :-1], p[:, 1:])


def regenerate(ds: str, cp6: Path, e34: Path, pause_ms: float):
    ev = pd.read_parquet(cp6 / "windows" / f"{ds}_L{L}_events.parquet")
    split = json.loads((e34 / "split.json").read_text())[ds]
    s, codes, hands = to_seqset(ev, f"{ds}_L{L}")
    uid = np.array([codes[int(u)] for u in s.user_ids], dtype=object)
    tok = s.keycode.astype("int64") if ds == "nqmitcsxpd" else hand_pseudo_codes(hands).astype("int64")
    idx = np.flatnonzero(np.isin(uid, split["train"]))
    rows = np.concatenate([np.arange(s.offsets[i], s.offsets[i + 1]) for i in idx])
    st = a6.fit(tok[rows], s.hold[rows], s.pp[rows], np.r_[0, np.cumsum(s.lengths[idx])], pause_ms)
    em = np.flatnonzero(np.isin(uid, split["eval"]))
    em = em[np.argsort(s.session_ids[em].astype(str), kind="mergesort")]

    def gen():
        rng = np.random.default_rng(42)
        hold, pp = s.hold.copy(), s.pp.copy()
        for i in em:
            sl = slice(s.offsets[i], s.offsets[i + 1])
            hold[sl], pp[sl] = a6.generate(st, tok[sl], rng)
        return hold, pp

    h1, p1 = gen()
    h2, p2 = gen()
    det_ok = np.array_equal(h1, h2) and np.array_equal(p1, p2, equal_nan=True)
    srt = np.sort(em)
    rr = np.concatenate([np.arange(s.offsets[i], s.offsets[i + 1]) for i in srt])
    off = np.r_[0, np.cumsum(s.lengths[srt])]
    return {"real": (s.hold[rr], s.pp[rr]), "A6": (h1[rr], p1[rr])}, off, uid[srt], det_ok, st


def summarise(x: np.ndarray, users: np.ndarray) -> dict:
    ok = np.isfinite(x)
    pu = pd.Series(x[ok]).groupby(users[ok]).median()
    q = np.percentile(x[ok], [25, 50, 75])
    qu = np.percentile(pu, [25, 50, 75])
    return {"n_windows": int(ok.sum()), "n_excluded_zero_var": int((~ok).sum()), "n_users": int(pu.size),
            "median": q[1], "q25": q[0], "q75": q[2], "user_median": qu[1], "user_q25": qu[0], "user_q75": qu[2]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    a = ap.parse_args()
    if hashlib.sha256((REPO / "docs" / "DEVIATIONS_AND_ROBUSTNESS.md").read_bytes()).hexdigest() != DEV_SHA:
        raise SystemExit("docs/DEVIATIONS_AND_ROBUSTNESS.md does not match its recorded SHA-256")
    cp6, e34, out = (OUTPUTS_FAIRNESS / a.mode / x for x in ("cp6", "e3e4", "cp10"))
    out.mkdir(parents=True, exist_ok=True)
    pause_ms = float(load_yaml("config.yaml")["features"]["pause_threshold_ms"])
    saved = json.loads((e34 / "a6_stats.json").read_text())
    rows, meta = [], {}
    for ds in ("nqmitcsxpd", "tappy"):
        data, off, users, det_ok, st = regenerate(ds, cp6, e34, pause_ms)
        # the regenerated fit must equal the saved CP8 fit statistics
        d = st.describe()
        fit_ok = all(np.isclose(d[k], saved[ds][k], rtol=0, atol=1e-9) for k in ("phi", "sigma", "b", "mu_global_ms", "max_pp", "n_pause_pp"))
        n_bot = len(pd.read_parquet(e34 / "scores" / f"a6_{ds}_L{L}.parquet", columns=["window_id"]))
        meta[ds] = {"deterministic": bool(det_ok), "fit_equals_cp8": bool(fit_ok), "n_windows": int(len(off) - 1), "n_saved_A6_windows": n_bot}
        q = [0, 5, 25, 50, 75, 95, 100]
        sc = st.s_pool - st.s_mean
        meta[ds]["speed_factor"] = {"n_training_windows": int(len(st.s_pool)), "s_mean": float(st.s_mean), "s_sd": float(st.s_pool.std()),
                                    "pp_multiplier_exp_s_minus_mean_quantiles": dict(zip(map(str, q), np.exp(np.percentile(sc, q)).tolist())),
                                    "hold_multiplier_exp_b_s_quantiles": dict(zip(map(str, q), np.exp(st.b * np.percentile(sc, q)).tolist())),
                                    "b": float(st.b), "pause_share_quantiles": dict(zip(map(str, q), np.percentile(st.pause_share_pool, q).tolist())),
                                    "pause_pp_ms_quantiles": dict(zip(map(str, q), np.percentile(st.pause_pp, q).tolist()))}
        if not (det_ok and fit_ok and n_bot == len(off) - 1):
            raise SystemExit(f"{ds}: regeneration check failed {meta[ds]}")
        for grp, (h, p) in data.items():
            hf, ac = window_stats(h, p, off)
            for stat, x in (("hold_flight_r", hf), ("pp_lag1_autocorr", ac)):
                rows.append({"dataset": ds, "group": "held-out PD (real)" if grp == "real" else "A6", "statistic": stat, **summarise(x, users)})
    R = pd.DataFrame(rows)
    R.to_csv(out / "a6_describe.csv", index=False)
    (out / "a6_describe_meta.json").write_text(json.dumps({"dev_sha256": DEV_SHA, "label": "ROBUSTNESS (CP10)", **meta}, indent=1))
    pd.set_option("display.width", 250)
    print(json.dumps(meta))
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
