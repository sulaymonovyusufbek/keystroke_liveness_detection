#!/usr/bin/env python3
"""CP10 items 2-4 (docs/DEVIATIONS_AND_ROBUSTNESS.md; SHA-256 checked): ROBUSTNESS analyses, added after results.

    python experiments/cp10_robustness.py [--mode full|quick] [--B 20000] [--check-only]

No window is scored: reads the saved E1 / E3 / E4 scores and CP6 thresholds. The pre-registered code paths of
experiments/e1_analysis.py, e3e4_analysis.py and e3e4_exploratory.py are re-implemented here with (i) a replicate
count B, (ii) the bootstrap replicates and leave-one-cluster-out jackknife values kept for BCa intervals. Same seed
scheme: one numpy default_rng(42) per cell, draws in the original order (chunked draws give the identical stream).
SELF-CHECK first: with B = 1,000 and the W thresholds every point estimate and percentile CI must equal the saved
pre-registered outputs (e1_primary.csv, e3_summary.csv, e4_mitigations.csv, exploratory.csv) to 1e-12.

Calibration: W = pre-registered pooled window quantile (numpy.quantile) on Aalto validation windows; U = weighted
quantile, weight 1 / n_windows(user) (definition in the deviations document).
Writes outputs_fairness/<mode>/cp10/: thresholds_U.json, val_window_counts.csv, e1_primary_robust.csv,
e1_permutation.csv, e3_robust.csv, e4_robust.csv, exploratory_robust.csv, selfcheck_B1000.json, run_meta.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.paths import OUTPUTS_FAIRNESS, ensure_kl_importable  # noqa: E402

ensure_kl_importable()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from adapters.thms import _check_sidecar, thresholds_from_val  # noqa: E402
from experiments import e1_analysis as e1  # noqa: E402
from experiments.e1_analysis import ci, cols_of  # noqa: E402
from experiments.e3e4_analysis import CELLS, PRIMARY as E34_PRIMARY, STEP, aalto_order, cols, enroll_split, frr_user  # noqa: E402
from experiments.e3e4_exploratory import ordered, weighted_tau  # noqa: E402

DEV_SHA = "61b7b0cc53b7fe429d435af564b17861aad9fab3f2667a1ff9afd23362e22181"
SEED, L = 42, "15"
E1_PRIMARY = (("nqmitcsxpd", "D4", "control", "pd"), ("nqmitcsxpd", "D4-hand", "control", "pd"),
              ("tappy", "D4-hand", "control", "pd"), ("aalto", "D4", "20-29", "50+"))
LABEL = "ROBUSTNESS (CP10, added after results)"
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:5.0f}s] {msg}", flush=True)


# ============================================================================================ statistics helpers
def boot_apply(n: int, rng: np.random.Generator, B: int, f, max_elems: float = 2e7) -> np.ndarray:
    """f(W) on chunks of the (B, n) multinomial count matrix; identical stream to e3e4_analysis.boot_counts."""
    rows = max(1, int(max_elems // max(n, 1)))
    out = []
    for i in range(0, B, rows):
        m = min(rows, B - i)
        idx = rng.integers(0, n, size=(m, n))
        W = np.bincount((idx + (np.arange(m) * n)[:, None]).ravel(), minlength=m * n).reshape(m, n).astype("float64")
        out.append(f(W))
    return np.concatenate(out, axis=0)


def bca(theta: float, reps: np.ndarray, jacks: list[np.ndarray], level: float = 0.95) -> tuple[float, float]:
    """BCa interval. z0 from the share of replicates < theta; acceleration from per-sample jackknife values
    (multi-sample form: a = sum_s sum_i U^3 / n_s^3 / (6 (sum_s sum_i U^2 / n_s^2)^1.5), U = (n_s - 1)(mean - theta_i)).
    NaN when z0 is infinite or the jackknife is degenerate."""
    reps = np.asarray(reps, dtype="float64")
    reps = reps[np.isfinite(reps)]
    if not len(reps) or not np.isfinite(theta):
        return np.nan, np.nan
    p = float(np.mean(reps < theta))
    if p <= 0.0 or p >= 1.0:
        return np.nan, np.nan
    z0 = stats.norm.ppf(p)
    num = den = 0.0
    for j in jacks:
        j = np.asarray(j, dtype="float64")
        if len(j) < 2 or not np.isfinite(j).all():
            return np.nan, np.nan
        n = len(j)
        U = (n - 1) * (j.mean() - j)
        num += float((U ** 3).sum()) / n ** 3
        den += float((U ** 2).sum()) / n ** 2
    if den <= 0:
        return np.nan, np.nan
    a = num / (6 * den ** 1.5)
    z = stats.norm.ppf([(1 - level) / 2, 1 - (1 - level) / 2])
    adj = stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    lo, hi = np.percentile(reps, 100 * adj)
    return float(lo), float(hi)


def clopper_pearson(x: float, n: int, level: float = 0.95) -> tuple[float, float]:
    a = 1 - level
    lo = 0.0 if x <= 0 else float(stats.beta.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x >= n else float(stats.beta.ppf(1 - a / 2, x + 1, n - x))
    return lo, hi


def put(r: dict, name: str, est: float, reps: np.ndarray, jacks: list[np.ndarray], lo_name=None, hi_name=None) -> None:
    lo, hi = ci(np.asarray(reps, dtype="float64"))
    r[lo_name or f"{name}_lo"], r[hi_name or f"{name}_hi"] = lo, hi
    r[f"{name}_bca_lo"], r[f"{name}_bca_hi"] = bca(est, reps, jacks)


def jack_mean(v: np.ndarray) -> np.ndarray:
    return (v.sum() - v) / (len(v) - 1)


def jack_ratio(a: np.ndarray, n: np.ndarray) -> np.ndarray:
    return (a.sum() - a) / (n.sum() - n)


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Weighted analogue of numpy.quantile (linear): positions c_i = (S_i - w_i) / (S_n - w_n)."""
    o = np.argsort(x, kind="mergesort")
    xs, ws = np.asarray(x, "float64")[o], np.asarray(w, "float64")[o]
    S = np.cumsum(ws)
    c = (S - ws) / (S[-1] - ws[-1])
    return float(np.interp(q, c, xs))


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, dtype="float64")
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1.0)
    out = np.empty(m)
    out[o] = adj
    return out.tolist()


class Draws:
    """e1_analysis.Draws with replicate count B; draws only the first groups needed (same stream)."""

    def __init__(self, groups: dict[str, np.ndarray], B: int, upto: str | None = None):
        rng = np.random.default_rng(SEED)
        self.users, self.idx = {}, {}
        for g, u in groups.items():
            self.users[g] = np.asarray(u)
            self.idx[g] = rng.integers(0, len(u), size=(B, len(u)))
            if g == upto:
                break

    def stat(self, g: str, per_user: pd.Series) -> tuple[float, np.ndarray, np.ndarray]:
        v = per_user.reindex(self.users[g]).to_numpy(dtype="float64")
        return float(v.mean()), v[self.idx[g]].mean(axis=1), v


# ============================================================================================ thresholds
def thresholds(val: dict[str, pd.DataFrame], thr: dict) -> tuple[dict, dict, pd.DataFrame]:
    """W (saved, verified = numpy.quantile) and U thresholds for every L / score column; val window-count table."""
    thrW, thrU, counts = {}, {}, []
    for Lx, v in val.items():
        if Lx == "full":
            continue
        n = v.groupby("user_id")["window_id"].transform("size").to_numpy()
        w = 1.0 / n
        thrW[Lx], thrU[Lx] = {}, {}
        for c in [c for c in v.columns if "/seed" in c or c.startswith("D6")]:
            s = v[c].to_numpy(dtype="float64")
            for q, key in ((0.05, "tau5"), (0.10, "tau10")):
                assert np.quantile(s, q) == thr[Lx][c][key], (Lx, c, key)
                assert abs(wquantile(s, np.ones_like(s), q) - thr[Lx][c][key]) < 1e-12
            thrW[Lx][c] = {k: thr[Lx][c][k] for k in ("tau5", "tau10")}
            thrU[Lx][c] = {"tau5": wquantile(s, w, 0.05), "tau10": wquantile(s, w, 0.10)}
        nu = v.groupby("user_id").size().sort_values(ascending=False)
        k = int(np.ceil(0.01 * len(nu)))
        counts.append({"L": Lx, "n_users": len(nu), "n_windows": int(nu.sum()), "median": float(nu.median()), "q25": float(nu.quantile(0.25)),
                       "q75": float(nu.quantile(0.75)), "min": int(nu.min()), "max": int(nu.max()), "top1pct_users": k,
                       "top1pct_window_share": float(nu.iloc[:k].sum() / nu.sum())})
    return thrW, thrU, pd.DataFrame(counts)


# ============================================================================================ E1 primary
def e1_rows(data: dict, thrs: dict[str, dict], B: int, keys=("tau5", "tau10")) -> tuple[list[dict], dict]:
    rows, peruser = [], {}
    for ds, det, gr, gt in E1_PRIMARY:
        df = data[(ds, L)]
        groups = e1.groups_of(ds, df)
        dr = Draws(groups, B, upto=gt)
        nwin = df.groupby("user_id").size()
        for calib, thr in thrs.items():
            for key in keys:
                u = e1.user_frr(df, det, L, thr, key)
                peruser[(ds, det, calib, key)] = (u.reindex(dr.users[gr]).to_numpy(), u.reindex(dr.users[gt]).to_numpy())
                fr, br, vr = dr.stat(gr, u)
                ft, bt, vt = dr.stat(gt, u)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rat = np.where(br > 0, bt / br, np.nan)
                jr_r, jr_t = jack_mean(vr), jack_mean(vt)
                r = {"label": LABEL, "calibration": calib, "dataset": ds, "detector": det, "L": L, "tau": key,
                     "pre_registered_cell": calib == "W" and key == "tau5", "B": B, "ref_group": gr, "target_group": gt,
                     "n_ref": len(vr), "n_target": len(vt), "n_windows_ref": int(nwin.reindex(dr.users[gr]).sum()),
                     "n_windows_target": int(nwin.reindex(dr.users[gt]).sum()),
                     "tau_seed42": thr[L][f"{det}/seed42"][key], "frr_ref": fr}
                put(r, "frr_ref", fr, br, [jr_r])
                r["frr_target"] = ft
                put(r, "frr_target", ft, bt, [jr_t])
                r["diff"] = ft - fr
                d = bt - br
                jd = [vt.mean() - jr_r, jr_t - vr.mean()]
                put(r, "diff", ft - fr, d, jd)
                r["diff_lo_bonf"], r["diff_hi_bonf"] = ci(d, 1 - 0.05 / 4)
                r["diff_bca_lo_bonf"], r["diff_bca_hi_bonf"] = bca(ft - fr, d, jd, 1 - 0.05 / 4)
                r["ratio"] = ft / fr if fr > 0 else np.nan
                put(r, "ratio", r["ratio"], rat, [vt.mean() / jr_r, jr_t / vr.mean()])
                r["ratio_undefined_reps"] = int(np.isnan(rat).sum())
                rows.append(r)
    return rows, peruser


def permutation(peruser: dict, P: int) -> pd.DataFrame:
    rows = []
    for (ds, det, calib, key), (vr, vt) in peruser.items():
        if key != "tau5":
            continue
        rng = np.random.default_rng(SEED)
        v = np.r_[vr, vt]
        n, nt = len(v), len(vt)
        T = vt.mean() - vr.mean()
        S = v.sum()
        ge = ab = 0
        ch = max(1, int(2e7 // n))
        for i in range(0, P, ch):
            m = min(ch, P - i)
            perm = np.argsort(rng.random((m, n)), axis=1)[:, :nt]
            st = v[perm].sum(1)
            Ts = st / nt - (S - st) / (n - nt)
            ge += int((Ts >= T - 1e-12).sum())
            ab += int((np.abs(Ts) >= abs(T) - 1e-12).sum())
        rows.append({"label": LABEL, "calibration": calib, "dataset": ds, "detector": det, "tau": key, "n_ref": len(vr), "n_target": nt,
                     "diff": T, "n_permutations": P, "p_one_sided": (1 + ge) / (1 + P), "p_two_sided": (1 + ab) / (1 + P)})
    R = pd.DataFrame(rows)
    R["p_holm_one_sided"] = np.nan
    for calib in R["calibration"].unique():
        m = R["calibration"] == calib
        R.loc[m, "p_holm_one_sided"] = holm(R.loc[m, "p_one_sided"].tolist())
    return R


# ============================================================================================ E3
def rej_curve(df: pd.DataFrame, det: str, taus: dict, grid: np.ndarray, by: str):
    keys, inv = np.unique(df[by].astype(str).to_numpy(), return_inverse=True)
    rej = np.zeros((len(keys), len(grid)))
    for c in cols(df, det):
        m = taus[c] - df[c].to_numpy()
        j = np.searchsorted(grid, m, side="left")
        h = np.zeros((len(keys), len(grid) + 1))
        np.add.at(h, (inv, np.clip(j, 0, len(grid))), 1.0)
        rej += np.cumsum(h[:, ::-1], axis=1)[:, ::-1][:, 1:]
    n = np.bincount(inv, minlength=len(keys)).astype("float64")
    return keys, rej / len(cols(df, det)), n


def first_idx(curve: np.ndarray, target) -> np.ndarray:
    """First grid index with curve <= target (row-wise for 2-D); -1 if none."""
    ok = curve <= np.asarray(target)[..., None] + 1e-12 if np.ndim(curve) == 2 else curve <= target + 1e-12
    if np.ndim(curve) == 1:
        f = np.flatnonzero(ok)
        return int(f[0]) if len(f) else -1
    has = ok.any(1)
    return np.where(has, ok.argmax(1), -1)


def e3_cell(h, b6, A4, det, taus5: dict, B: int) -> list[dict]:
    m_all = np.concatenate([taus5[c] - h[c].to_numpy() for c in cols(h, det)])
    grid = np.arange(0.0, max(float(np.max(m_all)), 0.0) + STEP, STEP)
    rng = np.random.default_rng(SEED)
    pt, bs, per = {}, {}, {}
    for g in ("pd", "control"):
        k, r, n = rej_curve(h[h["group"] == g], det, taus5, grid, "user_id")
        fu = r / n[:, None]
        pt[g] = fu.mean(0)
        bs[g] = boot_apply(len(k), rng, B, lambda W, fu=fu: (W @ fu) / W.sum(1, keepdims=True))
        per[g] = fu
    nwin = {"pd": int((h["group"] == "pd").sum()), "control": int((h["group"] == "control").sum()), "A6": len(b6), "A4": len(A4)}
    for name, bd in (("A6", b6), ("A4", A4)):
        k, r, n = rej_curve(bd, det, taus5, grid, "user_id")
        acc = n[:, None] - r
        pt[name] = acc.sum(0) / n.sum()
        bs[name] = boot_apply(len(k), rng, B, lambda W, acc=acc, n=n: (W @ acc) / (W @ n)[:, None])
        per[name] = (acc, n)
    pdp, cp = pt["pd"], pt["control"]
    fu_pd, fu_c = per["pd"], per["control"]
    # jackknife curves
    jk_pd = (fu_pd.sum(0) - fu_pd) / (len(fu_pd) - 1)             # (n_pd, G): PD curve without user i
    jk_c = (fu_c.sum(0) - fu_c) / (len(fu_c) - 1)
    jk_bot = {nm: (per[nm][0].sum(0) - per[nm][0]) / (per[nm][1].sum() - per[nm][1])[:, None] for nm in ("A6", "A4")}
    rows = []
    for lab in ("tau5 (D=0)", "D_eq", "D_5"):
        if lab == "tau5 (D=0)":
            j, jb = 0, np.zeros(B, int)
            j_pd, j_c = np.zeros(len(fu_pd), int), np.zeros(len(fu_c), int)
        elif lab == "D_eq":
            j, jb = first_idx(pdp, cp[0]), first_idx(bs["pd"], bs["control"][:, 0])
            j_pd, j_c = first_idx(jk_pd, np.full(len(jk_pd), cp[0])), first_idx(np.broadcast_to(pdp, jk_c.shape), jk_c[:, 0])
        else:
            j, jb = first_idx(pdp, 0.05), first_idx(bs["pd"], np.full(B, 0.05))
            j_pd, j_c = first_idx(jk_pd, np.full(len(jk_pd), 0.05)), np.full(len(fu_c), first_idx(pdp, 0.05))
        okb = jb >= 0
        r = {"label": LABEL, "dataset": None, "detector": det, "point": lab, "B": B, "delta": grid[j] if j >= 0 else np.nan,
             **{f"n_windows_{g}": v for g, v in nwin.items()}, "n_users_pd": len(fu_pd), "n_users_control": len(fu_c),
             "n_clusters_A6": len(per["A6"][1]), "n_clusters_A4": len(per["A4"][1])}
        r["tau_seed42"] = taus5[f"{det}/seed42"] - r["delta"]
        dreps = np.where(okb, grid[np.clip(jb, 0, None)], np.nan)

        def at(curve, jj):
            jj = np.asarray(jj)
            return np.where(jj >= 0, curve[..., np.clip(jj, 0, None)] if np.ndim(curve) == 1 else curve[np.arange(len(curve)), np.clip(jj, 0, None)], np.nan)

        n_c, n_p = len(fu_c), len(fu_pd)
        # jackknife value of each statistic for removals of: PD user, control user, A6 cluster, A4 cluster
        jk_delta = [np.where(j_pd >= 0, grid[np.clip(j_pd, 0, None)], np.nan), np.where(j_c >= 0, grid[np.clip(j_c, 0, None)], np.nan),
                    np.full(len(per["A6"][1]), r["delta"]), np.full(len(per["A4"][1]), r["delta"])]
        put(r, "delta", r["delta"], dreps, jk_delta)
        for name in ("pd", "control", "A6", "A4"):
            p = pt[name]
            r[f"{name}_rate"] = p[j] if j >= 0 else np.nan
            vals = np.where(okb, bs[name][np.arange(B), np.clip(jb, 0, None)], np.nan)
            jk = []
            jk.append(at(jk_pd, j_pd) if name == "pd" else at(p, j_pd))
            jk.append(at(jk_c, j_c) if name == "control" else at(p, j_c))
            for nm in ("A6", "A4"):
                jk.append(jk_bot[nm][:, j] if (name == nm and j >= 0) else np.full(len(per[nm][1]), r[f"{name}_rate"]))
            put(r, name, r[f"{name}_rate"], vals, jk)
            if name in ("A6", "A4") and r[f"{name}_rate"] in (0.0, 1.0):
                r[f"{name}_cp_lo"], r[f"{name}_cp_hi"] = clopper_pearson(r[f"{name}_rate"] * nwin[name], nwin[name])
        r["boot_undefined"] = int((~okb).sum())
        rows.append(r)
    return rows, grid, pt


# ============================================================================================ E4
def gap_row(base: dict, u: pd.Series, groups: dict, B: int, nwin: pd.Series | None = None) -> dict:
    dr = Draws(groups, B)
    fc, bc, vc = dr.stat("control", u)
    fp, bp, vp = dr.stat("pd", u)
    base.update({"n_control": len(groups["control"]), "n_pd": len(groups["pd"])})
    if nwin is not None:
        base["n_windows_control"] = int(nwin.reindex(groups["control"]).sum())
        base["n_windows_pd"] = int(nwin.reindex(groups["pd"]).sum())
    base["frr_control"] = fc
    put(base, "frr_control", fc, bc, [jack_mean(vc)])
    base["frr_pd"] = fp
    put(base, "frr_pd", fp, bp, [jack_mean(vp)])
    base["gap"] = fp - fc
    put(base, "gap", fp - fc, bp - bc, [vp.mean() - jack_mean(vc), jack_mean(vp) - vc.mean()])
    return base


def apcer_cluster(r: dict, name: str, df: pd.DataFrame, det: str, taus: dict, rng, B: int) -> None:
    acc = sum((df[c] >= taus[c]).astype(float) for c in cols(df, det)) / len(cols(df, det))
    g = acc.groupby(df["user_id"].astype(str))
    a, n = g.sum().to_numpy(), g.size().to_numpy().astype(float)
    reps = boot_apply(len(a), rng, B, lambda W: (W @ a) / (W @ n))
    est = float(a.sum() / n.sum())
    r[f"apcer_{name}"] = est
    put(r, f"apcer_{name}", est, reps, [jack_ratio(a, n)])
    r[f"n_windows_{name}"], r[f"n_clusters_{name}"] = int(n.sum()), len(n)
    if est in (0.0, 1.0):
        r[f"apcer_{name}_cp_lo"], r[f"apcer_{name}_cp_hi"] = clopper_pearson(est * n.sum(), int(n.sum()))


def apcer_mean(r: dict, name: str, v: np.ndarray, rng, B: int, n_trials: int) -> None:
    """APCER = mean of v over resampled units (A4 per target user in (b) / X2; bot groups in (d))."""
    reps = boot_apply(len(v), rng, B, lambda W: (W @ v) / W.sum(1))
    est = float(v.mean())
    r[f"apcer_{name}"] = est
    put(r, f"apcer_{name}", est, reps, [jack_mean(v)])
    if est in (0.0, 1.0):
        r[f"apcer_{name}_cp_lo"], r[f"apcer_{name}_cp_hi"] = clopper_pearson(est * n_trials, n_trials)


def e4_cell(ds, det, h, b6, A4, val, vo, order, thr_cal: dict, calib: str, B: int, parts=("a", "b", "c", "d")) -> list[dict]:
    rows = []
    cs = cols(h, det)
    groups = {g: np.sort(h.loc[h["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
    tag = {"label": LABEL, "calibration": calib, "B": B, "dataset": ds, "detector": det, "primary": (ds, det) in E34_PRIMARY}
    rng = np.random.default_rng(SEED)
    nwin = h.groupby("user_id").size()
    t5 = {c: thr_cal[L][c]["tau5"] for c in cs}
    if "a" in parts:
        r = gap_row({**tag, "mitigation": "a_global_tau5", "metric": "user-avg window FRR"}, frr_user(h, det, t5), groups, B, nwin)
        for name, bd in (("A6", b6), ("A4", A4)):
            apcer_cluster(r, name, bd, det, t5, rng, B)
        rows.append(r)
    if "b" in parts:
        ve, vv = enroll_split(vo)
        ho = h.merge(order[["window_id", "file", "first_event"]], on="window_id").sort_values(["user_id", "file", "first_event"], kind="mergesort")
        he, hv = enroll_split(ho)
        med_v, med_h = ve.groupby("user_id")[cs].median(), he.groupby("user_id")[cs].median()
        tp, hvn = {}, hv.copy()
        wv = 1.0 / vv.groupby("user_id")["window_id"].transform("size").to_numpy()
        for c in cs:
            z = (vv[c] - vv["user_id"].map(med_v[c])).to_numpy()
            tp[c] = thresholds_from_val(z)["tau5"] if calib == "W" else wquantile(z, wv, 0.05)
            hvn[c] = hv[c] - hv["user_id"].map(med_h[c])
        g_b = {g: np.sort(hvn.loc[hvn["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
        r = gap_row({**tag, "mitigation": "b_per_user_enroll5", "metric": "user-avg window FRR (non-enrollment windows)"},
                    frr_user(hvn, det, tp), g_b, B, hvn.groupby("user_id").size())
        enr_ids = set(he["window_id"])
        b6b = b6[~b6["window_id"].isin(enr_ids) & b6["user_id"].isin(med_h.index)].copy()
        for c in cs:
            b6b[c] = b6b[c] - b6b["user_id"].map(med_h[c])
        apcer_cluster(r, "A6", b6b, det, tp, rng, B)
        per_user = np.zeros(len(med_h))
        for c in cs:
            a4s = np.sort(A4[c].to_numpy())
            per_user += 1 - np.searchsorted(a4s, tp[c] + med_h[c].to_numpy(), side="left") / len(a4s)
        per_user /= len(cs)
        apcer_mean(r, "A4", per_user, rng, B, len(A4) * len(per_user))
        r["n_windows_A4"], r["n_clusters_A4"] = len(A4), len(per_user)
        r["tau_norm_seed42"] = tp[f"{det}/seed42"]
        rows.append(r)
    if "c" in parts:
        ctrl = h[h["group"] == "control"]
        tc = {c: thresholds_from_val(ctrl[c].to_numpy())["tau5"] for c in cs}
        cu = groups["control"][np.random.default_rng(SEED).permutation(len(groups["control"]))]
        folds = [set(cu[: len(cu) // 2]), set(cu[len(cu) // 2:])]
        u_ctrl = []
        for f in (0, 1):
            tf = {c: thresholds_from_val(ctrl.loc[ctrl["user_id"].isin(folds[1 - f]), c].to_numpy())["tau5"] for c in cs}
            u_ctrl.append(frr_user(ctrl[ctrl["user_id"].isin(folds[f])], det, tf))
        u_c = pd.concat([pd.concat(u_ctrl), frr_user(h[h["group"] == "pd"], det, tc)])
        r = gap_row({**tag, "mitigation": "c_population_tau5", "metric": "user-avg window FRR (controls 2-fold cross-fit)"}, u_c, groups, B, nwin)
        for name, bd in (("A6", b6), ("A4", A4)):
            apcer_cluster(r, name, bd, det, tc, rng, B)
        r["tau_pop_minus_tau5_seed42"] = tc[f"{det}/seed42"] - t5[f"{det}/seed42"]
        rows.append(r)
    if "d" in parts:
        def sample10(df):
            rg = np.random.default_rng(SEED)
            pos = df.groupby("user_id").indices
            return {u: rg.choice(pos[u], 10, replace=False) for u in sorted(pos) if len(pos[u]) >= 10}
        pv, ph = sample10(val), sample10(h)
        gk = {g: np.sort([u for u in ph if u in set(groups[g])]) for g in ("control", "pd")}
        for k in (5, 10):
            rej, tk = None, {}
            for c in cs:
                vm = np.array([np.median(val[c].to_numpy()[ix[:k]]) for ix in pv.values()])
                tk[c] = thresholds_from_val(vm)["tau5"]
                hm = pd.Series({u: np.median(h[c].to_numpy()[ix[:k]]) for u, ix in ph.items()})
                x = (hm < tk[c]).astype(float)
                rej = x if rej is None else rej + x
            r = gap_row({**tag, "mitigation": f"d_k{k}", "metric": f"share of users rejected (median of {k} windows)"}, rej / len(cs), gk, B)
            r["n_windows_control"], r["n_windows_pd"] = k * len(gk["control"]), k * len(gk["pd"])
            for name, bd in (("A6", b6), ("A4", A4)):
                rg = np.random.default_rng(SEED)
                perm = rg.permutation(len(bd))
                ng = len(bd) // k
                grp = perm[: ng * k].reshape(ng, k)
                acc = np.zeros(ng)
                for c in cs:
                    acc += (np.median(bd[c].to_numpy()[grp], axis=1) >= tk[c])
                acc /= len(cs)
                apcer_mean(r, name, acc, rg, B, ng)
                r[f"n_groups_{name}"] = ng
                r[f"n_windows_{name}"] = ng * k
            rows.append(r)
    return rows


# ============================================================================================ exploratory X1 / X2
def x_cell(ds, det, h, b6, A4, val, order, B: int) -> list[dict]:
    rows = []
    rng = np.random.default_rng(SEED)
    cs = cols(h, det)
    groups = {g: np.sort(h.loc[h["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
    tag = {"label": "EXPLORATORY (decided after results, CP8 review); " + LABEL, "B": B, "dataset": ds, "detector": det}
    # X1
    ctrl = h[h["group"] == "control"]
    tc = {c: weighted_tau(ctrl[c].to_numpy(), ctrl["user_id"].to_numpy()) for c in cs}
    cu = groups["control"][np.random.default_rng(SEED).permutation(len(groups["control"]))]
    folds = [set(cu[: len(cu) // 2]), set(cu[len(cu) // 2:])]
    uc = []
    for f in (0, 1):
        o = ctrl[ctrl["user_id"].isin(folds[1 - f])]
        tf = {c: weighted_tau(o[c].to_numpy(), o["user_id"].to_numpy()) for c in cs}
        uc.append(frr_user(ctrl[ctrl["user_id"].isin(folds[f])], det, tf))
    u = pd.concat([pd.concat(uc), frr_user(h[h["group"] == "pd"], det, tc)])
    r = gap_row({**tag, "analysis": "X1 (c) equal weight per control user", "metric": "user-avg window FRR (controls 2-fold cross-fit)"},
                u, groups, B, h.groupby("user_id").size())
    for name, bd in (("A6", b6), ("A4", A4)):
        apcer_cluster(r, name, bd, det, tc, rng, B)
    rows.append(r)
    # X2
    ho, vo = ordered(h, order), aalto_order(val)
    for df in (ho, vo):
        df["_pos"] = df.groupby("user_id").cumcount()
        df["_n"] = df.groupby("user_id")["window_id"].transform("size")
    ho, vo = ho[ho["_n"] >= 15], vo[vo["_n"] >= 15]
    med_h = ho[ho["_pos"] < 5].groupby("user_id")[cs].median()
    med_v = vo[vo["_pos"] < 5].groupby("user_id")[cs].median()
    g2 = {g: np.sort(ho.loc[ho["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
    pos_of = dict(zip(ho["window_id"], ho["_pos"]))
    for k in (5, 10):
        rng = np.random.default_rng(SEED)
        rej, taus = 0.0, {}
        hs = ho[(ho["_pos"] >= 5) & (ho["_pos"] < 5 + k)]
        vs = vo[(vo["_pos"] >= 5) & (vo["_pos"] < 5 + k)]
        for c in cs:
            vdec = (vs[c] - vs["user_id"].map(med_v[c])).groupby(vs["user_id"]).median()
            taus[c] = thresholds_from_val(vdec.to_numpy())["tau5"]
            hdec = (hs[c] - hs["user_id"].map(med_h[c])).groupby(hs["user_id"]).median()
            rej = rej + (hdec < taus[c]).astype(float)
        r = gap_row({**tag, "analysis": f"X2 (b)+(d) enroll 5 + next k={k}", "metric": "share of users rejected"}, rej / len(cs), g2, B)
        r["n_windows_control"], r["n_windows_pd"] = 15 * len(g2["control"]), 15 * len(g2["pd"])
        r["n_val_users"] = int(vs["user_id"].nunique())
        b = b6[b6["user_id"].isin(med_h.index)].copy()
        b["_pos"] = b["window_id"].map(pos_of)
        b = b[b["_pos"].notna() & (b["_pos"] >= 5)].sort_values(["user_id", "_pos"])
        b["_g"] = b.groupby("user_id").cumcount() // k
        b["_gs"] = b.groupby(["user_id", "_g"])["window_id"].transform("size")
        b = b[b["_gs"] == k]
        acc = 0.0
        for c in cs:
            norm = b[c] - b["user_id"].map(med_h[c])
            acc = acc + (norm.groupby([b["user_id"], b["_g"]]).median() >= taus[c]).astype(float)
        acc = acc / len(cs)
        gu = acc.index.get_level_values(0).to_numpy()
        a_u, n_u = acc.groupby(gu).sum().to_numpy(), acc.groupby(gu).size().astype(float).to_numpy()
        reps = boot_apply(len(a_u), rng, B, lambda W: (W @ a_u) / (W @ n_u))
        r["apcer_A6"] = float(a_u.sum() / n_u.sum())
        put(r, "apcer_A6", r["apcer_A6"], reps, [jack_ratio(a_u, n_u)])
        r["n_groups_A6"], r["n_users_A6"] = int(n_u.sum()), int(len(a_u))
        perm = np.random.default_rng(SEED).permutation(len(A4))
        ng = len(A4) // k
        grp = perm[: ng * k].reshape(ng, k)
        users = np.r_[g2["control"], g2["pd"]]
        per_user = np.zeros(len(users))
        for c in cs:
            gm = np.sort(np.median(A4[c].to_numpy()[grp], axis=1))
            per_user += 1 - np.searchsorted(gm, taus[c] + med_h.loc[users, c].to_numpy(), side="left") / ng
        per_user /= len(cs)
        apcer_mean(r, "A4", per_user, rng, B, ng * len(users))
        r["n_groups_A4"] = ng
        rows.append(r)
    return rows


# ============================================================================================ run
def run(mode: str, B: int, thrW: dict, thrU: dict, data, val, H, A6, A4, order, with_u: bool = True):
    thrs = {"W": thrW, "U": thrU} if with_u else {"W": thrW}
    e1r, peruser = e1_rows(data, thrs, B)
    log(f"E1 primary B={B}")
    e3r = []
    for calib, th in thrs.items():
        for ds, det in CELLS:
            rows, _, _ = e3_cell(H[ds], A6[ds], A4, det, {c: th[L][c]["tau5"] for c in cols(H[ds], det)}, B)
            for r in rows:
                r.update({"dataset": ds, "calibration": calib, "primary": (ds, det) in E34_PRIMARY})
            e3r += rows
    log(f"E3 B={B}")
    e4r = []
    vo = aalto_order(val)
    for calib, th in thrs.items():
        for ds, det in CELLS:
            e4r += e4_cell(ds, det, H[ds], A6[ds], A4, val, vo, order[ds], th, calib, B, ("a", "b", "c", "d") if calib == "W" else ("a", "b"))
    log(f"E4 B={B}")
    xr = []
    for ds, det in CELLS:
        xr += x_cell(ds, det, H[ds], A6[ds], A4, val, order[ds], B)
    log(f"exploratory B={B}")
    return pd.DataFrame(e1r), peruser, pd.DataFrame(e3r), pd.DataFrame(e4r), pd.DataFrame(xr)


def selfcheck(F: Path, E1, E3, E4, X) -> dict:
    """B = 1,000, W: every saved pre-registered column must be reproduced."""
    res = {}

    def cmp(name, saved, new, keys, skip=()):
        s = saved.set_index(keys)
        n = new.set_index(keys).loc[s.index]
        bad = []
        for c in s.columns:
            if c in skip or c not in n.columns or not pd.api.types.is_numeric_dtype(s[c]):
                continue
            a, b = s[c].to_numpy(dtype=float), n[c].to_numpy(dtype=float)
            if not np.allclose(a, b, rtol=0, atol=1e-12, equal_nan=True):
                bad.append(c)
        res[name] = {"rows": len(s), "mismatched_columns": bad}

    p = pd.read_csv(F / "e1" / "e1_primary.csv", dtype={"L": str})
    cmp("e1_primary", p[["dataset", "detector", "tau", "frr_ref", "frr_ref_lo", "frr_ref_hi", "frr_target", "frr_target_lo", "frr_target_hi", "diff",
                         "diff_lo", "diff_hi", "ratio", "ratio_lo", "ratio_hi", "diff_lo_bonf", "diff_hi_bonf", "n_ref", "n_target"]],
        E1[(E1["calibration"] == "W") & (E1["tau"] == "tau5")], ["dataset", "detector", "tau"])
    cmp("e3_summary", pd.read_csv(F / "e3e4" / "e3_summary.csv"), E3[E3["calibration"] == "W"], ["dataset", "detector", "point"])
    cmp("e4_mitigations", pd.read_csv(F / "e3e4" / "e4_mitigations.csv"), E4[E4["calibration"] == "W"], ["dataset", "detector", "mitigation"])
    cmp("exploratory", pd.read_csv(F / "e3e4" / "exploratory.csv"), X, ["dataset", "detector", "analysis"])
    res["passed"] = all(not v["mismatched_columns"] for v in res.values() if isinstance(v, dict))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if hashlib.sha256((REPO / "docs" / "DEVIATIONS_AND_ROBUSTNESS.md").read_bytes()).hexdigest() != DEV_SHA:
        raise SystemExit("docs/DEVIATIONS_AND_ROBUSTNESS.md does not match its recorded SHA-256")
    F = OUTPUTS_FAIRNESS / a.mode
    out = F / "cp10"
    out.mkdir(parents=True, exist_ok=True)
    thr, data, val_all = e1.load(a.mode)
    _check_sidecar(F / "cp6" / "thresholds.json")
    thrW, thrU, vc = thresholds(val_all, thr)
    vc.to_csv(out / "val_window_counts.csv", index=False)
    (out / "thresholds_U.json").write_text(json.dumps({"label": LABEL, "rule": "weighted quantile, weight 1/n_windows(user), Aalto validation", "thresholds": thrU}, indent=1))
    H = {ds: pd.read_parquet(F / "e1" / "scores" / f"{ds}_L{L}.parquet") for ds in ("nqmitcsxpd", "tappy")}
    A6 = {ds: pd.read_parquet(F / "e3e4" / "scores" / f"a6_{ds}_L{L}.parquet") for ds in H}
    A4 = pd.read_parquet(F / "e3e4" / "scores" / f"a4_test_L{L}.parquet")
    order = {ds: pd.read_parquet(F / "e3e4" / f"window_order_{ds}.parquet") for ds in H}
    val = val_all[L]
    log("loaded; thresholds W verified, U computed")
    chk = selfcheck(F, *[x for i, x in enumerate(run(a.mode, 1000, thrW, thrU, data, val, H, A6, A4, order, with_u=False)) if i != 1])
    (out / "selfcheck_B1000.json").write_text(json.dumps(chk, indent=1))
    log(f"self-check B=1000: {chk}")
    if not chk["passed"]:
        raise SystemExit("self-check against the pre-registered outputs FAILED")
    if a.check_only:
        return
    E1, peruser, E3, E4, X = run(a.mode, a.B, thrW, thrU, data, val, H, A6, A4, order)
    P = permutation(peruser, a.B)
    E1.to_csv(out / "e1_primary_robust.csv", index=False)
    P.to_csv(out / "e1_permutation.csv", index=False)
    E3.to_csv(out / "e3_robust.csv", index=False)
    E4.to_csv(out / "e4_robust.csv", index=False)
    X.to_csv(out / "exploratory_robust.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({"dev_sha256": DEV_SHA, "B": a.B, "n_permutations": a.B, "seed": SEED, "label": LABEL,
                                                   "runtime_s": time.time() - T0}, indent=1))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(vc.round(3).to_string(index=False))
    print(E1[["calibration", "dataset", "detector", "tau", "tau_seed42", "frr_ref", "frr_target", "diff", "diff_lo", "diff_hi", "diff_bca_lo", "diff_bca_hi",
              "diff_lo_bonf", "diff_hi_bonf"]].round(4).to_string(index=False))
    print(P.round(5).to_string(index=False))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
