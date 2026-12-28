#!/usr/bin/env python3
"""E3 / E4 (CP8) step B: security-fairness trade-off and mitigations, exactly per docs/E3_E4_ANALYSIS_PLAN.md.

    python experiments/e3e4_analysis.py [--mode full|quick]

Inputs: e1/scores/{ds}_L15.parquet (humans), e3e4/scores/ (A6, A4 at L = 15), cp6/scores/aalto_val_orig_L15.parquet
(Aalto val, for the per-user and k-window thresholds), cp6/thresholds.json. Outputs in outputs_fairness/<mode>/e3e4/.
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
from sklearn.metrics import roc_auc_score  # noqa: E402

from adapters.thms import _check_sidecar, thresholds_from_val  # noqa: E402
from experiments.e1_analysis import Draws, ci  # noqa: E402

PLAN_SHA = "8e265fb4919b43e9f2c237483f0c7a88cd715b0a17d42adecabe99a20edfaf46"
L, B, SEED = "15", 1000, 42
CELLS = (("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand"))
PRIMARY = {("nqmitcsxpd", "D4"), ("tappy", "D4-hand")}
STEP = 0.005
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:5.0f}s] {msg}", flush=True)


def cols(df: pd.DataFrame, det: str) -> list[str]:
    return [c for c in df.columns if c.split("/seed")[0] == det]


def boot_counts(n: int, rng: np.random.Generator) -> np.ndarray:
    """(B, n) multinomial resampling counts."""
    idx = rng.integers(0, n, size=(B, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype("float64")


# ------------------------------------------------------------------------------------------------- E3 curves
def rej_curve(df: pd.DataFrame, det: str, thr: dict, grid: np.ndarray, by: str):
    """Per-cluster (rows) x grid: (rejected-window counts, window counts), averaged over seeds (counts / n_seeds)."""
    keys, inv = np.unique(df[by].astype(str).to_numpy(), return_inverse=True)
    rej = np.zeros((len(keys), len(grid)))
    for c in cols(df, det):
        m = thr[L][c]["tau5"] - df[c].to_numpy()          # rejected at shift D iff D < m
        j = np.searchsorted(grid, m, side="left")          # rejected for grid indices < j
        h = np.zeros((len(keys), len(grid) + 1))
        np.add.at(h, (inv, np.clip(j, 0, len(grid))), 1.0)
        rej += np.cumsum(h[:, ::-1], axis=1)[:, ::-1][:, 1:]  # windows with j > k
    n = np.bincount(inv, minlength=len(keys)).astype("float64")
    return keys, rej / len(cols(df, det)), n


def e3(out: Path, H: dict, A6: dict, A4: pd.DataFrame, thr: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, curves = [], []
    for ds, det in CELLS:
        h, b6 = H[ds], A6[ds]
        m_all = np.concatenate([thr[L][c]["tau5"] - h[c].to_numpy() for c in cols(h, det)])
        grid = np.arange(0.0, max(float(np.max(m_all)), 0.0) + STEP, STEP)
        rng = np.random.default_rng(SEED)
        res = {}
        for g in ("pd", "control"):
            k, r, n = rej_curve(h[h["group"] == g], det, thr, grid, "user_id")
            frr_u = r / n[:, None]
            W = boot_counts(len(k), rng)
            res[g] = (frr_u.mean(0), (W @ frr_u) / W.sum(1, keepdims=True))
        for name, bd in (("A6", b6), ("A4", A4)):
            k, r, n = rej_curve(bd, det, thr, grid, "user_id")
            acc = n[:, None] - r
            W = boot_counts(len(k), rng)
            res[name] = (acc.sum(0) / n.sum(), (W @ acc) / (W @ n)[:, None])
        pdp, pdb = res["pd"]
        cp, cb = res["control"]

        def first(curve, target):
            ok = np.flatnonzero(curve <= target + 1e-12)
            return int(ok[0]) if len(ok) else -1

        j_eq, j_5 = first(pdp, cp[0]), first(pdp, 0.05)
        jb_eq = np.array([first(pdb[i], cb[i, 0]) for i in range(B)])
        jb_5 = np.array([first(pdb[i], 0.05) for i in range(B)])
        for lab, j, jb in (("tau5 (D=0)", 0, np.zeros(B, int)), ("D_eq", j_eq, jb_eq), ("D_5", j_5, jb_5)):
            r = {"dataset": ds, "detector": det, "primary": (ds, det) in PRIMARY, "point": lab,
                 "delta": grid[j] if j >= 0 else np.nan}
            okb = jb >= 0
            r["delta_lo"], r["delta_hi"] = ci(np.where(okb, grid[np.clip(jb, 0, None)], np.nan))
            r["tau_seed42"] = thr[L][f"{det}/seed42"]["tau5"] - r["delta"]
            for name, (p, bb) in res.items():
                r[f"{name}_rate"] = p[j] if j >= 0 else np.nan
                vals = np.where(okb, bb[np.arange(B), np.clip(jb, 0, None)], np.nan)
                r[f"{name}_lo"], r[f"{name}_hi"] = ci(vals)
            r["boot_undefined"] = int((~okb).sum())
            rows.append(r)
        curves.append(pd.DataFrame({"dataset": ds, "detector": det, "delta": grid, "frr_pd": pdp, "frr_control": cp,
                                    "apcer_A6": res["A6"][0], "apcer_A4": res["A4"][0]}))
        log(f"E3 {ds} {det}: D_eq={grid[j_eq] if j_eq >= 0 else np.nan:.3f}")
    S, C = pd.DataFrame(rows), pd.concat(curves, ignore_index=True)
    S.to_csv(out / "e3_summary.csv", index=False)
    C.to_csv(out / "e3_curves.csv", index=False)
    return S, C


# ------------------------------------------------------------------------------------------------- E4
def frr_user(df: pd.DataFrame, det: str, taus: dict[str, float], score_cols=None) -> pd.Series:
    cs = score_cols or cols(df, det)
    return sum((df[c] < taus[c]).groupby(df["user_id"]).mean() for c in cs) / len(cs)


def apcer_cluster(df: pd.DataFrame, det: str, taus: dict[str, float], rng) -> tuple[float, float, float]:
    acc = sum((df[c] >= taus[c]).astype(float) for c in cols(df, det)) / len(cols(df, det))
    g = acc.groupby(df["user_id"].astype(str))
    a, n = g.sum().to_numpy(), g.size().to_numpy().astype(float)
    W = boot_counts(len(a), rng)
    lo, hi = ci((W @ a) / (W @ n))
    return float(a.sum() / n.sum()), lo, hi


def gap_row(base: dict, u: pd.Series, groups: dict[str, np.ndarray]) -> dict:
    dr = Draws(groups)
    fc, bc = dr.stat("control", u)
    fp, bp = dr.stat("pd", u)
    d = bp - bc
    base.update({"n_control": len(groups["control"]), "n_pd": len(groups["pd"]), "frr_control": fc, "frr_control_lo": ci(bc)[0],
                 "frr_control_hi": ci(bc)[1], "frr_pd": fp, "frr_pd_lo": ci(bp)[0], "frr_pd_hi": ci(bp)[1], "gap": fp - fc,
                 "gap_lo": ci(d)[0], "gap_hi": ci(d)[1]})
    return base


def aalto_order(df: pd.DataFrame) -> pd.DataFrame:
    w = df["window_id"].astype(str)
    sess = w.str.split("#").str[0]
    return df.assign(_sec=sess.str.split("_").str[1].astype("int64"), _k=w.str.rsplit(".", n=1).str[1].astype(int)) \
             .sort_values(["user_id", "_sec", "_k"], kind="mergesort").drop(columns=["_sec", "_k"])


def enroll_split(df: pd.DataFrame, n_enroll: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """df already in recording order within user; first n windows = enrollment; users with < n+1 windows dropped."""
    pos = df.groupby("user_id").cumcount()
    size = df.groupby("user_id")["window_id"].transform("size")
    keep = size >= n_enroll + 1
    return df[keep & (pos < n_enroll)], df[keep & (pos >= n_enroll)]


def e4(out: Path, H: dict, A6: dict, A4: pd.DataFrame, thr: dict, val: pd.DataFrame, order: dict) -> pd.DataFrame:
    rows, counts = [], []
    vo = aalto_order(val)
    for ds, det in CELLS:
        h, b6, cs = H[ds], A6[ds], cols(H[ds], det)
        groups = {g: np.sort(h.loc[h["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
        tag = {"dataset": ds, "detector": det, "primary": (ds, det) in PRIMARY}
        rng = np.random.default_rng(SEED)
        # (a) global tau5
        t5 = {c: thr[L][c]["tau5"] for c in cs}
        r = gap_row({**tag, "mitigation": "a_global_tau5", "metric": "user-avg window FRR"}, frr_user(h, det, t5), groups)
        for name, bd in (("A6", b6), ("A4", A4)):
            r[f"apcer_{name}"], r[f"apcer_{name}_lo"], r[f"apcer_{name}_hi"] = apcer_cluster(bd, det, t5, rng)
        rows.append(r)
        # (b) per-user calibration (enrollment = first 5 windows)
        ve, vv = enroll_split(vo)
        ho = h.merge(order[ds][["window_id", "file", "first_event"]], on="window_id").sort_values(["user_id", "file", "first_event"], kind="mergesort")
        he, hv = enroll_split(ho)
        med_v, med_h = ve.groupby("user_id")[cs].median(), he.groupby("user_id")[cs].median()
        tp, hvn = {}, hv.copy()
        for c in cs:
            tp[c] = thresholds_from_val((vv[c] - vv["user_id"].map(med_v[c])).to_numpy())["tau5"]
            hvn[c] = hv[c] - hv["user_id"].map(med_h[c])
        g_b = {g: np.sort(hvn.loc[hvn["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
        r = gap_row({**tag, "mitigation": "b_per_user_enroll5", "metric": "user-avg window FRR (non-enrollment windows)"}, frr_user(hvn, det, tp), g_b)
        enr_ids = set(he["window_id"])
        b6b = b6[~b6["window_id"].isin(enr_ids) & b6["user_id"].isin(med_h.index)].copy()
        for c in cs:
            b6b[c] = b6b[c] - b6b["user_id"].map(med_h[c])
        r["apcer_A6"], r["apcer_A6_lo"], r["apcer_A6_hi"] = apcer_cluster(b6b, det, tp, rng)
        per_user = np.zeros(len(med_h))
        for c in cs:
            a4s = np.sort(A4[c].to_numpy())
            per_user += 1 - np.searchsorted(a4s, tp[c] + med_h[c].to_numpy(), side="left") / len(a4s)
        per_user /= len(cs)
        W = boot_counts(len(per_user), rng)
        r["apcer_A4"], (r["apcer_A4_lo"], r["apcer_A4_hi"]) = float(per_user.mean()), ci((W @ per_user) / W.sum(1))
        rows.append(r)
        counts.append({"dataset": ds, "detector": det, "mitigation": "b", **{f"{g}_users_in_cell": len(groups[g]) for g in groups},
                       **{f"{g}_users_used": len(g_b[g]) for g in g_b}, "aalto_val_users_used": int(vv["user_id"].nunique())})
        # (c) population-specific tau5 on target controls (2-fold cross-fit for control FRR)
        ctrl = h[h["group"] == "control"]
        tc = {c: thresholds_from_val(ctrl[c].to_numpy())["tau5"] for c in cs}
        cu = groups["control"][np.random.default_rng(SEED).permutation(len(groups["control"]))]
        folds = [set(cu[: len(cu) // 2]), set(cu[len(cu) // 2:])]
        u_ctrl = []
        for f in (0, 1):
            tf = {c: thresholds_from_val(ctrl.loc[ctrl["user_id"].isin(folds[1 - f]), c].to_numpy())["tau5"] for c in cs}
            sub = ctrl[ctrl["user_id"].isin(folds[f])]
            u_ctrl.append(frr_user(sub, det, tf))
        u_c = pd.concat([pd.concat(u_ctrl), frr_user(h[h["group"] == "pd"], det, tc)])
        r = gap_row({**tag, "mitigation": "c_population_tau5", "metric": "user-avg window FRR (controls 2-fold cross-fit)"}, u_c, groups)
        for name, bd in (("A6", b6), ("A4", A4)):
            r[f"apcer_{name}"], r[f"apcer_{name}_lo"], r[f"apcer_{name}_hi"] = apcer_cluster(bd, det, tc, rng)
        r["tau_pop_minus_tau5_seed42"] = tc[f"{det}/seed42"] - t5[f"{det}/seed42"]
        rows.append(r)
        # (d) k = 5 vs k = 10 windows per decision (users with >= 10 windows)
        def sample10(df):
            rg = np.random.default_rng(SEED)
            pos = df.groupby("user_id").indices
            pick = {u: rg.choice(pos[u], 10, replace=False) for u in sorted(pos) if len(pos[u]) >= 10}
            return pick
        pv, ph = sample10(val), sample10(h)
        gk = {g: np.sort([u for u in ph if u in set(groups[g])]) for g in ("control", "pd")}
        counts.append({"dataset": ds, "detector": det, "mitigation": "d", **{f"{g}_users_in_cell": len(groups[g]) for g in groups},
                       **{f"{g}_users_used": len(gk[g]) for g in gk}, "aalto_val_users_used": len(pv)})
        for k in (5, 10):
            rej = None
            tk = {}
            for c in cs:
                vm = np.array([np.median(val[c].to_numpy()[ix[:k]]) for ix in pv.values()])
                tk[c] = thresholds_from_val(vm)["tau5"]
                hm = pd.Series({u: np.median(h[c].to_numpy()[ix[:k]]) for u, ix in ph.items()})
                x = (hm < tk[c]).astype(float)
                rej = x if rej is None else rej + x
            r = gap_row({**tag, "mitigation": f"d_k{k}", "metric": f"share of users rejected (median of {k} windows)"}, rej / len(cs), gk)
            for name, bd in (("A6", b6), ("A4", A4)):
                rg = np.random.default_rng(SEED)
                perm = rg.permutation(len(bd))
                ng = len(bd) // k
                grp = perm[: ng * k].reshape(ng, k)
                acc = np.zeros(ng)
                for c in cs:
                    acc += (np.median(bd[c].to_numpy()[grp], axis=1) >= tk[c])
                acc /= len(cs)
                W = boot_counts(ng, rg)
                r[f"apcer_{name}"], (r[f"apcer_{name}_lo"], r[f"apcer_{name}_hi"]) = float(acc.mean()), ci((W @ acc) / W.sum(1))
                r[f"n_groups_{name}"] = ng
            rows.append(r)
        log(f"E4 {ds} {det} done")
    E = pd.DataFrame(rows)
    E.to_csv(out / "e4_mitigations.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "e4_user_counts.csv", index=False)
    return E


def sanity(out: Path, H: dict, A6: dict) -> pd.DataFrame:
    rows = []
    for ds, det in CELLS:
        h, b = H[ds], A6[ds]
        for g in ("pd_eval_half", "control"):
            hh = h[h["user_id"].isin(set(b["user_id"]))] if g == "pd_eval_half" else h[h["group"] == "control"]
            auc = np.mean([roc_auc_score(np.r_[np.ones(len(hh)), np.zeros(len(b))], np.r_[hh[c], b[c]]) for c in cols(h, det)])
            rows.append({"dataset": ds, "detector": det, "humans": g, "n_human_windows": len(hh), "n_A6_windows": len(b), "auc_humans_vs_A6": auc})
    S = pd.DataFrame(rows)
    S.to_csv(out / "a6_sanity_auc.csv", index=False)
    return S


def figure(out: Path, C: pd.DataFrame, S: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666"})
    col = {"frr_pd": ("#f47230", "-", "FRR PD"), "frr_control": ("#257de0", "-", "FRR control"),
           "apcer_A6": ("#f47230", "--", "APCER A6 (PD mimic)"), "apcer_A4": ("#00b894", "--", "APCER A4 (Aalto imitator)")}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (ds, det) in zip(axes, CELLS):
        c = C[(C["dataset"] == ds) & (C["detector"] == det)]
        c = c[c["delta"] <= 3.0]
        for k, (clr, ls, lab) in col.items():
            ax.plot(c["delta"], c[k] * 100, ls, color=clr, lw=2, label=lab)
        s = S[(S["dataset"] == ds) & (S["detector"] == det) & (S["point"] == "D_eq")]
        if len(s) and np.isfinite(s["delta"].iloc[0]):
            ax.axvline(s["delta"].iloc[0], color="#666666", lw=0.8, ls=":")
            ax.text(s["delta"].iloc[0], 97, " Δ_eq", fontsize=7.5, color="#666666", va="top")
        ax.set_title(f"{'neuroQWERTY' if ds == 'nqmitcsxpd' else 'Tappy'}: {det} (L = 15)", loc="left", fontsize=10)
        ax.set_xlabel("loosening Δ of τ5 (nats)")
    axes[0].set_ylabel("rate (%)")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.text(0.01, 0.01, "Δ_eq: smallest loosening at which PD FRR ≤ control FRR at τ5. Rates averaged over seeds 42–44.", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "e3_tradeoff_L15.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    a = ap.parse_args()
    if hashlib.sha256((REPO / "docs" / "E3_E4_ANALYSIS_PLAN.md").read_bytes()).hexdigest() != PLAN_SHA:
        raise SystemExit("docs/E3_E4_ANALYSIS_PLAN.md does not match its pre-registered SHA-256")
    cp6, e1, out = (OUTPUTS_FAIRNESS / a.mode / x for x in ("cp6", "e1", "e3e4"))
    _check_sidecar(cp6 / "thresholds.json")
    thr = json.loads((cp6 / "thresholds.json").read_text())
    H = {ds: pd.read_parquet(e1 / "scores" / f"{ds}_L{L}.parquet") for ds in ("nqmitcsxpd", "tappy")}
    A6 = {ds: pd.read_parquet(out / "scores" / f"a6_{ds}_L{L}.parquet") for ds in H}
    A4 = pd.read_parquet(out / "scores" / f"a4_test_L{L}.parquet")
    val = pd.read_parquet(cp6 / "scores" / f"aalto_val_orig_L{L}.parquet")
    order = {ds: pd.read_parquet(out / f"window_order_{ds}.parquet") for ds in H}
    S, C = e3(out, H, A6, A4, thr)
    E = e4(out, H, A6, A4, thr, val, order)
    Q = sanity(out, H, A6)
    figure(out, C, S)
    (out / "analysis_meta.json").write_text(json.dumps({"plan_sha256": PLAN_SHA, "B": B, "seed": SEED, "runtime_s": time.time() - T0}, indent=1))
    pd.set_option("display.width", 250)
    print(S[["dataset", "detector", "point", "delta", "frr_pd_rate" if "frr_pd_rate" in S else "pd_rate", "control_rate", "A6_rate", "A4_rate"]].round(3).to_string(index=False))
    print(E[["dataset", "detector", "mitigation", "frr_control", "frr_pd", "gap", "gap_lo", "gap_hi", "apcer_A6", "apcer_A4"]].round(3).to_string(index=False))
    print(Q.round(3).to_string(index=False))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
