#!/usr/bin/env python3
"""E1 (CP7) step B: fairness analysis exactly per docs/E1_ANALYSIS_PLAN.md (pre-registered; hash checked).

    python experiments/e1_analysis.py [--mode full|quick]

Inputs: outputs_fairness/<mode>/e1/scores/ (neuroQWERTY, Tappy; e1_score_targets.py), Aalto val / test window scores
of CP6 (outputs_fairness/<mode>/cp6/scores/, not re-scored), CP6 thresholds (SHA-256 sidecar checked).
Outputs: outputs_fairness/<mode>/e1/ tables (CSV / JSON) and figures (PNG).

Metric: user-averaged window FRR (per-user share of windows with score < tau, D4 variants averaged over the 3 seeds
with their own tau; mean over users). CIs: 1,000 user-cluster bootstrap replicates, users drawn with replacement
within each group, draws from numpy default_rng(42) once per cell, shared by every detector / tau of the cell.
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

from adapters import aalto  # noqa: E402
from adapters.thms import _check_sidecar, thresholds_from_val  # noqa: E402
from core.demographics import age_band  # noqa: E402

PLAN_SHA = "7bcac7dae8e781c355305453b8f65e587f4de6de9a52c2378e8cff4cd298e584"
B, SEED, K = 1000, 42, 5
TAUS = ("tau5", "tau10")
WEAK = {"D6-gauss-hand", "D6-hist-hand"}
DETS = {"nqmitcsxpd": ("D4", "D4-hand", "D4-nokey", "D6-gauss", "D6-hist"),
        "tappy": ("D4-hand", "D4-nokey", "D6-gauss-hand", "D6-hist-hand"),
        "aalto": ("D1", "D4", "D4-nokey", "D4-hand", "D6-gauss", "D6-hist", "D6-gauss-hand", "D6-hist-hand")}
LS = {"nqmitcsxpd": ("10", "15", "25", "47"), "tappy": ("10", "15", "25"), "aalto": ("10", "15", "25", "47")}
AGE_GROUPS = ("10-19", "20-29", "30-39", "40-49", "50+", "60+")
PRIMARY = {("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand"), ("aalto", "D4")}
H3_PAIRS = {"nqmitcsxpd": ("D4", ("D6-gauss", "D6-hist")), "tappy": ("D4-hand", ("D6-gauss-hand", "D6-hist-hand")),
            "aalto": ("D4", ("D6-gauss", "D6-hist"))}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:5.0f}s] {msg}", flush=True)


def ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    a = (1 - level) / 2 * 100
    return (float(np.percentile(x, a)), float(np.percentile(x, 100 - a))) if len(x) else (np.nan, np.nan)


def cols_of(df: pd.DataFrame, det: str) -> list[str]:
    c = [x for x in df.columns if x.split("/seed")[0] == det]
    if not c:
        raise KeyError(det)
    return c


def tau_of(thr: dict, L: str, col: str, key: str) -> float:
    return thr["D1"]["full"][key] if L == "full" else thr[L][col][key]


def user_frr(df: pd.DataFrame, det: str, L: str, thr: dict, key: str) -> pd.Series:
    """Per-user FRR (share of windows rejected), averaged over seeds."""
    per = [(df[c] < tau_of(thr, L, c, key)).groupby(df["user_id"]).mean() for c in cols_of(df, det)]
    return sum(per) / len(per)


class Draws:
    """Bootstrap index draws per cell: rng(42) per cell, groups drawn in the given order."""

    def __init__(self, groups: dict[str, np.ndarray]):
        rng = np.random.default_rng(SEED)
        self.users = {g: np.asarray(u) for g, u in groups.items()}
        self.idx = {g: rng.integers(0, len(u), size=(B, len(u))) for g, u in self.users.items()}

    def stat(self, g: str, per_user: pd.Series) -> tuple[float, np.ndarray]:
        v = per_user.reindex(self.users[g]).to_numpy(dtype="float64")
        return float(v.mean()), v[self.idx[g]].mean(axis=1)


def compare(row: dict, dr_ref: Draws, g_ref: str, dr_tgt: Draws, g_tgt: str, ref_u: pd.Series, tgt_u: pd.Series):
    """Group FRRs, difference, ratio with CIs; returns (row, difference replicates)."""
    fr, br = dr_ref.stat(g_ref, ref_u)
    ft, bt = dr_tgt.stat(g_tgt, tgt_u)
    with np.errstate(divide="ignore", invalid="ignore"):
        rat = np.where(br > 0, bt / br, np.nan)
    d = bt - br
    row.update({"ref_group": g_ref, "target_group": g_tgt, "n_ref": len(dr_ref.users[g_ref]), "n_target": len(dr_tgt.users[g_tgt]),
                "frr_ref": fr, "frr_ref_lo": ci(br)[0], "frr_ref_hi": ci(br)[1],
                "frr_target": ft, "frr_target_lo": ci(bt)[0], "frr_target_hi": ci(bt)[1],
                "diff": ft - fr, "diff_lo": ci(d)[0], "diff_hi": ci(d)[1],
                "ratio": ft / fr if fr > 0 else np.nan, "ratio_lo": ci(rat)[0], "ratio_hi": ci(rat)[1],
                "ratio_undefined_reps": int(np.isnan(rat).sum())})
    return row, d


def k5_scores(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """k = 5 windows per user (users with >= 5), drawn with rng(42), users in sorted id order; median per user."""
    rng = np.random.default_rng(SEED)
    pos = df.groupby("user_id").indices
    keep = []
    for u in sorted(pos):
        ix = pos[u]
        if len(ix) >= K:
            keep.append(np.sort(rng.choice(ix, K, replace=False)))
    sub = df.iloc[np.concatenate(keep)] if keep else df.iloc[:0]
    return sub.groupby("user_id")[cols].median()


# ---------------------------------------------------------------------------------------------------------- load
def load(mode: str):
    cp6, e1 = OUTPUTS_FAIRNESS / mode / "cp6", OUTPUTS_FAIRNESS / mode / "e1"
    _check_sidecar(cp6 / "thresholds.json")
    thr = json.loads((cp6 / "thresholds.json").read_text())
    data: dict[tuple[str, str], pd.DataFrame] = {}
    val: dict[str, pd.DataFrame] = {}
    for ds in ("nqmitcsxpd", "tappy"):
        for L in LS[ds]:
            data[(ds, L)] = pd.read_parquet(e1 / "scores" / f"{ds}_L{L}.parquet")
    users = aalto.load_users(mode)
    b = dict(zip(users["user_id"].astype(int), age_band(users["age"]).to_numpy()))
    b50 = dict(zip(users["user_id"].astype(int), age_band(users["age"], merge_50plus=True).to_numpy()))
    for L in LS["aalto"]:
        data[("aalto", L)] = pd.read_parquet(cp6 / "scores" / f"aalto_test_orig_L{L}.parquet")
        val[L] = pd.read_parquet(cp6 / "scores" / f"aalto_val_orig_L{L}.parquet")
    d1 = pd.read_parquet(cp6 / "scores" / "aalto_test_D1_full.parquet").rename(columns={"session_id": "window_id", "D1_orig": "D1"})
    data[("aalto", "full")] = d1[["window_id", "user_id", "D1"]]
    v1 = pd.read_parquet(cp6 / "scores" / "aalto_val_D1_full.parquet").rename(columns={"session_id": "window_id", "D1_orig": "D1"})
    val["full"] = v1[["window_id", "user_id", "D1"]]
    for (ds, L), df in data.items():
        if ds == "aalto":
            uid = df["user_id"].astype(int)
            df["group"] = uid.map(b).astype(object)
            df["group50"] = uid.map(b50).astype(object)
    return thr, data, val


def groups_of(ds: str, df: pd.DataFrame) -> dict[str, np.ndarray]:
    if ds != "aalto":
        return {g: np.sort(df.loc[df["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
    out = {}
    for g in AGE_GROUPS:
        col = "group50" if g == "50+" else "group"
        out[g] = np.sort(df.loc[df[col] == g, "user_id"].unique())
    out["all"] = np.sort(df["user_id"].unique())
    return out


def det_L(ds: str, det: str) -> tuple[str, ...]:
    return ("full",) if det == "D1" else LS[ds]


# ---------------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    a = ap.parse_args()
    if hashlib.sha256((REPO / "docs" / "E1_ANALYSIS_PLAN.md").read_bytes()).hexdigest() != PLAN_SHA:
        raise SystemExit("docs/E1_ANALYSIS_PLAN.md does not match its pre-registered SHA-256")
    out = OUTPUTS_FAIRNESS / a.mode / "e1"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    thr, data, val = load(a.mode)
    log("loaded scores + thresholds")

    draws: dict[tuple[str, str], Draws] = {}
    for (ds, L), df in data.items():
        draws[(ds, L)] = Draws(groups_of(ds, df))
    rows, grp_rows, reps = [], [], {}
    uf: dict[tuple, pd.Series] = {}
    # ---- main comparisons (window metric) -----------------------------------------------------------------------
    for ds in ("nqmitcsxpd", "tappy", "aalto"):
        for det in DETS[ds]:
            for L in det_L(ds, det):
                df, dr = data[(ds, L)], draws[(ds, L)]
                for key in TAUS:
                    u = user_frr(df, det, L, thr, key)
                    uf[(ds, det, L, key)] = u
                    for g, us in dr.users.items():
                        f, bt = dr.stat(g, u)
                        grp_rows.append({"dataset": ds, "detector": det, "L": L, "tau": key, "group": g, "n_users": len(us),
                                         "n_windows": int(df["user_id"].isin(us).sum()), "frr": f, "lo": ci(bt)[0], "hi": ci(bt)[1]})
                    pairs = [("control", "pd")] if ds != "aalto" else [("20-29", g) for g in ("10-19", "30-39", "40-49", "50+", "60+")]
                    for gr, gt in pairs:
                        base = {"analysis": "group", "dataset": ds, "detector": det, "role": "weak baseline" if det in WEAK else "main",
                                "L": L, "tau": key, "metric": "user-avg window FRR",
                                "primary": key == "tau5" and L == "15" and (ds, det) in PRIMARY and gt in ("pd", "50+"),
                                "exploratory": gt == "60+"}
                        r, d = compare(base, dr, gr, dr, gt, u, u)
                        if r["primary"]:
                            r["diff_lo_bonf"], r["diff_hi_bonf"] = ci(d, 1 - 0.05 / 4)
                        reps[(ds, det, L, key, gt)] = d
                        rows.append(r)
    log(f"group comparisons: {len(rows)} rows")
    # ---- H3: difference in differences ---------------------------------------------------------------------------
    h3 = []
    for ds, (strong, weaks) in H3_PAIRS.items():
        gt = "50+" if ds == "aalto" else "pd"
        for weak in weaks:
            for L in LS[ds]:
                for key in TAUS:
                    ds_ = reps[(ds, strong, L, key, gt)] - reps[(ds, weak, L, key, gt)]
                    r_s = next(r for r in rows if (r["dataset"], r["detector"], r["L"], r["tau"], r["target_group"]) == (ds, strong, L, key, gt))
                    r_w = next(r for r in rows if (r["dataset"], r["detector"], r["L"], r["tau"], r["target_group"]) == (ds, weak, L, key, gt))
                    lo, hi = ci(ds_)
                    h3.append({"dataset": ds, "strong": strong, "weak": weak, "L": L, "tau": key, "contrast": f"{gt} - {r_s['ref_group']}",
                               "disparity_strong": r_s["diff"], "disparity_weak": r_w["diff"], "did": r_s["diff"] - r_w["diff"],
                               "did_lo": lo, "did_hi": hi,
                               "prespecified_h3_cell": L == "15" and key == "tau5" and weak in ("D6-gauss", "D6-gauss-hand")})
    pd.DataFrame(h3).to_csv(out / "h3_did.csv", index=False)
    # ---- domain shift ------------------------------------------------------------------------------------------------
    for ds in ("nqmitcsxpd", "tappy"):
        for det in DETS[ds]:
            for L in LS[ds]:
                for key in TAUS:
                    refs = [("20-29",)] + ([("50+",)] if ds == "tappy" else [])
                    for (gref,) in refs:
                        base = {"analysis": "domain shift", "dataset": f"{ds} control vs aalto", "detector": det,
                                "role": "weak baseline" if det in WEAK else "main", "L": L, "tau": key, "metric": "user-avg window FRR",
                                "primary": False, "exploratory": False}
                        r, _ = compare(base, draws[("aalto", L)], gref, draws[(ds, L)], "control",
                                       uf[("aalto", det, L, key)], uf[(ds, det, L, key)])
                        rows.append(r)
    # ---- k = 5 user decision -----------------------------------------------------------------------------------------
    k5_counts = []
    for ds in ("nqmitcsxpd", "tappy", "aalto"):
        for L in sorted({L for det in DETS[ds] for L in det_L(ds, det)}):
            df = data[(ds, L)]
            dets = [d for d in DETS[ds] if L in det_L(ds, d)]
            cols = [c for d in dets for c in cols_of(df, d)]
            ks = k5_scores(df, cols)
            vk = k5_scores(val[L], cols)
            gmap = df.groupby("user_id")["group"].first()
            g50 = df.groupby("user_id")["group50"].first() if ds == "aalto" else None
            kg = {}
            for g in (("control", "pd") if ds != "aalto" else AGE_GROUPS):
                m = (g50 if g == "50+" else gmap).reindex(ks.index) == g
                kg[g] = np.sort(ks.index[m.to_numpy()])
                tot = int(((g50 if g == "50+" else gmap) == g).sum())
                k5_counts.append({"dataset": ds, "L": L, "group": g, "users_in_cell": tot, "users_k5": len(kg[g]), "excluded_lt5": tot - len(kg[g])})
            dr = Draws(kg)
            for det in dets:
                for key in TAUS:
                    per = []
                    for c in cols_of(df, det):
                        tau = thresholds_from_val(vk[c].to_numpy())[key]
                        per.append((ks[c] < tau).astype(float))
                    u = sum(per) / len(per)
                    pairs = [("control", "pd")] if ds != "aalto" else [("20-29", g) for g in ("10-19", "30-39", "40-49", "50+", "60+")]
                    for gr, gt in pairs:
                        base = {"analysis": "k5 user decision", "dataset": ds, "detector": det, "role": "weak baseline" if det in WEAK else "main",
                                "L": L, "tau": key, "metric": "share of users rejected (k=5 median)", "primary": False, "exploratory": gt == "60+"}
                        r, _ = compare(base, dr, gr, dr, gt, u, u)
                        rows.append(r)
    pd.DataFrame(k5_counts).to_csv(out / "k5_counts.csv", index=False)
    log("k5 done")
    # ---- Tappy clock split -----------------------------------------------------------------------------------------
    clk = pd.read_csv(out / "tappy_clock.csv", dtype={"user_id": str}).set_index("user_id")
    clock_share = []
    for L in ("all",) + LS["tappy"]:
        us = clk if L == "all" else clk.loc[clk.index.isin(data[("tappy", L)]["user_id"].unique())]
        tab = pd.crosstab(us["group"], us["clock"]).reindex(index=["control", "pd"], columns=["coarse", "fine"], fill_value=0)
        _, p = stats.fisher_exact(tab.to_numpy())
        clock_share.append({"users": "all labelled" if L == "all" else f"in L={L} cell", "control_coarse": int(tab.loc["control", "coarse"]),
                            "control_n": int(tab.loc["control"].sum()), "pd_coarse": int(tab.loc["pd", "coarse"]), "pd_n": int(tab.loc["pd"].sum()),
                            "control_coarse_share": tab.loc["control", "coarse"] / tab.loc["control"].sum(),
                            "pd_coarse_share": tab.loc["pd", "coarse"] / tab.loc["pd"].sum(), "fisher_p": p})
    pd.DataFrame(clock_share).to_csv(out / "tappy_clock_share.csv", index=False)
    for L in LS["tappy"]:
        df = data[("tappy", L)]
        for ctype in ("coarse", "fine"):
            sub = df[df["user_id"].map(clk["clock"]) == ctype]
            dr = Draws({g: np.sort(sub.loc[sub["group"] == g, "user_id"].unique()) for g in ("control", "pd")})
            for det in DETS["tappy"]:
                for key in TAUS:
                    u = uf[("tappy", det, L, key)]
                    base = {"analysis": f"clock={ctype}", "dataset": "tappy", "detector": det, "role": "weak baseline" if det in WEAK else "main",
                            "L": L, "tau": key, "metric": "user-avg window FRR", "primary": False, "exploratory": False}
                    r, _ = compare(base, dr, "control", dr, "pd", u, u)
                    rows.append(r)
    # ---- UPDRS-III ----------------------------------------------------------------------------------------------------
    nqu = pd.read_parquet(REPO / "outputs_repro" / "cp4" / "nqmitcsxpd_users.parquet").set_index("user_id")
    updrs = []
    for det in ("D4", "D4-hand"):
        for L in LS["nqmitcsxpd"]:
            for key in TAUS:
                u = uf[("nqmitcsxpd", det, L, key)]
                pdu = [x for x in draws[("nqmitcsxpd", L)].users["pd"] if np.isfinite(nqu.loc[x, "updrs3"])]
                x, y = u.reindex(pdu).to_numpy(), nqu.loc[pdu, "updrs3"].to_numpy(dtype=float)
                rho, p = stats.spearmanr(x, y)
                rng = np.random.default_rng(SEED)
                bs = []
                for _ in range(B):
                    i = rng.integers(0, len(x), len(x))
                    bs.append(stats.spearmanr(x[i], y[i])[0])
                lo, hi = ci(np.array(bs, dtype=float))
                updrs.append({"detector": det, "L": L, "tau": key, "n_pd_users": len(pdu), "spearman_rho": rho, "rho_lo": lo, "rho_hi": hi,
                              "p_asymptotic": p, "prespecified_cell": L == "15" and key == "tau5"})
    pd.DataFrame(updrs).to_csv(out / "updrs_spearman.csv", index=False)
    # ---- security vs usability ------------------------------------------------------------------------------------------
    sec = []
    for det in ("D4", "D4-nokey", "D4-hand"):
        for L in LS["aalto"]:
            df, dr = data[("aalto", L)], draws[("aalto", L)]
            for key in ("apcer1_A4", "apcer1_A5b", "tau5"):
                u = user_frr(df, det, L, thr, key)
                f, bt = dr.stat("all", u)
                wf = np.mean([np.mean(df[c] < thr[L][c][key]) for c in cols_of(df, det)])
                sec.append({"detector": det, "L": L, "threshold": key, "n_users": len(dr.users["all"]), "user_avg_frr": f,
                            "lo": ci(bt)[0], "hi": ci(bt)[1], "window_frr": wf})
    pd.DataFrame(sec).to_csv(out / "security_vs_usability.csv", index=False)
    # ---- write -------------------------------------------------------------------------------------------------------
    R = pd.DataFrame(rows)
    R.to_csv(out / "e1_results.csv", index=False)
    G = pd.DataFrame(grp_rows)
    G.to_csv(out / "e1_group_frr.csv", index=False)
    R[R["primary"]].to_csv(out / "e1_primary.csv", index=False)
    figures(out, G, uf, nqu, draws)
    (out / "analysis_meta.json").write_text(json.dumps({"plan_sha256": PLAN_SHA, "B": B, "seed": SEED, "k": K, "runtime_s": time.time() - T0}, indent=1))
    pd.set_option("display.width", 250)
    show = ["dataset", "detector", "L", "tau", "n_ref", "n_target", "frr_ref", "frr_target", "diff", "diff_lo", "diff_hi", "diff_lo_bonf", "diff_hi_bonf", "ratio", "ratio_lo", "ratio_hi"]
    print(R[R["primary"]][show].round(4).to_string(index=False))
    log(f"done -> {out}")


# ---------------------------------------------------------------------------------------------------------- figures
BLUE, ORANGE, GREY, TEXT = "#257de0", "#f47230", "#666666", "#191919"


def figures(out: Path, G: pd.DataFrame, uf: dict, nqu: pd.DataFrame, draws: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                         "axes.labelcolor": TEXT, "xtick.color": GREY, "ytick.color": GREY, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
    sel = G[(G["tau"] == "tau5") & (G["L"].isin(["15", "full"]))]
    panels = [("nqmitcsxpd", "neuroQWERTY", ("control", "pd")), ("tappy", "Tappy", ("control", "pd")),
              ("aalto", "Aalto test (age bands)", ("10-19", "20-29", "30-39", "40-49", "50+"))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, gridspec_kw={"width_ratios": [5, 4, 8]})
    for ax, (ds, title, groups) in zip(axes, panels):
        dets = [d for d in DETS[ds] if d != "D1"] + (["D1"] if ds == "aalto" else [])
        for i, det in enumerate(dets):
            for j, g in enumerate(groups):
                r = sel[(sel["dataset"] == ds) & (sel["detector"] == det) & (sel["group"] == g)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = i + (j - (len(groups) - 1) / 2) * (0.8 / len(groups))
                col = (BLUE if g == "control" else ORANGE) if ds != "aalto" else plt.cm.Blues(0.35 + 0.15 * j)
                ax.errorbar(x, r["frr"] * 100, yerr=[[100 * (r["frr"] - r["lo"])], [100 * (r["hi"] - r["frr"])]], fmt="o", ms=5,
                            color=col, ecolor=col, elinewidth=1.5, capsize=0, label=g if i == 0 else None)
        ax.axhline(5, color=GREY, lw=0.8, ls="--")
        ax.set_xticks(range(len(dets)))
        ax.set_xticklabels([d.replace("-hand", "\n-hand") + ("\n(weak)" if d in WEAK else "") + ("\nfull sent." if d == "D1" else "") for d in dets], rotation=0, fontsize=7.5)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("user-averaged window FRR (%) at τ5, L = 15")
    fig.text(0.01, 0.01, "Points: group FRR; bars: 95 % user-cluster bootstrap CI. Dashed: 5 % (Aalto validation target). "
             "60+ omitted (exploratory, n = 20).", fontsize=7, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "figures" / "frr_by_group_L15_tau5.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, det in zip(axes, ("D4", "D4-hand")):
        u = uf[("nqmitcsxpd", det, "15", "tau5")]
        pdu = [x for x in draws[("nqmitcsxpd", "15")].users["pd"] if np.isfinite(nqu.loc[x, "updrs3"])]
        ax.scatter(nqu.loc[pdu, "updrs3"], u.reindex(pdu) * 100, s=28, color=ORANGE, edgecolor="white", linewidth=1)
        rho = stats.spearmanr(u.reindex(pdu), nqu.loc[pdu, "updrs3"])[0]
        ax.set_title(f"neuroQWERTY PD, {det} (Spearman ρ = {rho:.2f}, n = {len(pdu)})", fontsize=9, loc="left", color=TEXT)
        ax.set_xlabel("UPDRS-III")
    axes[0].set_ylabel("per-user window FRR (%) at τ5, L = 15")
    fig.tight_layout()
    fig.savefig(out / "figures" / "frr_vs_updrs3.png", dpi=200)
    plt.close(fig)

    curves = [("nqmitcsxpd", "neuroQWERTY", ("D4", "D4-hand", "D4-nokey", "D6-gauss"), ("control", "pd")),
              ("tappy", "Tappy", ("D4-hand", "D4-nokey", "D6-gauss-hand"), ("control", "pd")),
              ("aalto", "Aalto test", ("D4", "D4-hand", "D4-nokey", "D6-gauss"), ("20-29", "50+"))]
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.5), sharey=True)
    for r_i, (ds, title, dets, groups) in enumerate(curves):
        for c_i in range(4):
            ax = axes[r_i, c_i]
            if c_i >= len(dets):
                ax.axis("off")
                continue
            det = dets[c_i]
            for g, col in zip(groups, (BLUE, ORANGE)):
                s = G[(G["dataset"] == ds) & (G["detector"] == det) & (G["group"] == g) & (G["tau"] == "tau5") & (G["L"] != "full")]
                s = s.assign(Ln=s["L"].astype(int)).sort_values("Ln")
                ax.fill_between(s["Ln"], s["lo"] * 100, s["hi"] * 100, color=col, alpha=0.15, lw=0)
                ax.plot(s["Ln"], s["frr"] * 100, "-o", color=col, lw=2, ms=5, label=g)
            ax.axhline(5, color=GREY, lw=0.8, ls="--")
            ax.set_xticks([10, 15, 25, 47])
            ax.set_title(f"{title}: {det}" + (" (weak)" if det in WEAK else ""), fontsize=9, loc="left", color=TEXT)
            if ds == "tappy":
                ax.text(47, 2, "L = 47 not evaluated\n(< 20 users / group)", ha="right", fontsize=7, color=GREY)
            if c_i == 0:
                ax.set_ylabel("user-avg window FRR (%) at τ5")
            if r_i == 2:
                ax.set_xlabel("window length L (keys)")
            ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "figures" / "frr_vs_L_tau5.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
