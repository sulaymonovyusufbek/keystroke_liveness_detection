#!/usr/bin/env python3
"""CP9: paper results package (figures, LaTeX tables, Methods notes). No new analyses: every number is read from the
saved E1 / E3 / E4 / CP2 / CP4 / CP5 / CP6 outputs.

    python experiments/cp9_paper_package.py [--mode full]

Writes results/paper/ (git-ignored: unpublished paper material; backed up by scripts/backup_artifacts.sh):
  fig1_frr_by_group.{pdf,png}  fig2_frr_vs_updrs3.{pdf,png}  fig3_frr_vs_L.{pdf,png}  fig4_e3_tradeoff.{pdf,png}
  fig5_e4_mitigations.{pdf,png}  tables/*.tex (booktabs)  METHODS_NOTES.md
Figures: 300 dpi, Okabe-Ito-like validated categorical slots (blue / orange / aqua) + markers, DejaVu Sans, 8 pt,
TrueType fonts in PDFs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from core.paths import OUTPUTS_FAIRNESS, OUTPUTS_REPRO, load_yaml  # noqa: E402

BLUE, ORANGE, AQUA, GREY, TEXT = "#257de0", "#f47230", "#00b894", "#666666", "#191919"
DSN = {"nqmitcsxpd": "neuroQWERTY", "tappy": "Tappy", "aalto": "Aalto test"}
WEAK = {"D6-gauss-hand", "D6-hist-hand"}
LS = ("10", "15", "25", "47")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pct(x: float, d: int = 1) -> str:
    return "--" if pd.isna(x) else f"{100 * x:.{d}f}"


def pp_ci(m, lo, hi, d: int = 1) -> str:
    return "--" if pd.isna(m) else f"{100 * m:+.{d}f} [{100 * lo:+.{d}f}, {100 * hi:+.{d}f}]"


def rate_ci(m, lo, hi, d: int = 1) -> str:
    return "--" if pd.isna(m) else f"{100 * m:.{d}f} [{100 * lo:.{d}f}, {100 * hi:.{d}f}]"


TEX_UNI = (("Δ\\_eq", r"$\Delta_{eq}$"), ("Δ\\_5", r"$\Delta_5$"), ("τ5", r"$\tau_5$"), ("τ10", r"$\tau_{10}$"), ("Δ", r"$\Delta$"),
           ("ρ", r"$\rho$"), ("−", r"$-$"), ("≤", r"$\le$"), ("±", r"$\pm$"), ("†", r"\dag{}"), ("×", r"$\times$"), ("–", "--"))


def tex_escape(s: str) -> str:
    s = str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#")
    for a, b in TEX_UNI:
        s = s.replace(a, b)
    return s


def write_table(path: Path, df: pd.DataFrame, caption: str, label: str, align: str | None = None, note: str = "", wide: bool = False,
                long: bool = False) -> None:
    """booktabs table; wide = table* (two columns); long = longtable (needs \\usepackage{longtable})."""
    align = align or "l" * len(df.columns)
    head = " & ".join(tex_escape(c) for c in df.columns) + r" \\"
    if long:
        lines = [r"\begin{small}", rf"\begin{{longtable}}{{{align}}}", rf"\caption{{{caption}}}\label{{{label}}} \\", r"\toprule", head, r"\midrule",
                 r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
        for _, r in df.iterrows():
            lines.append(" & ".join(tex_escape(v) for v in r.to_list()) + r" \\")
        lines.append(r"\end{longtable}")
        if note:
            lines.append(rf"{{\footnotesize {tex_escape(note)}}}")
        lines.append(r"\end{small}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    env = "table*" if wide else "table"
    lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", head, r"\midrule"]
    prev = None
    for _, r in df.iterrows():
        first = str(r.iloc[0])
        if prev is not None and first != prev and first != "":
            lines.append(r"\addlinespace")
        prev = first if first else prev
        lines.append(" & ".join(tex_escape(v) for v in r.to_list()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip", rf"\parbox{{\linewidth}}{{\footnotesize {tex_escape(note)}}}"]
    lines.append(rf"\end{{{env}}}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ============================================================================================ figures
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": GREY, "axes.labelcolor": TEXT, "xtick.color": GREY,
                         "ytick.color": GREY, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                         "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
                         "lines.linewidth": 1.5})
    return plt


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")


def fig1(plt, out, G):
    sel = G[(G["tau"] == "tau5") & (G["L"].isin(["15", "full"]))]
    panels = [("nqmitcsxpd", ("D4", "D4-hand", "D4-nokey", "D6-gauss", "D6-hist"), ("control", "pd")),
              ("tappy", ("D4-hand", "D4-nokey", "D6-gauss-hand", "D6-hist-hand"), ("control", "pd")),
              ("aalto", ("D4", "D4-hand", "D4-nokey", "D6-gauss", "D6-hist", "D1"), ("10-19", "20-29", "30-39", "40-49", "50+"))]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [5, 4, 7]})
    shades = ["#a9cdf4", "#6aa8ec", BLUE, "#1858a6", "#0b2f5e"]
    markers = ["o", "s", "D", "^", "v"]
    for ax, (ds, dets, groups) in zip(axes, panels):
        for i, det in enumerate(dets):
            for j, g in enumerate(groups):
                r = sel[(sel["dataset"] == ds) & (sel["detector"] == det) & (sel["group"] == g)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = i + (j - (len(groups) - 1) / 2) * (0.75 / len(groups))
                if ds == "aalto":
                    c, m = shades[j], markers[j]
                else:
                    c, m = (BLUE, "o") if g == "control" else (ORANGE, "s")
                ax.errorbar(x, 100 * r["frr"], yerr=[[100 * (r["frr"] - r["lo"])], [100 * (r["hi"] - r["frr"])]], fmt=m, ms=3.5,
                            color=c, ecolor=c, elinewidth=1, capsize=0, label=(g.upper() if g == "pd" else g) if i == 0 else None)
        ax.axhline(5, color=GREY, lw=0.6, ls="--")
        ax.set_xticks(range(len(dets)))
        ax.set_xticklabels([d.replace("-", "\n-") + ("\n(weak)" if d in WEAK else "") + ("\n(sent.)" if d == "D1" else "") for d in dets], fontsize=6.5)
        ax.set_title(DSN[ds] + (" (age bands)" if ds == "aalto" else ""), loc="left")
        ax.legend(frameon=False, loc="upper left", ncol=1 if ds != "aalto" else 2, handletextpad=0.2)
        if ds == "aalto":
            ax.set_ylim(0, 12)
    axes[0].set_ylabel("user-averaged window FRR (%)")
    fig.tight_layout()
    save(fig, out, "fig1_frr_by_group")
    plt.close(fig)


def fig2(plt, out, e1dir, thr):
    from scipy import stats
    nqu = pd.read_parquet(REPO / "outputs_repro" / "cp4" / "nqmitcsxpd_users.parquet").set_index("user_id")
    h = pd.read_parquet(e1dir / "scores" / "nqmitcsxpd_L15.parquet")
    U = pd.read_csv(e1dir / "updrs_spearman.csv", dtype={"L": str})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, det in zip(axes, ("D4", "D4-hand")):
        cs = [c for c in h.columns if c.split("/seed")[0] == det]
        u = sum((h[c] < thr["15"][c]["tau5"]).groupby(h["user_id"]).mean() for c in cs) / len(cs)
        pdu = [x for x in u.index if nqu.loc[x, "group"] == "pd" and np.isfinite(nqu.loc[x, "updrs3"])]
        x, y = nqu.loc[pdu, "updrs3"].to_numpy(float), 100 * u.reindex(pdu).to_numpy()
        ax.scatter(x, y, s=14, color=ORANGE, edgecolor="white", linewidth=0.6, zorder=3)
        rr = U[(U["detector"] == det) & (U["L"] == "15") & (U["tau"] == "tau5")].iloc[0]
        rho = stats.spearmanr(x, y)[0]
        assert abs(rho - rr["spearman_rho"]) < 1e-9
        ax.set_title(f"{det}: Spearman ρ = {rho:.2f} [{rr['rho_lo']:.2f}, {rr['rho_hi']:.2f}], n = {len(pdu)}", loc="left")
        ax.set_xlabel("UPDRS-III")
    axes[0].set_ylabel("per-user window FRR (%)\nneuroQWERTY PD, τ5, L = 15")
    fig.tight_layout()
    save(fig, out, "fig2_frr_vs_updrs3")
    plt.close(fig)


def fig3(plt, out, G):
    rows = [("nqmitcsxpd", ("D4", "D4-hand", "D6-gauss"), ("control", "pd")),
            ("tappy", ("D4-hand", "D4-nokey", "D6-gauss-hand"), ("control", "pd")),
            ("aalto", ("D4", "D4-hand", "D6-gauss"), ("20-29", "50+"))]
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.0), sharex=True)
    for ri, (ds, dets, groups) in enumerate(rows):
        ymax = 0
        for ci_, det in enumerate(dets):
            ax = axes[ri, ci_]
            for g, c, m in zip(groups, (BLUE, ORANGE), ("o", "s")):
                s = G[(G["dataset"] == ds) & (G["detector"] == det) & (G["group"] == g) & (G["tau"] == "tau5") & (G["L"] != "full")]
                s = s.assign(Ln=s["L"].astype(int)).sort_values("Ln")
                ax.fill_between(s["Ln"], 100 * s["lo"], 100 * s["hi"], color=c, alpha=0.15, lw=0)
                ax.plot(s["Ln"], 100 * s["frr"], "-", marker=m, ms=3.5, color=c, label=g.upper() if g == "pd" else g)
                ymax = max(ymax, 100 * s["hi"].max())
            ax.axhline(5, color=GREY, lw=0.6, ls="--")
            ax.set_xticks([10, 15, 25, 47])
            ax.set_title(f"{DSN[ds]}: {det}" + (" (weak)" if det in WEAK else ""), loc="left")
            if ds == "tappy":
                ax.text(46, 1, "L = 47 n.e.", ha="right", fontsize=6, color=GREY)
            if ci_ == 0:
                ax.set_ylabel("user-avg window FRR (%)")
                ax.legend(frameon=False, loc="upper left")
            if ri == 2:
                ax.set_xlabel("window length L (keys)")
        for ax in axes[ri]:
            ax.set_ylim(0, max(10, ymax * 1.08))
    fig.tight_layout()
    save(fig, out, "fig3_frr_vs_L")
    plt.close(fig)


def fig4(plt, out, C, S):
    cells = (("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand"))
    spec = [("frr_pd", ORANGE, "-", "FRR PD"), ("frr_control", BLUE, "-", "FRR control"),
            ("apcer_A6", ORANGE, "--", "APCER A6 (PD mimic)"), ("apcer_A4", AQUA, ":", "APCER A4 (Aalto imitator)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, (ds, det) in zip(axes, cells):
        c = C[(C["dataset"] == ds) & (C["detector"] == det) & (C["delta"] <= 2.0)]
        for k, col, ls, lab in spec:
            ax.plot(c["delta"], 100 * c[k], ls, color=col, label=lab, lw=1.6 if ls != ":" else 1.9)
        s = S[(S["dataset"] == ds) & (S["detector"] == det) & (S["point"] == "D_eq")].iloc[0]
        ax.axvline(s["delta"], color=GREY, lw=0.6, ls="-.")
        ax.text(s["delta"] + 0.03, 50, "Δ_eq", fontsize=6.5, color=GREY, rotation=90, va="center")
        ax.set_title(f"{DSN[ds]}: {det}", loc="left")
        ax.set_xlabel("loosening Δ of τ5 (nats)")
    axes[0].set_ylabel("rate (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, out, "fig4_e3_tradeoff")
    plt.close(fig)


SHORT = {"a_global_tau5": "a", "b_per_user_enroll5": "b", "c_population_tau5": "c", "d_k5": "d5", "d_k10": "d10"}
OFFS = {("nqmitcsxpd", "d5"): (5, -9), ("nqmitcsxpd", "d10"): (5, 3), ("nqmitcsxpd", "b"): (5, 4), ("nqmitcsxpd", "X2-5"): (5, -9),
        ("nqmitcsxpd", "X2-10"): (-22, 4), ("nqmitcsxpd", "X1"): (5, 2), ("nqmitcsxpd", "c"): (-9, 4),
        ("tappy", "d10"): (-15, 4), ("tappy", "d5"): (5, -9), ("tappy", "b"): (-9, -10), ("tappy", "X1"): (5, 4), ("tappy", "a"): (5, 3),
        ("tappy", "X2-5"): (5, 4), ("tappy", "X2-10"): (5, -9), ("tappy", "c"): (5, 3)}
MIT_LAB = {"a_global_tau5": "(a) global τ5", "b_per_user_enroll5": "(b) per-user", "c_population_tau5": "(c) population τ5",
           "d_k5": "(d) k = 5", "d_k10": "(d) k = 10"}


def fig5(plt, out, E, X):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, (ds, det) in zip(axes, (("nqmitcsxpd", "D4"), ("tappy", "D4-hand"))):
        e = E[(E["dataset"] == ds) & (E["detector"] == det)]
        x = X[(X["dataset"] == ds) & (X["detector"] == det)]
        for _, r in e.iterrows():
            ax.errorbar(100 * r["apcer_A6"], 100 * r["gap"], xerr=[[100 * (r["apcer_A6"] - r["apcer_A6_lo"])], [100 * (r["apcer_A6_hi"] - r["apcer_A6"])]],
                        yerr=[[100 * (r["gap"] - r["gap_lo"])], [100 * (r["gap_hi"] - r["gap"])]], fmt="o", ms=4.5, color=BLUE, ecolor=BLUE,
                        elinewidth=0.8, capsize=0, zorder=3)
            code = SHORT[r["mitigation"]]
            ax.annotate(code, (100 * r["apcer_A6"], 100 * r["gap"]), xytext=OFFS.get((ds, code), (4, 3)), textcoords="offset points", fontsize=7, color=TEXT, fontweight="bold")
        for _, r in x.iterrows():
            lab = "X1" if r["analysis"].startswith("X1") else ("X2-5" if "k=5" in r["analysis"] else "X2-10")
            ax.errorbar(100 * r["apcer_A6"], 100 * r["gap"], xerr=[[100 * (r["apcer_A6"] - r["apcer_A6_lo"])], [100 * (r["apcer_A6_hi"] - r["apcer_A6"])]],
                        yerr=[[100 * (r["gap"] - r["gap_lo"])], [100 * (r["gap_hi"] - r["gap"])]], fmt="D", ms=4, mfc="white", color=ORANGE,
                        ecolor=ORANGE, elinewidth=0.6, capsize=0, zorder=2, alpha=0.9)
            ax.annotate(lab, (100 * r["apcer_A6"], 100 * r["gap"]), xytext=OFFS.get((ds, lab), (4, -8)), textcoords="offset points", fontsize=6.5, color=ORANGE)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(f"{DSN[ds]}: {det} (L = 15)", loc="left")
        ax.set_xlabel("A6 mimicry-bot acceptance, APCER (%)")
        ax.set_xlim(-3, 105)
    axes[0].set_ylabel("FRR gap PD − control (pp)")
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", label="pre-specified"),
                            Line2D([], [], marker="D", color=ORANGE, mfc="white", ls="", label="exploratory")], frameon=False, loc="upper right")
    fig.text(0.01, -0.10, "a = global τ5; b = per-user calibration (5 enrollment windows); c = population-specific τ5; d5 / d10 = median of 5 / 10 windows;\n"
             "X1 = c with equal weight per control user; X2-5 / X2-10 = b + decision on the next 5 / 10 windows (X = exploratory).", fontsize=6.3, color=GREY)
    fig.text(0.01, -0.02, "Tappy: the Aalto τ5 is loose (A6 APCER 82 % at baseline); its security numbers mainly reflect domain shift.", fontsize=6.3, color=GREY)
    fig.tight_layout()
    save(fig, out, "fig5_e4_mitigations")
    plt.close(fig)


# ============================================================================================ tables
# ============================================================================================ CP10 helpers / robustness tables
def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt_eq(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def apcer_txt(r, name: str) -> str:
    s = rate_ci(r[f"apcer_{name}"], r[f"apcer_{name}_lo"], r[f"apcer_{name}_hi"])
    lo, hi = r.get(f"apcer_{name}_cp_lo", np.nan), r.get(f"apcer_{name}_cp_hi", np.nan)
    if pd.notna(lo):
        s += f"; exact [{100 * lo:.1f}, {100 * hi:.1f}]‡"
    return s


def frr_txt(r, grp: str) -> str:
    """FRR with bootstrap CI; for user-share rows ((d), X2) an observed 0 also gets the exact Clopper-Pearson 95 % interval on
    the number of users (scipy beta quantile, as cp10_robustness.clopper_pearson)."""
    s = rate_ci(r[f"frr_{grp}"], r[f"frr_{grp}_lo"], r[f"frr_{grp}_hi"])
    share = str(r.get("mitigation", r.get("analysis", ""))).startswith(("d_", "X2"))
    if share and r[f"frr_{grp}"] == 0:
        from scipy import stats
        n = int(r[f"n_{grp}"])
        s += f"; exact [0.0, {100 * float(stats.beta.ppf(0.975, 1, n)):.1f}]‡ (0/{n})"
    return s


def iv(lo, hi, kind: str) -> str:
    if pd.isna(lo) or pd.isna(hi):
        return "NA"
    if kind == "rate":
        return f"[{100 * lo:.1f}, {100 * hi:.1f}]"
    if kind == "pp":
        return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"
    if kind == "nats":
        return f"[{lo:.3f}, {hi:.3f}]"
    return f"[{lo:.2f}, {hi:.2f}]"


def est(x, kind: str) -> str:
    if pd.isna(x):
        return "--"
    return {"rate": f"{100 * x:.1f}", "pp": f"{100 * x:+.1f}", "nats": f"{x:.3f}"}.get(kind, f"{x:.2f}")


CONTRAST = {"nqmitcsxpd": "PD − control", "tappy": "PD − control", "aalto": "50+ − 20–29"}
CELLS3 = (("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand"))


def robustness_tables(td: Path, F: Path, C: Path, P: pd.DataFrame, nn) -> None:
    """CP10 (docs/DEVIATIONS_AND_ROBUSTNESS.md): W vs U, BCa, permutation p, A6 descriptives, 1,000 vs 20,000 CIs."""
    P10 = pd.read_csv(C / "e1_primary_robust.csv")
    PM = pd.read_csv(C / "e1_permutation.csv")
    VC = pd.read_csv(C / "val_window_counts.csv", dtype={"L": str}).set_index("L")
    v = VC.loc["15"]
    # E1 robustness
    rows = []
    for (ds, det), e in P10.groupby(["dataset", "detector"], sort=False):
        e = e.assign(_o=e["tau"].map({"tau5": 0, "tau10": 1}) * 2 + e["calibration"].map({"W": 0, "U": 1})).sort_values("_o")
        for _, r in e.iterrows():
            pm = PM[(PM["calibration"] == r["calibration"]) & (PM["dataset"] == ds) & (PM["detector"] == det) & (PM["tau"] == r["tau"])]
            rows.append({"Comparison": f"{DSN[ds]} {det}: {CONTRAST[ds]}", "τ": "τ5" if r["tau"] == "tau5" else "τ10", "Calib.": r["calibration"],
                         "τ (seed 42)": f"{r['tau_seed42']:.3f}", "Difference (pp)": est(r["diff"], "pp"),
                         "95 % percentile": iv(r["diff_lo"], r["diff_hi"], "pp"), "95 % BCa": iv(r["diff_bca_lo"], r["diff_bca_hi"], "pp"),
                         "98.75 % percentile": iv(r["diff_lo_bonf"], r["diff_hi_bonf"], "pp"), "98.75 % BCa": iv(r["diff_bca_lo_bonf"], r["diff_bca_hi_bonf"], "pp"),
                         "p one-sided (Holm)": f"{fmt_p(pm['p_one_sided'].iloc[0])} ({fmt_p(pm['p_holm_one_sided'].iloc[0])})" if len(pm) else "--",
                         "p two-sided": fmt_p(pm["p_two_sided"].iloc[0]) if len(pm) else "--"})
    t = pd.DataFrame(rows)
    t.loc[t["Comparison"].duplicated(), "Comparison"] = ""
    write_table(td / "tab_robust_e1.tex", t, "ROBUSTNESS (CP10): E1 primary comparisons (L = 15) under window-weighted (W, pre-specified) and "
                "user-weighted (U) calibration, with percentile and BCa CIs and permutation p-values.", "tab:robe1", "lllrrrrrrrr",
                f"W: τ = pooled quantile of Aalto validation windows; U: each window weighted 1 / n_windows(user). Aalto validation, L = 15: "
                f"{int(v['n_users']):,} users, {int(v['n_windows']):,} windows; windows per user median {v['median']:.0f} (IQR {v['q25']:.0f}–{v['q75']:.0f}, "
                f"max {int(v['max'])}); the top 1 % of users ({int(v['top1pct_users'])}) hold {100 * v['top1pct_window_share']:.1f} % of windows. "
                "20,000 bootstrap replicates (seed 42); BCa acceleration from a leave-one-user-out jackknife. 98.75 % = Bonferroni for 4 comparisons. "
                "p: Monte Carlo permutation of group labels across users (20,000; p = (1 + #≥) / 20,001), one-sided in the pre-specified direction, "
                "Holm over the 4 comparisons; τ5 only. The pre-specified decision rule (95 % percentile CI above 0) is unchanged.", wide=True)
    # E3 / E4 under W and U
    S = pd.read_csv(C / "e3_robust.csv")
    E = pd.read_csv(C / "e4_robust.csv")
    rows = []
    for ds, det in CELLS3:
        for pt in ("tau5 (D=0)", "D_eq", "D_5"):
            for cal in ("W", "U"):
                r = S[(S["dataset"] == ds) & (S["detector"] == det) & (S["point"] == pt) & (S["calibration"] == cal)].iloc[0]
                rows.append({"Cell": f"{DSN[ds]} {det}", "Point": {"tau5 (D=0)": "E3 τ5", "D_eq": "E3 Δ_eq", "D_5": "E3 Δ_5"}[pt], "Calib.": cal,
                             "Δ (nats) / gap (pp)": "0" if pt.startswith("tau5") else f"{est(r['delta'], 'nats')} {iv(r['delta_lo'], r['delta_hi'], 'nats')}",
                             "FRR PD (%)": f"{est(r['pd_rate'], 'rate')} {iv(r['pd_lo'], r['pd_hi'], 'rate')}",
                             "FRR control (%)": f"{est(r['control_rate'], 'rate')} {iv(r['control_lo'], r['control_hi'], 'rate')}",
                             "APCER A6 (%)": f"{est(r['A6_rate'], 'rate')} {iv(r['A6_lo'], r['A6_hi'], 'rate')}",
                             "APCER A4 (%)": f"{est(r['A4_rate'], 'rate')} {iv(r['A4_lo'], r['A4_hi'], 'rate')}"})
        for m in ("a_global_tau5", "b_per_user_enroll5"):
            for cal in ("W", "U"):
                r = E[(E["dataset"] == ds) & (E["detector"] == det) & (E["mitigation"] == m) & (E["calibration"] == cal)].iloc[0]
                rows.append({"Cell": f"{DSN[ds]} {det}", "Point": "E4 " + MIT_LAB[m], "Calib.": cal,
                             "Δ (nats) / gap (pp)": f"{est(r['gap'], 'pp')} {iv(r['gap_lo'], r['gap_hi'], 'pp')}",
                             "FRR PD (%)": f"{est(r['frr_pd'], 'rate')} {iv(r['frr_pd_lo'], r['frr_pd_hi'], 'rate')}",
                             "FRR control (%)": f"{est(r['frr_control'], 'rate')} {iv(r['frr_control_lo'], r['frr_control_hi'], 'rate')}",
                             "APCER A6 (%)": f"{est(r['apcer_A6'], 'rate')} {iv(r['apcer_A6_lo'], r['apcer_A6_hi'], 'rate')}",
                             "APCER A4 (%)": f"{est(r['apcer_A4'], 'rate')} {iv(r['apcer_A4_lo'], r['apcer_A4_hi'], 'rate')}"})
    t = pd.DataFrame(rows)
    t.loc[t["Cell"].duplicated(), "Cell"] = ""
    write_table(td / "tab_robust_calibration.tex", t, "ROBUSTNESS (CP10): E3 and E4 (a), (b) under window-weighted (W) and user-weighted (U) "
                "calibration on Aalto validation, L = 15 (95 \\% CI, 20,000 replicates).", "tab:robcal", "lllrrrrr",
                "E3 Δ is measured from the respective τ5. E4 (b): the normalised-score τ5 is set with the same rule (U: weight 1 / n evaluated windows "
                "of the validation user). E4 (c) does not use Aalto validation (its user-weighted version is the exploratory X1, Table tab:e4); "
                "E4 (d) uses one score per validation user, so W = U. n users / windows as in Tables tab:e3 and tab:e4.", wide=True)
    # A6 descriptives
    D = pd.read_csv(C / "a6_describe.csv")
    rows = []
    for (ds, st), e in D.groupby(["dataset", "statistic"], sort=False):
        h, b = e[e["group"] != "A6"].iloc[0], e[e["group"] == "A6"].iloc[0]
        rows.append({"Dataset": DSN[ds], "Statistic": "hold–flight r" if st == "hold_flight_r" else "lag-1 autocorr. of press-to-press",
                     "n windows (users)": nn(h["n_users"], h["n_windows"]),
                     "Held-out PD: windows": f"{h['median']:+.2f} [{h['q25']:+.2f}, {h['q75']:+.2f}]",
                     "Held-out PD: users": f"{h['user_median']:+.2f} [{h['user_q25']:+.2f}, {h['user_q75']:+.2f}]",
                     "A6: windows": f"{b['median']:+.2f} [{b['q25']:+.2f}, {b['q75']:+.2f}]",
                     "A6: users": f"{b['user_median']:+.2f} [{b['user_q25']:+.2f}, {b['user_q75']:+.2f}]"})
    t = pd.DataFrame(rows)
    t.loc[t["Dataset"].duplicated(), "Dataset"] = ""
    write_table(td / "tab_a6_describe.tex", t, "ROBUSTNESS (CP10): timing dependence in real held-out PD windows vs A6 bot windows (L = 15), "
                "median [IQR].", "tab:a6desc", "lllrrrr",
                "Per window (raw ms): Pearson r of hold_i and flight_i = press-to-press_i − hold_i (14 pairs); Pearson r of consecutive press-to-press "
                "intervals (13 pairs). Windows: over all windows; users: per-user median first, then over users. Held-out PD = evaluation-half PD "
                "users; one A6 window per held-out window (same keys). A6 timings regenerated deterministically (not re-scored).", wide=True)
    # 1,000 (pre-specified) vs 20,000 replicate CIs
    recs = []

    def add(an, row, stt, kind, o, n, oc, nc):
        e_ = n[nc[0]]
        lo0, hi0, lo1, hi1 = o[oc[1]], o[oc[2]], n[nc[1]], n[nc[2]]
        bl, bh = n.get(nc[0].replace("_rate", "") + "_bca_lo", np.nan) if nc[0].endswith("_rate") else n.get(f"{nc[0]}_bca_lo", np.nan), \
            n.get(nc[0].replace("_rate", "") + "_bca_hi", np.nan) if nc[0].endswith("_rate") else n.get(f"{nc[0]}_bca_hi", np.nan)
        recs.append({"Analysis": an, "Row": row, "Statistic": stt, "Estimate": est(e_, kind), "1,000 percentile (pre-spec.)": iv(lo0, hi0, kind),
                     "20,000 percentile": iv(lo1, hi1, kind), "20,000 BCa": iv(bl, bh, kind), "_differs": iv(lo0, hi0, kind) != iv(lo1, hi1, kind),
                     "est": e_, "lo_1000": lo0, "hi_1000": hi0, "lo_20000": lo1, "hi_20000": hi1, "bca_lo_20000": bl, "bca_hi_20000": bh})

    w = P10[(P10["calibration"] == "W") & (P10["tau"] == "tau5")]
    for _, n in w.iterrows():
        o = P[(P["dataset"] == n["dataset"]) & (P["detector"] == n["detector"])].iloc[0]
        for stt, kind in (("frr_ref", "rate"), ("frr_target", "rate"), ("diff", "pp"), ("ratio", "ratio")):
            add("E1 primary", f"{DSN[n['dataset']]} {n['detector']}", stt, kind, o, n, (stt, f"{stt}_lo", f"{stt}_hi"), (stt, f"{stt}_lo", f"{stt}_hi"))
    So = pd.read_csv(F / "e3e4" / "e3_summary.csv")
    for _, n in S[S["calibration"] == "W"].iterrows():
        o = So[(So["dataset"] == n["dataset"]) & (So["detector"] == n["detector"]) & (So["point"] == n["point"])].iloc[0]
        for stt, kind in (("delta", "nats"), ("pd", "rate"), ("control", "rate"), ("A6", "rate"), ("A4", "rate")):
            if stt == "delta" and n["point"].startswith("tau5"):
                continue
            c = (stt if stt == "delta" else f"{stt}_rate", f"{stt}_lo", f"{stt}_hi")
            add("E3", f"{DSN[n['dataset']]} {n['detector']} {n['point']}", stt, kind, o, n, c, c)
    Eo = pd.read_csv(F / "e3e4" / "e4_mitigations.csv")
    Xo = pd.read_csv(F / "e3e4" / "exploratory.csv")
    X = pd.read_csv(C / "exploratory_robust.csv")
    for an, new, old, key in (("E4", E[E["calibration"] == "W"], Eo, "mitigation"), ("E4 exploratory", X, Xo, "analysis")):
        for _, n in new.iterrows():
            o = old[(old["dataset"] == n["dataset"]) & (old["detector"] == n["detector"]) & (old[key] == n[key])].iloc[0]
            for stt, kind in (("frr_pd", "rate"), ("frr_control", "rate"), ("gap", "pp"), ("apcer_A6", "rate"), ("apcer_A4", "rate")):
                add(an, f"{DSN[n['dataset']]} {n['detector']} {n[key]}", stt, kind, o, n, (stt, f"{stt}_lo", f"{stt}_hi"), (stt, f"{stt}_lo", f"{stt}_hi"))
    R = pd.DataFrame(recs)
    R.drop(columns=[c for c in R.columns if c.startswith("_")]).to_csv(td.parent / "ci_comparison.csv", index=False)
    t = R[["Analysis", "Row", "Statistic", "Estimate", "1,000 percentile (pre-spec.)", "20,000 percentile", "20,000 BCa"]].copy()
    t["Row"] = t["Row"].str.replace("_", " ")
    t["Statistic"] = t["Statistic"].str.replace("_", " ")
    for c in ("Analysis", "Row"):
        t.loc[t[c].eq(t[c].shift()), c] = ""
    write_table(td / "tab_ci_comparison.tex", t, "SUPPLEMENTARY. ROBUSTNESS (CP10): pre-specified 1,000-replicate percentile CIs vs 20,000-replicate percentile and "
                "BCa CIs (same seed scheme).", "tab:cicomp", "llllrrr",
                f"{int(R['_differs'].sum())} of {len(R)} intervals differ at printed precision. Rates in %, differences in pp, Δ in nats. "
                "NA: BCa undefined (all replicates on one side of the estimate, e.g. rates of 0). Full precision: ci_comparison.csv.", long=True)


def tables(td: Path, F: Path, R: Path):
    e1, e34, cp6 = F / "e1", F / "e3e4", F / "cp6"
    W = pd.read_csv(cp6 / "window_counts.csv", dtype={"L": str})
    rep = json.loads((REPO / "outputs_repro" / "cp4" / "dataset_report.json").read_text())
    # T1 datasets and counts
    rows = []
    for ds, groups in (("aalto", ("10-19", "20-29", "30-39", "40-49", "50+", "60+", "unknown", "all")), ("nqmitcsxpd", ("control", "pd")), ("tappy", ("control", "pd"))):
        for g in groups:
            w = W[(W["dataset"] == ds) & (W["group"] == g) & (W["split"] == ("test" if ds == "aalto" else "all"))]
            r = {"Dataset": DSN[ds] if g == groups[0] else "", "Group": ("PD" if g == "pd" else g) + (" (expl.)" if g == "60+" else ""),
                 "Users listed": int(w["users_listed"].iloc[0])}
            for L in LS:
                x = w[w["L"] == L]
                r[f"L={L} users / windows"] = (f"{int(x['n_users'].iloc[0])} / {int(x['n_windows'].iloc[0]):,}" + ("" if bool(x["evaluated"].iloc[0]) else " (n.e.)")) if len(x) else "--"
            r["Med. win./user (L=15)"] = f"{w[w['L'] == '15']['windows_per_user_median'].iloc[0]:.0f}"
            rows.append(r)
    v = W[(W["dataset"] == "aalto") & (W["split"] == "val") & (W["group"] == "all")]
    rows.append({"Dataset": "Aalto val (thresholds)", "Group": "all", "Users listed": int(v["users_listed"].iloc[0]),
                 **{f"L={L} users / windows": f"{int(v[v['L'] == L]['n_users'].iloc[0])} / {int(v[v['L'] == L]['n_windows'].iloc[0]):,}" for L in LS},
                 "Med. win./user (L=15)": f"{v[v['L'] == '15']['windows_per_user_median'].iloc[0]:.0f}"})
    write_table(td / "tab_datasets.tex", pd.DataFrame(rows), "Datasets, groups and length-matched windows (exactly L keys, non-overlapping).",
                "tab:datasets", "llr" + "r" * 5, "n.e. = not evaluated (< 20 users per group). Aalto: test split by age band (ages outside 10-90 = unknown); "
                "60+ is part of 50+ and exploratory. Tappy: labelled users only; streams = strictly chained runs.")
    # ------------------------------------------------------------------ CP10 inputs (docs/DEVIATIONS_AND_ROBUSTNESS.md)
    C = F / "cp10"
    WC = W.copy()

    def nw(ds: str, Lx: str, g: str) -> tuple[int, int]:
        x = WC[(WC["dataset"] == ds) & (WC["group"] == g) & (WC["L"] == Lx) & (WC["split"] == ("test" if ds == "aalto" else "all"))]
        return int(x["n_users"].iloc[0]), int(x["n_windows"].iloc[0])

    def nn(u, w) -> str:
        return f"{int(u):,} ({int(w):,})"

    def gname(g: str) -> str:
        return "PD" if g == "pd" else g

    # T2 primary (CP10: 20,000 replicates; pre-specified 1,000-replicate CI kept in a column)
    P = pd.read_csv(e1 / "e1_primary.csv")
    P10 = pd.read_csv(C / "e1_primary_robust.csv")
    PM = pd.read_csv(C / "e1_permutation.csv")
    rows = []
    for _, r in P10[(P10["calibration"] == "W") & (P10["tau"] == "tau5")].iterrows():
        o = P[(P["dataset"] == r["dataset"]) & (P["detector"] == r["detector"])].iloc[0]
        assert abs(o["diff"] - r["diff"]) < 1e-12
        pm = PM[(PM["calibration"] == "W") & (PM["dataset"] == r["dataset"]) & (PM["detector"] == r["detector"])].iloc[0]
        rows.append({"Dataset": DSN[r["dataset"]], "Detector": r["detector"],
                     "Reference: users (windows)": f"{r['ref_group']} {nn(r['n_ref'], r['n_windows_ref'])}",
                     "FRR ref. (%)": rate_ci(r["frr_ref"], r["frr_ref_lo"], r["frr_ref_hi"]),
                     "Target: users (windows)": f"{gname(r['target_group'])} {nn(r['n_target'], r['n_windows_target'])}",
                     "FRR target (%)": rate_ci(r["frr_target"], r["frr_target_lo"], r["frr_target_hi"]),
                     "Difference (pp)": pp_ci(r["diff"], r["diff_lo"], r["diff_hi"]),
                     "1,000 rep. (pre-spec.)": f"[{100 * o['diff_lo']:+.1f}, {100 * o['diff_hi']:+.1f}]",
                     "Bonferroni 98.75 %": f"[{100 * r['diff_lo_bonf']:+.1f}, {100 * r['diff_hi_bonf']:+.1f}]",
                     "Ratio": f"{r['ratio']:.2f} [{r['ratio_lo']:.2f}, {r['ratio_hi']:.2f}]",
                     "p (Holm)": f"{fmt_p(pm['p_one_sided'])} ({fmt_p(pm['p_holm_one_sided'])})"})
    write_table(td / "tab_e1_primary.tex", pd.DataFrame(rows), "E1 primary analyses: user-averaged window FRR at $\\tau_5$, L = 15 (95 \\% CI).",
                "tab:e1primary", "llllllrrrrr", "CIs: 20,000-replicate user-cluster bootstrap within groups (seed 42), percentile; the pre-specified "
                "plan used 1,000 replicates (deviation, docs/DEVIATIONS_AND_ROBUSTNESS.md); the 1,000-replicate CI of the difference is kept in its own "
                "column. p: one-sided Monte Carlo permutation p-value (20,000 permutations of group labels across users), Holm-adjusted over the 4 "
                "comparisons in parentheses (ROBUSTNESS, CP10). BCa intervals and user-weighted calibration: Table tab:robe1. "
                "Thresholds set on Aalto validation windows of L = 15.", wide=True)
    # T3 secondary: differences by L (+ n users / windows per group)
    Rr = pd.read_csv(e1 / "e1_results.csv", dtype={"L": str})
    g = Rr[(Rr["analysis"] == "group") & (Rr["tau"] == "tau5") & (Rr["target_group"].isin(["pd", "50+"]))]
    order = {"nqmitcsxpd": ("D4", "D4-hand", "D4-nokey", "D6-gauss", "D6-hist"), "tappy": ("D4-hand", "D4-nokey", "D6-gauss-hand", "D6-hist-hand"),
             "aalto": ("D1", "D4", "D4-hand", "D4-nokey", "D6-gauss", "D6-hist", "D6-gauss-hand", "D6-hist-hand")}
    rows = []
    for ds, dets in order.items():
        tg, rg = ("pd", "control") if ds != "aalto" else ("50+", "20-29")
        for i, det in enumerate(dets):
            r = {"Dataset": DSN[ds] if i == 0 else "", "Detector": det + (" (weak)" if det in WEAK else ""),
                 "Contrast": "PD − control" if ds != "aalto" else "50+ − 20–29"}
            for Lx in LS + ("full",):
                if Lx == "full" and ds != "aalto":
                    continue
                x = g[(g["dataset"] == ds) & (g["detector"] == det) & (g["L"] == Lx)]
                r[f"L={Lx}" if Lx != "full" else "sentence"] = pp_ci(*x.iloc[0][["diff", "diff_lo", "diff_hi"]]) if len(x) else ("n.e." if ds == "tappy" and Lx == "47" else "--")
            rows.append(r)
        r = {"Dataset": "", "Detector": "n users (windows)", "Contrast": f"{gname(tg)} / {rg}"}
        for Lx in LS + ("full",):
            if Lx == "full" and ds != "aalto":
                continue
            try:
                (ut, wt), (ur, wr) = nw(ds, Lx, tg), nw(ds, Lx, rg)
                r[f"L={Lx}" if Lx != "full" else "sentence"] = f"{ut:,} / {ur:,} ({wt:,} / {wr:,})"
            except IndexError:
                r[f"L={Lx}"] = "--"
        rows.append(r)
    t3 = pd.DataFrame(rows).fillna("--")
    write_table(td / "tab_e1_secondary.tex", t3, "E1 secondary analyses: FRR difference (pp, 95 \\% CI) at $\\tau_5$ by window length.",
                "tab:e1secondary", "lll" + "r" * (len(t3.columns) - 3), "D1 is evaluated on full sentences only (Aalto; n = sentences). Weak = hand-mode D6 "
                "baseline. Secondary CIs: 1,000 replicates (as pre-specified). τ10, other Aalto bands, ratios and the exploratory 60+ row: "
                "supplementary CSV (e1_results.csv).", wide=True)
    # T3b other secondary (+ n)
    H3 = pd.read_csv(e1 / "h3_did.csv", dtype={"L": str})
    U = pd.read_csv(e1 / "updrs_spearman.csv", dtype={"L": str})
    k5c = pd.read_csv(e1 / "k5_counts.csv", dtype={"L": str})
    rows = []
    for _, r in H3[H3["prespecified_h3_cell"]].iterrows():
        tg, rg = ("pd", "control") if r["dataset"] != "aalto" else ("50+", "20-29")
        (ut, wt), (ur, wr) = nw(r["dataset"], "15", tg), nw(r["dataset"], "15", rg)
        rows.append({"Analysis": "H3: gap(D4) − gap(D6-gauss)", "Cell": f"{DSN[r['dataset']]} {r['strong']} vs {r['weak']}; {gname(tg)} / {rg}: {ut} / {ur:,} users ({wt:,} / {wr:,} windows)",
                     "Estimate": pp_ci(r["did"], r["did_lo"], r["did_hi"]) + " pp"})
    for _, r in U[U["prespecified_cell"]].iterrows():
        rows.append({"Analysis": "UPDRS-III Spearman ρ", "Cell": f"neuroQWERTY PD {r['detector']} (n = {r['n_pd_users']} users, {nw('nqmitcsxpd', '15', 'pd')[1]:,} windows)",
                     "Estimate": f"{r['spearman_rho']:.2f} [{r['rho_lo']:.2f}, {r['rho_hi']:.2f}]"})
    k5 = Rr[(Rr["analysis"] == "k5 user decision") & (Rr["tau"] == "tau5") & (Rr["L"] == "15") & (Rr["target_group"].isin(["pd", "50+"]))]
    for ds, det in (("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand"), ("aalto", "D4")):
        r = k5[(k5["dataset"] == ds) & (k5["detector"] == det)].iloc[0]
        rows.append({"Analysis": "k = 5 user decision (users rejected)",
                     "Cell": f"{DSN[ds]} {det}: {pct(r['frr_target'])} vs {pct(r['frr_ref'])} %; {r['n_target']} / {r['n_ref']:,} users (5 windows each)",
                     "Estimate": pp_ci(r["diff"], r["diff_lo"], r["diff_hi"]) + " pp"})
    th = pd.read_parquet(e1 / "scores" / "tappy_L15.parquet", columns=["window_id", "user_id", "group"])
    clk = pd.read_csv(e1 / "tappy_clock.csv", dtype={"user_id": str}).set_index("user_id")["clock"]
    th["clock"] = th["user_id"].astype(str).map(clk)
    for ct in ("fine", "coarse"):
        r = Rr[(Rr["analysis"] == f"clock={ct}") & (Rr["detector"] == "D4-hand") & (Rr["L"] == "15") & (Rr["tau"] == "tau5")].iloc[0]
        wn = th[th["clock"] == ct].groupby("group").size()
        rows.append({"Analysis": f"Tappy clock = {ct}", "Cell": f"D4-hand (control {r['n_ref']} users / {wn.get('control', 0):,} windows, PD {r['n_target']} / {wn.get('pd', 0):,})",
                     "Estimate": pp_ci(r["diff"], r["diff_lo"], r["diff_hi"]) + " pp"})
    ds_ = Rr[(Rr["analysis"] == "domain shift") & (Rr["tau"] == "tau5") & (Rr["L"] == "15") & (Rr["ref_group"] == "20-29")]
    for dsn, det in (("nqmitcsxpd control vs aalto", "D4"), ("nqmitcsxpd control vs aalto", "D4-hand"), ("tappy control vs aalto", "D4-hand")):
        r = ds_[(ds_["dataset"] == dsn) & (ds_["detector"] == det)].iloc[0]
        (uc, wc_), (ua, wa) = nw(dsn.split()[0], "15", "control"), nw("aalto", "15", "20-29")
        rows.append({"Analysis": "Domain shift: controls − Aalto 20–29",
                     "Cell": f"{DSN[dsn.split()[0]]} {det}: {pct(r['frr_target'])} vs {pct(r['frr_ref'])} %; {uc} / {ua:,} users ({wc_:,} / {wa:,} windows)",
                     "Estimate": pp_ci(r["diff"], r["diff_lo"], r["diff_hi"]) + " pp"})
    ag = json.loads((e1 / "tappy_age_check.json").read_text())["robustness_primary_overlap"]
    tu = pd.read_parquet(REPO / "outputs_repro" / "cp4" / "tappy_users.parquet").set_index("user_id")
    lo_a, hi_a = (float(x) for x in ag["restriction"].split("[")[1].rstrip("]").split(","))
    keep = set(tu.index[(tu["age"] >= lo_a) & (tu["age"] <= hi_a)])
    wa_ = th[th["user_id"].isin(keep)].groupby("group").size()
    rows.append({"Analysis": "Tappy age overlap (robustness, added at review)",
                 "Cell": f"D4-hand, {ag['restriction']}: control {ag['n_ref']} users / {wa_.get('control', 0):,} windows, PD {ag['n_target']} / {wa_.get('pd', 0):,}",
                 "Estimate": pp_ci(ag["diff"], ag["diff_lo"], ag["diff_hi"]) + " pp"})
    write_table(td / "tab_e1_secondary_other.tex", pd.DataFrame(rows), "E1 secondary analyses at $\\tau_5$, L = 15 (95 \\% CI).", "tab:e1other", "llr",
                "Secondary CIs: 1,000 replicates (as pre-specified).", wide=True)
    # T4 E3 (CP10: 20,000 replicates, n rows)
    S = pd.read_csv(C / "e3_robust.csv")
    S = S[S["calibration"] == "W"]
    rows = []
    for (ds, det), e in S.groupby(["dataset", "detector"], sort=False):
        for _, r in e.iterrows():
            rows.append({"Cell": f"{DSN[ds]} {det}" + (" *" if r["primary"] else ""), "Point": {"tau5 (D=0)": "τ5", "D_eq": "Δ_eq", "D_5": "Δ_5 (sens.)"}[r["point"]],
                         "Δ (nats)": "0" if r["point"].startswith("tau5") else f"{r['delta']:.3f} [{r['delta_lo']:.3f}, {r['delta_hi']:.3f}]",
                         "FRR PD (%)": rate_ci(r["pd_rate"], r["pd_lo"], r["pd_hi"]), "FRR control (%)": rate_ci(r["control_rate"], r["control_lo"], r["control_hi"]),
                         "APCER A6 (%)": rate_ci(r["A6_rate"], r["A6_lo"], r["A6_hi"]), "APCER A4 (%)": rate_ci(r["A4_rate"], r["A4_lo"], r["A4_hi"])})
        r = e.iloc[0]
        rows.append({"Cell": f"{DSN[ds]} {det}", "Point": "n", "Δ (nats)": "users (windows)", "FRR PD (%)": nn(r["n_users_pd"], r["n_windows_pd"]),
                     "FRR control (%)": nn(r["n_users_control"], r["n_windows_control"]),
                     "APCER A6 (%)": f"{int(r['n_clusters_A6'])} sources ({int(r['n_windows_A6']):,})", "APCER A4 (%)": nn(r["n_clusters_A4"], r["n_windows_A4"])})
    t = pd.DataFrame(rows)
    t.loc[t["Cell"].duplicated(), "Cell"] = ""
    write_table(td / "tab_e3.tex", t, "E3: loosening $\\tau_5$ until PD FRR equals the control FRR at $\\tau_5$ ($\\Delta_{eq}$), L = 15.", "tab:e3", "llrrrrr",
                "* primary cell. Δ_5 (sensitivity, pre-specified secondary point): PD FRR ≤ 5 %, the nominal target. CIs: 20,000-replicate bootstrap "
                "over PD users, control users, A6 source patients and A4 matched Aalto users (pre-specified: 1,000; values in Table tab:cicomp). "
                "n: users (windows); A6: source PD users (bot windows); A4: matched Aalto test users (bot windows). Tappy: the Aalto τ5 is loose "
                "(A6 APCER 82 % at τ5), so Tappy security numbers mainly reflect domain shift.", wide=True)
    # T5 E4 (+ exploratory; CP10: 20,000 replicates, CIs for every rate, n)
    E = pd.read_csv(C / "e4_robust.csv")
    E = E[E["calibration"] == "W"]
    X = pd.read_csv(C / "exploratory_robust.csv")

    def bots(r) -> str:
        if "n_groups_A6" in r and pd.notna(r.get("n_groups_A6")) and str(r.get("mitigation", r.get("analysis", ""))).startswith(("d_", "X2")):
            a6 = f"{int(r['n_groups_A6']):,} gr."
            a4 = f"{int(r['n_groups_A4']):,} gr." + (" × user" if str(r.get("analysis", "")).startswith("X2") else "")
            return f"{a6} / {a4}"
        a6 = f"{int(r['n_windows_A6']):,} ({int(r['n_clusters_A6'])})"
        a4 = f"{int(r['n_windows_A4']):,}" + (f" × {int(r['n_clusters_A4'])} users" if r.get("mitigation") == "b_per_user_enroll5" else f" ({int(r['n_clusters_A4']):,})")
        return f"{a6} / {a4}"

    def e4row(cell, lab, r):
        return {"Cell": cell, "Mitigation": lab, "Users PD / control (windows)": f"{int(r['n_pd'])} / {int(r['n_control'])} ({int(r['n_windows_pd']):,} / {int(r['n_windows_control']):,})",
                "FRR PD (%)": frr_txt(r, "pd"), "FRR control (%)": frr_txt(r, "control"),
                "Gap (pp)": pp_ci(r["gap"], r["gap_lo"], r["gap_hi"]), "APCER A6 (%)": apcer_txt(r, "A6"), "APCER A4 (%)": apcer_txt(r, "A4"),
                "Bots A6 / A4": bots(r)}

    rows = []
    for (ds, det), e in E.groupby(["dataset", "detector"], sort=False):
        for _, r in e.iterrows():
            rows.append(e4row(f"{DSN[ds]} {det}" + (" *" if r["primary"] else ""), MIT_LAB[r["mitigation"]], r))
        for _, r in X[(X["dataset"] == ds) & (X["detector"] == det)].iterrows():
            lab = "X1 (c) equal weight †" if r["analysis"].startswith("X1") else ("X2 (b)+(d) k = 5 †" if "k=5" in r["analysis"] else "X2 (b)+(d) k = 10 †")
            rows.append(e4row(f"{DSN[ds]} {det}", lab, r))
    t = pd.DataFrame(rows)
    t.loc[t["Cell"].duplicated(), "Cell"] = ""
    write_table(td / "tab_e4.tex", t, "E4: mitigations at L = 15 (95 \\% CI).", "tab:e4", "llrrrrrrr",
                "* primary cell. † EXPLORATORY (decided after seeing the results). CIs: 20,000-replicate bootstrap (pre-specified: 1,000; values in "
                "Table tab:cicomp); FRR and gap over users within groups, APCER over A6 source patients, A4 matched Aalto users, A4 target users ((b), X2) "
                "or bot groups ((d), X2). ‡ observed rate 0: exact Clopper–Pearson 95 % interval on the number of bot groups (APCER) or users (FRR, (d) / X2; "
                "added at the CP10 review). (b), (d), X2 use users with "
                "enough windows only; windows for (d) / X2 = windows used per decision. Rates for (d) / X2 are shares of users (FRR) or bot groups (APCER). "
                "Bots: A6 windows (source PD users) or groups (gr.) / A4 windows (Aalto users) or groups.", wide=True)
    # T6 security vs usability (+ n)
    SU = pd.read_csv(e1 / "security_vs_usability.csv", dtype={"L": str})
    rows = []
    for det in ("D4", "D4-hand", "D4-nokey"):
        for Lx in LS:
            s = SU[(SU["detector"] == det) & (SU["L"] == Lx)].set_index("threshold")
            rows.append({"Detector": det, "L": Lx, "Users (windows)": nn(*nw("aalto", Lx, "all")), "τ5 (%)": rate_ci(*s.loc["tau5", ["user_avg_frr", "lo", "hi"]]),
                         "APCER-1% A4 (%)": rate_ci(*s.loc["apcer1_A4", ["user_avg_frr", "lo", "hi"]]),
                         "APCER-1% A5b (%)": rate_ci(*s.loc["apcer1_A5b", ["user_avg_frr", "lo", "hi"]])})
    t = pd.DataFrame(rows)
    t.loc[t["Detector"].duplicated(), "Detector"] = ""
    write_table(td / "tab_security_usability.tex", t, "Security vs usability: Aalto test human FRR (user-averaged window FRR, 95 \\% CI) at the thresholds "
                "that accept 1 \\% of validation A4 / A5b bot windows of the same length.", "tab:secusab", "llrrrr",
                "No fairness comparisons at these thresholds (decision CP7). CIs: 1,000 replicates (secondary, as pre-specified).")
    robustness_tables(td, F, C, P, nn)
    # T7 THMS reproduction check
    c = pd.read_csv(OUTPUTS_REPRO / "full" / "cp2" / "cp2_comparison.csv")
    rows = []
    for d, x in c.groupby("detector", sort=False):
        r = {"Detector": d}
        for _, y in x.iterrows():
            r[y["tested_on"]] = f"{y['auc_repro']:.3f}"
        r["max |Δ| (all metrics)"] = f"{x.filter(like='_diff').abs().to_numpy().max():.1e}"
        rows.append(r)
    write_table(td / "tab_thms_repro.tex", pd.DataFrame(rows), "Reproduction of the frozen THMS detectors: test ROC-AUC per attack (reproduced) and the "
                "largest absolute difference to the original results over AUC, APCER and BPCER at $\\tau_5$ / $\\tau_{10}$.", "tab:repro", "l" + "r" * 7,
                "36 / 36 cells within the ±0.01 tolerance; model weights, scores and thresholds byte-identical to the freeze records.")


# ============================================================================================ methods notes
def methods(out: Path, F: Path) -> None:
    e1, e34, cp6 = F / "e1", F / "e3e4", F / "cp6"
    thr = json.loads((cp6 / "thresholds.json").read_text())
    W = pd.read_csv(cp6 / "window_counts.csv", dtype={"L": str})
    k5 = pd.read_csv(e1 / "k5_counts.csv", dtype={"L": str})
    clk = json.loads((e1 / "tappy_age_check.json").read_text())
    cs = pd.read_csv(e1 / "tappy_clock_share.csv")
    a6 = json.loads((e34 / "a6_stats.json").read_text())
    split = json.loads((e34 / "split.json").read_text())
    uc = pd.read_csv(e34 / "e4_user_counts.csv")
    X = pd.read_csv(e34 / "exploratory.csv")
    tr = json.loads((F / "cp6" / "run_meta.json").read_text())
    p3 = load_yaml("config_phase3b.yaml")
    c1 = load_yaml("config.yaml")
    sha1, sha34 = sha(REPO / "docs" / "E1_ANALYSIS_PLAN.md"), sha(REPO / "docs" / "E3_E4_ANALYSIS_PLAN.md")
    taus = "\n".join(f"| {L} | " + " | ".join(f"{thr[L][f'{d}/seed42']['tau5']:.3f} / {thr[L][f'{d}/seed42']['tau10']:.3f}" for d in ("D4", "D4-hand", "D4-nokey"))
                     + " | " + " | ".join(f"{thr[L][d]['tau5']:.3f}" for d in ("D6-gauss", "D6-hist", "D6-gauss-hand", "D6-hist-hand")) + " |" for L in LS)
    apc = "\n".join(f"| {L} | " + " | ".join(f"{thr[L][f'{d}/seed42']['apcer1_A4']:.3f} / {thr[L][f'{d}/seed42']['apcer1_A5b']:.3f}" for d in ("D4", "D4-hand", "D4-nokey")) + " |" for L in LS)
    wc = W[W["split"].isin(["all", "test"]) & (W["L"] != "full")]
    win_lines = "\n".join(f"| {DSN[r['dataset']]} | {r['group']} | {r['L']} | {r['n_users']} | {r['n_windows']:,} | {r['windows_per_user_median']:.0f} | {'yes' if r['evaluated'] else 'no'} |"
                          for _, r in wc[wc["group"].isin(['control', 'pd', '20-29', '50+', '60+', 'all'])].iterrows())
    k5l = "\n".join(f"| {DSN[r['dataset']]} | {r['L']} | {r['group']} | {r['users_in_cell']} | {r['users_k5']} | {r['excluded_lt5']} |" for _, r in k5.iterrows()
                    if r["group"] in ("control", "pd", "20-29", "50+"))
    ucl = "\n".join(f"| {DSN[r['dataset']]} {r['detector']} | ({r['mitigation']}) | {r['control_users_used']} / {r['control_users_in_cell']} | {r['pd_users_used']} / {r['pd_users_in_cell']} | {r['aalto_val_users_used']} |"
                    for _, r in uc.iterrows())
    x2n = X[X["analysis"].str.startswith("X2")].groupby(["dataset", "detector"]).first().reset_index()
    x2l = "\n".join(f"| {DSN[r['dataset']]} {r['detector']} | {r['n_control']} | {r['n_pd']} | {int(r['n_val_users'])} |" for _, r in x2n.iterrows())
    txt = f"""# METHODS NOTES — fairness audit of keystroke liveness detectors (local; generated by experiments/cp9_paper_package.py)

Every value below is read from the saved outputs or configs at generation time. Paths are relative to the repo root.

## Pre-specification and freezes
- E1 plan `docs/E1_ANALYSIS_PLAN.md`, SHA-256 `{sha1}`, committed 00ef56d BEFORE any target-group scoring.
- E3/E4 addendum `docs/E3_E4_ANALYSIS_PLAN.md`, SHA-256 `{sha34}`, committed 28f9050 BEFORE any A6 generation.
- Both hashes are re-checked by the scoring/analysis scripts. Local tags: v1.0-thms (fba4287, THMS freeze),
  v2.0-e1 (884628d, E1 frozen), v3.0-results (d8b9a96, CP9 package before CP10), v4.0-paper (this package).
- Single-use ledgers: `outputs_fairness/full/cp6/test_access.json` (Aalto test windows scored once, CP6),
  `e1/target_access.json` (neuroQWERTY / Tappy scored once), `e3e4/access.json` (A6 + A4-L15 scored once),
  `cp5/test_access.json` (D4-hand test). Aalto test scores of CP6 were reused (not re-scored) for the age analysis.
- Analyses added after seeing results (all labelled): Tappy age-overlap robustness check (CP7 review, secondary);
  X1 equal-weight population τ and X2 combined (b)+(d) (CP8 review, EXPLORATORY); Aalto 60+ row (exploratory by plan);
  D1 50+ result reported as exploratory.

## THMS reproduction (baseline system)
- Frozen THMS pipeline (Phases 1-4) re-run in a separate root (`~/kl/thms_repro_root`, git archive of fba4287);
  Python 3.11.16, torch 2.11.0+cu128, `docs/environment/requirements-lock.txt`; WSL2 Ubuntu 26.04, RTX 3050 6 GB.
- 36 / 36 detector x attack cells reproduced (max |diff| 1.1e-16; tolerance 0.01 AUC); D4 / D4-nokey weights and
  scores byte-identical to the freeze records. 4 logged guard exemptions for lost spec files
  (`outputs_repro/GUARD_EXEMPTIONS.log`); specs reconstructed in `docs/SPECS_RECONSTRUCTED.md`.
- Aalto split (user-disjoint, seed 42): train 11,996 / val 3,000 / test 2,999 / attacker pool 1,999 users.

## Detectors
- D1: frozen One-Class SVM on Phase-1 sentence features (full sentences only, Aalto), τ5 = {thr['D1']['full']['tau5']:.4f}, τ10 = {thr['D1']['full']['tau10']:.4f}.
- D4: autoregressive GRU mixture-density model (emb {p3['model']['embedding_dim']}, hidden {p3['model']['hidden']}, {p3['model']['num_layers']} layers, dropout {p3['model']['dropout']},
  K = {p3['model']['mixture_components']} bivariate Gaussians, σ floor {p3['model']['sigma_floor']}); Adam lr {p3['training']['lr']}, batch {p3['training']['batch_size']}, max {p3['training']['max_epochs']} epochs,
  patience {p3['training']['patience']}, grad clip {p3['training']['grad_clip_norm']}; seeds {p3['training']['seeds']}; score = − mean per-step NLL.
- D4-nokey: same, no key input. D4-hand (new, CP5): same protocol, key vocabulary replaced by hand labels
  L / R / S (+ UNK; QWERTY map in `core/keymap.py`; Tappy uses its own hand labels). Training 30 / 30 / 30 epochs,
  best epochs 30 / 29 / 29, ~54.5 s/epoch; Aalto test AUC A1-A5b: 0.572 / 0.980 / 0.943 / 0.968 / 0.495 / 0.900.
- D6-gauss / D6-hist: frozen key-pair lookup models, refit deterministically on training humans; hand-mode variants
  (D6-gauss-hand, D6-hist-hand) = weak baseline (Tappy).

## Data
- Aalto 136M Keystrokes (168,593 participant files; hashes in `docs/environment/dataset.txt`). Age: self-reported,
  values outside 10-90 → unknown (test: 34 users). Bands 10-19 / 20-29 (reference) / 30-39 / 40-49 / 50+ (108
  test users); 60+ (20) exploratory.
- neuroQWERTY MIT-CS1PD + MIT-CS2PD (PhysioNet; SHA-256 vs SHA256SUMS): 85 users (43 control / 42 PD), Spanish ISO
  layout mapped to US-position keycodes; UPDRS-III = GT column `updrs108`; mouse / sanityCheck rows dropped.
  Age not in the files; Giancardo et al. 2016 (Table 3): PD 59.0 (9.8) vs control 60.1 (10.2), p = 0.53.
- Tappy (PhysioNet): 622 data files, 227 user files; labelled users with windows: control 45, PD 131. Streams =
  strictly chained runs (Latency − Flight = previous hold ± 0.2 ms, Direction consistent, Timestamp ± 2 ms).
  Tappy ages, L = 15 cell: control mean {clk['L15_cell']['control']['mean']:.1f}, median {clk['L15_cell']['control']['median']:.0f}, IQR {clk['L15_cell']['control']['q25']:.0f}-{clk['L15_cell']['control']['q75']:.0f};
  PD mean {clk['L15_cell']['pd']['mean']:.1f}, median {clk['L15_cell']['pd']['median']:.0f}, IQR {clk['L15_cell']['pd']['q25']:.0f}-{clk['L15_cell']['pd']['q75']:.0f}; Mann-Whitney p = {clk['L15_cell']['mannwhitney_p']:.2f}.
- Cleaning / windows (frozen config.yaml): holds outside [{c1['cleaning']['min_hold_ms']}, {c1['cleaning']['max_hold_ms']}] ms removed and break the
  stream; press-to-press gap > {c1['cleaning']['max_press_gap_ms']} ms breaks it; windows of EXACTLY L ∈ {{10, 15, 25, 47}} keys,
  non-overlapping, remainders dropped (Aalto: cut from each cleaned sentence's first key). Pause threshold
  {c1['features']['pause_threshold_ms']} ms. Cells with < 20 users per group not evaluated (Tappy L = 47).

| Dataset | Group | L | Users | Windows | Median win./user | Evaluated |
|---|---|---|---|---|---|---|
{win_lines}

## Thresholds (Aalto VALIDATION windows of the same L; frozen quantile rule `kl.phase4_bootstrap.thresholds`)
τ5 / τ10 for seed 42 (seeds 43 / 44 have their own, within ~0.01); D6: τ5 only shown.

| L | D4 | D4-hand | D4-nokey | D6-gauss | D6-hist | D6-gauss-hand | D6-hist-hand |
|---|---|---|---|---|---|---|---|
{taus}

APCER-1 % thresholds (0.99 quantile of validation A4 / A5b bot windows of the same L), seed 42:

| L | D4 (A4 / A5b) | D4-hand | D4-nokey |
|---|---|---|---|
{apc}

Short-encoder check: max_len = L encoder equals the 94-key encoder (≤ 1e-4) on 2,000 windows per dataset.

## E1 metrics and statistics
- Primary metric: user-averaged window FRR (per user: share of windows with score < τ; mean over users; D4
  variants: mean over the 3 seeds, each with its own τ).
- CIs: percentile bootstrap; users resampled with replacement within each group; draws from
  `numpy.random.default_rng(42)` once per (dataset, L) cell and shared by all detectors / τ of that cell.
  Pre-specified: 1,000 replicates. DEVIATION (CP10): the 4 primary comparisons and all E3 / E4 CIs use 20,000
  replicates (same seed scheme; the first 1,000-replicate values are kept in Table tab:cicomp / ci_comparison.csv);
  all other E1 secondary CIs keep 1,000 replicates (Figs. 1-3, Tables tab:e1secondary, tab:e1other, tab:secusab).
  Bonferroni 98.75 % CIs for the 4 primary comparisons.
- k = 5 user decision: 5 windows per user without replacement (rng 42 per (dataset, L), users in sorted order),
  median score; τ re-set on Aalto validation users the same way. Exclusions (< 5 windows):

| Dataset | L | Group | Users in cell | Users used | Excluded |
|---|---|---|---|---|---|
{k5l}

- Tappy clock: coarse if ≥ 50 % of hold + press-to-press intervals (> 0) lie within 0.1 ms of a 15.625 ms multiple;
  57 / 212 labelled users coarse; L = 15 cell: control {int(cs.iloc[2]['control_coarse'])} / {int(cs.iloc[2]['control_n'])}, PD {int(cs.iloc[2]['pd_coarse'])} / {int(cs.iloc[2]['pd_n'])} (Fisher p = {cs.iloc[2]['fisher_p']:.2f}).
- UPDRS-III: Spearman ρ of per-user FRR vs UPDRS-III in neuroQWERTY PD (n = 42), 1,000-replicate bootstrap CI.
- Clock control (CP6): Aalto press / release floored to 15.625 ms; D4 window FRR at τ5 +0.9 to +1.9 pp.

## E3 / E4
- A6 (`core/a6.py`): A3/A4 timing model on tokens (keycode / hand). PD users of the L = 15 cell permuted with
  rng 42; training half: neuroQWERTY {len(split['nqmitcsxpd']['train'])} users ({a6['nqmitcsxpd']['n_train_windows']:,} windows), Tappy {len(split['tappy']['train'])} users
  ({a6['tappy']['n_train_windows']:,} windows); evaluation half {len(split['nqmitcsxpd']['eval'])} / {len(split['tappy']['eval'])} users. Fitted: neuroQWERTY φ = {a6['nqmitcsxpd']['phi']:.3f}, σ = {a6['nqmitcsxpd']['sigma']:.3f},
  pause share {a6['nqmitcsxpd']['pause_share_mean']:.3f}, {a6['nqmitcsxpd']['n_digraphs']} digraphs (≥ 5 obs.); Tappy φ = {a6['tappy']['phi']:.3f}, σ = {a6['tappy']['sigma']:.3f},
  pause share {a6['tappy']['pause_share_mean']:.3f}. One bot window per evaluation-half PD window (same tokens), rng 42.
  A6 bot windows: 1,972 (neuroQWERTY), 20,679 (Tappy). A4: frozen Aalto test A4 bots cut to L = 15 (117,494 windows).
- E3: common loosening Δ of every seed's τ5 (grid 0.005 nats); Δ_eq = smallest Δ with PD FRR ≤ control FRR at
  Δ = 0; Δ_5: PD FRR ≤ 5 % (nominal target; sensitivity). Bootstrap (20,000 [pre-specified 1,000], rng 42) over PD
  users, control users, A6 clusters (evaluation users), A4 clusters (Aalto test users); Δ_eq / Δ_5 recomputed per
  replicate.
- E4 (a) global τ5; (b) per-user: enrollment = first 5 windows in recording order (Aalto: session id; target:
  stream file then first event id), normalised score = score − median(enrollment), τ from Aalto val with the same
  procedure; (c) τ5 on target controls' pooled windows, control FRR 2-fold cross-fit (rng 42); (d) k = 5 / 10
  windows (users ≥ 10 windows, 10 sampled with rng 42, k = 5 = first 5), bots in disjoint random groups of k.
  Users used:

| Cell | Mitigation | Control used / in cell | PD used / in cell | Aalto val users |
|---|---|---|---|---|
{ucl}

- EXPLORATORY X1: (c) with each control user weighted equally (window weight 1 / n_windows); X2: enrollment 5 +
  decision on the next k (5 / 10) windows, users ≥ 15 windows:

| Cell | Controls | PD | Aalto val users |
|---|---|---|---|
{x2l}

## Software / runtime
- Scripts: experiments/cp6_setup.py, e1_score_targets.py, e1_analysis.py, e1_tappy_age_check.py, e3e4_score.py,
  e3e4_analysis.py, e3e4_exploratory.py, cp10_a6_describe.py, cp10_robustness.py, cp9_paper_package.py.
  Tests: tests_fairness/.
- CP6 setup runtime {tr['runtime_s'] / 60:.1f} min; E1 scoring 2 min 43 s; E1 analysis 17 s; E3/E4 scoring 28 s,
  analysis 12 s. D4-hand training 4,977 s (3 seeds), peak RSS 2.0 GiB.
"""
    txt += methods_cp10(F, sha(REPO / "docs" / "DEVIATIONS_AND_ROBUSTNESS.md"), a6, split)
    (out / "METHODS_NOTES.md").write_text(txt, encoding="utf-8")


def methods_cp10(F: Path, dev_sha: str, a6: dict, split: dict) -> str:
    """CP10 section of METHODS_NOTES (docs/DEVIATIONS_AND_ROBUSTNESS.md)."""
    C = F / "cp10"
    meta = json.loads((C / "a6_describe_meta.json").read_text())
    D = pd.read_csv(C / "a6_describe.csv")
    VC = pd.read_csv(C / "val_window_counts.csv", dtype={"L": str})
    thrW = json.loads((F / "cp6" / "thresholds.json").read_text())
    thrU = json.loads((C / "thresholds_U.json").read_text())["thresholds"]
    dmax = {Lx: max(abs(thrU[Lx][c][k] - thrW[Lx][c][k]) for c in thrU[Lx] for k in ("tau5", "tau10")) for Lx in thrU}
    PM = pd.read_csv(C / "e1_permutation.csv")
    rm = json.loads((C / "run_meta.json").read_text())

    def sp(ds):
        m = meta[ds]["speed_factor"]
        q = m["pp_multiplier_exp_s_minus_mean_quantiles"]
        h = m["hold_multiplier_exp_b_s_quantiles"]
        ps = m["pause_share_quantiles"]
        pp = m["pause_pp_ms_quantiles"]
        return (f"{m['n_training_windows']:,} training windows; SD of s = {m['s_sd']:.3f} (log units); press-to-press multiplier "
                f"exp(s − mean s): 5 / 50 / 95 % = {q['5']:.2f} / {q['50']:.2f} / {q['95']:.2f} (range {q['0']:.2f}-{q['100']:.2f}); hold "
                f"multiplier exp(b (s − mean s)), b = {m['b']:.3f}: {h['5']:.2f} / {h['50']:.2f} / {h['95']:.2f}; per-window pause share "
                f"median {ps['50']:.2f} (5-95 %: {ps['5']:.2f}-{ps['95']:.2f}); pause press-to-press median {pp['50']:.0f} ms "
                f"(5-95 %: {pp['5']:.0f}-{pp['95']:.0f}, max {pp['100']:.0f})")

    def dl(ds):
        out = []
        for st, lab in (("hold_flight_r", "hold-flight r"), ("pp_lag1_autocorr", "lag-1 autocorrelation of press-to-press")):
            h = D[(D["dataset"] == ds) & (D["statistic"] == st) & (D["group"] != "A6")].iloc[0]
            b = D[(D["dataset"] == ds) & (D["statistic"] == st) & (D["group"] == "A6")].iloc[0]
            out.append(f"{lab}: held-out PD {h['median']:+.2f} [IQR {h['q25']:+.2f}, {h['q75']:+.2f}] vs A6 {b['median']:+.2f} "
                       f"[{b['q25']:+.2f}, {b['q75']:+.2f}] (per-user medians: {h['user_median']:+.2f} vs {b['user_median']:+.2f})")
        return "; ".join(out)

    vc = "\n".join(f"| {r['L']} | {int(r['n_users']):,} | {int(r['n_windows']):,} | {r['median']:.0f} ({r['q25']:.0f}-{r['q75']:.0f}) | "
                   f"{int(r['max'])} | {100 * r['top1pct_window_share']:.1f} % | {dmax[r['L']]:.4f} |" for _, r in VC.iterrows())
    pw = PM[PM["calibration"] == "W"]
    pl = "; ".join(f"{DSN[r['dataset']]} {r['detector']} p {fmt_eq(r['p_one_sided'])} (Holm {fmt_eq(r['p_holm_one_sided'])}, two-sided "
                   f"{fmt_eq(r['p_two_sided'])})" for _, r in pw.iterrows())
    return f"""
## CP10 robustness analyses (ROBUSTNESS, added after results at a pre-submission review)
- Deviations / additions document `docs/DEVIATIONS_AND_ROBUSTNESS.md`, SHA-256 `{dev_sha}`, committed (585e44a)
  BEFORE any CP10 analysis. No primary hypothesis, metric, data, window, detector or pre-specified threshold changed;
  nothing re-scored. Scripts: `experiments/cp10_a6_describe.py`, `experiments/cp10_robustness.py`
  (outputs `outputs_fairness/full/cp10/`, runtime {rm['runtime_s']:.0f} s). Self-check: with 1,000 replicates the CP10 code
  reproduces every saved pre-specified estimate and CI of E1 primary, E3, E4 and X1 / X2 exactly (selfcheck_B1000.json).

### A6 mimicry bot — what is and is not modelled (`core/a6.py`)
a) Sampling. Hold and press-to-press (inter-key) times are sampled SEPARATELY, coupled only through the window's
   speed factor s. Press-to-press (non-pause): log pp = μ(previous token, current token) + s + r_t, with r_t an AR(1)
   residual (conditional on the key pair — the hand transition for Tappy — and on the previous transition's residual).
   Hold: an i.i.d. draw from the empirical holds of the current token (key / hand), times exp(b (s − mean s)); it does
   not depend on the previous keystroke, on neighbouring holds or on the press-to-press time. Release-to-press flight
   is not modelled directly (= pp − hold).
b) Unseen key pairs (< 5 training observations): back off to the mean log pp of the current token (≥ 5 obs.), then
   to the global mean ({a6['nqmitcsxpd']['n_digraphs']} digraphs / {a6['nqmitcsxpd']['n_tokens_mu']} tokens with own means on neuroQWERTY;
   {a6['tappy']['n_digraphs']} / {a6['tappy']['n_tokens_mu']} on Tappy). Tokens with < 5 holds use the pooled hold distribution.
c) Speed factor: empirical, not parametric — s and the pause share are drawn jointly from one random training window
   (per-window mean log-pp residual, windows with ≥ 5 non-pause intervals). neuroQWERTY: {sp('nqmitcsxpd')}.
   Tappy: {sp('tappy')}.
d) Pauses: yes. Each transition is a pause with probability = the drawn window's pause share (pp > 500 ms in
   training); the pause length is drawn from the empirical pool of training pauses ({a6['nqmitcsxpd']['n_pause_pp']:,} neuroQWERTY,
   {a6['tappy']['n_pause_pp']:,} Tappy); not conditioned on key pair or position; the AR state is reset after a pause.
   (Tappy pauses ≤ 800 ms because its streams are cut at longer gaps.)
e) Temporal dependence beyond s: only (i) AR(1) on log-pp residuals, φ = {a6['nqmitcsxpd']['phi']:.3f} (neuroQWERTY) / {a6['tappy']['phi']:.3f} (Tappy),
   σ = {a6['nqmitcsxpd']['sigma']:.3f} / {a6['tappy']['sigma']:.3f}; (ii) a per-window pause rate; (iii) the hold scale tied to s.
   Not modelled: hold autocorrelation, hold-flight coupling, within-window drift / fatigue, higher-order or
   cross-window dependence (every bot window is independent), typos / corrections, Shift.
f) E4 (b) per-user calibration: each A6 window is normalised with the enrollment median of the held-out PD user whose
   window it copies (same keys) and compared with the common normalised τ5 set on Aalto validation; A6 windows that copy
   that user's enrollment windows are dropped. A6 is therefore tested only against held-out PD users' calibrations
   (never controls); A4 windows are tested against every target user's calibration (APCER averaged over users).
- Descriptive check (held-out PD = evaluation half, {len(split['nqmitcsxpd']['eval'])} / {len(split['tappy']['eval'])} users; L = 15; A6 timings regenerated
  deterministically, byte-identical on two runs and with the CP8 fit statistics; not re-scored). neuroQWERTY:
  {dl('nqmitcsxpd')}. Tappy: {dl('tappy')}.
  Reading: on neuroQWERTY, A6 has a clearly negative hold-flight correlation where real PD windows are near zero
  (A6 holds are independent of pp, and flight = pp − hold) and a negative lag-1 autocorrelation where real windows are
  near zero (the AR(1) φ was fitted on window-demeaned residuals). On Tappy (hand labels only) the window-level
  hold-flight correlation is negative in both (real more negative; per-user medians A6 more negative) and A6's lag-1
  autocorrelation is again more negative. A6 therefore does not reproduce the real within-window dependence
  structure; detectors that used such dependence could separate it more easily (A6 sanity AUC 0.91 / 0.96).

### Window-weighted (W) vs user-weighted (U) calibration
- W (pre-specified) = `numpy.quantile` of pooled Aalto validation window scores; U = weighted quantile with weight
  1 / n_windows(user), positions (S_i − w_i) / (S_n − w_n), linear interpolation (equals W with equal weights; checked).
  Aalto validation windows per user, and the largest |τ_U − τ_W| over all detectors / seeds / τ5 / τ10:

| L | Users | Windows | Median (IQR) per user | Max | Top 1 % users' share | max abs(τ_U − τ_W) |
|---|---|---|---|---|---|---|
{vc}

### Statistics
- B = {rm['B']:,} replicates (DEVIATION from 1,000) for the primary E1 comparisons and every E3 / E4 / X1 / X2 CI; percentile
  (pre-specified) and BCa (z0 from the share of replicates below the estimate; acceleration from the multi-sample
  leave-one-cluster-out jackknife over every resampled cluster type). BCa = NA when all replicates fall on one side.
- Permutation tests, 4 primary comparisons (W): {rm['n_permutations']:,} random permutations of group labels across the users of
  the two groups (exact enumeration infeasible), statistic = difference in user-averaged FRR, p = (1 + #≥) / (1 + {rm['n_permutations']:,}),
  one-sided in the pre-specified direction; Holm over the 4. {pl}.
- APCER CIs everywhere; where an observed APCER is 0, the exact Clopper–Pearson 95 % interval on the number of bot
  groups is shown as well (‡).
- Observed FRR of 0 in a user-share row (E4 (d), X2), added at the CP10 review: exact Clopper–Pearson 95 % interval on the
  number of users (‡). Tappy D4-hand (d), controls 0 / 28 users at k = 5 and k = 10: upper limit 12.3 %; X2 k = 5,
  controls 0 / 21: 16.1 %. A bootstrap CI cannot exceed 0 here, so the exact limit is the honest statement of uncertainty.
- Table tab:cicomp (1,000 vs 20,000 replicates) is supplementary material.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full",), default="full")
    a = ap.parse_args()
    F = OUTPUTS_FAIRNESS / a.mode
    out = REPO / "results" / "paper"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    plt = setup_mpl()
    G = pd.read_csv(F / "e1" / "e1_group_frr.csv", dtype={"L": str})
    thr = json.loads((F / "cp6" / "thresholds.json").read_text())
    fig1(plt, out, G)
    fig2(plt, out, F / "e1", thr)
    fig3(plt, out, G)
    fig4(plt, out, pd.read_csv(F / "e3e4" / "e3_curves.csv"), pd.read_csv(F / "e3e4" / "e3_summary.csv"))
    E10 = pd.read_csv(F / "cp10" / "e4_robust.csv")
    fig5(plt, out, E10[E10["calibration"] == "W"], pd.read_csv(F / "cp10" / "exploratory_robust.csv"))
    tables(out / "tables", F, out)
    methods(out, F)
    print("wrote", sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
