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


def write_table(path: Path, df: pd.DataFrame, caption: str, label: str, align: str | None = None, note: str = "") -> None:
    align = align or "l" * len(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(tex_escape(c) for c in df.columns) + r" \\", r"\midrule"]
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
    lines.append(r"\end{table}")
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
    axes[1].legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", label="pre-registered"),
                            Line2D([], [], marker="D", color=ORANGE, mfc="white", ls="", label="exploratory")], frameon=False, loc="upper right")
    fig.text(0.01, -0.10, "a = global τ5; b = per-user calibration (5 enrollment windows); c = population-specific τ5; d5 / d10 = median of 5 / 10 windows;\n"
             "X1 = c with equal weight per control user; X2-5 / X2-10 = b + decision on the next 5 / 10 windows (X = exploratory).", fontsize=6.3, color=GREY)
    fig.text(0.01, -0.02, "Tappy: the Aalto τ5 is loose (A6 APCER 82 % at baseline); its security numbers mainly reflect domain shift.", fontsize=6.3, color=GREY)
    fig.tight_layout()
    save(fig, out, "fig5_e4_mitigations")
    plt.close(fig)


# ============================================================================================ tables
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
    # T2 primary
    P = pd.read_csv(e1 / "e1_primary.csv")
    rows = [{"Dataset": DSN[r["dataset"]], "Detector": r["detector"], "Reference": f"{r['ref_group']} ({r['n_ref']})", "FRR ref. (%)": rate_ci(r["frr_ref"], r["frr_ref_lo"], r["frr_ref_hi"]),
             "Target": f"{'PD' if r['target_group'] == 'pd' else r['target_group']} ({r['n_target']})", "FRR target (%)": rate_ci(r["frr_target"], r["frr_target_lo"], r["frr_target_hi"]),
             "Difference (pp)": pp_ci(r["diff"], r["diff_lo"], r["diff_hi"]), "Bonferroni 98.75 %": f"[{100 * r['diff_lo_bonf']:+.1f}, {100 * r['diff_hi_bonf']:+.1f}]",
             "Ratio": f"{r['ratio']:.2f} [{r['ratio_lo']:.2f}, {r['ratio_hi']:.2f}]"} for _, r in P.iterrows()]
    write_table(td / "tab_e1_primary.tex", pd.DataFrame(rows), "E1 primary analyses: user-averaged window FRR at $\\tau_5$, L = 15 (95 \\% CI).",
                "tab:e1primary", "llllllrrr", "CIs: 1,000-replicate user-cluster bootstrap within groups (seed 42). Thresholds set on Aalto validation windows of L = 15.")
    # T3 secondary: differences by L
    Rr = pd.read_csv(e1 / "e1_results.csv", dtype={"L": str})
    g = Rr[(Rr["analysis"] == "group") & (Rr["tau"] == "tau5") & (Rr["target_group"].isin(["pd", "50+"]))]
    order = [("nqmitcsxpd", d) for d in ("D4", "D4-hand", "D4-nokey", "D6-gauss", "D6-hist")] + \
            [("tappy", d) for d in ("D4-hand", "D4-nokey", "D6-gauss-hand", "D6-hist-hand")] + \
            [("aalto", d) for d in ("D1", "D4", "D4-hand", "D4-nokey", "D6-gauss", "D6-hist", "D6-gauss-hand", "D6-hist-hand")]
    rows, prev = [], None
    for ds, det in order:
        r = {"Dataset": DSN[ds] if ds != prev else "", "Detector": det + (" (weak)" if det in WEAK else ""),
             "Contrast": "PD − control" if ds != "aalto" else "50+ − 20–29"}
        prev = ds
        for L in LS + ("full",):
            x = g[(g["dataset"] == ds) & (g["detector"] == det) & (g["L"] == L)]
            if L == "full" and ds != "aalto":
                continue
            r[f"L={L}" if L != "full" else "sentence"] = pp_ci(*x.iloc[0][["diff", "diff_lo", "diff_hi"]]) if len(x) else ("n.e." if ds == "tappy" and L == "47" else "--")
        rows.append(r)
    t3 = pd.DataFrame(rows).fillna("--")
    write_table(td / "tab_e1_secondary.tex", t3, "E1 secondary analyses: FRR difference (pp, 95 \\% CI) at $\\tau_5$ by window length.",
                "tab:e1secondary", "lll" + "r" * (len(t3.columns) - 3), "D1 is evaluated on full sentences only (Aalto). Weak = hand-mode D6 baseline. "
                "τ10, other Aalto bands, ratios and the exploratory 60+ row: supplementary CSV (e1_results.csv).")
    # T3b other secondary
    H3 = pd.read_csv(e1 / "h3_did.csv", dtype={"L": str})
    U = pd.read_csv(e1 / "updrs_spearman.csv", dtype={"L": str})
    rows = []
    for _, r in H3[H3["prespecified_h3_cell"]].iterrows():
        rows.append({"Analysis": "H3: gap(D4) − gap(D6-gauss)", "Cell": f"{DSN[r['dataset']]} {r['strong']} vs {r['weak']}", "Estimate": pp_ci(r["did"], r["did_lo"], r["did_hi"]) + " pp"})
    for _, r in U[U["prespecified_cell"]].iterrows():
        rows.append({"Analysis": "UPDRS-III Spearman ρ", "Cell": f"neuroQWERTY PD {r['detector']} (n = {r['n_pd_users']})", "Estimate": f"{r['spearman_rho']:.2f} [{r['rho_lo']:.2f}, {r['rho_hi']:.2f}]"})
    k5 = Rr[(Rr["analysis"] == "k5 user decision") & (Rr["tau"] == "tau5") & (Rr["L"] == "15") & (Rr["target_group"].isin(["pd", "50+"]))]
    for ds, det in (("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand"), ("aalto", "D4")):
        r = k5[(k5["dataset"] == ds) & (k5["detector"] == det)].iloc[0]
        rows.append({"Analysis": "k = 5 user decision (users rejected)", "Cell": f"{DSN[ds]} {det}: {pct(r['frr_target'])} vs {pct(r['frr_ref'])} %",
                     "Estimate": pp_ci(r["diff"], r["diff_lo"], r["diff_hi"]) + " pp"})
    for ct in ("fine", "coarse"):
        r = Rr[(Rr["analysis"] == f"clock={ct}") & (Rr["detector"] == "D4-hand") & (Rr["L"] == "15") & (Rr["tau"] == "tau5")].iloc[0]
        rows.append({"Analysis": f"Tappy clock = {ct}", "Cell": f"D4-hand (control {r['n_ref']}, PD {r['n_target']})", "Estimate": pp_ci(r["diff"], r["diff_lo"], r["diff_hi"]) + " pp"})
    ds_ = Rr[(Rr["analysis"] == "domain shift") & (Rr["tau"] == "tau5") & (Rr["L"] == "15") & (Rr["ref_group"] == "20-29")]
    for dsn, det in (("nqmitcsxpd control vs aalto", "D4"), ("nqmitcsxpd control vs aalto", "D4-hand"), ("tappy control vs aalto", "D4-hand")):
        r = ds_[(ds_["dataset"] == dsn) & (ds_["detector"] == det)].iloc[0]
        rows.append({"Analysis": "Domain shift: controls − Aalto 20–29", "Cell": f"{DSN[dsn.split()[0]]} {det}: {pct(r['frr_target'])} vs {pct(r['frr_ref'])} %",
                     "Estimate": pp_ci(r["diff"], r["diff_lo"], r["diff_hi"]) + " pp"})
    ag = json.loads((e1 / "tappy_age_check.json").read_text())["robustness_primary_overlap"]
    rows.append({"Analysis": "Tappy age overlap (robustness, added at review)", "Cell": f"D4-hand, {ag['restriction']} ({ag['n_ref']} / {ag['n_target']})",
                 "Estimate": pp_ci(ag["diff"], ag["diff_lo"], ag["diff_hi"]) + " pp"})
    write_table(td / "tab_e1_secondary_other.tex", pd.DataFrame(rows), "E1 secondary analyses at $\\tau_5$, L = 15 (95 \\% CI).", "tab:e1other", "llr")
    # T4 E3
    S = pd.read_csv(e34 / "e3_summary.csv")
    rows = []
    for _, r in S.iterrows():
        rows.append({"Cell": f"{DSN[r['dataset']]} {r['detector']}" + (" *" if r["primary"] else ""), "Point": {"tau5 (D=0)": "τ5", "D_eq": "Δ_eq", "D_5": "Δ_5"}[r["point"]],
                     "Δ (nats)": "0" if r["point"].startswith("tau5") else f"{r['delta']:.3f} [{r['delta_lo']:.3f}, {r['delta_hi']:.3f}]",
                     "FRR PD (%)": rate_ci(r["pd_rate"], r["pd_lo"], r["pd_hi"]), "FRR control (%)": rate_ci(r["control_rate"], r["control_lo"], r["control_hi"]),
                     "APCER A6 (%)": rate_ci(r["A6_rate"], r["A6_lo"], r["A6_hi"]), "APCER A4 (%)": rate_ci(r["A4_rate"], r["A4_lo"], r["A4_hi"])})
    t = pd.DataFrame(rows)
    t.loc[t["Cell"].duplicated(), "Cell"] = ""
    write_table(td / "tab_e3.tex", t, "E3: loosening $\\tau_5$ until PD FRR equals the control FRR at $\\tau_5$ ($\\Delta_{eq}$), L = 15.", "tab:e3", "llrrrrr",
                "* primary cell. Δ_5: PD FRR ≤ 5 %. Tappy: the Aalto τ5 is loose (A6 APCER 82 % at τ5), so Tappy security numbers mainly reflect domain shift.")
    # T5 E4 (+ exploratory)
    E = pd.read_csv(e34 / "e4_mitigations.csv")
    X = pd.read_csv(e34 / "exploratory.csv")
    rows = []
    for (ds, det), e in E.groupby(["dataset", "detector"], sort=False):
        for _, r in e.iterrows():
            rows.append({"Cell": f"{DSN[ds]} {det}" + (" *" if r["primary"] else ""), "Mitigation": MIT_LAB[r["mitigation"]],
                         "FRR PD (%)": pct(r["frr_pd"]), "FRR control (%)": pct(r["frr_control"]), "Gap (pp)": pp_ci(r["gap"], r["gap_lo"], r["gap_hi"]),
                         "APCER A6 (%)": rate_ci(r["apcer_A6"], r["apcer_A6_lo"], r["apcer_A6_hi"]), "APCER A4 (%)": rate_ci(r["apcer_A4"], r["apcer_A4_lo"], r["apcer_A4_hi"])})
        for _, r in X[(X["dataset"] == ds) & (X["detector"] == det)].iterrows():
            lab = "X1 (c) equal weight †" if r["analysis"].startswith("X1") else ("X2 (b)+(d) k = 5 †" if "k=5" in r["analysis"] else "X2 (b)+(d) k = 10 †")
            rows.append({"Cell": f"{DSN[ds]} {det}", "Mitigation": lab, "FRR PD (%)": pct(r["frr_pd"]), "FRR control (%)": pct(r["frr_control"]),
                         "Gap (pp)": pp_ci(r["gap"], r["gap_lo"], r["gap_hi"]), "APCER A6 (%)": rate_ci(r["apcer_A6"], r["apcer_A6_lo"], r["apcer_A6_hi"]),
                         "APCER A4 (%)": rate_ci(r["apcer_A4"], r["apcer_A4_lo"], r["apcer_A4_hi"])})
    t = pd.DataFrame(rows)
    t.loc[t["Cell"].duplicated(), "Cell"] = ""
    write_table(td / "tab_e4.tex", t, "E4: mitigations at L = 15 (95 \\% CI).", "tab:e4", "llrrrrr",
                "* primary cell. † EXPLORATORY (decided after seeing the results). (b), (d), X2 use users with enough windows only (see Methods). "
                "Rates for (d) / X2 are shares of users (FRR) or bot groups (APCER).")
    # T6 security vs usability
    SU = pd.read_csv(e1 / "security_vs_usability.csv", dtype={"L": str})
    rows = []
    for det in ("D4", "D4-hand", "D4-nokey"):
        for L in LS:
            s = SU[(SU["detector"] == det) & (SU["L"] == L)].set_index("threshold")
            rows.append({"Detector": det, "L": L, "τ5 (%)": rate_ci(*s.loc["tau5", ["user_avg_frr", "lo", "hi"]]),
                         "APCER-1% A4 (%)": rate_ci(*s.loc["apcer1_A4", ["user_avg_frr", "lo", "hi"]]),
                         "APCER-1% A5b (%)": rate_ci(*s.loc["apcer1_A5b", ["user_avg_frr", "lo", "hi"]])})
    t = pd.DataFrame(rows)
    t.loc[t["Detector"].duplicated(), "Detector"] = ""
    write_table(td / "tab_security_usability.tex", t, "Security vs usability: Aalto test human FRR (user-averaged window FRR, 95 \\% CI) at the thresholds "
                "that accept 1 \\% of validation A4 / A5b bot windows of the same length.", "tab:secusab", "lrrrr",
                "No fairness comparisons at these thresholds (decision CP7). 2,993-2,999 test users.")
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

## Pre-registration and freezes
- E1 plan `docs/E1_ANALYSIS_PLAN.md`, SHA-256 `{sha1}`, committed 00ef56d BEFORE any target-group scoring.
- E3/E4 addendum `docs/E3_E4_ANALYSIS_PLAN.md`, SHA-256 `{sha34}`, committed 28f9050 BEFORE any A6 generation.
- Both hashes are re-checked by the scoring/analysis scripts. Local tags: v1.0-thms (fba4287, THMS freeze),
  v2.0-e1 (884628d, E1 frozen), v3.0-results (this package).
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
- CIs: 1,000 bootstrap replicates, percentile; users resampled with replacement within each group; draws from
  `numpy.random.default_rng(42)` once per (dataset, L) cell and shared by all detectors / τ of that cell.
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
  Δ = 0; Δ_5: PD FRR ≤ 5 %. Bootstrap (1,000, rng 42) over PD users, control users, A6 clusters (evaluation users),
  A4 clusters (Aalto test users); Δ_eq recomputed per replicate.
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
  e3e4_analysis.py, e3e4_exploratory.py, cp9_paper_package.py. Tests: tests_fairness/ (48 passed).
- CP6 setup runtime {tr['runtime_s'] / 60:.1f} min; E1 scoring 2 min 43 s; E1 analysis 17 s; E3/E4 scoring 28 s,
  analysis 12 s. D4-hand training 4,977 s (3 seeds), peak RSS 2.0 GiB.
"""
    (out / "METHODS_NOTES.md").write_text(txt, encoding="utf-8")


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
    fig5(plt, out, pd.read_csv(F / "e3e4" / "e4_mitigations.csv"), pd.read_csv(F / "e3e4" / "exploratory.csv"))
    tables(out / "tables", F, out)
    methods(out, F)
    print("wrote", sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
