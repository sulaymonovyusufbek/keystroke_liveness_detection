#!/usr/bin/env python3
"""Supplementary Table S2 (CP11, two-way / cluster bootstrap for bot acceptance) from results/paper/cp11_two_way.csv.

    python experiments/cp11_table_s2.py

No computation beyond formatting. Writes results/paper/tab_s2_cp11.csv (numbers in %) and
results/paper/tables/tab_s2_cp11.tex (booktabs longtable; same writer as the CP9 package). Local only.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.cp10_robustness import clopper_pearson  # noqa: E402
from experiments.cp9_paper_package import write_table  # noqa: E402

DSN = {"nqmitcsxpd": "neuroQWERTY", "tappy": "Tappy"}
CELL_ORDER = [("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand")]
AN_ORDER = {"E4(b)": 0, "X2": 1, "E4(d)": 2}


def p(x: float) -> str:
    if pd.isna(x):
        return "–"
    v = 100 * x
    return f"{v:.2f}" if abs(v) < 1 else f"{v:.1f}"


def iv(lo: float, hi: float) -> str:
    return "–" if pd.isna(lo) or pd.isna(hi) else f"[{p(lo)}, {p(hi)}]"


def main() -> None:
    out = REPO / "results" / "paper"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(out / "cp11_two_way.csv")
    R["within"] = R["variant"].str.contains("SENSITIVITY")
    R["_c"] = [CELL_ORDER.index((d, t)) for d, t in zip(R["dataset"], R["detector"])]
    R["_a"] = R["mitigation"].map(AN_ORDER)
    R["_k"] = R["k"].fillna(0)
    R = R.sort_values(["_c", "_a", "_k", "bot", "within"], kind="mergesort").reset_index(drop=True)
    zero = (R["dataset"] == "nqmitcsxpd") & (R["mitigation"] == "E4(d)") & (R["bot"] == "A6")
    # group-level limit with x = groups accepted under ANY seed (same rule as the cluster-level limit; integer x)
    R["cp_group_hi"] = [clopper_pearson(x, int(n))[1] if z else np.nan
                        for x, n, z in zip(R["accepted_groups_any_seed"], R["n_windows_or_groups"], zero)]

    csv = pd.DataFrame({
        "dataset": R["dataset"].map(DSN), "detector": R["detector"], "primary_cell": R["primary"], "analysis": R["mitigation"],
        "bot": R["bot"], "k": R["k"], "grouping": np.where(R["mitigation"] == "E4(b)", "per window (pre-specified)",
                                                           np.where(R["within"], "within source (sensitivity)", "random (pre-specified)")),
        "estimate_pct": 100 * R["estimate"],
        "ci_old_lo_pct": 100 * R["ci_old_lo"], "ci_old_hi_pct": 100 * R["ci_old_hi"],
        "ci_new_pct_lo_pct": 100 * R["ci_new_pct_lo"], "ci_new_pct_hi_pct": 100 * R["ci_new_pct_hi"],
        "ci_new_bca_lo_pct": 100 * R["ci_new_bca_lo"], "ci_new_bca_hi_pct": 100 * R["ci_new_bca_hi"],
        "n_targets": R["n_targets"], "n_source_clusters": R["n_source_clusters"], "n_windows_or_groups": R["n_windows_or_groups"],
        "accepted_groups_any_seed": R["accepted_groups_any_seed"].where(zero),
        "cp_upper_group_pct": (100 * R["cp_group_hi"]).where(zero),
        "n_clusters_cp": R["n_clusters_cp"].where(zero), "accepted_clusters_any_seed": R["accepted_clusters_any_seed"].where(zero),
        "cp_upper_cluster_pct": (100 * R["cp_cluster_hi"]).where(zero),
    })
    csv.to_csv(out / "tab_s2_cp11.csv", index=False)

    def units(r) -> str:
        n = f"{int(r['n_windows_or_groups']):,}" + (" win." if r["mitigation"] == "E4(b)" else " gr.")
        t = "" if pd.isna(r["n_targets"]) else f"{int(r['n_targets'])} × "
        return f"{t}{int(r['n_source_clusters']):,} / {n}"

    rows, prev = [], None
    for i, r in R.iterrows():
        cell = f"{DSN[r['dataset']]} {r['detector']}" + (" *" if r["primary"] else "")
        lim = "–"
        if zero[i]:
            lim = f"{p(r['cp_group_hi'])} ({int(r['accepted_groups_any_seed'])}/{int(r['n_windows_or_groups'])} gr.); " \
                  f"{p(r['cp_cluster_hi'])} ({int(r['accepted_clusters_any_seed'])}/{int(r['n_clusters_cp'])} pat.)"
        rows.append({"Cell": cell if cell != prev else "", "Analysis": r["mitigation"], "Bot": r["bot"],
                     "k": "–" if pd.isna(r["k"]) else str(int(r["k"])),
                     "Grouping": "–" if r["mitigation"] == "E4(b)" else ("within source †" if r["within"] else "random"),
                     "Estimate (%)": p(r["estimate"]), "CP10 CI": iv(r["ci_old_lo"], r["ci_old_hi"]),
                     "CP11 percentile": iv(r["ci_new_pct_lo"], r["ci_new_pct_hi"]), "CP11 BCa": iv(r["ci_new_bca_lo"], r["ci_new_bca_hi"]),
                     "Targets × sources / units": units(r), "CP upper: group; cluster (%)": lim})
        prev = cell
    note = ("ROBUSTNESS (CP11, added after results; deviations/CP11_two_way_bootstrap.md). * primary cell. Estimates are the "
            "pre-specified values (unchanged) except † = SENSITIVITY grouping (k consecutive windows of one source). CP10 CI: 20,000-"
            "replicate percentile interval of the main tables (E4(b), X2: target users resampled; E4(d): groups resampled as "
            "independent). CP11: 20,000 replicates; E4(b) and X2 resample target users and A4 source users (2,999 Aalto test users) "
            "jointly, APCER* = (w' M v) / (sum(w) (n . v)); E4(d) resamples source clusters (A4: Aalto test users; A6: source PD patients) "
            "with all their windows and, for random grouping, re-shuffles them into groups of k in every replicate. BCa: "
            "leave-one-cluster-out jackknife (targets and sources); – = not computable (all replicates 0). Units: windows (win.) "
            "or groups of k (gr.). Zero cells (neuroQWERTY A6, E4(d)): upper limit of the exact two-sided 95 % Clopper–Pearson "
            "interval, group level (n = groups) and cluster level (n = source patients; a patient counts as accepted if a group "
            "containing one of their windows is accepted under any seed; groups likewise).")
    write_table(out / "tables" / "tab_s2_cp11.tex", pd.DataFrame(rows),
                "Supplementary Table S2. Two-way / cluster bootstrap intervals for bot acceptance (APCER, \\%) at L = 15.",
                "tab:s2cp11", "lllllrlllll", note=note, long=True)
    print(f"wrote {out / 'tab_s2_cp11.csv'} ({len(csv)} rows) and {out / 'tables' / 'tab_s2_cp11.tex'}")


if __name__ == "__main__":
    main()
