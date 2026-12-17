#!/usr/bin/env python3
"""E1 caveat check (CP7 review, SECONDARY robustness analysis requested after the results; not in the plan's list).

    python experiments/e1_tappy_age_check.py [--mode full|quick]

Tappy PD vs control age distribution (mean, median, IQR, range; Mann-Whitney U) from the user files, for all
labelled users and for the users of the primary cell (L = 15). The primary comparison (D4-hand, tau5, L = 15,
user-averaged window FRR, bootstrap as in the plan) is re-run on users with known age inside the overlapping age
range [max(min_control, min_pd), min(max_control, max_pd)] of the L = 15 cell. Writes e1/tappy_age_check.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from core.paths import OUTPUTS_FAIRNESS  # noqa: E402
from experiments.e1_analysis import Draws, compare, user_frr  # noqa: E402
from adapters.thms import _check_sidecar  # noqa: E402


def desc(a: pd.Series) -> dict:
    a = a.dropna()
    return {"n_known": int(len(a)), "mean": float(a.mean()), "sd": float(a.std()), "median": float(a.median()),
            "q25": float(a.quantile(.25)), "q75": float(a.quantile(.75)), "min": float(a.min()), "max": float(a.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    a = ap.parse_args()
    e1, cp6 = OUTPUTS_FAIRNESS / a.mode / "e1", OUTPUTS_FAIRNESS / a.mode / "cp6"
    _check_sidecar(cp6 / "thresholds.json")
    thr = json.loads((cp6 / "thresholds.json").read_text())
    users = pd.read_parquet(REPO / "outputs_repro" / "cp4" / "tappy_users.parquet").set_index("user_id")
    df = pd.read_parquet(e1 / "scores" / "tappy_L15.parquet")
    cell = users.loc[df["user_id"].unique()]
    out = {"note": "SECONDARY robustness check requested at CP7 review (after results)"}
    for name, u in (("all_labelled", users), ("L15_cell", cell)):
        c, p = u.loc[u["group"] == "control", "age"], u.loc[u["group"] == "pd", "age"]
        out[name] = {"control": {"n": int(len(c)), **desc(c)}, "pd": {"n": int(len(p)), **desc(p)},
                     "mannwhitney_p": float(stats.mannwhitneyu(c.dropna(), p.dropna()).pvalue)}
    lo = max(out["L15_cell"]["control"]["min"], out["L15_cell"]["pd"]["min"])
    hi = min(out["L15_cell"]["control"]["max"], out["L15_cell"]["pd"]["max"])
    keep = cell.index[(cell["age"] >= lo) & (cell["age"] <= hi)]
    sub = df[df["user_id"].isin(keep)]
    dr = Draws({g: np.sort(sub.loc[sub["group"] == g, "user_id"].unique()) for g in ("control", "pd")})
    u = user_frr(df, "D4-hand", "15", thr, "tau5")
    r, _ = compare({"dataset": "tappy", "detector": "D4-hand", "L": "15", "tau": "tau5", "restriction": f"known age in [{lo:g}, {hi:g}]"},
                   dr, "control", dr, "pd", u, u)
    c2, p2 = cell.loc[keep][cell.loc[keep, "group"] == "control"]["age"], cell.loc[keep][cell.loc[keep, "group"] == "pd"]["age"]
    r["age_restricted"] = {"control": desc(c2), "pd": desc(p2), "mannwhitney_p": float(stats.mannwhitneyu(c2, p2).pvalue)}
    out["robustness_primary_overlap"] = r
    (e1 / "tappy_age_check.json").write_text(json.dumps(out, indent=1, default=float))
    for k in ("all_labelled", "L15_cell"):
        o = out[k]
        print(k, {g: f"n={o[g]['n']} known={o[g]['n_known']} mean {o[g]['mean']:.1f} median {o[g]['median']:.0f} IQR {o[g]['q25']:.0f}-{o[g]['q75']:.0f} range {o[g]['min']:.0f}-{o[g]['max']:.0f}" for g in ("control", "pd")}, f"MWU p={o['mannwhitney_p']:.2f}")
    print(f"overlap [{lo:g},{hi:g}]: control {r['n_ref']} {r['frr_ref']:.3f}, PD {r['n_target']} {r['frr_target']:.3f}, diff {r['diff']:+.3f} ({r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}), ratio {r['ratio']:.2f}")


if __name__ == "__main__":
    main()
