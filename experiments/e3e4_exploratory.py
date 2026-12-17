#!/usr/bin/env python3
"""E3 / E4 EXPLORATORY analyses (decided by the user at the CP8 review, AFTER seeing the results; not pre-registered).

    python experiments/e3e4_exploratory.py [--mode full|quick]

X1  Mitigation (c) with EQUAL WEIGHT PER CONTROL USER: tau5 = weighted 5 % quantile of the target controls' window
    scores, each window weighted 1 / n_windows(user) (every control user contributes weight 1). Control FRR 2-fold
    cross-fitted (same folds as (c)); PD FRR and APCER(A6 / A4) at tau from all controls.
X2  Combined (b) + (d): per-user calibration (enrollment = first 5 windows in recording order; normalised score =
    score - median(enrollment)), then ONE decision on the median normalised score of the NEXT k windows (6..5+k),
    k = 5 and k = 10; users with >= 15 windows (same users for both k). tau5 = 5 % quantile (frozen rule) of Aalto
    validation users' decision scores built the same way. FRR = share of users rejected (seed mean). A6: the bot
    windows copying a user's non-enrollment windows, in recording order, cut into disjoint groups of k; each group
    normalised with that user's enrollment; APCER = share of groups accepted (cluster bootstrap by user). A4: the A4
    test windows shuffled (rng 42) into disjoint groups of k; APCER = mean over target users (PD + control, the users
    used) of the share of groups accepted after normalising with the user's enrollment.
Cells: neuroQWERTY D4, Tappy D4-hand (and neuroQWERTY D4-hand), L = 15. Writes e3e4/exploratory.csv.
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

from adapters.thms import _check_sidecar, thresholds_from_val  # noqa: E402
from core.paths import OUTPUTS_FAIRNESS  # noqa: E402
from experiments.e1_analysis import ci  # noqa: E402
from experiments.e3e4_analysis import (CELLS, L, SEED, aalto_order, apcer_cluster, boot_counts, cols, frr_user,  # noqa: E402
                                       gap_row)


def weighted_tau(scores: np.ndarray, users: np.ndarray, q: float = 0.05) -> float:
    """Smallest score s with (weight of windows with score <= s) >= q * total; weights 1 / n_windows(user)."""
    u, inv, n = np.unique(users, return_inverse=True, return_counts=True)
    w = 1.0 / n[inv]
    o = np.argsort(scores, kind="mergesort")
    cw = np.cumsum(w[o]) / w.sum()
    return float(scores[o][np.searchsorted(cw, q, side="left")])


def x1(h, b6, A4, det, rng) -> dict:
    cs = cols(h, det)
    groups = {g: np.sort(h.loc[h["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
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
    r = gap_row({"analysis": "X1 (c) equal weight per control user", "metric": "user-avg window FRR (controls 2-fold cross-fit)"}, u, groups)
    for name, bd in (("A6", b6), ("A4", A4)):
        r[f"apcer_{name}"], r[f"apcer_{name}_lo"], r[f"apcer_{name}_hi"] = apcer_cluster(bd, det, tc, rng)
    in_s = frr_user(ctrl, det, tc)
    r["control_frr_in_sample"] = float(in_s.mean())
    return r


def ordered(h: pd.DataFrame, order: pd.DataFrame) -> pd.DataFrame:
    return h.merge(order[["window_id", "file", "first_event"]], on="window_id").sort_values(["user_id", "file", "first_event"], kind="mergesort")


def x2(h, b6, A4, val, order, det) -> list[dict]:
    cs = cols(h, det)
    ho, vo = ordered(h, order), aalto_order(val)
    for df in (ho, vo):
        df["_pos"] = df.groupby("user_id").cumcount()
        df["_n"] = df.groupby("user_id")["window_id"].transform("size")
    ho, vo = ho[ho["_n"] >= 15], vo[vo["_n"] >= 15]
    med_h = ho[ho["_pos"] < 5].groupby("user_id")[cs].median()
    med_v = vo[vo["_pos"] < 5].groupby("user_id")[cs].median()
    groups = {g: np.sort(ho.loc[ho["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
    pos_of = dict(zip(ho["window_id"], ho["_pos"]))
    rows = []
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
        r = gap_row({"analysis": f"X2 (b)+(d) enroll 5 + next k={k}", "metric": "share of users rejected"}, rej / len(cs), groups)
        r["n_val_users"] = int(vs["user_id"].nunique())
        # A6: groups of k bot windows per eval user (non-enrollment windows, recording order)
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
        a_u, n_u = acc.groupby(gu).sum(), acc.groupby(gu).size().astype(float)
        W = boot_counts(len(a_u), rng)
        r["apcer_A6"] = float(a_u.sum() / n_u.sum())
        r["apcer_A6_lo"], r["apcer_A6_hi"] = ci((W @ a_u.to_numpy()) / (W @ n_u.to_numpy()))
        r["n_groups_A6"], r["n_users_A6"] = int(n_u.sum()), int(len(a_u))
        # A4: disjoint random groups of k, normalised with every used target user's enrollment
        perm = np.random.default_rng(SEED).permutation(len(A4))
        ng = len(A4) // k
        grp = perm[: ng * k].reshape(ng, k)
        users = np.r_[groups["control"], groups["pd"]]
        per_user = np.zeros(len(users))
        for c in cs:
            gm = np.sort(np.median(A4[c].to_numpy()[grp], axis=1))
            per_user += 1 - np.searchsorted(gm, taus[c] + med_h.loc[users, c].to_numpy(), side="left") / ng
        per_user /= len(cs)
        W = boot_counts(len(per_user), rng)
        r["apcer_A4"] = float(per_user.mean())
        r["apcer_A4_lo"], r["apcer_A4_hi"] = ci((W @ per_user) / W.sum(1))
        r["n_groups_A4"] = ng
        rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    a = ap.parse_args()
    cp6, e1, out = (OUTPUTS_FAIRNESS / a.mode / x for x in ("cp6", "e1", "e3e4"))
    _check_sidecar(cp6 / "thresholds.json")
    A4 = pd.read_parquet(out / "scores" / f"a4_test_L{L}.parquet")
    val = pd.read_parquet(cp6 / "scores" / f"aalto_val_orig_L{L}.parquet")
    rows = []
    for ds, det in CELLS:
        h = pd.read_parquet(e1 / "scores" / f"{ds}_L{L}.parquet")
        b6 = pd.read_parquet(out / "scores" / f"a6_{ds}_L{L}.parquet")
        order = pd.read_parquet(out / f"window_order_{ds}.parquet")
        rng = np.random.default_rng(SEED)
        for r in [x1(h, b6, A4, det, rng)] + x2(h, b6, A4, val, order, det):
            rows.append({"dataset": ds, "detector": det, "label": "EXPLORATORY (decided after results, CP8 review)", **r})
    X = pd.DataFrame(rows)
    X.to_csv(out / "exploratory.csv", index=False)
    (out / "exploratory_meta.json").write_text(json.dumps({"note": "EXPLORATORY, not pre-registered", "seed": SEED}, indent=1))
    pd.set_option("display.width", 250)
    print(X[["dataset", "detector", "analysis", "n_control", "n_pd", "frr_control", "frr_pd", "gap", "gap_lo", "gap_hi", "apcer_A6", "apcer_A4"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
