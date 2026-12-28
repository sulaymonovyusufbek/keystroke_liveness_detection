#!/usr/bin/env python3
"""CP11: two-way cluster bootstrap for bot acceptance (deviations/CP11_two_way_bootstrap.md; SHA-256 checked).

    python experiments/cp11_two_way.py [--mode full|quick] [--B 20000] [--n-jobs 6]

ROBUSTNESS re-analysis, added after results. No window is scored and no estimate of record changes: reads the saved
E1 / E3-E4 scores and CP6 thresholds exactly as experiments/cp10_robustness.py does, recomputes the E4 / X2
thresholds with the same code, and ASSERTS that every pre-specified point estimate equals the saved CP10 value.

  E4(b) A4      M[t, s] = accepted A4 windows of source s under target t's enrolment (seed-averaged);
                APCER* = (w' M v) / (sum(w) (n . v)), w = target-user counts, v = source-user counts.
  X2 A4         (1) pre-specified random grouping: two-way bootstrap with per-replicate regrouping;
                (2) sensitivity: groups of k consecutive windows within a source user, two-way bootstrap.
  E4(d) A4, A6  (i) pre-specified random grouping: cluster bootstrap with per-replicate regrouping;
                (ii) sensitivity: groups within a source cluster, cluster bootstrap.
Writes results/paper/cp11_two_way.csv and outputs_fairness/<mode>/cp11/run_meta.json.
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
from joblib import Parallel, delayed  # noqa: E402

from adapters.thms import _check_sidecar, thresholds_from_val  # noqa: E402
from experiments import e1_analysis as e1  # noqa: E402
from experiments.cp10_robustness import bca, clopper_pearson, thresholds  # noqa: E402
from experiments.e1_analysis import ci  # noqa: E402
from experiments.e3e4_analysis import CELLS, PRIMARY, aalto_order, cols, enroll_split  # noqa: E402
from experiments.e3e4_exploratory import ordered  # noqa: E402

NOTE_SHA = "0a0f39dceceb393e9e7da9824e4d1a7d52e358ba9c0e2f5796758537917af55e"
SEED, L = 42, "15"
LABEL = "ROBUSTNESS (CP11, added after results)"
CODE = {"b": 1, "x2_random": 2, "x2_within": 3, "d_i_A4": 4, "d_i_A6": 5, "d_ii_A4": 6, "d_ii_A6": 7}
CHUNK = 500
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:5.0f}s] {msg}", flush=True)


# ============================================================================================ building blocks
def rngs(cell: int, analysis: str, k: int) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    """Independent streams: target counts, source counts, per-replicate regrouping."""
    base = [SEED, 11, cell, CODE[analysis], k]
    return tuple(np.random.default_rng(np.random.SeedSequence(base + [i])) for i in range(3))


def counts(rng: np.random.Generator, n: int, m: int) -> np.ndarray:
    """(m, n) multinomial resampling counts (n units drawn with replacement), as cp10_robustness.boot_apply."""
    idx = rng.integers(0, n, size=(m, n))
    return np.bincount((idx + (np.arange(m) * n)[:, None]).ravel(), minlength=m * n).reshape(m, n).astype("float64")


def source_blocks(src: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For rows already ordered by source: (unique sources, block starts, block sizes)."""
    first = np.r_[True, src[1:] != src[:-1]]
    starts = np.flatnonzero(first)
    sizes = np.diff(np.r_[starts, len(src)])
    return src[starts], starts, sizes


def expand(v: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Row indices of the resampled clusters: block s repeated v[s] times (in cluster order)."""
    rep = np.repeat(np.arange(len(v)), v.astype("int64"))
    ln = sizes[rep]
    off = np.repeat(starts[rep] - np.r_[0, np.cumsum(ln)[:-1]], ln)
    return off + np.arange(ln.sum())


def group_medians(X: np.ndarray, rows: np.ndarray, k: int) -> np.ndarray:
    """(ng, n_seeds) medians of consecutive groups of k of ``rows`` (remainder dropped)."""
    ng = len(rows) // k
    g = rows[: ng * k].reshape(ng, k)
    return np.median(X[g], axis=1)


def within_groups(src: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Groups of k consecutive rows within each source block (rows ordered by source; remainder dropped).
    Returns (group row matrix (ng, k), source position of each group)."""
    u, starts, sizes = source_blocks(src)
    rows, gsrc = [], []
    for j, (st, sz) in enumerate(zip(starts, sizes)):
        ng = sz // k
        if ng:
            rows.append(np.arange(st, st + ng * k).reshape(ng, k))
            gsrc.append(np.full(ng, j))
    return np.concatenate(rows), np.concatenate(gsrc)


def two_way(M: np.ndarray, n: np.ndarray, B: int, rt, rs) -> dict[str, np.ndarray]:
    """Replicates of (w' M v) / (sum w (n . v)) and the one-way versions with the same draws."""
    T, S = M.shape
    out = {"two": [], "targets": [], "sources": []}
    mt, ms, N = M.sum(1), M.sum(0), n.sum()
    for i in range(0, B, CHUNK):
        m = min(CHUNK, B - i)
        W, V = counts(rt, T, m), counts(rs, S, m)
        out["two"].append(((W @ M) * V).sum(1) / (W.sum(1) * (V @ n)))
        out["targets"].append((W @ mt) / (W.sum(1) * N))
        out["sources"].append((V @ ms) / (T * (V @ n)))
    return {key: np.concatenate(val) for key, val in out.items()}


def two_way_jack(M: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-target-out and leave-one-source-out values of 1'M1 / (T N)."""
    T, tot, N = M.shape[0], M.sum(), n.sum()
    return (tot - M.sum(1)) / ((T - 1) * N), (tot - M.sum(0)) / (T * (N - n))


def ratio_boot(a: np.ndarray, g: np.ndarray, B: int, rs) -> np.ndarray:
    out = []
    for i in range(0, B, CHUNK):
        m = min(CHUNK, B - i)
        V = counts(rs, len(a), m)
        out.append((V @ a) / (V @ g))
    return np.concatenate(out)


def intervals(r: dict, est: float, reps: np.ndarray, jacks: list[np.ndarray], prefix: str = "ci_new") -> None:
    lo, hi = ci(np.asarray(reps, dtype="float64"))
    blo, bhi = bca(est, reps, jacks)
    r[f"{prefix}_pct_lo"], r[f"{prefix}_pct_hi"] = lo, hi
    r[f"{prefix}_bca_lo"], r[f"{prefix}_bca_hi"] = blo, bhi


# ============================================================================================ analyses (workers)
def m_matrix(Xs: np.ndarray, starts: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """M[t, s] = seed-averaged count of rows of block s with score >= thr[t, seed]. Xs rows ordered by block."""
    T, ns = thr.shape
    M = np.zeros((T, len(starts)))
    for c in range(ns):
        acc = (Xs[None, :, c] >= thr[:, c][:, None]).astype(np.int32)
        M += np.add.reduceat(acc, starts, axis=1)
    return M / ns


def run_b(cell, Xs, starts, sizes, thr, B):
    M = m_matrix(Xs, starts, thr)
    n = sizes.astype("float64")
    est = float(M.sum() / (M.shape[0] * n.sum()))
    rt, rs, _ = rngs(cell, "b", 0)
    reps = two_way(M, n, B, rt, rs)
    jt, js = two_way_jack(M, n)
    r = {"estimate": est, "n_targets": M.shape[0], "n_source_clusters": M.shape[1], "n_windows_or_groups": int(n.sum())}
    intervals(r, est, reps["two"], [jt, js])
    intervals(r, est, reps["targets"], [jt], "ci_targets_only")
    intervals(r, est, reps["sources"], [js], "ci_sources_only")
    return r


def run_x2_within(cell, k, Xs, src, thr, B):
    """X2 sensitivity: groups of k consecutive windows within a source user; two-way bootstrap."""
    grp, gsrc = within_groups(src, k)
    med = np.median(Xs[grp], axis=1)                                     # (ng, seeds)
    gstarts = np.flatnonzero(np.r_[True, gsrc[1:] != gsrc[:-1]])
    M = m_matrix(med, gstarts, thr)
    g = np.diff(np.r_[gstarts, len(gsrc)]).astype("float64")
    est = float(M.sum() / (M.shape[0] * g.sum()))
    rt, rs, _ = rngs(cell, "x2_within", k)
    reps = two_way(M, g, B, rt, rs)
    jt, js = two_way_jack(M, g)
    r = {"estimate": est, "n_targets": M.shape[0], "n_source_clusters": M.shape[1], "n_windows_or_groups": int(g.sum())}
    intervals(r, est, reps["two"], [jt, js])
    intervals(r, est, reps["targets"], [jt], "ci_targets_only")
    intervals(r, est, reps["sources"], [js], "ci_sources_only")
    return r


def regroup_share(Xs_rows: np.ndarray, k: int, thr: np.ndarray) -> np.ndarray:
    """Per-target (or single-threshold) share of groups accepted: thr (T, seeds); groups = consecutive k of the rows."""
    ng = len(Xs_rows) // k
    med = np.median(Xs_rows[: ng * k].reshape(ng, k, -1), axis=1)       # (ng, seeds)
    share = np.zeros(thr.shape[0])
    for c in range(thr.shape[1]):
        ms = np.sort(med[:, c])
        share += 1 - np.searchsorted(ms, thr[:, c], side="left") / ng
    return share / thr.shape[1]


def run_x2_random(cell, k, X, src_order, starts, sizes, perm0, thr, B):
    """X2 pre-specified random grouping (estimate from the CP10 permutation perm0 of the loaded A4 rows);
    two-way bootstrap with per-replicate regrouping. src_order: loaded-row indices sorted by source."""
    per_t = regroup_share(X[perm0], k, thr)
    est = float(per_t.mean())
    rt, rs, rg = rngs(cell, "x2_random", k)
    T, S = thr.shape[0], len(starts)
    reps = np.empty(B)
    for i in range(0, B, CHUNK):
        m = min(CHUNK, B - i)
        W, V = counts(rt, T, m), counts(rs, S, m)
        for j in range(m):
            rows = src_order[expand(V[j], starts, sizes)]
            rows = rows[rg.permutation(len(rows))]
            reps[i + j] = float(W[j] @ regroup_share(X[rows], k, thr) / W[j].sum())
    # jackknife: targets (fixed pre-specified grouping); sources (drop the source's rows from perm0, regroup)
    jt = (per_t.sum() - per_t) / (T - 1)
    src_of_row = np.empty(len(X), dtype="int64")
    src_of_row[src_order] = np.repeat(np.arange(S), sizes)
    sp = src_of_row[perm0]
    js = np.array([regroup_share(X[perm0[sp != s]], k, thr).mean() for s in range(S)])
    r = {"estimate": est, "n_targets": T, "n_source_clusters": S, "n_windows_or_groups": len(perm0) // k}
    intervals(r, est, reps, [jt, js])
    return r


def run_d_i(cell, k, bot, X, src_order, starts, sizes, perm0, tk, B):
    """E4(d) (i): pre-specified random grouping; cluster bootstrap with per-replicate regrouping."""
    thr = tk[None, :]
    est = float(regroup_share(X[perm0], k, thr)[0])
    _, rs, rg = rngs(cell, f"d_i_{bot}", k)
    S = len(starts)
    reps = np.empty(B)
    for i in range(0, B, CHUNK):
        m = min(CHUNK, B - i)
        V = counts(rs, S, m)
        for j in range(m):
            rows = src_order[expand(V[j], starts, sizes)]
            rows = rows[rg.permutation(len(rows))]
            reps[i + j] = regroup_share(X[rows], k, thr)[0]
    src_of_row = np.empty(len(X), dtype="int64")
    src_of_row[src_order] = np.repeat(np.arange(S), sizes)
    sp = src_of_row[perm0]
    js = np.array([regroup_share(X[perm0[sp != s]], k, thr)[0] for s in range(S)])
    r = {"estimate": est, "n_targets": np.nan, "n_source_clusters": S, "n_windows_or_groups": len(perm0) // k}
    intervals(r, est, reps, [js])
    # zero-cell limits: group level and cluster level (a cluster is accepted if any group containing one of its windows is)
    ng = len(perm0) // k
    g = perm0[: ng * k].reshape(ng, k)
    acc = np.zeros(ng)
    for c in range(len(tk)):
        acc += np.median(X[g, c], axis=1) >= tk[c]
    acc /= len(tk)
    in_groups = np.unique(src_of_row[g.ravel()])
    acc_src = np.unique(src_of_row[g[acc > 0].ravel()])
    r.update({"accepted_groups_any_seed": int((acc > 0).sum()), "cp_group_hi": clopper_pearson(acc.sum(), ng)[1],
              "n_clusters_cp": len(in_groups), "accepted_clusters_any_seed": len(acc_src),
              "cp_cluster_hi": clopper_pearson(len(acc_src), len(in_groups))[1]})
    return r


def run_d_ii(cell, k, bot, Xs, src, tk, B):
    """E4(d) (ii): groups of k consecutive windows within a source cluster; cluster bootstrap."""
    grp, gsrc = within_groups(src, k)
    med = np.median(Xs[grp], axis=1)
    acc = (med >= tk[None, :]).mean(1)
    S = int(gsrc.max()) + 1
    a = np.bincount(gsrc, weights=acc, minlength=S)
    g = np.bincount(gsrc, minlength=S).astype("float64")
    keep = g > 0
    a, g = a[keep], g[keep]
    est = float(a.sum() / g.sum())
    _, rs, _ = rngs(cell, f"d_ii_{bot}", k)
    reps = ratio_boot(a, g, B, rs)
    r = {"estimate": est, "n_targets": np.nan, "n_source_clusters": int(keep.sum()), "n_windows_or_groups": int(g.sum())}
    intervals(r, est, reps, [(a.sum() - a) / (g.sum() - g)])
    acc_src = int((np.bincount(gsrc, weights=(acc > 0).astype(float), minlength=S)[keep] > 0).sum())
    r.update({"accepted_groups_any_seed": int((acc > 0).sum()), "cp_group_hi": clopper_pearson(acc.sum(), int(g.sum()))[1],
              "n_clusters_cp": int(keep.sum()), "accepted_clusters_any_seed": acc_src,
              "cp_cluster_hi": clopper_pearson(acc_src, int(keep.sum()))[1]})
    return r


# ============================================================================================ preparation (CP10 code)
def prep_cell(ds, det, h, b6, A4, val, vo, order, thrW):
    """Thresholds, enrolment medians and orderings exactly as cp10_robustness.e4_cell / x_cell (calibration W)."""
    cs = cols(h, det)
    P = {"cs": cs}
    # (b)
    ve, vv = enroll_split(vo)
    ho = h.merge(order[["window_id", "file", "first_event"]], on="window_id").sort_values(["user_id", "file", "first_event"], kind="mergesort")
    he, _ = enroll_split(ho)
    med_v, med_h = ve.groupby("user_id")[cs].median(), he.groupby("user_id")[cs].median()
    tp = {c: thresholds_from_val((vv[c] - vv["user_id"].map(med_v[c])).to_numpy())["tau5"] for c in cs}
    P["b_thr"] = np.column_stack([tp[c] + med_h[c].to_numpy() for c in cs])
    # X2
    hx, vx = ordered(h, order), aalto_order(val)
    for df in (hx, vx):
        df["_pos"] = df.groupby("user_id").cumcount()
        df["_n"] = df.groupby("user_id")["window_id"].transform("size")
    hx, vx = hx[hx["_n"] >= 15], vx[vx["_n"] >= 15]
    mh = hx[hx["_pos"] < 5].groupby("user_id")[cs].median()
    mv = vx[vx["_pos"] < 5].groupby("user_id")[cs].median()
    g2 = {g: np.sort(hx.loc[hx["group"] == g, "user_id"].unique()) for g in ("control", "pd")}
    users = np.r_[g2["control"], g2["pd"]]
    P["x2_thr"] = {}
    for k in (5, 10):
        vs = vx[(vx["_pos"] >= 5) & (vx["_pos"] < 5 + k)]
        taus = {c: thresholds_from_val((vs[c] - vs["user_id"].map(mv[c])).groupby(vs["user_id"]).median().to_numpy())["tau5"] for c in cs}
        P["x2_thr"][k] = np.column_stack([taus[c] + mh.loc[users, c].to_numpy() for c in cs])
    # (d)
    rg = np.random.default_rng(SEED)
    pos = val.groupby("user_id").indices
    pv = {u: rg.choice(pos[u], 10, replace=False) for u in sorted(pos) if len(pos[u]) >= 10}
    P["d_tk"] = {k: np.array([thresholds_from_val(np.array([np.median(val[c].to_numpy()[ix[:k]]) for ix in pv.values()]))["tau5"] for c in cs])
                 for k in (5, 10)}
    # bot orderings: A4 by source user in recording order (aalto_order), A6 by source patient in recording order
    a4o = aalto_order(A4.assign(_row=np.arange(len(A4))))
    P["a4_order"] = a4o["_row"].to_numpy()
    b6o = ordered(b6.assign(_row=np.arange(len(b6))), order)
    P["a6_order"] = b6o["_row"].to_numpy()
    return P


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--n-jobs", type=int, default=6)
    a = ap.parse_args()
    if hashlib.sha256((REPO / "deviations" / "CP11_two_way_bootstrap.md").read_bytes()).hexdigest() != NOTE_SHA:
        raise SystemExit("deviations/CP11_two_way_bootstrap.md does not match its recorded SHA-256")
    F = OUTPUTS_FAIRNESS / a.mode
    thr, _, val_all = e1.load(a.mode)
    _check_sidecar(F / "cp6" / "thresholds.json")
    thrW, _, _ = thresholds(val_all, thr)
    val = val_all[L]
    vo = aalto_order(val)
    H = {ds: pd.read_parquet(F / "e1" / "scores" / f"{ds}_L{L}.parquet") for ds in ("nqmitcsxpd", "tappy")}
    A6 = {ds: pd.read_parquet(F / "e3e4" / "scores" / f"a6_{ds}_L{L}.parquet") for ds in H}
    A4 = pd.read_parquet(F / "e3e4" / "scores" / f"a4_test_L{L}.parquet")
    order = {ds: pd.read_parquet(F / "e3e4" / f"window_order_{ds}.parquet") for ds in H}
    E4 = pd.read_csv(F / "cp10" / "e4_robust.csv")
    E4 = E4[E4["calibration"] == "W"].set_index(["dataset", "detector", "mitigation"])
    XR = pd.read_csv(F / "cp10" / "exploratory_robust.csv").set_index(["dataset", "detector", "analysis"])
    log("loaded (thresholds W verified)")

    jobs, meta = [], []
    for ci_, (ds, det) in enumerate(CELLS):
        P = prep_cell(ds, det, H[ds], A6[ds], A4, val, vo, order[ds], thrW)
        cs = P["cs"]
        tag = {"dataset": ds, "detector": det, "primary": (ds, det) in PRIMARY}
        X4 = A4[cs].to_numpy("float64")
        X6 = A6[ds][cs].to_numpy("float64")
        o4, o6 = P["a4_order"], P["a6_order"]
        _, st4, sz4 = source_blocks(A4["user_id"].astype(str).to_numpy()[o4])
        _, st6, sz6 = source_blocks(A6[ds]["user_id"].astype(str).to_numpy()[o6])
        src4 = A4["user_id"].astype(str).to_numpy()[o4]
        src6 = A6[ds]["user_id"].astype(str).to_numpy()[o6]
        old = E4.loc[(ds, det, "b_per_user_enroll5")]
        jobs.append(delayed(run_b)(ci_, X4[o4], st4, sz4, P["b_thr"], a.B))
        meta.append({**tag, "mitigation": "E4(b)", "variant": "pre-specified (per-user mean); two-way bootstrap", "bot": "A4", "k": np.nan,
                     "saved_estimate": old["apcer_A4"], "ci_old_lo": old["apcer_A4_lo"], "ci_old_hi": old["apcer_A4_hi"]})
        perm_a4 = np.random.default_rng(SEED).permutation(len(A4))
        for k in (5, 10):
            xo = XR.loc[(ds, det, f"X2 (b)+(d) enroll 5 + next k={k}")]
            jobs.append(delayed(run_x2_random)(ci_, k, X4, o4, st4, sz4, perm_a4, P["x2_thr"][k], a.B))
            meta.append({**tag, "mitigation": "X2", "variant": "pre-specified random grouping; two-way bootstrap with regrouping", "bot": "A4", "k": k,
                         "saved_estimate": xo["apcer_A4"], "ci_old_lo": xo["apcer_A4_lo"], "ci_old_hi": xo["apcer_A4_hi"]})
            jobs.append(delayed(run_x2_within)(ci_, k, X4[o4], src4, P["x2_thr"][k], a.B))
            meta.append({**tag, "mitigation": "X2", "variant": "SENSITIVITY: groups within a source user; two-way bootstrap", "bot": "A4", "k": k,
                         "saved_estimate": np.nan, "ci_old_lo": np.nan, "ci_old_hi": np.nan})
            od = E4.loc[(ds, det, f"d_k{k}")]
            for bot, X, o, st, sz, srcs in (("A4", X4, o4, st4, sz4, src4), ("A6", X6, o6, st6, sz6, src6)):
                perm = np.random.default_rng(SEED).permutation(len(X))
                jobs.append(delayed(run_d_i)(ci_, k, bot, X, o, st, sz, perm, P["d_tk"][k], a.B))
                meta.append({**tag, "mitigation": "E4(d)", "variant": "(i) pre-specified random grouping; cluster bootstrap with regrouping", "bot": bot,
                             "k": k, "saved_estimate": od[f"apcer_{bot}"], "ci_old_lo": od[f"apcer_{bot}_lo"], "ci_old_hi": od[f"apcer_{bot}_hi"]})
                jobs.append(delayed(run_d_ii)(ci_, k, bot, X[o], srcs, P["d_tk"][k], a.B))
                meta.append({**tag, "mitigation": "E4(d)", "variant": "(ii) SENSITIVITY: groups within a source cluster; cluster bootstrap", "bot": bot,
                             "k": k, "saved_estimate": np.nan, "ci_old_lo": np.nan, "ci_old_hi": np.nan})
    log(f"prepared {len(jobs)} analyses; running with n_jobs={a.n_jobs}, B={a.B}")
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(jobs)
    R = pd.DataFrame([{**m, **r} for m, r in zip(meta, res)])
    pre = R["saved_estimate"].notna()
    diff = (R.loc[pre, "estimate"] - R.loc[pre, "saved_estimate"]).abs()
    if not (diff <= 1e-12).all():
        print(R.loc[pre, ["dataset", "detector", "mitigation", "bot", "k", "estimate", "saved_estimate"]].to_string())
        raise SystemExit("pre-specified point estimates NOT reproduced")
    log(f"all {int(pre.sum())} pre-specified estimates reproduced (max |diff| {diff.max():.1e})")
    R.insert(0, "label", LABEL)
    first = ["label", "dataset", "detector", "primary", "mitigation", "variant", "bot", "k", "estimate", "ci_old_lo", "ci_old_hi",
             "ci_new_pct_lo", "ci_new_pct_hi", "ci_new_bca_lo", "ci_new_bca_hi", "n_targets", "n_source_clusters", "n_windows_or_groups"]
    R = R[first + [c for c in R.columns if c not in first]]
    out = REPO / "results" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "cp11_two_way.csv", index=False)
    md = F / "cp11"
    md.mkdir(parents=True, exist_ok=True)
    (md / "run_meta.json").write_text(json.dumps({"note_sha256": NOTE_SHA, "B": a.B, "seed": SEED, "label": LABEL, "n_jobs": a.n_jobs,
                                                  "max_abs_diff_prespecified": float(diff.max()), "runtime_s": time.time() - T0}, indent=1))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["dataset", "detector", "mitigation", "bot", "k", "estimate", "ci_old_lo", "ci_old_hi", "ci_new_pct_lo", "ci_new_pct_hi", "ci_new_bca_lo",
            "ci_new_bca_hi", "n_targets", "n_source_clusters", "n_windows_or_groups"]
    print(R[show].round(4).to_string(index=False))
    log(f"done -> {out / 'cp11_two_way.csv'}")


if __name__ == "__main__":
    main()
