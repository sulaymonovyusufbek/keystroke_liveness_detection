#!/usr/bin/env python3
"""CP12 Part D (EXPLORATORY, deviations/CP12_robustness.md; SHA-256 checked): A6-T "transplant" patient attacker.

    python experiments/cp12_a6t.py [--B 20000] [--n-jobs 6]

D1  Same PD split, held-out windows, counts and exclusions as A6 (evaluation-half PD windows, L = 15). Windows in
    sorted window-id order, numpy default_rng(42): for each held-out window one donor window is drawn uniformly with
    replacement from all TRAINING-half PD windows of the dataset; its hold and press-to-press sequences are copied in
    order onto the held-out window's 15 tokens (keys / hand labels). No timing of the held-out patient is used.
    Scored with the ORIGINAL D4 (key) and D4-hand networks, three seeds, short encoder (max_len = 15).
D2  Realism (cp10_a6_describe definitions): hold-flight Pearson r and lag-1 press-to-press autocorrelation per window,
    for real held-out PD windows, the training-half donor pool, A6 and A6-T. AUC humans vs bots (humans positive;
    mean over seeds; e3e4_analysis.sanity definition) vs held-out PD windows and vs control windows.
D3  ORIGINAL thresholds. APCER of A6 and A6-T side by side at tau5, at tau5 - Delta_eq (E3; Delta_eq from humans,
    unchanged), E4 (a), (b) (normalised with the held-out patient's enrolment median; enrolment windows dropped),
    (c), (d) k = 5 / 10. CP10 code (e3_cell, e4_cell): cluster bootstrap over source patients (the held-out patients
    the bot windows are generated for), B replicates, seed 42. E4 (d): the CP10 point estimate (pre-specified random
    grouping) with the CP11 cluster bootstrap over source patients with per-replicate regrouping (run_d_i; the A6-T
    run uses the same random streams as A6) and Clopper-Pearson upper limits for zero cells.
Checks (stop on failure): regenerated A6 scored with the original models reproduces e3e4/scores (<= 1e-6); the A6
rows reproduce cp10 e3_robust / e4_robust (W) and cp11_two_way.csv; the A6 AUCs reproduce e3e4/a6_sanity_auc.csv.
Writes outputs_fairness/full/cp12/a6t/ and results/paper/cp12/cp12_a6t_vs_a6.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.paths import OUTPUTS_FAIRNESS, ensure_kl_importable, load_yaml  # noqa: E402

ensure_kl_importable()
from kl.phase3b import nets  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from adapters.thms import D4Adapter, _check_sidecar  # noqa: E402
from core.keymap import seqset_for_mode  # noqa: E402
from core.schema import to_seqset  # noqa: E402
from experiments import cp10_robustness as cp10  # noqa: E402
from experiments import e1_analysis as e1  # noqa: E402
from experiments.cp10_a6_describe import summarise, window_stats  # noqa: E402
from experiments.cp11_two_way import prep_cell, run_d_i, source_blocks  # noqa: E402
from experiments.cp12_common import LABEL_D, note_sha, out_dirs, sidecar  # noqa: E402
from experiments.cp12_rescore import regen_a6  # noqa: E402
from experiments.e3e4_analysis import CELLS, aalto_order, cols  # noqa: E402

MODE, L, LI = "full", "15", 15
DETS = {"nqmitcsxpd": (("D4", "key"), ("D4-hand", "hand")), "tappy": (("D4-hand", "hand"),)}
F = OUTPUTS_FAIRNESS / MODE
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}", flush=True)


def gen_a6t(ds: str):
    """Returns (bot SeqSet in sorted held-out index order, hands, donor table, real held-out arrays, donor-pool arrays)."""
    ev = pd.read_parquet(F / "cp6" / "windows" / f"{ds}_L{L}_events.parquet")
    split = json.loads((F / "e3e4" / "split.json").read_text())[ds]
    s, codes, hands = to_seqset(ev, f"{ds}_L{L}")
    assert (s.lengths == LI).all()
    uid = np.array([codes[int(u)] for u in s.user_ids], dtype=object)
    tr = np.flatnonzero(np.isin(uid, split["train"]))
    em = np.flatnonzero(np.isin(uid, split["eval"]))
    assert not set(uid[tr]) & set(uid[em])
    em = em[np.argsort(s.session_ids[em].astype(str), kind="mergesort")]
    rng = np.random.default_rng(42)
    hold, pp = s.hold.copy(), s.pp.copy()
    donor = {}
    for i in em:
        j = tr[rng.integers(0, len(tr))]
        si, sj = slice(s.offsets[i], s.offsets[i + 1]), slice(s.offsets[j], s.offsets[j + 1])
        hold[si], pp[si] = s.hold[sj], s.pp[sj]
        donor[i] = j
    srt = np.sort(em)
    rr = np.concatenate([np.arange(s.offsets[i], s.offsets[i + 1]) for i in srt])
    bot = replace(s.take(srt), name=f"A6T_{ds}_L{L}", kind="bot")
    bot = replace(bot, hold=hold[rr], pp=pp[rr])
    dj = np.array([donor[i] for i in srt])
    D = pd.DataFrame({"window_id": s.session_ids[srt], "user_id": uid[srt], "donor_window_id": s.session_ids[dj], "donor_user_id": uid[dj]})
    assert not set(D["donor_user_id"]) & set(split["eval"])
    tr_rows = np.concatenate([np.arange(s.offsets[i], s.offsets[i + 1]) for i in tr])
    off_tr = np.r_[0, np.cumsum(s.lengths[tr])]
    return bot, (None if ds == "nqmitcsxpd" else hands[rr]), D, (s.hold[rr], s.pp[rr]), (s.hold[tr_rows], s.pp[tr_rows], off_tr, uid[tr])


def score(models: dict, ds: str, s, hands) -> dict[str, np.ndarray]:
    out = {}
    for n, km in DETS[ds]:
        for sd, ad in models[km].items():
            enc = replace(ad.encoder, max_len=LI)
            out[f"{n}/seed{sd}"] = -nets.d4_session_scores(ad.model, enc.encode(seqset_for_mode(km, s, hands)), ad.eval_batch_size, ad.device)
    return out


def auc_rows(H: dict, bots: dict, name: str) -> list[dict]:
    rows = []
    for ds, det in CELLS:
        h, b = H[ds], bots[ds]
        for g in ("pd_eval_half", "control"):
            hh = h[h["user_id"].isin(set(b["user_id"]))] if g == "pd_eval_half" else h[h["group"] == "control"]
            auc = np.mean([roc_auc_score(np.r_[np.ones(len(hh)), np.zeros(len(b))], np.r_[hh[c], b[c]]) for c in cols(h, det)])
            rows.append({"dataset": ds, "detector": det, "bot": name, "humans": g, "n_human_windows": len(hh), "n_bot_windows": len(b), "auc": auc})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--n-jobs", type=int, default=6)
    a = ap.parse_args()
    sha = note_sha()
    out, paper = out_dirs(MODE)
    res = out / "a6t"
    res.mkdir(exist_ok=True)
    thr0, data0, val0 = e1.load(MODE)
    _check_sidecar(F / "cp6" / "thresholds.json")
    thrW = {Lx: {c: {k: v[k] for k in ("tau5", "tau10")} for c, v in d.items()} for Lx, d in thr0.items() if Lx not in ("D1", "_meta")}
    H = {ds: data0[(ds, L)] for ds in DETS}
    A6 = {ds: pd.read_parquet(F / "e3e4" / "scores" / f"a6_{ds}_L{L}.parquet") for ds in DETS}
    A4 = pd.read_parquet(F / "e3e4" / "scores" / f"a4_test_L{L}.parquet")
    order = {ds: pd.read_parquet(F / "e3e4" / f"window_order_{ds}.parquet") for ds in DETS}
    val = val0[L]
    vo = aalto_order(val)

    # ledger, then D1 -----------------------------------------------------------------------------------------
    entry = {"label": LABEL_D, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "note_sha256": sha,
             "sets": "A6-T bot windows (L=15) built from neuroQWERTY / Tappy training-half PD windows, scored with the original models"}
    for lp in (F / "e3e4" / "access.json", out / "access.json"):
        led = json.loads(lp.read_text()) if lp.exists() else {}
        led.setdefault("cp12_a6t", []).append(entry)
        lp.write_text(json.dumps(led, indent=1))
    seeds = [int(x) for x in load_yaml("config_phase3b.yaml")["training"]["seeds"]]
    models = {km: {sd: D4Adapter.from_repro("D4", sd, MODE, km) for sd in seeds} for km in ("key", "hand")}
    pause_ms = float(load_yaml("config.yaml")["features"]["pause_threshold_ms"])
    A6T, real, pool, checks = {}, {}, {}, []
    for ds in DETS:
        bot6, bh6, ids6 = regen_a6(ds, pause_ms)
        sc6 = score(models, ds, bot6, bh6)
        assert np.array_equal(np.asarray(ids6).astype(str), A6[ds]["window_id"].astype(str).to_numpy())
        for c, v in sc6.items():
            d = float(np.max(np.abs(v - A6[ds][c].to_numpy())))
            checks.append({"check": f"A6 {ds} {c} regenerated vs saved", "max_abs_diff": d})
            if d > 1e-6:
                raise SystemExit(f"A6 {ds} {c}: regenerated scores differ from the saved ones ({d})")
        bot, bh, D, real[ds], pool[ds] = gen_a6t(ds)
        if not np.array_equal(D["window_id"].astype(str).to_numpy(), A6[ds]["window_id"].astype(str).to_numpy()) or \
                not np.array_equal(D["user_id"].astype(str).to_numpy(), A6[ds]["user_id"].astype(str).to_numpy()):
            raise SystemExit(f"{ds}: A6-T windows / users differ from A6")
        A6T[ds] = pd.concat([D, pd.DataFrame(score(models, ds, bot, bh))], axis=1)
        A6T[ds]["_hold"], A6T[ds]["_pp"] = list(bot.hold.reshape(-1, LI)), list(bot.pp.reshape(-1, LI))
        p = res / f"a6t_{ds}_L{L}.parquet"
        A6T[ds].drop(columns=["_hold", "_pp"]).to_parquet(p, index=False)
        sidecar(p)
        log(f"{ds}: {len(D):,} A6-T windows for {D['user_id'].nunique()} held-out patients from "
            f"{D['donor_window_id'].nunique():,} distinct donor windows of {D['donor_user_id'].nunique()} training-half patients; scored")
    pd.DataFrame(checks).to_csv(res / "checks_regeneration.csv", index=False)

    # D2 realism + AUC -------------------------------------------------------------------------------------------
    R = []
    for ds in DETS:
        b6, _, _ = regen_a6(ds, pause_ms)
        off = b6.offsets
        users = np.repeat(A6[ds]["user_id"].to_numpy(), 1)
        sets = {"real held-out PD": (real[ds][0], real[ds][1], off, users), "A6": (b6.hold, b6.pp, off, users),
                "A6-T": (np.concatenate(A6T[ds]["_hold"].to_list()), np.concatenate(A6T[ds]["_pp"].to_list()), off, users),
                "training-half PD (donor pool)": pool[ds]}
        for name, (hh, pp, o, u) in sets.items():
            r1, r2 = window_stats(hh, pp, o)
            for stat, x in (("hold_flight_r", r1), ("pp_lag1_autocorr", r2)):
                R.append({"dataset": ds, "windows": name, "statistic": stat, **summarise(x, np.asarray(u, dtype=object))})
    R = pd.DataFrame(R)
    R.to_csv(res / "realism.csv", index=False)
    A = pd.DataFrame(auc_rows(H, A6, "A6") + auc_rows(H, A6T, "A6-T"))
    sv = pd.read_csv(F / "e3e4" / "a6_sanity_auc.csv")
    chk = A[A["bot"] == "A6"].merge(sv, on=["dataset", "detector", "humans"])
    if len(chk) != len(sv) or not np.allclose(chk["auc"], chk["auc_humans_vs_A6"], rtol=0, atol=1e-12):
        raise SystemExit("A6 AUC does not reproduce e3e4/a6_sanity_auc.csv")
    A.to_csv(res / "auc.csv", index=False)
    log("D2 realism + AUC done (A6 AUC reproduces the saved values)")

    # D3 acceptance ----------------------------------------------------------------------------------------------
    A6Ts = {ds: A6T[ds].drop(columns=["_hold", "_pp", "donor_window_id", "donor_user_id"]) for ds in DETS}
    e3r, e4r = [], []
    for name, bots in (("A6", A6), ("A6-T", A6Ts)):
        for ds, det in CELLS:
            rows, _, _ = cp10.e3_cell(H[ds], bots[ds], A4, det, {c: thrW[L][c]["tau5"] for c in cols(H[ds], det)}, a.B)
            e3r += [{**r, "dataset": ds, "bot": name} for r in rows]
            e4r += [{**r, "bot": name} for r in cp10.e4_cell(ds, det, H[ds], bots[ds], A4, val, vo, order[ds], thrW, "W", a.B)]
    E3, E4 = pd.DataFrame(e3r), pd.DataFrame(e4r)
    log("E3 / E4 cells done")
    jobs, meta = [], []
    for ci_, (ds, det) in enumerate(CELLS):
        for name, bots in (("A6", A6), ("A6-T", A6Ts)):
            P = prep_cell(ds, det, H[ds], bots[ds], A4, val, vo, order[ds], thrW)
            X = bots[ds][P["cs"]].to_numpy("float64")
            o = P["a6_order"]
            _, st, sz = source_blocks(bots[ds]["user_id"].astype(str).to_numpy()[o])
            for k in (5, 10):
                perm = np.random.default_rng(42).permutation(len(X))
                jobs.append(delayed(run_d_i)(ci_, k, "A6", X, o, st, sz, perm, P["d_tk"][k], a.B))
                meta.append({"dataset": ds, "detector": det, "bot": name, "k": k})
    D3d = pd.DataFrame([{**m, **r} for m, r in zip(meta, Parallel(n_jobs=a.n_jobs)(jobs))])
    log("E4 (d) source-cluster bootstrap done")

    # checks against saved A6 results
    bad = []
    s3 = pd.read_csv(F / "cp10" / "e3_robust.csv")
    s3 = s3[s3["calibration"] == "W"].set_index(["dataset", "detector", "point"])
    n3 = E3[E3["bot"] == "A6"].set_index(["dataset", "detector", "point"]).loc[s3.index]
    s4 = pd.read_csv(F / "cp10" / "e4_robust.csv")
    s4 = s4[s4["calibration"] == "W"].set_index(["dataset", "detector", "mitigation"])
    n4 = E4[E4["bot"] == "A6"].set_index(["dataset", "detector", "mitigation"]).loc[s4.index]
    for s_, n_, cs_ in ((s3, n3, ["A6_rate", "A6_lo", "A6_hi", "A6_bca_lo", "A6_bca_hi", "delta"]),
                        (s4, n4, ["apcer_A6", "apcer_A6_lo", "apcer_A6_hi", "apcer_A6_bca_lo", "apcer_A6_bca_hi"])):
        for c in cs_:
            if not np.allclose(s_[c].to_numpy(float), n_[c].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True):
                bad.append(c)
    s11 = pd.read_csv(REPO / "results" / "paper" / "cp11_two_way.csv")
    s11 = s11[(s11["mitigation"] == "E4(d)") & (s11["bot"] == "A6") & s11["variant"].str.startswith("(i)")]
    m11 = s11.merge(D3d[D3d["bot"] == "A6"], on=["dataset", "detector", "k"], suffixes=("_saved", ""))
    for c in ("estimate", "ci_new_pct_lo", "ci_new_pct_hi"):
        if len(m11) != 6 or not np.allclose(m11[f"{c}_saved"], m11[c], rtol=0, atol=1e-12, equal_nan=True):
            bad.append(f"cp11 {c}")
    if bad:
        raise SystemExit(f"A6 rows do not reproduce the saved CP10 / CP11 results: {bad}")
    log("A6 rows reproduce CP10 e3/e4 (W) and CP11 E4(d) exactly")
    E3.to_csv(res / "e3_a6_a6t.csv", index=False)
    E4.to_csv(res / "e4_a6_a6t.csv", index=False)
    D3d.to_csv(res / "e4d_source_cluster.csv", index=False)

    # side-by-side table -------------------------------------------------------------------------------------------
    T = []

    def put(ds, det, point, src, name, est, lo, hi, kind, extra=None):
        T.append({"label": LABEL_D, "dataset": ds, "detector": det, "operating_point": point, "bot": name, "apcer": est, "ci_lo": lo, "ci_hi": hi,
                  "interval": kind, **(extra or {}), "source": src})

    for name in ("A6", "A6-T"):
        for ds, det in CELLS:
            e3 = E3[(E3["bot"] == name) & (E3["dataset"] == ds) & (E3["detector"] == det)].set_index("point")
            for pt, lab in (("tau5 (D=0)", "tau5"), ("D_eq", "tau5 - Delta_eq")):
                r = e3.loc[pt]
                put(ds, det, lab, "e3_cell", name, r["A6_rate"], r["A6_lo"], r["A6_hi"], "cluster bootstrap (held-out patients), percentile",
                    {"delta": r["delta"], "bca_lo": r["A6_bca_lo"], "bca_hi": r["A6_bca_hi"]})
            e4 = E4[(E4["bot"] == name) & (E4["dataset"] == ds) & (E4["detector"] == det)].set_index("mitigation")
            for m in ("a_global_tau5", "b_per_user_enroll5", "c_population_tau5"):
                r = e4.loc[m]
                put(ds, det, f"E4 {m}", "e4_cell", name, r["apcer_A6"], r["apcer_A6_lo"], r["apcer_A6_hi"],
                    "cluster bootstrap (held-out patients), percentile", {"bca_lo": r["apcer_A6_bca_lo"], "bca_hi": r["apcer_A6_bca_hi"],
                                                                          "n_windows": r["n_windows_A6"], "n_clusters": r["n_clusters_A6"]})
            for k in (5, 10):
                r = D3d[(D3d["bot"] == name) & (D3d["dataset"] == ds) & (D3d["detector"] == det) & (D3d["k"] == k)].iloc[0]
                assert abs(r["estimate"] - e4.loc[f"d_k{k}", "apcer_A6"]) < 1e-12
                put(ds, det, f"E4 d_k{k}", "e4_cell estimate + cp11 run_d_i", name, r["estimate"], r["ci_new_pct_lo"], r["ci_new_pct_hi"],
                    "cluster bootstrap (held-out patients) with regrouping, percentile",
                    {"bca_lo": r["ci_new_bca_lo"], "bca_hi": r["ci_new_bca_hi"], "n_windows": r["n_windows_or_groups"] * k,
                     "n_clusters": r["n_source_clusters"], "cp_group_hi": r["cp_group_hi"], "cp_cluster_hi": r["cp_cluster_hi"],
                     "accepted_groups_any_seed": r["accepted_groups_any_seed"]})
    T = pd.DataFrame(T)
    W = T.pivot_table(index=["dataset", "detector", "operating_point"], columns="bot", values=["apcer", "ci_lo", "ci_hi"], sort=False)
    W.columns = [f"{b}_{v}" for v, b in W.columns]
    W = W.reset_index()[["dataset", "detector", "operating_point", "A6_apcer", "A6_ci_lo", "A6_ci_hi", "A6-T_apcer", "A6-T_ci_lo", "A6-T_ci_hi"]]
    T.to_csv(res / "a6t_vs_a6_long.csv", index=False)
    W.insert(0, "label", LABEL_D)
    W.to_csv(paper / "cp12_a6t_vs_a6.csv", index=False)
    (res / "run_meta.json").write_text(json.dumps({"label": LABEL_D, "note_sha256": sha, "B": a.B, "seed": 42, "runtime_s": time.time() - T0}, indent=1))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(R[R["statistic"].notna()][["dataset", "windows", "statistic", "n_windows", "median", "q25", "q75", "user_median"]].round(3).to_string(index=False))
    print(A.round(4).to_string(index=False))
    print(W.drop(columns="label").round(4).to_string(index=False))
    log(f"done -> {res}")


if __name__ == "__main__":
    main()
