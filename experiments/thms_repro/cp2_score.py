#!/usr/bin/env python3
"""CP2: score the THMS reproduction (D1, D4-primary, D4-nokey, D6-*) and compare with the frozen reference.

Runs inside the repro root (KL_REPRO_ROOT) with the reconstruction-mode guards (core/guards.py). It uses ONLY frozen
``kl`` functions and follows ``scripts/phase4_run.py`` line by line for these detectors (same thresholds, same test
population / user index / bootstrap replicates, same D6 fit), but leaves out what this reproduction does not
retrain (D2, D3 refit, D4-20k, D5, Phase 3c pairs), which is why phase4_run.py itself cannot run here.

Guards: frozen ``assert_frozen_p123`` (P1-3a strict; exemption 1 = PHASE3B_PREREGISTRATION.md), byte check of every
step-30 file D4/D6 read against the THMS Phase 3b record (strict), Phase 3b sources (exemption 2), Phase 4 spec
(exemption 4). D4 networks/scores are retrained and therefore compared by numbers, not bytes.

Writes <repro root>/outputs/<mode>/cp2/: results_repro.csv, cp2_comparison.csv, d6_thresholds.json, d6_meta.json,
test_access_cp2.json (single test evaluation of D6 unless --allow-rerun).
Reference (read-only): <repo>/outputs/phase4/<mode>/results_all.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["KL_REPRO_ROOT"]).resolve()
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import core.guards as cg  # noqa: E402

cg.install()
import kl.phase4_guard as g4  # noqa: E402
from kl.config import ROOT as KL_ROOT, load_settings, setup_logging, write_json  # noqa: E402
from kl.phase2.detectors import d1_from_model  # noqa: E402
from kl.phase3b.config import load_phase3b_config  # noqa: E402
from kl.phase3b.guard import assert_frozen_p123  # noqa: E402
from kl.phase3b.runner import load_encoder, load_scores, score_path  # noqa: E402
from kl.phase3b.sequences import SeqSet  # noqa: E402
from kl.phase3c.swap import pair_index  # noqa: E402
from kl.phase4_bootstrap import SeedScores, evaluate_cell, test_weights, thresholds, user_index  # noqa: E402
from kl.phase4_d6 import VARIANTS, D6Model, assert_train_only, steps_from_seqset  # noqa: E402

ATTACKERS = ["A1", "A2", "A3", "A4", "A5a", "A5b"]
D4_VARIANTS = {"D4-primary": "D4", "D4-nokey": "D4-nokey"}
STEP30_INPUTS = (["interim/encoder.json", "interim/human_train_all.npz", "interim/human_val.npz", "interim/human_test.npz"]
                 + [f"interim/bot_{a}_test.npz" for a in ATTACKERS])
TOL_AUC = 0.01


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--allow-rerun", action="store_true", help="allow a second test-split evaluation of D6")
    args = ap.parse_args()
    if KL_ROOT.resolve() != ROOT:
        raise RuntimeError(f"kl imported from {KL_ROOT}, expected the repro root {ROOT}")
    st = load_settings(None, args.quick)
    mode = "quick" if args.quick else "full"
    out = st.out_dir / "cp2"
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logging(out, "cp2_score")

    model = assert_frozen_p123(st)
    cg.verify_phase3b_inputs(st, STEP30_INPUTS)
    g4.verify_spec()
    log.info("guards passed (reconstruction mode; exemptions logged in %s)", cg.EXEMPTION_LOG)

    p3 = load_phase3b_config()
    seeds = [int(s) for s in p3["training"]["seeds"]]
    reps, level, seed = int(st.cfg["evaluation"]["bootstrap_reps"]), float(st.cfg["evaluation"]["ci_level"]), st.seed
    in3b, in2 = st.out_dir / "phase3b", st.out_dir / "phase2"
    manifest = json.loads((st.results_dir / "split_manifest.json").read_text())

    # ---- test population, user index, replicates (as phase4_run.py) --------------------------------------------------
    H = SeqSet.load(in3b / "interim" / "human_test.npz")
    B = {a: SeqSet.load(in3b / "interim" / f"bot_{a}_test.npz") for a in ATTACKERS}
    feats_te = pd.read_parquet(st.interim_dir / "features_test.parquet")
    users = np.sort(feats_te["user_id"].unique())
    if not np.array_equal(users, np.unique(H.user_ids)) or list(feats_te["session_id"]) != list(H.session_ids):
        raise AssertionError("Phase 2 and Phase 3b test sets differ")
    if set(map(int, users)) != set(map(int, manifest["users"]["test"])):
        raise AssertionError("test users differ from the split manifest")
    h_u = user_index(users, H.user_ids)
    for a, b in B.items():
        _, bi = pair_index(H, b)
        if not (np.array_equal(b.session_ids, H.session_ids) and np.array_equal(b.user_ids, H.user_ids) and len(bi) == H.n_sessions):
            raise AssertionError(f"{a}: bots are not matched one-to-one to the test human sessions")
    b_u = h_u
    W = test_weights(len(users), reps, seed)
    rows: list[dict] = []
    timings: dict[str, float] = {}

    def add(det: str, a: str, res, source: str) -> None:
        rows.append({"analysis": "human_only", "detector": det, "trained_on": "attack-free", "tested_on": a, "subset": "all",
                     "source": source, **res.row(level)})

    # ---- D1 ------------------------------------------------------------------------------------------------------------
    t0 = time.time()
    d1 = d1_from_model(model)
    h1 = d1.score(feats_te)
    for a in ATTACKERS:
        bf = pd.read_parquet(in2 / f"bots_{a}_test.parquet")
        add("D1", a, evaluate_cell([SeedScores(h1, d1.score(bf), d1.thresholds)], h_u, b_u, W, seeds=[0]), "repro: frozen D1")
    timings["D1"] = time.time() - t0

    # ---- D4-primary, D4-nokey (retrained; saved scores of the reproduction) ----------------------------------------------
    t0 = time.time()
    for name, stem in D4_VARIANTS.items():
        z_s = {s: load_scores(score_path(in3b, f"{stem}/seed{s}")) for s in seeds}
        for s, z in z_s.items():
            taus = thresholds(-z["val_m"])
            for k in ("tau5", "tau10"):
                if abs(taus[k] - float(z[f"{k}_primary"])) > 1e-12:
                    raise AssertionError(f"{name} seed{s} {k}: saved threshold != recomputed on val humans")
        for a in ATTACKERS:
            per = [SeedScores(-z["test_m"], -z[f"bot_m_{a}"], {"tau5": float(z["tau5_primary"]), "tau10": float(z["tau10_primary"])})
                   for z in z_s.values()]
            add(name, a, evaluate_cell(per, h_u, b_u, W, seeds=seeds), "repro: retrained phase3b scores")
    timings["D4"] = time.time() - t0

    # ---- D6 (fit on train humans, tau on val humans, test once) -- as phase4_run.py ----------------------------------------
    t0 = time.time()
    enc = load_encoder(in3b)
    Htr = SeqSet.load(in3b / "interim" / "human_train_all.npz")
    Hval = SeqSet.load(in3b / "interim" / "human_val.npz")
    if Htr.kind != "human" or Htr.split != "train":
        raise AssertionError("D6 must be fitted on training humans")
    others = [u for s in ("val", "test", "attacker_pool") for u in manifest["users"][s]]
    assert_train_only(np.unique(Htr.user_ids), manifest["users"]["train"], others)
    tr_steps = steps_from_seqset(Htr, enc)
    d6 = D6Model.fit(tr_steps, enc.vocab_size)
    val_steps = steps_from_seqset(Hval, enc)
    d6_val = {v: d6.session_scores(val_steps, v) for v in VARIANTS}
    d6_taus = {v: thresholds(-d6_val[v]) for v in VARIANTS}
    write_json(out / "d6_thresholds.json", d6_taus)                     # saved BEFORE the test split is touched
    ledger_path = out / "test_access_cp2.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    for v in VARIANTS:
        key = f"D6-{v}"
        if key in ledger and not args.allow_rerun:
            raise SystemExit(f"{key} already evaluated on the test split ({ledger[key]}); use --allow-rerun")
        ledger[key] = list(ledger.get(key, [])) + [time.strftime("%Y-%m-%dT%H:%M:%S")]
    write_json(ledger_path, ledger)
    te_steps = steps_from_seqset(H, enc)
    bot_steps = {a: steps_from_seqset(B[a], enc) for a in ATTACKERS}
    for v in VARIANTS:
        th = d6.session_scores(te_steps, v)
        for a in ATTACKERS:
            per = [SeedScores(-th, -d6.session_scores(bot_steps[a], v), d6_taus[v])]
            add(f"D6-{v}", a, evaluate_cell(per, h_u, b_u, W, seeds=[0]), "repro: D6 refit (frozen code)")
    write_json(out / "d6_meta.json", {"n_train_sessions": Htr.n_sessions, "vocab_size": enc.vocab_size, "max_len": enc.max_len,
                                      "edges_h": d6.edges_h, "edges_p": d6.edges_p, "variants": d6_taus})
    timings["D6"] = time.time() - t0

    # ---- outputs + comparison with the frozen reference ----------------------------------------------------------------
    res = pd.DataFrame(rows)
    res.to_csv(out / "results_repro.csv", index=False)
    ref = pd.read_csv(REPO / "outputs" / "phase4" / mode / "results_all.csv")
    ref = ref[(ref.analysis == "human_only") & (ref.subset == "all")]
    cmp = res.merge(ref, on=["detector", "tested_on"], suffixes=("_repro", "_ref"))
    cols = ["detector", "tested_on"]
    for m in ("auc", "apcer_fpr_tau5", "apcer_fpr_tau10", "bpcer_fnr_tau5", "bpcer_fnr_tau10"):
        cmp[f"{m}_diff"] = cmp[f"{m}_repro"] - cmp[f"{m}_ref"]
        cols += [f"{m}_ref", f"{m}_repro", f"{m}_diff"]
    cmp["auc_beyond_tol"] = cmp["auc_diff"].abs() > TOL_AUC
    cmp[cols + ["auc_beyond_tol"]].to_csv(out / "cp2_comparison.csv", index=False)
    write_json(out / "cp2_meta.json", {"mode": mode, "tolerance_auc": TOL_AUC, "timings_seconds": timings,
                                       "n_cells": int(len(cmp)), "n_beyond_tol": int(cmp["auc_beyond_tol"].sum()),
                                       "reference": str(REPO / "outputs" / "phase4" / mode / "results_all.csv")})
    piv = cmp.pivot(index="detector", columns="tested_on", values="auc_diff").round(4)
    log.info("AUC repro - reference:\n%s", piv.to_string())
    log.info("cells beyond +-%.3f: %d of %d", TOL_AUC, int(cmp["auc_beyond_tol"].sum()), len(cmp))


if __name__ == "__main__":
    main()
