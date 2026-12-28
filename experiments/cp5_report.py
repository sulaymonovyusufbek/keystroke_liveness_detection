#!/usr/bin/env python3
"""CP5: Aalto test AUC (A1-A5b) of D4-hand next to D4 and D4-nokey, plus D6 in hand mode (no code changes).

    python experiments/cp5_report.py [--mode full|quick] [--allow-rerun]

D4 / D4-nokey: saved scores of the reproduction (outputs_repro/<mode>/phase3b/scores, verified against the THMS
records). D4-hand: outputs_fairness/<mode>/d4_hand/scores (SHA-256 sidecars). D6-gauss / D6-hist in key and hand
mode: refitted on training humans with the frozen phase4_d6 code via adapters.thms.D6Adapter, tau on val humans; the
hand-mode D6 test evaluation is new and recorded in a single-use ledger. Metrics: frozen phase4_bootstrap
(1,000-replicate test-user cluster bootstrap, seed 42; seeds averaged inside each replicate), as CP2.
Writes outputs_fairness/<mode>/cp5/{results_cp5.csv, auc_table.csv, test_access.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.paths import OUTPUTS_FAIRNESS, ensure_kl_importable, load_yaml, repro_dir  # noqa: E402

ensure_kl_importable()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from adapters.thms import D6Adapter, _check_sidecar, load_seqset, verify_repro_file  # noqa: E402
from kl.phase3b.runner import load_scores, score_path  # noqa: E402
from kl.phase4_bootstrap import SeedScores, evaluate_cell, test_weights, user_index  # noqa: E402

ATTACKERS = ["A1", "A2", "A3", "A4", "A5a", "A5b"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    ap.add_argument("--allow-rerun", action="store_true")
    a = ap.parse_args()
    out = OUTPUTS_FAIRNESS / a.mode / "cp5"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml("config.yaml")
    reps, level, seed = int(cfg["evaluation"]["bootstrap_reps"]), float(cfg["evaluation"]["ci_level"]), int(cfg["seed"])
    seeds = [int(s) for s in load_yaml("config_phase3b.yaml")["training"]["seeds"]]

    H = load_seqset(a.mode, "human_test")
    B = {x: load_seqset(a.mode, f"bot_{x}_test") for x in ATTACKERS}
    for x, b in B.items():
        if not (np.array_equal(b.session_ids, H.session_ids) and np.array_equal(b.user_ids, H.user_ids)):
            raise AssertionError(f"{x}: bots not matched one-to-one to the test human sessions")
    users = np.unique(H.user_ids)
    h_u = user_index(users, H.user_ids)
    W = test_weights(len(users), reps, seed)
    rows = []

    def add(det, x, res, source):
        rows.append({"detector": det, "tested_on": x, "source": source, **res.row(level)})

    def d4(name, files):
        zs = [load_scores(f) for f in files]
        for x in ATTACKERS:
            per = [SeedScores(-z["test_m"], -z[f"bot_m_{x}"], {"tau5": float(z["tau5_primary"]), "tau10": float(z["tau10_primary"])}) for z in zs]
            add(name, x, evaluate_cell(per, h_u, h_u, W, seeds=seeds), "saved scores, 3 seeds")

    in3b = repro_dir(a.mode) / "phase3b"
    for name, stem in (("D4-primary", "D4"), ("D4-nokey", "D4-nokey")):
        files = [score_path(in3b, f"{stem}/seed{s}") for s in seeds]
        for f in files:
            verify_repro_file(a.mode, f"phase3b/scores/{f.name}")
        d4(name, files)
    hand = [OUTPUTS_FAIRNESS / a.mode / "d4_hand" / "scores" / f"D4-hand_seed{s}.npz" for s in seeds]
    for f in hand:
        _check_sidecar(f)
    d4("D4-hand", hand)

    ledger_p = out / "test_access.json"
    ledger = json.loads(ledger_p.read_text()) if ledger_p.exists() else {}
    t0 = time.time()
    for km in ("key", "hand"):
        for v in ("gauss", "hist"):
            d6 = D6Adapter.fit_on_repro(v, a.mode, km)          # thresholds fixed on val humans here
            if km == "hand":
                if d6.name in ledger and not a.allow_rerun:
                    raise SystemExit(f"{d6.name} already evaluated on test ({ledger[d6.name]}); --allow-rerun")
                ledger[d6.name] = list(ledger.get(d6.name, [])) + [time.strftime("%Y-%m-%dT%H:%M:%S")]
                ledger_p.write_text(json.dumps(ledger, indent=1))
            h = d6.score(H)
            for x in ATTACKERS:
                add(d6.name, x, evaluate_cell([SeedScores(h, d6.score(B[x]), d6.thresholds)], h_u, h_u, W, seeds=[0]),
                    "D6 refit (frozen code) via adapter")
    res = pd.DataFrame(rows)
    res.to_csv(out / "results_cp5.csv", index=False)
    piv = res.pivot(index="detector", columns="tested_on", values="auc")[ATTACKERS]
    piv.to_csv(out / "auc_table.csv")
    print(piv.round(3).to_string())
    print(f"D6 fits + scoring {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
