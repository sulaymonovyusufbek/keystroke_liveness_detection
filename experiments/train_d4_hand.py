#!/usr/bin/env python3
"""CP5: train D4-hand (D4 with hand identity L / R / S instead of keycodes) on Aalto, seeds 42-44.

    python experiments/train_d4_hand.py [--mode full|quick] [--allow-rerun]

Same protocol as the frozen scripts/31_train_d4.py for variant D4 (config_phase3b.yaml: model, training, seeds; train
on human_train_all, early stopping on the val-human NLL, tau5/tau10 on val humans, frozen nets.fit / D4Model /
ThermalGuard), with the hand-mode encoder of core/keymap.py (vocabulary {L, R, S}, UNK for unmapped keys, timing
standardisation and max_len of the frozen encoder). Inputs: the reproduced step-30 sequence sets, each verified against
the THMS freeze record (adapters.thms.load_seqset).

Writes outputs_fairness/<mode>/d4_hand/: models/D4-hand_seed<s>.pt, scores/D4-hand_seed<s>.npz (val_m, val_median,
test_m, tau5_primary, tau10_primary, bot_m_<A> for A1-A5b test bots, val_bot_m_A4 / val_bot_m_A5b for the secondary
APCER-1 % thresholds), a SHA-256 sidecar next to each, training_curves.csv, runtime.json and test_access.json (single
test use per seed; --allow-rerun to retrain). A seed whose files are complete is skipped, so a stopped run resumes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.paths import OUTPUTS_FAIRNESS, ensure_kl_importable, load_yaml  # noqa: E402

ensure_kl_importable()
from kl.phase3b import nets  # noqa: E402  (sets CUBLAS_WORKSPACE_CONFIG before torch touches CUDA)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from adapters.thms import load_encoder, load_seqset  # noqa: E402
from core.keymap import hand_coverage, hand_encoder, seqset_for_mode  # noqa: E402
from kl.phase3b.evaluation import Scored, thresholds_from_val_humans  # noqa: E402
from kl.phase3b.runner import save_scores  # noqa: E402
from kl.phase3b.thermal import ThermalGuard  # noqa: E402

ATTACKERS = ["A1", "A2", "A3", "A4", "A5a", "A5b"]
VAL_BOTS = ["A4", "A5b"]
VARIANT = "D4"          # protocol of this frozen variant, with hand identity


def sha_sidecar(path: Path) -> None:
    path.with_name(path.name + ".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + path.name + "\n")


def read_json(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    ap.add_argument("--allow-rerun", action="store_true")
    a = ap.parse_args()
    out = OUTPUTS_FAIRNESS / a.mode / "d4_hand"
    for d in ("models", "scores"):
        (out / d).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out / "train_d4_hand.log"), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("d4_hand")
    p3 = load_yaml("config_phase3b.yaml")
    mc, tc, vcfg = p3["model"], p3["training"], p3["d4_variants"][VARIANT]
    seeds, bs, ebs = [int(s) for s in tc["seeds"]], int(tc["batch_size"]), int(tc["eval_batch_size"])
    device = nets.pick_device()
    log.info("device %s; config: model %s, training %s, variant %s", nets.device_info(device), mc, tc, vcfg)
    thermal = ThermalGuard(out, log)

    t0 = time.time()
    enc = hand_encoder(load_encoder(a.mode))
    def enc_set(stem: str):
        return enc.encode(seqset_for_mode("hand", load_seqset(a.mode, stem)))
    assert vcfg["train_set"] == "train_all"
    train = enc_set("human_train_all")
    val = enc_set("human_val")
    cov = hand_coverage(load_seqset(a.mode, "human_train_all"))
    log.info("loaded train %d / val %d sessions in %.0fs; vocab %d, max_len %d; QWERTY hand coverage (train) %s",
             len(train), len(val), time.time() - t0, enc.vocab_size, enc.max_len, cov)
    runtime = read_json(out / "runtime.json", {"runs": {}})
    runtime["encoder"] = {"vocab_size": enc.vocab_size, "max_len": enc.max_len, "info": enc.info, "hand_coverage_train": cov}
    ledger_p = out / "test_access.json"
    curves = []

    for seed in seeds:
        key = f"D4-hand/seed{seed}"
        wpath, spath = out / "models" / f"D4-hand_seed{seed}.pt", out / "scores" / f"D4-hand_seed{seed}.npz"
        ledger = read_json(ledger_p, {})
        done = wpath.exists() and spath.exists() and key in ledger and key in runtime["runs"]
        if done and not a.allow_rerun:
            log.info("%s complete earlier, skipped", key)
            continue
        if key in ledger and not a.allow_rerun:
            raise SystemExit(f"{key}: used the test split earlier without a complete result; check, then --allow-rerun")
        nets.set_determinism(seed)
        gen = torch.Generator().manual_seed(seed)
        model = nets.D4Model(enc.vocab_size, int(mc["embedding_dim"]), int(mc["hidden"]), int(mc["num_layers"]), float(mc["dropout"]),
                             int(mc["mixture_components"]), float(mc["sigma_floor"]), bool(vcfg["use_keys"])).to(device)
        log.info("== %s: training on human_train_all (%d sessions), %d parameters", key, len(train), sum(p.numel() for p in model.parameters()))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        res = nets.fit(model, nets.d4_epoch_batches(model, train, bs, gen, device), lambda: nets.d4_mean_nll(model, val, ebs, device),
                       float(tc["lr"]), int(tc["max_epochs"]), int(tc["patience"]), float(tc["grad_clip_norm"]), lambda m: log.info("%s %s", key, m),
                       between_epochs=lambda e: thermal.check(key, e))
        torch.save(model.state_dict(), wpath)
        sha_sidecar(wpath)
        ts = time.time()
        val_m = nets.d4_session_scores(model, val, ebs, device)
        taus = thresholds_from_val_humans(Scored(-val_m, "val", "human", "val humans"))
        arrays = {"val_m": val_m, "val_median": float(np.median(val_m)), "tau5_primary": taus["tau5"], "tau10_primary": taus["tau10"]}
        for b in VAL_BOTS:
            arrays[f"val_bot_m_{b}"] = nets.d4_session_scores(model, enc_set(f"bot_{b}_val"), ebs, device)
        ledger[key] = list(ledger.get(key, [])) + [time.strftime("%Y-%m-%dT%H:%M:%S")]   # thresholds fixed BEFORE test access
        ledger_p.write_text(json.dumps(ledger, indent=1))
        arrays["test_m"] = nets.d4_session_scores(model, enc_set("human_test"), ebs, device)
        for b in ATTACKERS:
            arrays[f"bot_m_{b}"] = nets.d4_session_scores(model, enc_set(f"bot_{b}_test"), ebs, device)
        save_scores(spath, **arrays)
        sha_sidecar(spath)
        curves += [{"detector": "D4-hand", "seed": seed, **c} for c in res.curve]
        pd.DataFrame(curves).to_csv(out / "training_curves.csv", mode="a", header=not (out / "training_curves.csv").exists(), index=False)
        curves = []
        runtime["runs"][key] = {"epochs_run": res.epochs_run, "best_epoch": res.best_epoch, "best_val_nll": res.best_val,
                                "stopped_early": res.stopped_early, "train_seconds": res.seconds, "score_seconds": time.time() - ts,
                                "seconds_per_epoch": res.seconds / max(res.epochs_run, 1), "thermal_paused_seconds": res.paused_seconds,
                                "gpu_peak_alloc_GiB": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None}
        (out / "runtime.json").write_text(json.dumps(runtime, indent=1, default=float))
        log.info("%s: best epoch %d / %d (val NLL %.5f), %.0fs; taus %s", key, res.best_epoch, res.epochs_run, res.best_val, res.seconds, taus)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    (out / "runtime.json").write_text(json.dumps(runtime, indent=1, default=float))
    log.info("done in %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
