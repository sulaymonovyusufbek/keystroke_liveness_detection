#!/usr/bin/env python3
"""CP12 Part C1 (ROBUSTNESS, deviations/CP12_robustness.md; SHA-256 checked): retrain the five capped D4-family runs
with a longer epoch budget.

    python experiments/cp12_train_extended.py [--max-epochs 60] [--runs D4/seed43 ...] [--out DIR]

Runs (default): D4 seeds 43, 44 (key mode, human_train_all, keys on) and D4-hand seeds 42, 43, 44 (hand mode, as in
experiments/train_d4_hand.py). Everything except max_epochs comes from config_phase3b.yaml (not edited): patience,
lr, batch, clip, seeds, nets.set_determinism(seed), torch.Generator().manual_seed(seed), frozen nets.D4Model / fit /
d4_epoch_batches / d4_mean_nll, ThermalGuard; reproduced, freeze-verified sequence sets (adapters.thms.load_seqset).
Restart from scratch (the saved .pt files hold best weights only, no optimizer / RNG state).

Determinism check (both must hold, otherwise the run is marked failed, its weights are saved as *.FAILED.pt and the
script exits 1):
  (1) WEIGHTS: the model state after the original best epoch is copied (read-only, between epochs) and must equal the
      ORIGINAL saved weights bit for bit (torch.equal on every tensor);
  (2) LOSSES: epochs 1..min(30, run) must equal the ORIGINAL per-epoch train / validation losses at the precision the
      original curve files store (|diff| <= 1e-15). The frozen D4 curve writer (kl.phase3b.runner.append_curves)
      re-reads and rewrites its CSV with pandas' default float parser, so stored D4 values can be off by ~1 ulp; an
      exact 0 comparison against that file is not possible, which is why (1) is the exact test.
Writes <out>/models/<run>.pt (+ .sha256), <out>/training_curves.csv, <out>/runtime.json, <out>/train.log.
Default <out> = outputs_fairness/full/cp12. A run whose files are complete is skipped. Original weights are never touched.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.paths import ensure_kl_importable, load_yaml  # noqa: E402

ensure_kl_importable()
from kl.phase3b import nets  # noqa: E402  (sets CUBLAS_WORKSPACE_CONFIG before torch touches CUDA)
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from adapters.thms import load_encoder, load_seqset  # noqa: E402
from core.keymap import hand_encoder, seqset_for_mode  # noqa: E402
from experiments.cp12_common import note_sha, out_dirs, sidecar  # noqa: E402
from kl.phase3b.thermal import ThermalGuard  # noqa: E402

RUNS = ("D4/seed43", "D4/seed44", "D4-hand/seed42", "D4-hand/seed43", "D4-hand/seed44")
MODE = "full"


LOSS_TOL = 1e-15


def original_weights(name: str, seed: int) -> Path:
    if name == "D4":
        return REPO / "outputs_repro" / "full" / "phase3b" / "models" / f"D4_seed{seed}.pt"
    return REPO / "outputs_fairness" / "full" / "d4_hand" / "models" / f"D4-hand_seed{seed}.pt"


def original_best_epoch(name: str, seed: int) -> int:
    if name == "D4":
        rt = json.loads((REPO / "outputs_repro" / "full" / "phase3b" / "runtime_log.json").read_text())["runs"]
    else:
        rt = json.loads((REPO / "outputs_fairness" / "full" / "d4_hand" / "runtime.json").read_text())["runs"]
    return int(rt[f"{name}/seed{seed}"]["best_epoch"])


def original_curve(name: str, seed: int) -> pd.DataFrame:
    if name == "D4":
        c = pd.read_csv(REPO / "outputs_repro" / "full" / "phase3b" / "training_curves.csv")
        c = c[(c["detector"] == "D4") & (c["trained_on"] == "train_all")]
    else:
        c = pd.read_csv(REPO / "outputs_fairness" / "full" / "d4_hand" / "training_curves.csv")
    return c[c["seed"] == seed].set_index("epoch")[["train_loss", "val_loss"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=RUNS)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    sha = note_sha()
    out = a.out or out_dirs()[0]
    (out / "models").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out / "train.log"), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("cp12")
    p3 = load_yaml("config_phase3b.yaml")
    mc, tc, vcfg = p3["model"], p3["training"], p3["d4_variants"]["D4"]
    assert vcfg == {"train_set": "train_all", "use_keys": True}
    bs, ebs = int(tc["batch_size"]), int(tc["eval_batch_size"])
    device = nets.pick_device()
    log.info("CP12 extended training; note SHA-256 %s; device %s; max_epochs %d (config %s, not edited); other settings %s",
             sha, nets.device_info(device), a.max_epochs, tc["max_epochs"], {k: v for k, v in tc.items() if k != "max_epochs"})
    thermal = ThermalGuard(out, log)
    rt_p, cv_p = out / "runtime.json", out / "training_curves.csv"
    runtime = json.loads(rt_p.read_text()) if rt_p.exists() else {"note_sha256": sha, "max_epochs": a.max_epochs, "runs": {}}

    key_enc = load_encoder(MODE)
    encs = {"key": key_enc, "hand": hand_encoder(key_enc)}
    cache: dict = {}

    def data(km: str):
        if km not in cache:
            t = time.time()
            cache[km] = tuple(encs[km].encode(seqset_for_mode(km, load_seqset(MODE, s))) for s in ("human_train_all", "human_val"))
            log.info("%s mode: train %d / val %d sessions encoded in %.0fs", km, len(cache[km][0]), len(cache[km][1]), time.time() - t)
        return cache[km]

    failed = []
    for run in a.runs:
        name, seed = run.split("/seed")[0], int(run.split("/seed")[1])
        km = "key" if name == "D4" else "hand"
        wpath = out / "models" / f"{name}_seed{seed}.pt"
        if wpath.exists() and run in runtime["runs"] and runtime["runs"][run].get("determinism_check") == "passed":
            log.info("%s complete earlier, skipped", run)
            continue
        train, val = data(km)
        enc = encs[km]
        nets.set_determinism(seed)
        gen = torch.Generator().manual_seed(seed)
        model = nets.D4Model(enc.vocab_size, int(mc["embedding_dim"]), int(mc["hidden"]), int(mc["num_layers"]), float(mc["dropout"]),
                             int(mc["mixture_components"]), float(mc["sigma_floor"]), bool(vcfg["use_keys"])).to(device)
        best0 = original_best_epoch(name, seed)
        snap: dict = {}

        def between(e: int) -> float:
            if e == best0:   # read-only copy of the weights after the original best epoch (no RNG use, model untouched)
                snap.update({k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
            return thermal.check(run, e)

        log.info("== %s (%s mode): training from scratch, max %d epochs; original best epoch %d", run, km, a.max_epochs, best0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        res = nets.fit(model, nets.d4_epoch_batches(model, train, bs, gen, device), lambda: nets.d4_mean_nll(model, val, ebs, device),
                       float(tc["lr"]), a.max_epochs, int(tc["patience"]), float(tc["grad_clip_norm"]), lambda m: log.info("%s %s", run, m),
                       between_epochs=between)
        new = pd.DataFrame(res.curve).set_index("epoch")
        orig = original_curve(name, seed)
        n = min(30, len(new), len(orig))
        dtrain = float((new["train_loss"].iloc[:n] - orig["train_loss"].iloc[:n]).abs().max())
        dval = float((new["val_loss"].iloc[:n] - orig["val_loss"].iloc[:n]).abs().max())
        if snap:
            ref = torch.load(original_weights(name, seed), map_location="cpu", weights_only=True)
            w_ok = set(ref) == set(snap) and all(torch.equal(ref[k], snap[k]) for k in ref)
        else:
            w_ok = None   # the run ended before the original best epoch (only in a short smoke run)
        loss_ok = dtrain <= LOSS_TOL and dval <= LOSS_TOL
        ok = loss_ok and w_ok is not False
        if not ok:
            wpath = wpath.with_name(wpath.stem + ".FAILED.pt")
            failed.append(run)
        torch.save(model.state_dict(), wpath)
        sidecar(wpath)
        pd.DataFrame([{"detector": name, "seed": seed, "epoch": e, **r} for e, r in new.iterrows()]).to_csv(
            cv_p, mode="a", header=not cv_p.exists(), index=False)
        runtime["runs"][run] = {"epochs_run": res.epochs_run, "best_epoch": res.best_epoch, "best_val_nll": res.best_val,
                                "stopped_early": res.stopped_early, "train_seconds": res.seconds,
                                "seconds_per_epoch": res.seconds / max(res.epochs_run, 1), "thermal_paused_seconds": res.paused_seconds,
                                "determinism_epochs_compared": n, "max_abs_diff_train": dtrain, "max_abs_diff_val": dval,
                                "original_best_epoch": best0, "weights_at_original_best_epoch_identical": w_ok,
                                "determinism_check": "passed" if ok else "FAILED", "weights": wpath.name,
                                "gpu_peak_alloc_GiB": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None}
        rt_p.write_text(json.dumps(runtime, indent=1, default=float))
        log.info("%s: best epoch %d / %d (val NLL %.5f), %.0fs; epochs 1-%d vs original: max|d train| %.3g, max|d val| %.3g; "
                 "weights at original best epoch %d identical: %s -> %s", run, res.best_epoch, res.epochs_run, res.best_val, res.seconds,
                 n, dtrain, dval, best0, w_ok, "passed" if ok else "FAILED")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if failed:
        log.error("determinism check FAILED for %s", failed)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
