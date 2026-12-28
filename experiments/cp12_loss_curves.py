#!/usr/bin/env python3
"""CP12 Part B (ROBUSTNESS, deviations/CP12_robustness.md; SHA-256 checked): loss curves of the 9 D4-family runs.

    python experiments/cp12_loss_curves.py

No training. Reads the saved per-epoch curves (D4 / D4-nokey: outputs_repro/full/phase3b/training_curves.csv, D4-hand:
outputs_fairness/full/d4_hand/training_curves.csv) and the runtime records (best epoch, early stop). Writes
  results/paper/cp12/figS3_loss_curves.{pdf,png,csv}   3 panels, one colour per seed; train dashed, validation solid,
                                                       best epoch marked
  outputs_fairness/full/cp12/loss_improvement.csv      validation-NLL improvement over the last 3 / 5 epochs run
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import re  # noqa: E402

import pandas as pd  # noqa: E402

from experiments.cp12_common import note_sha, out_dirs  # noqa: E402
from experiments.cp9_paper_package import AQUA, BLUE, GREY, ORANGE, TEXT, save, setup_mpl  # noqa: E402

DETS = ("D4", "D4-nokey", "D4-hand")
SEEDS = (42, 43, 44)
COLOR = {42: BLUE, 43: ORANGE, 44: AQUA}
NOTE_TXT = ("Dashed: training loss = mean NLL over the training batches of each epoch, with dropout active. Solid: validation NLL, computed "
            "after each epoch in evaluation mode (no dropout)\non Aalto validation users. Because of dropout the two are not directly "
            "comparable at the same epoch (validation NLL can lie below the training loss). Circle: best epoch (lowest validation NLL;\n"
            "these weights are kept). Dotted line: 30-epoch training limit. Early stopping: patience 3 epochs. Epochs 1-2 lie above the "
            "plotted range.")
CAPTION = ("Supplementary Figure S3. Training curves of the D4-family detectors (three seeds each): D4, D4-nokey and D4-hand. "
           "Dashed lines show the training loss, the mean negative log-likelihood (NLL, nats per keystroke step) over the training batches "
           "of each epoch with dropout active; solid lines show the validation NLL, computed after each epoch in evaluation mode (no "
           "dropout) on the Aalto validation users. Because dropout is active only during training, the two curves are not directly "
           "comparable at the same epoch, and the validation NLL can lie below the training loss. Circles mark the best epoch (lowest "
           "validation NLL), whose weights were kept; the dotted line marks the 30-epoch training limit (early stopping with patience 3). "
           "Five runs (D4 seeds 43 and 44, D4-hand seeds 42-44) reached the limit without early stopping; their retraining with a "
           "60-epoch limit is reported in Supplementary Table S3. Epochs 1-2 lie above the plotted range.")


def DASH(t: str) -> str:
    """En dash only in number ranges (42-44 -> 42–44); hyphens in names stay."""
    return re.sub(r"(?<=\d)-(?=\d)", "–", t)


def load() -> tuple[pd.DataFrame, dict]:
    a = pd.read_csv(REPO / "outputs_repro" / "full" / "phase3b" / "training_curves.csv")
    a = a[a["detector"].isin(["D4", "D4-nokey"])].drop(columns=["trained_on"])
    b = pd.read_csv(REPO / "outputs_fairness" / "full" / "d4_hand" / "training_curves.csv")
    c = pd.concat([a, b], ignore_index=True)[["detector", "seed", "epoch", "train_loss", "val_loss", "seconds"]]
    rt = json.loads((REPO / "outputs_repro" / "full" / "phase3b" / "runtime_log.json").read_text())["runs"]
    rt.update(json.loads((REPO / "outputs_fairness" / "full" / "d4_hand" / "runtime.json").read_text())["runs"])
    meta = {}
    for d in DETS:
        for s in SEEDS:
            r = rt[f"{d}/seed{s}"]
            cs = c[(c["detector"] == d) & (c["seed"] == s)]
            assert len(cs) == r["epochs_run"] == cs["epoch"].max(), (d, s)
            assert int(cs.loc[cs["val_loss"].idxmin(), "epoch"]) == r["best_epoch"], (d, s)
            meta[(d, s)] = r
    return c.sort_values(["detector", "seed", "epoch"]).reset_index(drop=True), meta


def improvement(c: pd.DataFrame, meta: dict) -> pd.DataFrame:
    rows = []
    for (d, s), r in meta.items():
        v = c[(c["detector"] == d) & (c["seed"] == s)].set_index("epoch")["val_loss"]
        E = int(v.index.max())
        row = {"detector": d, "seed": s, "epochs_run": E, "best_epoch": r["best_epoch"], "best_val_nll": r["best_val_nll"],
               "stopped_early": r["stopped_early"], "at_cap_without_early_stop": E == 30 and not r["stopped_early"], "val_nll_last": v[E]}
        for k in (3, 5):
            row[f"val_nll_epoch_minus_{k}"] = v[E - k]
            row[f"improvement_last{k}_abs"] = v[E - k] - v[E]
            row[f"improvement_last{k}_rel"] = (v[E - k] - v[E]) / v[E - k]
        rows.append(row)
    return pd.DataFrame(rows)


def figure(c: pd.DataFrame, meta: dict, out: Path) -> None:
    plt = setup_mpl()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, d in zip(axes, DETS):
        for s in SEEDS:
            cs = c[(c["detector"] == d) & (c["seed"] == s)]
            ax.plot(cs["epoch"], cs["train_loss"], color=COLOR[s], linestyle=(0, (4, 2)), linewidth=1.2)
            ax.plot(cs["epoch"], cs["val_loss"], color=COLOR[s], linewidth=1.6)
            b = meta[(d, s)]["best_epoch"]
            ax.plot([b], [cs.loc[cs["epoch"] == b, "val_loss"].iloc[0]], "o", ms=5, mfc=COLOR[s], mec="white", mew=1.0, zorder=4)
        ax.axvline(30, color=GREY, linestyle=":", linewidth=0.8)
        ax.set_title(d, color=TEXT)
        ax.set_xlabel("epoch")
        ax.set_xlim(0, 31.5)
        lo = c.loc[c["detector"] == d, ["train_loss", "val_loss"]].to_numpy()
        lo = lo[c.loc[c["detector"] == d, "epoch"].to_numpy() >= 3]
        ax.set_ylim(lo.min() - 0.01, lo.max() + 0.01)   # epochs 1-2 off-scale (start-up), so later differences are visible
    axes[0].set_ylabel("NLL per keystroke step (nats)")
    handles = [Line2D([], [], color=COLOR[s], linewidth=1.6, label=f"seed {s}") for s in SEEDS]
    handles += [Line2D([], [], color=GREY, linewidth=1.6, label="validation"),
                Line2D([], [], color=GREY, linewidth=1.2, linestyle=(0, (4, 2)), label="train"),
                Line2D([], [], color=GREY, marker="o", linestyle="none", ms=5, mec="white", label="best epoch")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.01, -0.16, DASH(NOTE_TXT), fontsize=6.2, color=GREY)
    fig.tight_layout()
    save(fig, out, "figS3_loss_curves")
    plt.close(fig)


def main() -> None:
    sha = note_sha()
    o, p = out_dirs()
    c, meta = load()
    c.to_csv(p / "figS3_loss_curves.csv", index=False)
    figure(c, meta, p)
    (p / "figS3_loss_curves_caption.txt").write_text(DASH(CAPTION) + "\n")
    imp = improvement(c, meta)
    imp.to_csv(o / "loss_improvement.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"note SHA-256 {sha}")
    print(imp[["detector", "seed", "epochs_run", "best_epoch", "stopped_early", "improvement_last3_abs", "improvement_last3_rel",
               "improvement_last5_abs", "improvement_last5_rel"]].to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
