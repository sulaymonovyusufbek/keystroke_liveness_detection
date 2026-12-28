#!/usr/bin/env python3
"""CP12 supplement table (ROBUSTNESS, deviations/CP12_robustness.md; SHA-256 checked).

    python experiments/cp12_tables.py

Reads outputs_fairness/full/cp12/c2_comparison.csv (written by experiments/cp12_rescore.py) and writes
results/paper/cp12/tab_s3_cp12.tex: original vs extended-training models for the re-scored quantities
(longtable + booktabs, plain labels).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.cp12_common import note_sha, out_dirs  # noqa: E402

DSN = {"nqmitcsxpd": "neuroQWERTY", "tappy": "Tappy", "aalto": "Aalto test"}
MIT = {"a_global_tau5": "(a) global $\\tau_5$", "b_per_user_enroll5": "(b) per-user calibration",
       "c_population_tau5": "(c) population-specific $\\tau_5$", "d_k5": "(d) median of 5 windows", "d_k10": "(d) median of 10 windows"}
GRP = {"control": "controls", "pd": "PD", "all": "all users"}


class Fmt:
    """Formatter; for percentages the decimals follow the estimate (2 if |estimate| < 1 %, else 1) for the whole cell."""

    def __init__(self, scale: float, d: int | None):
        self.scale, self.d = scale, d

    def __call__(self, x: float, d: int | None = None) -> str:
        if x is None or not np.isfinite(x):
            return "--"
        d = self.d if d is None else d
        v = round(self.scale * x, d)
        return f"{v + 0.0:.{d}f}".replace("-", "$-$")   # + 0.0 turns -0.0 into 0.0

    def dec(self, est: float) -> int:
        return self.d if self.d is not None else (2 if abs(self.scale * est) < 1 else 1)


pct = Fmt(100, None)


def num(d: int) -> Fmt:
    return Fmt(1, d)


def cell(est, lo, hi, f: Fmt) -> str:
    d = f.dec(est)
    s = f(est, d)
    if lo is not None and np.isfinite(lo):
        s += f" [{f(lo, d)}, {f(hi, d)}]"
    return s


def rows(T: pd.DataFrame) -> list[tuple]:
    out = []   # (block, label, original, extended, change)

    def add(block, label, r, f):
        chg = f(r["change"], 2 if f.d is None else f.d)   # changes in percentage points: always 2 decimals
        out.append((block, label, cell(r["original"], r["original_ci_lo"], r["original_ci_hi"], f),
                    cell(r["extended"], r["extended_ci_lo"], r["extended_ci_hi"], f), chg))

    q = T.set_index("quantity")
    blk = "Decision threshold $\\tau_5$ (score units; 5\\,\\% FRR on Aalto validation windows)"
    for c in ("D4/seed43", "D4/seed44", "D4-hand/seed42", "D4-hand/seed43", "D4-hand/seed44"):
        d, s = c.split("/seed")
        add(blk, f"{d}, seed {s}", q.loc[c], num(4))
    blk = "Aalto test FRR at $\\tau_5$ (\\%, all users)"
    for d in ("D4", "D4-hand"):
        add(blk, d, T[(T["section"].str.startswith("Aalto test FRR")) & (T["quantity"] == d)].iloc[0], pct)
    blk = "Primary group comparisons, FRR at $\\tau_5$ (\\%; difference in percentage points)"
    E1 = T[T["section"] == "E1 primary, tau5"]
    for head in dict.fromkeys(E1["quantity"].str.split(":").str[0]):
        ds, det = head.split(" ")[0], head.split(" ")[1]
        tgt, ref = ("50+", "20--29") if ds == "aalto" else ("PD", "controls")
        name = f"{DSN[ds]}, {det}"
        sub = E1[E1["quantity"].str.startswith(head + ":")].set_index("quantity")
        rr, rt = [k for k in sub.index if ": FRR " in k]
        add(blk, f"{name}: FRR {ref}", sub.loc[rr], pct)
        add(blk, f"{name}: FRR {tgt}", sub.loc[rt], pct)
        add(blk, f"{name}: difference", sub.loc[f"{head}: diff (pct. CI)"], pct)
        add(blk, f"{name}: difference, BCa interval", sub.loc[f"{head}: diff (BCa CI)"], pct)
        add(blk, f"{name}: ratio", sub.loc[f"{head}: ratio (pct. CI)"], num(2))
    add("Severity association (neuroQWERTY, D4, PD patients)", "Spearman $\\rho$, per-patient FRR vs UPDRS-III",
        T[T["section"] == "UPDRS-III"].iloc[0], num(3))
    blk = "Threshold loosening (bot acceptance in \\%; $\\Delta_{eq}$ in score units)"
    E3 = T[T["section"] == "E3"]
    for ds, det in (("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand")):
        name = f"{DSN[ds]}, {det}"
        g = E3.set_index("quantity")
        add(blk, f"{name}: $\\Delta_{{eq}}$", g.loc[f"{ds} {det} @ D_eq: Delta"], num(3))
        for bot in ("A6", "A4"):
            add(blk, f"{name}: {bot} APCER at $\\tau_5$", g.loc[f"{ds} {det} @ tau5 (D=0): APCER {bot}"], pct)
            add(blk, f"{name}: {bot} APCER at $\\tau_5 - \\Delta_{{eq}}$", g.loc[f"{ds} {det} @ D_eq: APCER {bot}"], pct)
    blk = "Mitigations (FRR gap PD $-$ controls in percentage points; bot acceptance in \\%)"
    E4 = T[T["section"] == "E4"].set_index("quantity")
    for ds, det in (("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand")):
        for m, mn in MIT.items():
            base = f"{ds} {det} E4 {m}"
            add(blk, f"{DSN[ds]}, {det}, {mn}: gap", E4.loc[f"{base}: gap"], pct)
            add(blk, f"{DSN[ds]}, {det}, {mn}: A6 APCER", E4.loc[f"{base}: apcer_A6"], pct)
            add(blk, f"{DSN[ds]}, {det}, {mn}: A4 APCER", E4.loc[f"{base}: apcer_A4"], pct)
    blk = "FRR at $\\tau_5$ by group (\\%; change in percentage points)"
    for _, r in T[T["section"] == "per-group FRR at tau5"].iterrows():
        head, n = r["quantity"].rsplit(" (n=", 1)
        ds, det, g = head.split(" ")
        g = GRP.get(g, g.replace("-", "--"))
        add(blk, f"{DSN[ds]}, {det}, {g} (n = {n.rstrip(')')})", r, pct)
    return out


def tex(R: list[tuple]) -> str:
    head = "Quantity & Original models & Extended training & Change \\\\"
    L = ["\\begin{small}", "\\begin{longtable}{p{7.2cm}lll}",
         "\\caption{Supplementary Table S3. Main results with the original detectors and with longer-trained detectors "
         "(training budget raised from 30 to 60 epochs; all other settings identical), window length 15 keystrokes. "
         "Estimates with 95\\,\\% confidence intervals.}\\label{tab:s3} \\\\",
         "\\toprule", head, "\\midrule", "\\endfirsthead", "\\toprule", head, "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
    cur = None
    for b, lab, o, e, c in R:
        if b != cur:
            if cur is not None:
                L.append("\\addlinespace")
            L.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{b}}}}} \\\\")
            cur = b
        L.append(f"\\quad {lab} & {o} & {e} & {c} \\\\")
    L.append("\\end{longtable}")
    L.append("{\\footnotesize Robustness analysis added after the main results; the main results are unchanged. "
             "Original models: D4 and D4-hand, three seeds each, trained for at most 30 epochs (early stopping with patience 3). "
             "Extended training: the five runs that had reached the 30-epoch limit (D4 seeds 43 and 44; D4-hand seeds 42, 43 and 44) "
             "were retrained from scratch with a 60-epoch limit and otherwise identical settings and seeds; epochs 1--30 reproduced the "
             "original runs exactly. D4 seed 42 had stopped early at epoch 28 and is used unchanged. D4 seeds 43 and 44 now stop "
             "early (best epochs 38 and 57); the three D4-hand runs reached the 60-epoch limit again (best epochs 59, 60 and 60) "
             "and were still improving slowly. $\\tau_5$ is recomputed for every network on the Aalto validation windows "
             "with the same rule (5\\,\\% of validation windows rejected). FRR: share of a user's windows rejected, averaged over users "
             "and over the three seeds. APCER: share of bot windows accepted. $\\Delta_{eq}$: loosening of $\\tau_5$ at which the PD FRR "
             "falls to the control FRR at $\\tau_5$. A6: bot built from the timing statistics of other PD patients; A4: Aalto "
             "test bot. Mitigations: (a) one global threshold; (b) scores normalised by the median of each user's first 5 windows; "
             "(c) threshold set separately on each population (controls by 2-fold cross-fitting); (d) decision on the median "
             "score of 5 or 10 windows per user (windows drawn at random from each user's windows; bot windows grouped at random), "
             "gap = difference in the share of users rejected. Intervals: 20,000-replicate "
             "user-cluster bootstrap, percentile unless marked BCa; Spearman $\\rho$: 1,000 replicates, as pre-specified. "
             "Aalto groups: age bands; ``50+'' merges 50--59 and 60+.}")
    L.append("\\end{small}")
    return "\n".join(L) + "\n"


def main() -> None:
    note_sha()
    o, p = out_dirs()
    T = pd.read_csv(o / "c2_comparison.csv")
    assert not T["label"].str.contains("dry run").any()
    R = rows(T)
    (p / "tab_s3_cp12.tex").write_text(tex(R))
    print(f"{len(R)} rows -> {p / 'tab_s3_cp12.tex'}")


if __name__ == "__main__":
    main()
