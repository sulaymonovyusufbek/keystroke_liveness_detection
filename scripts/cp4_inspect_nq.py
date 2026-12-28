#!/usr/bin/env python3
"""CP4: inspect the raw neuroQWERTY (MIT-CS1PD / MIT-CS2PD) files. Reads only; writes JSON.

    python scripts/cp4_inspect_nq.py [--sample 20] [--out outputs_repro/cp4/nq_inspect.json]

Per the authors' nqDataLoader.py ("PD format"): 4 comma-separated fields, no header:
  f0 key (X11 keysym name in double quotes), f1 hold time HT, f2 release time, f3 press time   (seconds)
Checks: field counts, HT == f2 - f3, press-time monotonicity, rows the authors' sanityCheck() would drop
(press <= 0, release <= 0, HT < 0, HT >= 5 s, non-monotonic press), key vocabulary, hold-time unit, and that every
data file is listed in the ground-truth CSVs (and vice versa).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home() / "kl" / "data" / "raw" / "nqmitcsxpd" / "extracted" / "neuroQWERTY"
REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "outputs_repro" / "cp4" / "nq_inspect.json"))
    a = ap.parse_args()
    files = sorted(ROOT.glob("MIT-CS*PD/data_MIT-CS*PD/*.csv"))
    gt_files = set()
    for g in ROOT.glob("MIT-CS*PD/GT_DataPD_*.csv"):
        with open(g, newline="") as fh:
            for row in csv.DictReader(fh):
                gt_files.update(v for k, v in row.items() if k.startswith("file_") and v)
    listed = {f.name for f in files}
    if a.sample:
        files = sorted(random.Random(42).sample(files, a.sample))
    nfields, keys = Counter(), Counter()
    rows = bad = ht_mismatch = nonmono = authors_drop = first_row_broken = 0
    holds, examples = [], []
    for i, f in enumerate(files, 1):
        prev_press, max_press = None, -np.inf
        with open(f, newline="", encoding="latin-1") as fh:
            for j, parts in enumerate(csv.reader(fh)):
                rows += 1
                nfields[len(parts)] += 1
                if len(parts) != 4:
                    bad += 1
                    continue
                if len(examples) < 3 and j > 0:
                    examples.append(",".join(parts))
                k = parts[0]
                try:
                    ht, rel, pr = float(parts[1]), float(parts[2]), float(parts[3])
                except ValueError:
                    bad += 1
                    continue
                keys[k] += 1
                ht_mismatch += abs((rel - pr) - ht) > 1e-3
                drop = pr <= 0 or rel <= 0 or ht < 0 or ht >= 5
                if j == 0 and pr <= 0:
                    first_row_broken += 1
                if pr < max_press:
                    nonmono += 1
                    drop = True
                max_press = max(max_press, pr)
                authors_drop += drop
                if not drop:
                    holds.append(ht)
        if i % 50 == 0 or i == len(files):
            print(f"[{i}/{len(files)}] rows={rows:,}", flush=True)
    h = np.asarray(holds) * 1000.0
    out = {
        "files": len(files), "files_listed_in_gt": len(gt_files & listed), "gt_files_missing_on_disk": sorted(gt_files - listed),
        "disk_files_not_in_gt": sorted(listed - gt_files), "rows": rows, "bad_rows": bad, "fields_per_row": dict(nfields),
        "ht_ne_release_minus_press": ht_mismatch, "first_row_with_nonpositive_press": first_row_broken,
        "nonmonotonic_press_rows": nonmono, "rows_authors_sanitycheck_drops": authors_drop,
        "hold_ms_after_x1000": {"median": float(np.median(h)), "p05": float(np.percentile(h, 5)), "p95": float(np.percentile(h, 95))},
        "n_distinct_keys": len(keys), "keys": dict(keys.most_common()), "example_rows": examples,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"files={out['files']} rows={rows:,} bad={bad} HT!=rel-press {ht_mismatch} first-row-broken {first_row_broken} "
          f"nonmono {nonmono} authors-drop {authors_drop}")
    print(f"gt: listed {out['files_listed_in_gt']}, missing {out['gt_files_missing_on_disk'][:5]}, unlisted {out['disk_files_not_in_gt'][:5]}")
    print(f"hold ms {out['hold_ms_after_x1000']}; {len(keys)} keys; top: {list(keys.most_common(25))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
