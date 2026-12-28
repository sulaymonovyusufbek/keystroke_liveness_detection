#!/usr/bin/env python3
"""CP4: inspect the raw Tappy files (format, Hand / Direction values, timing consistency). Reads only; writes JSON.

    python scripts/cp4_inspect_tappy.py [--sample 20] [--out outputs_repro/cp4/tappy_inspect.json]

Columns (PhysioNet docs, positional): UserKey, Date (YYMMDD), Timestamp (HH:MM:SS.mmm), Hand, Hold time,
Direction, Latency time, Flight time.  Times in ms.  Checks, for consecutive rows of the same file and date:

* Direction == previous Hand + this Hand?
* Latency - Flight == previous Hold   (Latency = press-to-press, Flight = release-to-press)
* Timestamp hypotheses: dTs == Latency (Timestamp = press)  vs  dTs == Latency + Hold - prevHold (= release)
  (only pairs with 0 < dTs < 5 s; residual tolerance 2 ms)
* Quantisation of Hold to the 15.625 ms (64 Hz) Windows timer tick.
* "Contiguous" pair = |Latency - Flight - prevHold| <= 0.2 ms (the previous key in the file really is the key the
  Latency / Flight / Direction refer to; this test does not use the Timestamp).  The Direction and Timestamp checks
  are repeated on contiguous pairs only, and backwards Timestamp steps are counted.
* "Chained" pair = contiguous AND Direction == prevHand + Hand AND |dTs - (Latency + Hold - prevHold)| <= 2 ms.
  Runs of chained rows = the unbroken streams the Tappy adapter will use; their length distribution is reported.
  For comparison, runs under a looser rule (contiguous AND Direction match, Timestamp ignored).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home() / "kl" / "data" / "raw" / "tappy" / "extracted"
DATA = ROOT / "Archived-Data" / "Tappy Data"
REPO = Path(__file__).resolve().parents[1]
TOL = 2.0
TICK = 15.625


def ts_ms(s: str) -> float:
    h, m, sec = s.split(":")
    return (int(h) * 3600 + int(m) * 60 + float(sec)) * 1000.0


def num(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _runs(lengths: list[int]) -> dict:
    r = np.asarray(lengths, dtype=int)
    tot = int(r.sum())
    return {"n_runs": int(len(r)), "rows": tot, "median_len": float(np.median(r)),
            "frac_rows_in_runs_ge10": float(r[r >= 10].sum() / tot), "frac_rows_in_runs_ge94": float(r[r >= 94].sum() / tot),
            "n_runs_ge10": int((r >= 10).sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="inspect N random files (seed 42); 0 = all")
    ap.add_argument("--out", default=str(REPO / "outputs_repro" / "cp4" / "tappy_inspect.json"))
    a = ap.parse_args()
    files = sorted(DATA.glob("*.txt"))
    if a.sample:
        files = sorted(random.Random(42).sample(files, a.sample))
    nfields, hands, dirs, dir_vs_hand = Counter(), Counter(), Counter(), Counter()
    bad_rows, rows, user_mismatch, unsorted_files, crlf_files, trailing_tab = 0, 0, 0, 0, 0, 0
    res_lat_flight, res_press, res_release, holds, flight_neg = [], [], [], [], 0
    c_dir, c_press, c_release, back_steps = Counter(), [], [], []
    run_lengths, cur_run = [], 0
    loose_lengths, cur_loose = [], 0
    examples = []
    t0 = time.time()
    for i, f in enumerate(files, 1):
        raw = f.read_bytes()
        crlf_files += b"\r\n" in raw
        text = raw.decode("latin-1")
        prev = None
        last_ts = -1.0
        sorted_ok = True
        uid = f.name.split("_")[0]
        for line in text.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if parts and parts[-1] == "":
                trailing_tab += 1
                parts = parts[:-1]
            nfields[len(parts)] += 1
            rows += 1
            if len(parts) != 8 or parts[3] not in ("L", "R", "S"):
                bad_rows += 1
                prev = None
                if cur_run:
                    run_lengths.append(cur_run)
                if cur_loose:
                    loose_lengths.append(cur_loose)
                cur_run = cur_loose = 0
                continue
            u, d, ts, hand, hold, direc, lat, fl = parts
            if len(examples) < 3:
                examples.append(line)
            user_mismatch += u != uid
            hands[hand] += 1
            dirs[direc] += 1
            try:
                t = ts_ms(ts)
            except ValueError:
                bad_rows += 1
                prev = None
                if cur_run:
                    run_lengths.append(cur_run)
                if cur_loose:
                    loose_lengths.append(cur_loose)
                cur_run = cur_loose = 0
                continue
            h, la, fl_ = num(hold), num(lat), num(fl)
            chained = loose = False
            holds.append(h)
            flight_neg += fl_ < 0
            if prev is not None and prev[0] == d:
                if t < prev[1]:
                    sorted_ok = False
                    back_steps.append(prev[1] - t)
                dmatch = direc == prev[2] + hand
                dir_vs_hand["match" if dmatch else "no_match"] += 1
                rlf = la - fl_ - prev[3]
                res_lat_flight.append(rlf)
                contig = abs(rlf) <= 0.2
                if contig:
                    c_dir["match" if dmatch else "no_match"] += 1
                dts = t - prev[1]
                chained = contig and dmatch and abs(dts - (la + h - prev[3])) <= TOL
                loose = contig and dmatch
                if 0 < dts < 5000:
                    res_press.append(dts - la)
                    res_release.append(dts - (la + h - prev[3]))
                    if contig:
                        c_press.append(dts - la)
                        c_release.append(dts - (la + h - prev[3]))
            if not chained:
                if cur_run:
                    run_lengths.append(cur_run)
                cur_run = 0
            cur_run += 1
            if not loose:
                if cur_loose:
                    loose_lengths.append(cur_loose)
                cur_loose = 0
            cur_loose += 1
            prev = (d, t, hand, h)
            last_ts = t
        if cur_run:
            run_lengths.append(cur_run)
        if cur_loose:
            loose_lengths.append(cur_loose)
        cur_run = cur_loose = 0
        unsorted_files += not sorted_ok
        if i % 50 == 0 or i == len(files):
            print(f"[{i}/{len(files)}] rows={rows:,} bad={bad_rows} {time.time() - t0:.0f}s", flush=True)

    def frac(x, tol=TOL):
        x = np.abs(np.asarray(x, dtype=float))
        x = x[np.isfinite(x)]
        return {"n": int(len(x)), "frac_le_tol": float(np.mean(x <= tol)) if len(x) else None,
                "median_abs": float(np.median(x)) if len(x) else None,
                "p99_abs": float(np.percentile(x, 99)) if len(x) else None}

    h = np.asarray(holds, dtype=float)
    h = h[np.isfinite(h)]
    q = np.abs(h / TICK - np.round(h / TICK)) * TICK
    out = {
        "files": len(files), "rows": rows, "bad_rows": bad_rows, "fields_per_row": dict(nfields),
        "files_with_crlf": crlf_files, "rows_with_trailing_tab": trailing_tab, "user_key_mismatch_rows": user_mismatch,
        "files_not_sorted_by_timestamp": unsorted_files, "hand": dict(hands.most_common()),
        "direction": dict(dirs.most_common()), "direction_eq_prevhand_plus_hand": dict(dir_vs_hand),
        "latency_minus_flight_eq_prev_hold": frac(res_lat_flight, 0.2),
        "timestamp_is_press": frac(res_press), "timestamp_is_release": frac(res_release),
        "hold_ms": {"median": float(np.median(h)), "p05": float(np.percentile(h, 5)), "p95": float(np.percentile(h, 95)),
                    "frac_on_15.625ms_tick(+-0.1)": float(np.mean(q <= 0.1)), "n_negative": int((h < 0).sum())},
        "contiguous_pairs": {"direction_match": dict(c_dir), "timestamp_is_press": frac(c_press),
                             "timestamp_is_release": frac(c_release)},
        "backward_timestamp_steps": {"n": len(back_steps), "median_ms": float(np.median(back_steps)) if back_steps else None,
                                     "max_ms": float(np.max(back_steps)) if back_steps else None},
        "chained_runs": _runs(run_lengths), "loose_runs_no_timestamp": _runs(loose_lengths),
        "negative_flight_rows": int(flight_neg), "example_rows": examples,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    s = out
    print(f"files={s['files']} rows={s['rows']:,} bad={s['bad_rows']} hand={s['hand']}")
    print(f"dir==prev+hand {s['direction_eq_prevhand_plus_hand']}  lat-fl==prevhold {s['latency_minus_flight_eq_prev_hold']}")
    print(f"ts=press {s['timestamp_is_press']}\nts=release {s['timestamp_is_release']}\nhold {s['hold_ms']}")
    print(f"chained runs: {s['chained_runs']}\nloose runs: {s['loose_runs_no_timestamp']}")
    print(f"contiguous: {s['contiguous_pairs']}\nbackward steps: {s['backward_timestamp_steps']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
