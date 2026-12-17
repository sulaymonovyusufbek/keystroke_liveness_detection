#!/usr/bin/env python3
"""CP4: build the common-schema tables + scoring windows of neuroQWERTY and Tappy, and the dataset report.

    python scripts/cp4_build_datasets.py [--only nqmitcsxpd tappy aalto] [--out outputs_repro/cp4]

Writes per dataset <out>/<name>_events.parquet (windowed EVENTS, session_id = window), <name>_windows.parquet,
<name>_users.parquet and <out>/dataset_report.json (+ a short console summary). Windows: core.windows.WindowRule
(<= 94 keys, >= 10 keys, break at gaps > 5 s and at removed keystrokes). "aalto" adds the age-band counts per split
(only USERS; no events are rebuilt). Nothing under outputs/ or data/ is written.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from core.demographics import band_counts  # noqa: E402
from core.keymap import hand_of_keycode  # noqa: E402
from core.schema import hold_time_check, quality_report, validate_events  # noqa: E402
from core.windows import WindowRule, make_windows  # noqa: E402


def per_group(ev: pd.DataFrame, win: pd.DataFrame, users: pd.DataFrame) -> dict:
    """Users / windows / keys per group, and per-user window counts."""
    g = users.set_index("user_id")["group"]
    out = {}
    wpu = win.groupby("user_id").size()
    for grp in sorted(users["group"].unique()):
        ids = set(g[g == grp].index)
        w = win[win["user_id"].isin(ids)]
        e = ev[ev["user_id"].isin(ids)]
        u = wpu[wpu.index.isin(ids)]
        hold = (e["release_ms"] - e["press_ms"]).to_numpy()
        out[grp] = {"users_listed": len(ids), "users_with_windows": int(len(u)), "windows": int(len(w)),
                    "keys_in_windows": int(len(e)), "windows_per_user_median": float(u.median()) if len(u) else None,
                    "windows_per_user_min": int(u.min()) if len(u) else None,
                    "keys_per_window_median": float(w["n_keys"].median()) if len(w) else None,
                    "median_hold_ms": float(np.median(hold)) if len(hold) else None}
    return out


def build(name: str, out: Path, rule: WindowRule) -> dict:
    t0 = time.time()
    if name == "nqmitcsxpd":
        from adapters import nqmitcsxpd as A
        users, _ = A.load_users()
        raw = A.load_events()
        extra = {"raw_rows": int(len(raw)), "raw_rows_dropped": int(raw["drop"].sum()),
                 "raw_keycode_unknown_0": int((raw["keycode"] == 0).sum()),
                 "hand_share_raw": pd.Series(hand_of_keycode(raw.loc[~raw["drop"], "keycode"].to_numpy())).fillna("UNK")
                                   .value_counts(normalize=True).round(4).to_dict()}
        ev_in = raw.drop(columns=["key_name"])
    elif name == "tappy":
        from adapters import tappy as A
        parts, tot = [], {}
        files = A.data_files()
        for i, f in enumerate(files, 1):
            ev, c = A.file_streams(f, rule.min_len)
            parts.append(ev)
            for k, v in c.items():
                tot[k] = tot.get(k, 0) + v
            if i % 50 == 0 or i == len(files):
                print(f"  tappy [{i}/{len(files)}] rows={tot['rows']:,} kept={tot['rows_kept']:,} {time.time() - t0:.0f}s", flush=True)
        ev_in = pd.concat(parts, ignore_index=True)
        first_year = {}
        for f in files:   # file name <user>_<YYMM>
            u, yymm = f.stem.split("_")
            first_year[u] = min(first_year.get(u, 9999), 2000 + int(yymm[:2]))
        users = A.load_users(first_year)
        users_no_file = sorted(set(users["user_id"]) - set(first_year))
        files_no_user = sorted(set(first_year) - set(users["user_id"]))
        extra = {"raw_counts": tot, "users_without_data_file": len(users_no_file), "data_users_without_user_file": files_no_user,
                 "hand_share_kept": ev_in["hand"].value_counts(normalize=True).round(4).to_dict(),
                 "age_bands_users_with_data": {grp: band_counts(users.loc[(users["group"] == grp) & users["user_id"].isin(first_year), "age"])
                                               for grp in ("control", "pd")}}
        extra["rows_kept_without_user_file"] = int((~ev_in["user_id"].isin(set(users["user_id"]))).sum())
        ev_in = ev_in[ev_in["user_id"].isin(set(users["user_id"]))]
    else:
        raise ValueError(name)
    ev, win, wc = make_windows(ev_in, rule)
    ev = validate_events(ev)
    win = win[win["user_id"].isin(set(users["user_id"]))]
    ev.to_parquet(out / f"{name}_events.parquet", index=False)
    win.to_parquet(out / f"{name}_windows.parquet", index=False)
    users.to_parquet(out / f"{name}_users.parquet", index=False)
    rep = {"window_counts": wc, "quality_windowed": quality_report(ev), "hold_time_check": hold_time_check(ev),
           "groups": per_group(ev, win, users), **extra, "seconds": round(time.time() - t0, 1)}
    g = rep["groups"]
    print(f"{name}: windows={wc['windows']:,} keys={wc['events_out']:,} hold-median={rep['hold_time_check']['median_hold_ms']:.1f} ms "
          f"(plausible={rep['hold_time_check']['plausible_ms']}); " +
          "; ".join(f"{k}: {v['users_with_windows']}/{v['users_listed']} users, {v['windows']:,} win" for k, v in g.items()))
    return rep


def aalto_ages() -> dict:
    from adapters.aalto import load_users
    rep = {}
    for split in ("train", "val", "test", "attacker_pool"):
        u = load_users("full", split)
        rep[split] = {"users": int(len(u)), **band_counts(u["age"])}
    t = rep["test"]
    rep["test_60plus_lt_200"] = t["60+"] < 200
    print("aalto age bands (test): " + ", ".join(f"{k}={t[k]}" for k in ("10-19", "20-29", "30-39", "40-49", "50-59", "60+", "50+", "unknown")))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["nqmitcsxpd", "tappy", "aalto"])
    ap.add_argument("--out", default=str(REPO / "outputs_repro" / "cp4"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rule = WindowRule.from_frozen_configs()
    path = out / "dataset_report.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    report["window_rule"] = rule.__dict__
    for name in a.only:
        report[name] = aalto_ages() if name == "aalto" else build(name, out, rule)
        path.write_text(json.dumps(report, indent=1, default=str))
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
