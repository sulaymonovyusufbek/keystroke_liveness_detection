#!/usr/bin/env python3
"""E1 (CP7) step A: score the neuroQWERTY and Tappy windows of CP6 ONCE, plus the Tappy per-user clock type.

    python experiments/e1_score_targets.py [--mode full|quick] [--allow-rerun]

Follows docs/E1_ANALYSIS_PLAN.md (pre-registered; SHA-256 in CHANGELOG_fairness.md) — the plan's hash is checked
first. Windows: outputs_fairness/<mode>/cp6/windows/{ds}_L{L}_events.parquet (exactly L keys). Tappy L = 47 is not
scored (< 20 users per group, CP6). Detectors:
  neuroQWERTY: D4, D4-nokey, D4-hand (QWERTY map of the US-position keycodes) x seeds 42-44; D6-gauss, D6-hist (key).
  Tappy:       D4-hand (Tappy's own L/R/S labels), D4-nokey (keycodes missing -> UNK; the net ignores keys) x seeds;
               D6-gauss-hand, D6-hist-hand (weak baseline).
Clock (Tappy, CP6 definition): per user, share of hold and press-to-press intervals (> 0, CP4 streams with
min_len 2) within 0.1 ms of a multiple of 15.625 ms; coarse if >= 0.5.
Writes outputs_fairness/<mode>/e1/scores/{ds}_L{L}.parquet, tappy_clock.csv, target_access.json (ledger).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.paths import OUTPUTS_FAIRNESS, ensure_kl_importable, load_yaml, repro_dir  # noqa: E402

ensure_kl_importable()
from kl.phase3b import nets  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from adapters.thms import D4Adapter, D6Adapter, _check_sidecar  # noqa: E402
from core.clock import TAPPY_GRID_MS  # noqa: E402
from core.keymap import seqset_for_mode  # noqa: E402
from core.schema import to_seqset  # noqa: E402

PLAN_SHA = "7bcac7dae8e781c355305453b8f65e587f4de6de9a52c2378e8cff4cd298e584"
LS = {"nqmitcsxpd": (10, 15, 25, 47), "tappy": (10, 15, 25)}
D4_SPECS = {"nqmitcsxpd": (("D4", "D4", "key"), ("D4-nokey", "D4-nokey", "key"), ("D4-hand", "D4", "hand")),
            "tappy": (("D4-nokey", "D4-nokey", "key"), ("D4-hand", "D4", "hand"))}
D6_SPECS = {"nqmitcsxpd": (("D6-gauss", "gauss", "key"), ("D6-hist", "hist", "key")),
            "tappy": (("D6-gauss-hand", "gauss", "hand"), ("D6-hist-hand", "hist", "hand"))}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:5.0f}s] {msg}", flush=True)


def tappy_clock(out: Path) -> None:
    from adapters import tappy
    users = pd.read_parquet(REPO / "outputs_repro" / "cp4" / "tappy_users.parquet")
    ev = pd.concat([tappy.file_streams(f, 2)[0] for f in tappy.data_files()], ignore_index=True)
    ev = ev[ev["user_id"].isin(set(users["user_id"]))]
    e = ev.sort_values(["stream_id", "press_ms", "event_id"], kind="mergesort")
    p, s = e["press_ms"].to_numpy(), e["stream_id"].to_numpy()
    pp = np.r_[np.diff(p), np.nan]
    pp[np.r_[s[1:] != s[:-1], True]] = np.nan
    x = np.r_[(e["release_ms"] - e["press_ms"]).to_numpy(), pp]
    u = np.r_[e["user_id"].to_numpy(), e["user_id"].to_numpy()]
    ok = np.isfinite(x) & (x > 0)
    r = x[ok] % TAPPY_GRID_MS
    near = np.minimum(r, TAPPY_GRID_MS - r) <= 0.1 + 1e-9
    g = pd.DataFrame({"user_id": u[ok], "on": near}).groupby("user_id")["on"].agg(["mean", "size"])
    df = users[["user_id", "group"]].merge(g.rename(columns={"mean": "on_grid_share", "size": "n_intervals"}),
                                           left_on="user_id", right_index=True, how="inner")
    df["clock"] = np.where(df["on_grid_share"] >= 0.5, "coarse", "fine")
    df.to_csv(out / "tappy_clock.csv", index=False)
    log(f"Tappy clock: {len(df)} labelled users, coarse {int((df['clock'] == 'coarse').sum())}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    ap.add_argument("--allow-rerun", action="store_true")
    a = ap.parse_args()
    plan = REPO / "docs" / "E1_ANALYSIS_PLAN.md"
    if hashlib.sha256(plan.read_bytes()).hexdigest() != PLAN_SHA:
        raise SystemExit("docs/E1_ANALYSIS_PLAN.md does not match its pre-registered SHA-256")
    cp6 = OUTPUTS_FAIRNESS / a.mode / "cp6"
    _check_sidecar(cp6 / "thresholds.json")
    out = OUTPUTS_FAIRNESS / a.mode / "e1"
    (out / "scores").mkdir(parents=True, exist_ok=True)
    ledger_p = out / "target_access.json"
    ledger = json.loads(ledger_p.read_text()) if ledger_p.exists() else {}
    if ledger.get("scored") and not a.allow_rerun:
        raise SystemExit(f"target windows already scored ({ledger['scored']}); use --allow-rerun")
    ledger["scored"] = list(ledger.get("scored", [])) + [time.strftime("%Y-%m-%dT%H:%M:%S")]
    ledger["plan_sha256"] = PLAN_SHA
    ledger_p.write_text(json.dumps(ledger, indent=1))

    seeds = [int(s) for s in load_yaml("config_phase3b.yaml")["training"]["seeds"]]
    d4 = {(n, km, sd): D4Adapter.from_repro(v, sd, a.mode, km) for n, v, km in {x for v in D4_SPECS.values() for x in v} for sd in seeds}
    d6 = {n: D6Adapter.fit_on_repro(v, a.mode, km) for n, v, km in {x for v in D6_SPECS.values() for x in v}}
    log(f"loaded {len(d4)} D4 nets, {len(d6)} D6 models")

    for ds, Ls in LS.items():
        users = pd.read_parquet(REPO / "outputs_repro" / "cp4" / f"{ds}_users.parquet")
        grp = dict(zip(users["user_id"], users["group"]))
        for L in Ls:
            ev = pd.read_parquet(cp6 / "windows" / f"{ds}_L{L}_events.parquet")
            s, codes, hands = to_seqset(ev, f"{ds}_L{L}")
            if not (s.lengths == L).all():
                raise AssertionError(f"{ds} L={L}: windows not exactly {L} keys")
            h = hands if ds == "tappy" else None
            if ds == "tappy" and any(x is None for x in hands):
                raise AssertionError("Tappy window keystroke without a hand label")
            cols = {}
            for n, _, km in D4_SPECS[ds]:
                for sd in seeds:
                    ad = d4[(n, km, sd)]
                    enc = replace(ad.encoder, max_len=L)
                    cols[f"{n}/seed{sd}"] = -nets.d4_session_scores(ad.model, enc.encode(seqset_for_mode(km, s, h)), ad.eval_batch_size, ad.device)
                    if L == Ls[0] and sd == seeds[0]:   # short encoder == 94-key encoder (CP6 check) on 2,000 windows
                        sub = s.take(np.arange(min(2000, s.n_sessions)))
                        hs = None if h is None else h[: sub.offsets[-1]]
                        d = float(np.max(np.abs(cols[f"{n}/seed{sd}"][: sub.n_sessions] - ad.score(sub, hs))))
                        if d > 1e-4:
                            raise AssertionError(f"{ds} {n}: short encoder changes scores by {d}")
            for n, _, km in D6_SPECS[ds]:
                cols[n] = d6[n].score(s, h)
            df = pd.DataFrame({"window_id": s.session_ids, "user_id": [codes[int(u)] for u in s.user_ids], **cols})
            df.insert(2, "group", df["user_id"].map(grp))
            if df["group"].isna().any():
                raise AssertionError(f"{ds}: window of an unlabelled user")
            df.to_parquet(out / "scores" / f"{ds}_L{L}.parquet", index=False)
            log(f"{ds} L={L}: {len(df):,} windows, {df['user_id'].nunique()} users scored ({len(cols)} columns)")
    tappy_clock(out)
    (out / "score_meta.json").write_text(json.dumps({"mode": a.mode, "seeds": seeds, "L": LS, "runtime_s": time.time() - T0}, indent=1))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
