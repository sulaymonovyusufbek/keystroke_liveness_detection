#!/usr/bin/env python3
"""E3 / E4 (CP8) step A: PD split, A6 fit + generation, single scoring of A6 and A4 (Aalto test, L = 15) windows.

    python experiments/e3e4_score.py [--mode full|quick] [--allow-rerun]

Per docs/E3_E4_ANALYSIS_PLAN.md (hash checked). Writes outputs_fairness/<mode>/e3e4/: split.json, a6_stats.json,
scores/a6_{ds}_L15.parquet, scores/a4_test_L15.parquet, window_order_{ds}.parquet, access.json (ledger).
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

from core.paths import OUTPUTS_FAIRNESS, ensure_kl_importable, load_yaml  # noqa: E402

ensure_kl_importable()
from kl.phase3b import nets  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from adapters.thms import D4Adapter, _check_sidecar, load_seqset  # noqa: E402
from core import a6  # noqa: E402
from core.keymap import hand_pseudo_codes, seqset_for_mode  # noqa: E402
from core.schema import to_seqset  # noqa: E402
from core.windows import cut_seqset  # noqa: E402

PLAN_SHA = "8e265fb4919b43e9f2c237483f0c7a88cd715b0a17d42adecabe99a20edfaf46"
L = 15
DETS = {"nqmitcsxpd": (("D4", "D4", "key"), ("D4-hand", "D4", "hand")), "tappy": (("D4-hand", "D4", "hand"),)}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:5.0f}s] {msg}", flush=True)


def score(models: dict, specs, s, hands) -> dict[str, np.ndarray]:
    out = {}
    for n, v, km in specs:
        for sd, ad in models[(v, km)].items():
            enc = replace(ad.encoder, max_len=L)
            out[f"{n}/seed{sd}"] = -nets.d4_session_scores(ad.model, enc.encode(seqset_for_mode(km, s, hands)), ad.eval_batch_size, ad.device)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    ap.add_argument("--allow-rerun", action="store_true")
    a = ap.parse_args()
    if hashlib.sha256((REPO / "docs" / "E3_E4_ANALYSIS_PLAN.md").read_bytes()).hexdigest() != PLAN_SHA:
        raise SystemExit("docs/E3_E4_ANALYSIS_PLAN.md does not match its pre-registered SHA-256")
    cp6, e1 = OUTPUTS_FAIRNESS / a.mode / "cp6", OUTPUTS_FAIRNESS / a.mode / "e1"
    _check_sidecar(cp6 / "thresholds.json")
    out = OUTPUTS_FAIRNESS / a.mode / "e3e4"
    (out / "scores").mkdir(parents=True, exist_ok=True)
    lp = out / "access.json"
    led = json.loads(lp.read_text()) if lp.exists() else {}
    if led.get("scored") and not a.allow_rerun:
        raise SystemExit(f"A6 / A4-L15 already scored ({led['scored']}); use --allow-rerun")
    led["scored"] = list(led.get("scored", [])) + [time.strftime("%Y-%m-%dT%H:%M:%S")]
    led["plan_sha256"] = PLAN_SHA
    lp.write_text(json.dumps(led, indent=1))

    seeds = [int(s) for s in load_yaml("config_phase3b.yaml")["training"]["seeds"]]
    pause_ms = float(load_yaml("config.yaml")["features"]["pause_threshold_ms"])
    models = {(v, km): {sd: D4Adapter.from_repro(v, sd, a.mode, km) for sd in seeds} for v, km in (("D4", "key"), ("D4", "hand"))}
    split, stats = {}, {}
    for ds, specs in DETS.items():
        ev = pd.read_parquet(cp6 / "windows" / f"{ds}_L{L}_events.parquet")
        hum = pd.read_parquet(e1 / "scores" / f"{ds}_L{L}.parquet", columns=["window_id", "user_id", "group"])
        # recording order of windows: stream file, then first event id
        o = ev.groupby("session_id").agg(user_id=("user_id", "first"), first_event=("event_id", "min")).reset_index()
        o["file"] = o["session_id"].str.split("#").str[0].str.split("/").str[0]
        o = o.sort_values(["user_id", "file", "first_event"]).rename(columns={"session_id": "window_id"})
        o["order"] = o.groupby("user_id").cumcount()
        o[["window_id", "user_id", "file", "first_event", "order"]].to_parquet(out / f"window_order_{ds}.parquet", index=False)
        pd_users = np.sort(hum.loc[hum["group"] == "pd", "user_id"].unique())
        perm = pd_users[np.random.default_rng(42).permutation(len(pd_users))]
        tr, evu = sorted(perm[: len(perm) // 2].tolist()), sorted(perm[len(perm) // 2:].tolist())
        split[ds] = {"train": tr, "eval": evu}
        s, codes, hands = to_seqset(ev, f"{ds}_L{L}")
        uid = np.array([codes[int(u)] for u in s.user_ids], dtype=object)
        tok = s.keycode.astype("int64") if ds == "nqmitcsxpd" else hand_pseudo_codes(hands).astype("int64")
        row_user = np.repeat(uid, s.lengths)
        trm = np.isin(uid, tr)
        idx = np.flatnonzero(trm)
        rows = np.concatenate([np.arange(s.offsets[i], s.offsets[i + 1]) for i in idx])
        st = a6.fit(tok[rows], s.hold[rows], s.pp[rows], np.r_[0, np.cumsum(s.lengths[idx])], pause_ms)
        stats[ds] = {"n_train_users": len(tr), "n_train_windows": int(len(idx)), **st.describe()}
        # generate: one bot window per evaluation-half PD window, sorted window id order
        em = np.flatnonzero(np.isin(uid, evu))
        em = em[np.argsort(s.session_ids[em].astype(str), kind="mergesort")]
        rng = np.random.default_rng(42)
        hold, pp = s.hold.copy(), s.pp.copy()
        for i in em:
            sl = slice(s.offsets[i], s.offsets[i + 1])
            hold[sl], pp[sl] = a6.generate(st, tok[sl], rng)
        bot = replace(s.take(np.sort(em)), name=f"A6_{ds}_L{L}", kind="bot")
        rr = np.concatenate([np.arange(s.offsets[i], s.offsets[i + 1]) for i in np.sort(em)])
        bot = replace(bot, hold=hold[rr], pp=pp[rr])
        bh = None if ds == "nqmitcsxpd" else hands[rr]
        sc = score(models, specs, bot, bh)
        df = pd.DataFrame({"window_id": bot.session_ids, "user_id": uid[np.sort(em)], **sc})
        df.to_parquet(out / "scores" / f"a6_{ds}_L{L}.parquet", index=False)
        log(f"{ds}: A6 fitted on {len(tr)} PD users / {len(idx):,} windows; {len(df):,} bot windows for {len(evu)} eval users scored")
        del row_user
    (out / "split.json").write_text(json.dumps(split, indent=1))
    (out / "a6_stats.json").write_text(json.dumps(stats, indent=1, default=float))
    a4, _ = cut_seqset(load_seqset(a.mode, "bot_A4_test"), L)
    sc = score(models, (("D4", "D4", "key"), ("D4-hand", "D4", "hand")), a4, None)
    pd.DataFrame({"window_id": a4.session_ids, "user_id": a4.user_ids, **sc}).to_parquet(out / "scores" / f"a4_test_L{L}.parquet", index=False)
    log(f"A4 test bots cut to L={L}: {a4.n_sessions:,} windows scored")
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
