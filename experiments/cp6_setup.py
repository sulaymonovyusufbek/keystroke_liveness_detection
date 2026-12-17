#!/usr/bin/env python3
"""CP6: evaluation setup with length-matched windows (no group comparisons; those are CP7).

    python experiments/cp6_setup.py [--mode full|quick] [--user-agg median|mean] [--allow-rerun]

(b) Windows of EXACTLY L keys, L in {10, 15, 25, 47}, non-overlapping, remainders dropped:
      Aalto val + test: every cleaned sentence (step-30 SeqSet) cut from its first key (core.windows.cut_seqset);
      neuroQWERTY, Tappy: the CP4 streams cut by core.windows.make_windows with core.windows.fixed_rule(L) (frozen
      cleaning breaks: removed keystroke, gap > 5 s). Counts per dataset x group x L; groups with < 20 users are
      marked "not evaluated". Target-dataset windows are saved for CP7, NOT scored here.
(c) Thresholds per L on Aalto VALIDATION windows of that L (written + SHA-256 sidecar BEFORE any test scoring):
      tau5 / tau10 (frozen rule, quantiles of val-human window scores) for every detector / seed; for the D4 variants
      also APCER-1 % on val A4 and val A5b bots cut to the same L (tau = 0.99 quantile of the val-bot window scores,
      so 1 % of them have score >= tau). D1 only at full sentences (frozen thresholds; it needs the target text).
(d) Aalto TEST window FRR at each tau (flag tau5 FRR outside 3-8 %), and the per-user FRR (user score = median of
      the user's window scores, --user-agg) at the same window-level tau.
(e) Clock control: Aalto val + test press and release snapped independently to the 15.625 ms grid (core.clock.snap,
      floor), keystroke order and window membership unchanged, re-scored; FRR change at the UNSNAPPED thresholds.
      neuroQWERTY's effective resolution is 0.1 ms (cp6_timing_resolution.py), i.e. not coarser than 1 ms, so no
      neuroQWERTY grid is applied.
Detectors: D1 (full sentences), D4 / D4-nokey / D4-hand (seeds 42-44), D6-gauss / D6-hist (key mode),
D6-gauss-hand / D6-hist-hand (secondary weak baseline, for Tappy). Writes outputs_fairness/<mode>/cp6/.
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
from kl.phase3b import nets  # noqa: E402  (sets CUBLAS_WORKSPACE_CONFIG before torch touches CUDA)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402

from adapters import aalto  # noqa: E402
from adapters.thms import D1Adapter, D4Adapter, D6Adapter, load_seqset, thresholds_from_val  # noqa: E402
from core.clock import TAPPY_GRID_MS, snap  # noqa: E402
from core.demographics import age_band  # noqa: E402
from core.keymap import seqset_for_mode  # noqa: E402
from core.schema import sort_events, to_seqset, validate_events  # noqa: E402
from core.windows import cut_seqset, fixed_rule, make_windows  # noqa: E402

LS = (10, 15, 25, 47)
D4_SPECS = (("D4", "D4", "key"), ("D4-nokey", "D4-nokey", "key"), ("D4-hand", "D4", "hand"))   # name, variant, key mode
D6_SPECS = (("D6-gauss", "gauss", "key"), ("D6-hist", "hist", "key"), ("D6-gauss-hand", "gauss", "hand"), ("D6-hist-hand", "hist", "hand"))
WEAK = {"D6-gauss-hand", "D6-hist-hand"}
VAL_BOTS = ("A4", "A5b")
MIN_USERS = 20
FRR_OK = (0.03, 0.08)
GRIDS = {"snap15.625": TAPPY_GRID_MS}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:5.0f}s] {msg}", flush=True)


def sidecar(p: Path) -> None:
    p.with_name(p.name + ".sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n")


# ----------------------------------------------------------------------------------------------------- (b) windows
def group_counts(rows: list, dataset: str, split: str, L, win_user: pd.Series, groups: dict[str, set], listed: dict[str, int]) -> None:
    wpu = win_user.value_counts()
    for g, ids in groups.items():
        u = wpu[wpu.index.isin(ids)]
        rows.append({"dataset": dataset, "split": split, "group": g, "L": L, "users_listed": listed[g], "n_users": int(len(u)),
                     "n_windows": int(u.sum()), "windows_per_user_median": float(u.median()) if len(u) else np.nan,
                     "windows_per_user_min": int(u.min()) if len(u) else 0,
                     "evaluated": bool(len(u) >= MIN_USERS), "note": "" if len(u) >= MIN_USERS else f"not evaluated (< {MIN_USERS} users)"})


def target_windows(out: Path, rows: list) -> None:
    """neuroQWERTY + Tappy: fixed-L windows from the CP4 streams; events saved per L (for CP7), counts per group."""
    from adapters import nqmitcsxpd, tappy
    cp4 = REPO / "outputs_repro" / "cp4"
    raw = {"nqmitcsxpd": nqmitcsxpd.load_events().drop(columns=["key_name"])}
    log("neuroQWERTY raw events loaded; reading Tappy streams (622 files)")
    tp = pd.concat([tappy.file_streams(f, min(LS))[0] for f in tappy.data_files()], ignore_index=True)
    raw["tappy"] = tp
    for ds, ev_in in raw.items():
        users = pd.read_parquet(cp4 / f"{ds}_users.parquet")
        ev_in = ev_in[ev_in["user_id"].isin(set(users["user_id"]))]
        groups = {g: set(users.loc[users["group"] == g, "user_id"]) for g in ("control", "pd")}
        listed = {g: len(v) for g, v in groups.items()}
        for L in LS:
            ev, win, _ = make_windows(ev_in, fixed_rule(L))
            if not (win["n_keys"] == L).all():
                raise AssertionError(f"{ds} L={L}: a window is not exactly {L} keys")
            ev = validate_events(ev)
            ev.to_parquet(out / "windows" / f"{ds}_L{L}_events.parquet", index=False)
            group_counts(rows, ds, "all", L, win["user_id"], groups, listed)
        log(f"{ds}: windows built for L={LS}")


# ----------------------------------------------------------------------------------------------------- scoring
class Scorer:
    def __init__(self, mode: str, seeds: list[int]):
        self.d4 = {(n, s): D4Adapter.from_repro(v, s, mode, km) for n, v, km in D4_SPECS for s in seeds}
        log(f"loaded {len(self.d4)} D4 networks on {next(iter(self.d4.values())).device}")
        self.d6 = {n: D6Adapter.fit_on_repro(v, mode, km) for n, v, km in D6_SPECS}
        log("refitted D6-gauss / -hist in key and hand mode on training humans")
        self.checked = False

    def _d4(self, ad: D4Adapter, s, L: int) -> np.ndarray:
        enc = replace(ad.encoder, max_len=L)     # windows are exactly L keys: same scores, no padding to 94
        return -nets.d4_session_scores(ad.model, enc.encode(seqset_for_mode(ad.key_mode, s)), ad.eval_batch_size, ad.device)

    def check(self, s, L: int) -> None:
        """Short-encoder D4 scores == the adapter's (max_len 94) scores on the first 2,000 windows."""
        sub = s.take(np.arange(min(2000, s.n_sessions)))
        for ad in self.d4.values():
            d = float(np.max(np.abs(self._d4(ad, sub, L) - ad.score(sub))))
            if d > 1e-4:
                raise AssertionError(f"{ad.name}: max_len={L} encoder changes scores by {d}")
        self.checked = True

    def score(self, s, L: int, d4_only: bool = False) -> dict[str, np.ndarray]:
        if not self.checked:
            self.check(s, L)
        out = {f"{n}/seed{sd}": self._d4(ad, s, L) for (n, sd), ad in self.d4.items()}
        if not d4_only:
            out.update({n: ad.score(s) for n, ad in self.d6.items()})
        return out


def aalto_snapped(mode: str, split: str, ref, grid: float):
    """``ref`` (step-30 SeqSet) with hold / pp from press and release snapped to ``grid`` (same keystroke order)."""
    ev, _ = aalto.load_split(mode, split)
    ev = sort_events(validate_events(ev))
    s, _, _ = to_seqset(ev, ref.name, ref.split, ref.kind)
    same = (np.array_equal(s.session_ids.astype(str), ref.session_ids.astype(str)) and np.array_equal(s.user_ids, ref.user_ids)
            and np.array_equal(s.offsets, ref.offsets) and np.array_equal(s.keycode, ref.keycode) and np.array_equal(s.hold, ref.hold)
            and np.array_equal(s.pp, ref.pp, equal_nan=True))
    if not same:
        raise AssertionError(f"Aalto {split}: schema path does not rebuild the step-30 SeqSet")
    p, r = snap(ev["press_ms"].to_numpy(), grid), snap(ev["release_ms"].to_numpy(), grid)
    sid = ev["session_id"].to_numpy(dtype=object).astype("U")
    pp = np.r_[np.diff(p), np.nan]
    pp[np.r_[sid[1:] != sid[:-1], True]] = np.nan
    if (r - p < 0).any() or (np.nan_to_num(pp) < 0).any():
        raise AssertionError("snapping produced a negative interval")
    return replace(ref, name=f"{ref.name}[snap{grid:g}]", hold=r - p, pp=pp)


def d1_features(mode: str, split: str, grid: float | None):
    """Phase 1 features of the split's sentences (frozen kl.features), times optionally snapped."""
    from kl.features import FeatureParams, extract_features_frame
    ref = pd.read_parquet(repro_dir(mode) / "interim" / f"features_{split}.parquet")
    cols = ["session_id", "PARTICIPANT_ID", "SENTENCE", "USER_INPUT", "PRESS_TIME", "RELEASE_TIME", "KEYSTROKE_ID", "KEYCODE", "LAYOUT"]
    ds = pads.dataset(repro_dir(mode) / "interim" / "sessions.parquet", format="parquet")
    df = ds.to_table(columns=cols, filter=pads.field("session_id").isin(list(ref["session_id"]))).to_pandas()
    if grid:
        df["PRESS_TIME"], df["RELEASE_TIME"] = snap(df["PRESS_TIME"].to_numpy(), grid), snap(df["RELEASE_TIME"].to_numpy(), grid)
    f = extract_features_frame(df, FeatureParams.from_config(load_yaml("config.yaml")["features"]))
    f = f.set_index("session_id").loc[ref["session_id"]].reset_index()
    return f, ref


def frr(scores: np.ndarray, tau: float) -> float:
    return float(np.mean(scores < tau))


def user_frr(scores: np.ndarray, users: np.ndarray, tau: float, agg: str) -> float:
    u = pd.Series(scores).groupby(users).agg(agg)
    return float(np.mean(u.to_numpy() < tau))


def detector_of(col: str) -> tuple[str, int | None]:
    if "/seed" in col:
        n, s = col.split("/seed")
        return n, int(s)
    return col, None


# ----------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    ap.add_argument("--user-agg", choices=("median", "mean"), default="median")
    ap.add_argument("--allow-rerun", action="store_true")
    a = ap.parse_args()
    out = OUTPUTS_FAIRNESS / a.mode / "cp6"
    for d in ("windows", "scores"):
        (out / d).mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in load_yaml("config_phase3b.yaml")["training"]["seeds"]]
    ledger_p = out / "test_access.json"
    ledger = json.loads(ledger_p.read_text()) if ledger_p.exists() else {}
    if "aalto_test_windows" in ledger and not a.allow_rerun:
        raise SystemExit(f"Aalto test windows already scored ({ledger['aalto_test_windows']}); use --allow-rerun")

    # (b) counts ------------------------------------------------------------------------------------------------
    counts: list[dict] = []
    log("[1/6] target-dataset windows (neuroQWERTY, Tappy)")
    target_windows(out, counts)
    H = {sp: load_seqset(a.mode, f"human_{sp}") for sp in ("val", "test")}
    users = aalto.load_users(a.mode)
    band = dict(zip(users["user_id"].astype(int), age_band(users["age"]).to_numpy()))
    band50 = dict(zip(users["user_id"].astype(int), age_band(users["age"], merge_50plus=True).to_numpy()))
    log("[2/6] Aalto windows + counts")
    for sp, s in H.items():
        ids = set(np.unique(s.user_ids).tolist())
        if sp == "val":
            groups = {"all": ids}
        else:
            groups = {b: {u for u in ids if band[u] == b} for b in ("10-19", "20-29", "30-39", "40-49", "50-59", "60+", "unknown")}
            groups["50+"] = {u for u in ids if band50[u] == "50+"}
            groups["all"] = ids
        listed = {g: len(v) for g, v in groups.items()}
        group_counts(counts, "aalto", sp, "full", pd.Series(s.user_ids), groups, listed)
        for L in LS:
            w, _ = cut_seqset(s, L)
            group_counts(counts, "aalto", sp, L, pd.Series(w.user_ids), groups, listed)
    pd.DataFrame(counts).to_csv(out / "window_counts.csv", index=False)

    # (c) thresholds on Aalto validation -----------------------------------------------------------------------------
    log("[3/6] loading detectors")
    sc = Scorer(a.mode, seeds)
    d1 = D1Adapter.from_repro(a.mode)
    thr: dict = {"D1": {"full": {**d1.thresholds, "source": "frozen Phase 1 thresholds (full sentences)"}}}
    val_scores: dict[int, pd.DataFrame] = {}
    log("[4/6] Aalto validation windows: scores + thresholds")
    VB = {b: load_seqset(a.mode, f"bot_{b}_val") for b in VAL_BOTS}
    for L in LS:
        w, _ = cut_seqset(H["val"], L)
        sc_ = sc.score(w, L)
        bots = {b: sc.score(cut_seqset(VB[b], L)[0], L, d4_only=True) for b in VAL_BOTS}
        thr[str(L)] = {}
        for col, x in sc_.items():
            t = thresholds_from_val(x)
            if col.split("/")[0] in {n for n, _, _ in D4_SPECS}:
                for b in VAL_BOTS:
                    t[f"apcer1_{b}"] = float(np.quantile(bots[b][col], 0.99))
            thr[str(L)][col] = t
        df = pd.DataFrame({"window_id": w.session_ids, "user_id": w.user_ids, **sc_})
        df.to_parquet(out / "scores" / f"aalto_val_orig_L{L}.parquet", index=False)
        val_scores[L] = df
        log(f"  L={L}: {w.n_sessions:,} val windows, {len(sc_)} score columns; bot windows A4 {len(bots['A4']['D4/seed42']):,}, A5b {len(bots['A5b']['D4/seed42']):,}")
    thr["_meta"] = {"rule_tau": "kl.phase4_bootstrap.thresholds (quantile of val-human window scores)",
                    "rule_apcer1": "np.quantile(val-bot window scores, 0.99); bots cut to the same L", "user_agg": a.user_agg,
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tp = out / "thresholds.json"
    tp.write_text(json.dumps(thr, indent=1))
    sidecar(tp)
    log(f"thresholds written + SHA-256 sidecar ({tp.name}) before any test scoring")

    # (d) test sanity + (e) clock control ----------------------------------------------------------------------------
    ledger["aalto_test_windows"] = list(ledger.get("aalto_test_windows", [])) + [time.strftime("%Y-%m-%dT%H:%M:%S")]
    ledger_p.write_text(json.dumps(ledger, indent=1))
    sanity, clock = [], []
    log("[5/6] Aalto test windows + snapped val/test (15.625 ms)")
    snapped = {(sp, g): aalto_snapped(a.mode, sp, H[sp], grid) for sp in ("val", "test") for g, grid in GRIDS.items()}
    for L in LS:
        sets = {("test", "orig"): cut_seqset(H["test"], L)[0]}
        for (sp, g), s in snapped.items():
            sets[(sp, g)] = cut_seqset(s, L)[0]
        res = {("val", "orig"): val_scores[L]}
        for (sp, g), w in sets.items():
            df = pd.DataFrame({"window_id": w.session_ids, "user_id": w.user_ids, **sc.score(w, L)})
            df.to_parquet(out / "scores" / f"aalto_{sp}_{g}_L{L}.parquet", index=False)
            res[(sp, g)] = df
        cols = [c for c in res[("val", "orig")].columns if c not in ("window_id", "user_id")]
        for col in cols:
            t = thr[str(L)][col]
            det, seed = detector_of(col)
            te = res[("test", "orig")]
            row = {"detector": det, "seed": seed, "L": L, "n_windows": len(te), "n_users": te["user_id"].nunique()}
            for k, tau in t.items():
                row[f"frr_{k}"] = frr(te[col].to_numpy(), tau)
            row["user_frr_tau5"] = user_frr(te[col].to_numpy(), te["user_id"].to_numpy(), t["tau5"], a.user_agg)
            row["user_frr_tau10"] = user_frr(te[col].to_numpy(), te["user_id"].to_numpy(), t["tau10"], a.user_agg)
            sanity.append(row)
            for sp in ("val", "test"):
                for g in GRIDS:
                    o, s_ = res[(sp, "orig")], res[(sp, g)]
                    if not np.array_equal(o["window_id"].to_numpy(), s_["window_id"].to_numpy()):
                        raise AssertionError("snapped windows differ from the original windows")
                    r = {"detector": det, "seed": seed, "L": L, "split": sp, "grid": g}
                    for k in ("tau5", "tau10"):
                        r[f"frr_{k}_orig"], r[f"frr_{k}_snap"] = frr(o[col].to_numpy(), t[k]), frr(s_[col].to_numpy(), t[k])
                    r["user_frr_tau5_orig"] = user_frr(o[col].to_numpy(), o["user_id"].to_numpy(), t["tau5"], a.user_agg)
                    r["user_frr_tau5_snap"] = user_frr(s_[col].to_numpy(), s_["user_id"].to_numpy(), t["tau5"], a.user_agg)
                    r["mean_score_shift"] = float(np.mean(s_[col].to_numpy() - o[col].to_numpy()))
                    clock.append(r)
        log(f"  L={L}: test {len(sets[('test', 'orig')].session_ids):,} windows scored, snapped val/test scored")

    log("[6/6] D1 at full sentences (orig + snapped features)")
    for sp in ("val", "test"):
        f0, ref = d1_features(a.mode, sp, None)
        s0 = d1.score_features(f0)
        diff = float(np.max(np.abs(s0 - d1.score_features(ref))))
        if diff > 1e-9:
            raise AssertionError(f"D1 {sp}: recomputed features change the scores by {diff}")
        u = f0["user_id"].to_numpy()
        if sp == "test":
            r = {"detector": "D1", "seed": None, "L": "full", "n_windows": len(s0), "n_users": len(np.unique(u))}
            for k, tau in d1.thresholds.items():
                r[f"frr_{k}"] = frr(s0, tau)
            r["user_frr_tau5"] = user_frr(s0, u, d1.thresholds["tau5"], a.user_agg)
            r["user_frr_tau10"] = user_frr(s0, u, d1.thresholds["tau10"], a.user_agg)
            sanity.append(r)
        for g, grid in GRIDS.items():
            f1, _ = d1_features(a.mode, sp, grid)
            s1 = d1.score_features(f1)
            r = {"detector": "D1", "seed": None, "L": "full", "split": sp, "grid": g}
            for k in ("tau5", "tau10"):
                r[f"frr_{k}_orig"], r[f"frr_{k}_snap"] = frr(s0, d1.thresholds[k]), frr(s1, d1.thresholds[k])
            r["user_frr_tau5_orig"], r["user_frr_tau5_snap"] = user_frr(s0, u, d1.thresholds["tau5"], a.user_agg), user_frr(s1, u, d1.thresholds["tau5"], a.user_agg)
            r["mean_score_shift"] = float(np.mean(s1 - s0))
            clock.append(r)
            pd.DataFrame({"session_id": f0["session_id"], "user_id": u, "D1_orig": s0, "D1_" + g: s1}).to_parquet(out / "scores" / f"aalto_{sp}_D1_full.parquet", index=False)
        log(f"  D1 {sp}: {len(s0):,} sentences (recomputed features reproduce the saved scores, max diff {diff:.1e})")

    # ---- summaries ---------------------------------------------------------------------------------------------------
    S = pd.DataFrame(sanity)
    S["L"] = S["L"].astype(str)
    S.to_csv(out / "sanity_test_frr_by_seed.csv", index=False)
    rate_cols = [c for c in S.columns if c.startswith("frr_") or c.startswith("user_frr_")]
    g = S.groupby(["detector", "L"], sort=False)
    summ = g[["n_windows", "n_users"] + rate_cols].mean()
    summ["frr_tau5_seed_min"], summ["frr_tau5_seed_max"] = g["frr_tau5"].min(), g["frr_tau5"].max()
    summ["role"] = ["secondary weak baseline" if d in WEAK else "main" for d, _ in summ.index]
    summ["flag_tau5_outside_3_8pct"] = (summ["frr_tau5_seed_min"] < FRR_OK[0]) | (summ["frr_tau5_seed_max"] > FRR_OK[1])
    summ.reset_index().to_csv(out / "sanity_test_frr.csv", index=False)
    C = pd.DataFrame(clock)
    C["L"] = C["L"].astype(str)
    C.to_csv(out / "clock_control_by_seed.csv", index=False)
    cc = C.groupby(["detector", "L", "split", "grid"], sort=False).mean(numeric_only=True).drop(columns=["seed"])
    for k in ("frr_tau5", "frr_tau10", "user_frr_tau5"):
        cc[f"delta_{k}"] = cc[f"{k}_snap"] - cc[f"{k}_orig"]
    cc.reset_index().to_csv(out / "clock_control.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({"mode": a.mode, "L": LS, "user_agg": a.user_agg, "grids": GRIDS, "seeds": seeds,
                                                   "runtime_s": time.time() - T0}, indent=1))
    pd.set_option("display.width", 200)
    print("\nAalto TEST window FRR at tau5 (seed mean) by L:")
    print(summ["frr_tau5"].unstack("L").round(3).to_string())
    print("flags (tau5 FRR outside 3-8 %):", int(summ["flag_tau5_outside_3_8pct"].sum()))
    print("\nClock control, TEST: change in window FRR at tau5 (snapped - original):")
    print(cc.xs("test", level="split")["delta_frr_tau5"].unstack("L").round(3).to_string())
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
