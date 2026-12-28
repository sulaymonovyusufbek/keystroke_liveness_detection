#!/usr/bin/env python3
"""CP12 Part C2 (ROBUSTNESS, deviations/CP12_robustness.md; SHA-256 checked): re-score at L = 15 with the
extended-training models and compare with the original models.

    python experiments/cp12_rescore.py [--B 20000] [--device cuda|cpu] [--dry-run]

Extended set: D4 seed 42 = ORIGINAL model (reused as is), D4 seeds 43/44 and D4-hand seeds 42/43/44 = the
models from experiments/cp12_train_extended.py (outputs_fairness/full/cp12/models, SHA-256 sidecars, determinism
check passed). Only these five score columns change; every other column is copied from the saved scores.

Steps (each check stops the script on failure):
  1. Aalto validation windows (L = 15, cut_seqset, short encoder) scored with the original and extended models.
     ORIGINAL scores must reproduce the saved cp6 scores (|d| <= 1e-6). Extended tau5 / tau10 = frozen
     thresholds_from_val (= numpy.quantile, checked); D4 seed 42 keeps its original tau. Saved with sidecar
     BEFORE any test / target scoring.
  2. Access ledger: "CP12 robustness, extended training" appended (new key "cp12") to e1/target_access.json,
     cp6/test_access.json, e3e4/access.json and mirrored in cp12/access.json.
  3. Aalto test windows, neuroQWERTY / Tappy windows, regenerated A6 windows (unchanged E3/E4 code path) and A4
     test bots cut to L = 15, scored with original and extended models; ORIGINAL must reproduce the saved
     scores (|d| <= 1e-6).
  4. Harness check: the CP10 code (run(), W calibration, B replicates, seed 42) on the ORIGINAL scores must reproduce
     the saved cp10 W rows (e1_primary_robust, e3_robust, e4_robust, exploratory_robust) to 1e-12.
  5. The same harness on the EXTENDED scores; UPDRS-III Spearman (E1 procedure, 1,000 replicates, D4 nq, L15 tau5,
     original reproduces e1/updrs_spearman.csv); Aalto test overall FRR; per-group FRR original vs extended.
--dry-run: the ORIGINAL weights stand in for the extended ones (end-to-end identity test: extended must equal
original everywhere); outputs go to cp12/dryrun/ and the ledger entry is labelled as a dry run.
Writes outputs_fairness/full/cp12/{scores/,thresholds_L15_extended.json,c2_*.csv,c2_meta.json} and
results/paper/cp12/cp12_extended_vs_original.csv.
"""
from __future__ import annotations

import argparse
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
import torch  # noqa: E402
from scipy import stats  # noqa: E402

from adapters.thms import D4Adapter, _check_sidecar, load_seqset, thresholds_from_val  # noqa: E402
from core import a6  # noqa: E402
from core.keymap import hand_pseudo_codes, seqset_for_mode  # noqa: E402
from core.schema import to_seqset  # noqa: E402
from core.windows import cut_seqset  # noqa: E402
from experiments import cp10_robustness as cp10  # noqa: E402
from experiments import e1_analysis as e1  # noqa: E402
from experiments.cp12_common import LABEL_C, note_sha, out_dirs, sidecar  # noqa: E402

MODE, L, LI = "full", "15", 15
NEW = ("D4/seed43", "D4/seed44", "D4-hand/seed42", "D4-hand/seed43", "D4-hand/seed44")   # replaced columns
SPEC = {c: ("D4", "key" if c.startswith("D4/") else "hand", int(c.split("seed")[1])) for c in NEW}   # variant, key mode, seed
TOL_SCORE = 1e-6
T0 = time.time()
F = OUTPUTS_FAIRNESS / MODE


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ models / scoring
def models(dry: bool, device: str, out: Path) -> tuple[dict, dict]:
    orig, ext = {}, {}
    for c, (v, km, sd) in SPEC.items():
        orig[c] = D4Adapter.from_repro(v, sd, MODE, km, device=device)
        if dry:
            ext[c] = orig[c]
            continue
        w = out / "models" / (f"D4_seed{sd}.pt" if km == "key" else f"D4-hand_seed{sd}.pt")
        _check_sidecar(w)
        ad = D4Adapter.from_repro(v, sd, MODE, km, device=device)
        ad.model.load_state_dict(torch.load(w, map_location=ad.device, weights_only=True))
        ad.model.eval()
        ext[c] = ad
    return orig, ext


def score_cols(ads: dict, s, hands, which=NEW) -> dict[str, np.ndarray]:
    out = {}
    for c in which:
        ad = ads[c]
        enc = replace(ad.encoder, max_len=LI)
        out[c] = -nets.d4_session_scores(ad.model, enc.encode(seqset_for_mode(ad.key_mode, s, hands)), ad.eval_batch_size, ad.device)
    return out


def both(name: str, saved: pd.DataFrame, ids, s, hands, orig, ext, checks: list, which=None) -> pd.DataFrame:
    """Score with original + extended; check original == saved; return a copy of saved with extended columns."""
    which = tuple(c for c in NEW if c in saved.columns) if which is None else which
    if not np.array_equal(saved["window_id"].astype(str).to_numpy(), np.asarray(ids).astype(str)):
        raise SystemExit(f"{name}: window order differs from the saved scores")
    so, se = score_cols(orig, s, hands, which), score_cols(ext, s, hands, which)
    for c in which:
        d = float(np.max(np.abs(so[c] - saved[c].to_numpy(dtype="float64"))))
        checks.append({"set": name, "column": c, "n_windows": len(saved), "max_abs_diff_original_vs_saved": d, "passed": d <= TOL_SCORE})
        if d > TOL_SCORE:
            raise SystemExit(f"{name} {c}: original model does not reproduce the saved scores (max |d| = {d})")
    df = saved.copy()
    for c in which:
        df[c] = se[c]
    log(f"{name}: {len(df):,} windows scored ({', '.join(which)}); original reproduces saved")
    return df


def regen_a6(ds: str, pause_ms: float):
    """Unchanged E3/E4 code path (experiments/e3e4_score.py): returns bot SeqSet, hands, window ids."""
    ev = pd.read_parquet(F / "cp6" / "windows" / f"{ds}_L{L}_events.parquet")
    split = json.loads((F / "e3e4" / "split.json").read_text())[ds]
    s, codes, hands = to_seqset(ev, f"{ds}_L{L}")
    uid = np.array([codes[int(u)] for u in s.user_ids], dtype=object)
    tok = s.keycode.astype("int64") if ds == "nqmitcsxpd" else hand_pseudo_codes(hands).astype("int64")
    idx = np.flatnonzero(np.isin(uid, split["train"]))
    rows = np.concatenate([np.arange(s.offsets[i], s.offsets[i + 1]) for i in idx])
    st = a6.fit(tok[rows], s.hold[rows], s.pp[rows], np.r_[0, np.cumsum(s.lengths[idx])], pause_ms)
    em = np.flatnonzero(np.isin(uid, split["eval"]))
    em = em[np.argsort(s.session_ids[em].astype(str), kind="mergesort")]
    rng = np.random.default_rng(42)
    hold, pp = s.hold.copy(), s.pp.copy()
    for i in em:
        sl = slice(s.offsets[i], s.offsets[i + 1])
        hold[sl], pp[sl] = a6.generate(st, tok[sl], rng)
    bot = replace(s.take(np.sort(em)), name=f"A6_{ds}_L{L}", kind="bot")
    rr = np.concatenate([np.arange(s.offsets[i], s.offsets[i + 1]) for i in np.sort(em)])
    bot = replace(bot, hold=hold[rr], pp=pp[rr])
    return bot, (None if ds == "nqmitcsxpd" else hands[rr]), bot.session_ids


# ------------------------------------------------------------------------------------------------ analysis helpers
def updrs(data: dict, thr: dict) -> dict:
    """E1 procedure (experiments/e1_analysis.py), D4, neuroQWERTY, L = 15, tau5, B = 1,000."""
    nqu = pd.read_parquet(REPO / "outputs_repro" / "cp4" / "nqmitcsxpd_users.parquet").set_index("user_id")
    df = data[("nqmitcsxpd", L)]
    dr = e1.Draws(e1.groups_of("nqmitcsxpd", df))
    u = e1.user_frr(df, "D4", L, thr, "tau5")
    pdu = [x for x in dr.users["pd"] if np.isfinite(nqu.loc[x, "updrs3"])]
    x, y = u.reindex(pdu).to_numpy(), nqu.loc[pdu, "updrs3"].to_numpy(dtype=float)
    rho, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(e1.SEED)
    bs = []
    for _ in range(e1.B):
        i = rng.integers(0, len(x), len(x))
        bs.append(stats.spearmanr(x[i], y[i])[0])
    lo, hi = e1.ci(np.array(bs, dtype=float))
    return {"n_pd_users": len(pdu), "spearman_rho": rho, "rho_lo": lo, "rho_hi": hi, "p_asymptotic": p}


GROUP_CELLS = (("nqmitcsxpd", "D4"), ("nqmitcsxpd", "D4-hand"), ("tappy", "D4-hand"), ("aalto", "D4"), ("aalto", "D4-hand"))


def group_frr(data: dict, thr: dict) -> pd.DataFrame:
    rows = []
    for ds, det in GROUP_CELLS:
        df = data[(ds, L)]
        u = e1.user_frr(df, det, L, thr, "tau5")
        for g, users in e1.groups_of(ds, df).items():
            if len(users):
                rows.append({"dataset": ds, "detector": det, "group": g, "n_users": len(users), "frr_tau5": float(u.reindex(users).mean())})
    return pd.DataFrame(rows)


def harness_cmp(saved: pd.DataFrame, new: pd.DataFrame, keys: list[str]) -> list[str]:
    s = saved.set_index(keys)
    n = new.set_index(keys).loc[s.index]
    bad = []
    for c in s.columns:
        if c in n.columns and pd.api.types.is_numeric_dtype(s[c]):
            if not np.allclose(s[c].to_numpy(float), n[c].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True):
                bad.append(c)
    return bad


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sha = note_sha()
    out, paper = out_dirs(MODE)
    res = out / "dryrun" if a.dry_run else out
    (res / "scores").mkdir(parents=True, exist_ok=True)
    label = LABEL_C + (" (pipeline dry run: original weights stand in for the extended ones)" if a.dry_run else "")
    if not a.dry_run:
        rt = json.loads((out / "runtime.json").read_text())["runs"]
        bad = [c for c in NEW if rt.get(c, {}).get("determinism_check") != "passed"]
        if bad:
            raise SystemExit(f"extended training not complete / determinism check not passed for {bad}")
    orig, ext = models(a.dry_run, a.device, out)
    log(f"models loaded on {next(iter(orig.values())).device}; note SHA-256 {sha}; {label}")
    checks: list[dict] = []
    thr0, data0, val0 = e1.load(MODE)
    _check_sidecar(F / "cp6" / "thresholds.json")

    # 1. validation windows + extended thresholds ------------------------------------------------------------
    hv = load_seqset(MODE, "human_val")
    wv, _ = cut_seqset(hv, LI)
    val_ext = both("aalto_val_L15", val0[L], wv.session_ids, wv, None, orig, ext, checks)
    del hv, wv
    thr_ext = json.loads(json.dumps(thr0))
    for c in [c for c in val_ext.columns if "/seed" in c or c.startswith("D6")]:
        x = val_ext[c].to_numpy(dtype="float64")
        t = thresholds_from_val(x)
        assert t["tau5"] == np.quantile(x, 0.05) and t["tau10"] == np.quantile(x, 0.10), c
        if c not in NEW:
            assert t["tau5"] == thr0[L][c]["tau5"] and t["tau10"] == thr0[L][c]["tau10"], c
        thr_ext[L][c] = {**thr0[L][c], "tau5": float(t["tau5"]), "tau10": float(t["tau10"])}
    tp = res / "thresholds_L15_extended.json"
    tp.write_text(json.dumps({"label": label, "note_sha256": sha, "rule": "adapters.thms.thresholds_from_val on Aalto validation windows, L = 15",
                              "L15": {c: {k: thr_ext[L][c][k] for k in ("tau5", "tau10")} for c in thr_ext[L]},
                              "original_L15": {c: {k: thr0[L][c][k] for k in ("tau5", "tau10")} for c in NEW}}, indent=1))
    sidecar(tp)
    log("extended thresholds written: " + ", ".join(f"{c} tau5 {thr0[L][c]['tau5']:.5f} -> {thr_ext[L][c]['tau5']:.5f}" for c in NEW))

    # 2. ledger ---------------------------------------------------------------------------------------------
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    entry = {"label": label, "time": stamp, "note_sha256": sha, "sets": "L=15 Aalto test windows, neuroQWERTY / Tappy windows, A6, A4 test"}
    for lp in (F / "e1" / "target_access.json", F / "cp6" / "test_access.json", F / "e3e4" / "access.json", out / "access.json"):
        led = json.loads(lp.read_text()) if lp.exists() else {}
        led.setdefault("cp12", []).append(entry)
        lp.write_text(json.dumps(led, indent=1))
    log("access ledger entries written")

    # 3. test / target / bot windows ------------------------------------------------------------------------
    ht = load_seqset(MODE, "human_test")
    wt, _ = cut_seqset(ht, LI)
    data_ext = dict(data0)
    data_ext[("aalto", L)] = both("aalto_test_L15", data0[("aalto", L)], wt.session_ids, wt, None, orig, ext, checks)
    del ht, wt
    H0, H1, A60, A61 = {}, {}, {}, {}
    pause_ms = float(load_yaml("config.yaml")["features"]["pause_threshold_ms"])
    for ds in ("nqmitcsxpd", "tappy"):
        ev = pd.read_parquet(F / "cp6" / "windows" / f"{ds}_L{L}_events.parquet")
        s, codes, hands = to_seqset(ev, f"{ds}_L{L}")
        H0[ds] = data0[(ds, L)]
        H1[ds] = both(f"{ds}_L15", H0[ds], s.session_ids, s, hands if ds == "tappy" else None, orig, ext, checks)
        data_ext[(ds, L)] = H1[ds]
        bot, bh, ids = regen_a6(ds, pause_ms)
        A60[ds] = pd.read_parquet(F / "e3e4" / "scores" / f"a6_{ds}_L{L}.parquet")
        A61[ds] = both(f"A6_{ds}_L15", A60[ds], ids, bot, bh, orig, ext, checks)
    a4, _ = cut_seqset(load_seqset(MODE, "bot_A4_test"), LI)
    A40 = pd.read_parquet(F / "e3e4" / "scores" / f"a4_test_L{L}.parquet")
    A41 = both("A4_test_L15", A40, a4.session_ids, a4, None, orig, ext, checks)
    del a4
    for name, df in (("aalto_val_L15", val_ext), ("aalto_test_L15", data_ext[("aalto", L)]), ("nqmitcsxpd_L15", H1["nqmitcsxpd"]),
                     ("tappy_L15", H1["tappy"]), ("a6_nqmitcsxpd_L15", A61["nqmitcsxpd"]), ("a6_tappy_L15", A61["tappy"]), ("a4_test_L15", A41)):
        p = res / "scores" / f"{name}_extended.parquet"
        df.to_parquet(p, index=False)
        sidecar(p)
    pd.DataFrame(checks).to_csv(res / "c2_score_checks.csv", index=False)

    # 4. harness check on original scores --------------------------------------------------------------------
    order = {ds: pd.read_parquet(F / "e3e4" / f"window_order_{ds}.parquet") for ds in H0}
    thrW0 = {Lx: {c: {k: v[k] for k in ("tau5", "tau10")} for c, v in d.items()} for Lx, d in thr0.items() if Lx not in ("D1", "_meta")}
    thrW1 = {Lx: {c: {k: v[k] for k in ("tau5", "tau10")} for c, v in d.items()} for Lx, d in thr_ext.items() if Lx not in ("D1", "_meta")}
    E1o, _, E3o, E4o, Xo = cp10.run(MODE, a.B, thrW0, None, data0, val0[L], H0, A60, A40, order, with_u=False)
    C = F / "cp10"
    hc = {}
    for name, new, keys in (("e1_primary_robust", E1o, ["dataset", "detector", "tau"]), ("e3_robust", E3o, ["dataset", "detector", "point"]),
                            ("e4_robust", E4o, ["dataset", "detector", "mitigation"]), ("exploratory_robust", Xo, ["dataset", "detector", "analysis"])):
        sv = pd.read_csv(C / f"{name}.csv", dtype={"L": str})
        if "calibration" in sv.columns:
            sv = sv[sv["calibration"] == "W"]
        hc[name] = harness_cmp(sv.drop(columns=[c for c in ("label",) if c in sv.columns]), new, keys)
    log(f"harness check (B={a.B}) mismatched columns: {hc}")
    if a.B == 20000 and any(hc.values()):
        raise SystemExit("harness check against saved CP10 outputs FAILED")

    # 5. extended ---------------------------------------------------------------------------------------------
    E1e, _, E3e, E4e, Xe = cp10.run(MODE, a.B, thrW1, None, data_ext, val_ext, H1, A61, A41, order, with_u=False)
    u0, u1 = updrs(data0, thr0), updrs(data_ext, thr_ext)
    sv = pd.read_csv(F / "e1" / "updrs_spearman.csv", dtype={"L": str})
    sv = sv[(sv["detector"] == "D4") & (sv["L"] == L) & (sv["tau"] == "tau5")].iloc[0]
    if not all(abs(sv[k] - u0[k]) < 1e-12 for k in ("spearman_rho", "rho_lo", "rho_hi")):
        raise SystemExit(f"UPDRS check failed: saved {sv.to_dict()} vs {u0}")
    G = group_frr(data0, thr0).merge(group_frr(data_ext, thr_ext), on=["dataset", "detector", "group", "n_users"], suffixes=("_original", "_extended"))
    G["change_pp"] = 100 * (G["frr_tau5_extended"] - G["frr_tau5_original"])
    for nm, o_, e_ in (("e1", E1o, E1e), ("e3", E3o, E3e), ("e4", E4o, E4e), ("exploratory", Xo, Xe)):
        o_.assign(model_set="original").to_csv(res / f"c2_{nm}_original.csv", index=False)
        e_.assign(model_set="extended").to_csv(res / f"c2_{nm}_extended.csv", index=False)
    G.to_csv(res / "c2_group_frr.csv", index=False)

    # comparison table ------------------------------------------------------------------------------------------
    rows = []

    def add(section, item, o, e, lo_o=None, hi_o=None, lo_e=None, hi_e=None):
        rows.append({"section": section, "quantity": item, "original": o, "original_ci_lo": lo_o, "original_ci_hi": hi_o,
                     "extended": e, "extended_ci_lo": lo_e, "extended_ci_hi": hi_e, "change": e - o})

    for c in NEW:
        add("tau5 (Aalto val, L15)", c, thr0[L][c]["tau5"], thr_ext[L][c]["tau5"])
    Ga = G[(G["dataset"] == "aalto") & (G["group"] == "all")]
    for _, r in Ga.iterrows():
        add("Aalto test FRR at tau5 (user-avg, all users)", r["detector"], r["frr_tau5_original"], r["frr_tau5_extended"])
    k1 = ["dataset", "detector", "tau"]
    for (_, o), (_, e) in zip(E1o[E1o["tau"] == "tau5"].sort_values(k1).iterrows(), E1e[E1e["tau"] == "tau5"].sort_values(k1).iterrows()):
        cell = f"{o['dataset']} {o['detector']} ({o['target_group']} vs {o['ref_group']})"
        add("E1 primary, tau5", f"{cell}: FRR {o['ref_group']}", o["frr_ref"], e["frr_ref"], o["frr_ref_lo"], o["frr_ref_hi"], e["frr_ref_lo"], e["frr_ref_hi"])
        add("E1 primary, tau5", f"{cell}: FRR {o['target_group']}", o["frr_target"], e["frr_target"], o["frr_target_lo"], o["frr_target_hi"], e["frr_target_lo"], e["frr_target_hi"])
        add("E1 primary, tau5", f"{cell}: diff (pct. CI)", o["diff"], e["diff"], o["diff_lo"], o["diff_hi"], e["diff_lo"], e["diff_hi"])
        add("E1 primary, tau5", f"{cell}: diff (BCa CI)", o["diff"], e["diff"], o["diff_bca_lo"], o["diff_bca_hi"], e["diff_bca_lo"], e["diff_bca_hi"])
        add("E1 primary, tau5", f"{cell}: ratio (pct. CI)", o["ratio"], e["ratio"], o["ratio_lo"], o["ratio_hi"], e["ratio_lo"], e["ratio_hi"])
    add("UPDRS-III", "nq D4 L15 tau5: Spearman rho", u0["spearman_rho"], u1["spearman_rho"], u0["rho_lo"], u0["rho_hi"], u1["rho_lo"], u1["rho_hi"])
    k3 = ["dataset", "detector", "point"]
    for (_, o), (_, e) in zip(E3o.sort_values(k3).iterrows(), E3e.sort_values(k3).iterrows()):
        cell = f"{o['dataset']} {o['detector']} @ {o['point']}"
        add("E3", f"{cell}: Delta", o["delta"], e["delta"], o["delta_lo"], o["delta_hi"], e["delta_lo"], e["delta_hi"])
        for m in ("pd", "control", "A6", "A4"):
            nm = f"{m}_rate"
            add("E3", f"{cell}: {'FRR ' if m in ('pd', 'control') else 'APCER '}{m}", o[nm], e[nm], o[f"{m}_lo"], o[f"{m}_hi"], e[f"{m}_lo"], e[f"{m}_hi"])
    k4 = ["dataset", "detector", "mitigation"]
    for (_, o), (_, e) in zip(E4o.sort_values(k4).iterrows(), E4e.sort_values(k4).iterrows()):
        cell = f"{o['dataset']} {o['detector']} E4 {o['mitigation']}"
        for m in ("gap", "apcer_A6", "apcer_A4"):
            add("E4", f"{cell}: {m}", o[m], e[m], o[f"{m}_lo"], o[f"{m}_hi"], e[f"{m}_lo"], e[f"{m}_hi"])
    for _, r in G.iterrows():
        add("per-group FRR at tau5", f"{r['dataset']} {r['detector']} {r['group']} (n={r['n_users']})", r["frr_tau5_original"], r["frr_tau5_extended"])
    T = pd.DataFrame(rows)
    T.insert(0, "label", label)
    T.to_csv((paper / "cp12_extended_vs_original.csv") if not a.dry_run else (res / "cp12_extended_vs_original.csv"), index=False)
    T.to_csv(res / "c2_comparison.csv", index=False)
    meta = {"label": label, "note_sha256": sha, "B": a.B, "seed": 42, "harness_check_mismatches": hc, "updrs_original": u0, "updrs_extended": u1,
            "score_checks_passed": all(c["passed"] for c in checks), "runtime_s": time.time() - T0, "dry_run": a.dry_run}
    (res / "c2_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    if a.dry_run:
        d = float(np.nanmax(np.abs(T["change"].to_numpy(float))))
        log(f"DRY RUN: max |extended - original| over the table = {d:.3g} (must be 0)")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(T.drop(columns=["label"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log(f"done -> {res}")


if __name__ == "__main__":
    main()
