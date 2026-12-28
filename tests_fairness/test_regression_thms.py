"""Regression test of the wrapper layer against the THMS reproduction and the ORIGINAL THMS records.

Needs ``outputs_repro/<mode>/`` (experiments/thms_repro/run_stages.sh); a mode without it is skipped. Checks:
* reproduced artefacts the adapters load are byte-identical to the THMS freeze records (docs/*_frozen_hashes.json);
* every adapter (D1, D4, D4-nokey, D6-gauss) reproduces the saved per-session scores / thresholds, and its AUC per
  attacker is within +-0.005 of the frozen THMS reference (outputs/phase4/<mode>/results_all.csv);
* the schema path (adapters.aalto -> core.schema.to_seqset) rebuilds the frozen step-30 test sequences exactly;
* nothing under outputs/ (frozen) was modified or created.
"""
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from core.guards import verify_repro_file
from core.paths import OUTPUTS_FROZEN, REPO, repro_dir

TOL_AUC = 0.005
ATTACKERS = ["A1", "A2", "A3", "A4", "A5a", "A5b"]
MODES = [m for m in ("quick", "full") if (repro_dir(m) / "cp2" / "cp2_comparison.csv").exists()]
pytestmark = pytest.mark.skipif(not MODES, reason="no THMS reproduction in outputs_repro/")


def auc(h, b):
    from kl.phase4_bootstrap import point_auc
    return point_auc(np.asarray(h, dtype="float64"), np.asarray(b, dtype="float64"))


def reference(mode):
    r = pd.read_csv(OUTPUTS_FROZEN / "phase4" / mode / "results_all.csv")
    return r[(r.analysis == "human_only") & (r.subset == "all")].set_index(["detector", "tested_on"])


@pytest.mark.parametrize("mode", MODES)
def test_loaded_artefacts_match_thms_records(mode):
    rels = ["model/model.joblib", "model/thresholds.json", "phase3b/interim/encoder.json"]
    rels += [f"phase3b/interim/{s}.npz" for s in ("human_train_all", "human_val", "human_test")]
    rels += [f"phase3b/interim/bot_{a}_test.npz" for a in ATTACKERS]
    for v in ("D4", "D4-nokey"):
        for s in (42, 43, 44):
            rels += [f"phase3b/models/{v}_seed{s}.pt", f"phase3b/scores/{v}_seed{s}.npz"]
    for rel in rels:
        assert verify_repro_file(mode, rel), rel


@pytest.mark.parametrize("mode", MODES)
def test_d1_adapter(mode):
    from adapters.thms import D1Adapter
    d1 = D1Adapter.from_repro(mode)
    inter = repro_dir(mode) / "interim"
    h = d1.score_features(pd.read_parquet(inter / "features_test.parquet"))
    np.testing.assert_allclose(h, pd.read_parquet(inter / "test_scores.parquet")["score"].to_numpy(), atol=1e-9, rtol=0)
    assert d1.thresholds == json.loads((OUTPUTS_FROZEN / mode / "model" / "thresholds.json").read_text())["thresholds"]
    ref = reference(mode)
    for a in ATTACKERS:
        b = d1.score_features(pd.read_parquet(repro_dir(mode) / "phase2" / f"bots_{a}_test.parquet"))
        assert abs(auc(h, b) - ref.loc[("D1", a), "auc"]) <= TOL_AUC, a


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("variant,label", [("D4", "D4-primary"), ("D4-nokey", "D4-nokey")])
def test_d4_adapter_rescores(mode, variant, label):
    from adapters.thms import D4Adapter, load_seqset, thresholds_from_val
    from kl.phase3b.runner import load_scores, score_path
    d4 = D4Adapter.from_repro(variant, 42, mode)
    z = load_scores(score_path(repro_dir(mode) / "phase3b", f"{variant}/seed42"))
    t = thresholds_from_val(-z["val_m"])
    assert abs(t["tau5"] - d4.thresholds["tau5"]) < 1e-12 and abs(t["tau10"] - d4.thresholds["tau10"]) < 1e-12
    h = d4.score(load_seqset(mode, "human_test"))
    np.testing.assert_allclose(h, -z["test_m"], atol=1e-6, rtol=0)
    ref = reference(mode)
    for a in ("A2", "A5b"):
        b = d4.score(load_seqset(mode, f"bot_{a}_test"))
        np.testing.assert_allclose(b, -z[f"bot_m_{a}"], atol=1e-6, rtol=0)
        assert abs(auc(h, b) - ref.loc[(label, a), "auc_seed42"]) <= TOL_AUC, a


@pytest.mark.parametrize("mode", MODES)
def test_d6_adapter(mode):
    from adapters.thms import D6Adapter, load_seqset
    d6 = D6Adapter.fit_on_repro("gauss", mode)
    frozen = json.loads((OUTPUTS_FROZEN / "phase4" / mode / "d6_thresholds.json").read_text())["gauss"]
    assert d6.thresholds == pytest.approx(frozen, abs=1e-12)
    h = d6.score(load_seqset(mode, "human_test"))
    ref = reference(mode)
    for a in ATTACKERS:
        b = d6.score(load_seqset(mode, f"bot_{a}_test"))
        assert abs(auc(h, b) - ref.loc[("D6-gauss", a), "auc"]) <= TOL_AUC, a


@pytest.mark.parametrize("mode", MODES)
def test_schema_path_rebuilds_step30_sequences(mode):
    from adapters.aalto import load_split
    from adapters.thms import load_seqset
    from core.schema import to_seqset
    ev, ses = load_split(mode, "test")
    got, users, _ = to_seqset(ev, "aalto_test", "test")
    ref = load_seqset(mode, "human_test")
    for f in ("session_ids", "user_ids", "offsets", "keycode"):
        np.testing.assert_array_equal(getattr(got, f), getattr(ref, f), err_msg=f)
    np.testing.assert_array_equal(got.hold, ref.hold)
    np.testing.assert_array_equal(got.pp, ref.pp)
    assert len(ses) == ref.n_sessions


@pytest.mark.parametrize("mode", MODES)
def test_cp2_table_within_tolerance(mode):
    c = pd.read_csv(repro_dir(mode) / "cp2" / "cp2_comparison.csv")
    assert len(c) == 36 and (c["auc_diff"].abs() <= TOL_AUC).all()


def test_frozen_outputs_untouched():
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--ignored", "--", "outputs/"],
                         cwd=REPO, capture_output=True, text=True, check=True).stdout
    assert out == "", f"outputs/ changed:\n{out}"
