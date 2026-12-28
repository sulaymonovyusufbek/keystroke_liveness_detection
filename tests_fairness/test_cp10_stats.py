"""CP10 statistics helpers: weighted quantile, chunked bootstrap stream, BCa, Holm, Clopper-Pearson."""
import numpy as np
import pytest

from experiments.cp10_robustness import boot_apply, bca, clopper_pearson, holm, wquantile
from experiments.e3e4_analysis import boot_counts


def test_wquantile_equal_weights_is_numpy_quantile():
    x = np.random.default_rng(0).normal(size=1001)
    for q in (0.05, 0.1, 0.5):
        assert wquantile(x, np.ones_like(x), q) == pytest.approx(np.quantile(x, q), abs=1e-12)


def test_wquantile_user_weights_downweight_heavy_user():
    x = np.r_[np.zeros(90), np.arange(1, 11, dtype=float)]           # user A: 90 windows at 0; users B..K: 1 window each
    w = np.r_[np.full(90, 1 / 90), np.ones(10)]
    assert np.quantile(x, 0.5) == 0.0
    assert wquantile(x, w, 0.5) > 0.0


def test_boot_apply_matches_boot_counts_stream():
    v = np.random.default_rng(1).random(37)
    a = boot_counts(37, np.random.default_rng(42))                  # B = 1000 (module constant)
    ref = (a @ v) / a.sum(1)
    got = boot_apply(37, np.random.default_rng(42), 1000, lambda W: (W @ v) / W.sum(1), max_elems=37 * 7)
    assert np.allclose(ref, got, rtol=0, atol=1e-12)          # same draws; matmul blocking may differ in the last bit


def test_bca_close_to_percentile_for_symmetric_mean():
    rng = np.random.default_rng(3)
    v = rng.normal(size=400)
    reps = boot_apply(400, rng, 4000, lambda W: (W @ v) / W.sum(1))
    lo, hi = bca(v.mean(), reps, [(v.sum() - v) / (len(v) - 1)])
    plo, phi = np.percentile(reps, [2.5, 97.5])
    assert abs(lo - plo) < 0.02 and abs(hi - phi) < 0.02


def test_bca_nan_when_degenerate():
    assert np.isnan(bca(0.0, np.zeros(100), [np.zeros(10)])[0])


def test_holm_and_clopper_pearson():
    assert holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])
    lo, hi = clopper_pearson(0, 394)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 394), rel=1e-9)
