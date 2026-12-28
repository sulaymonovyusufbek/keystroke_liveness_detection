"""CP11 two-way cluster bootstrap: building blocks on small synthetic data."""
from __future__ import annotations

import numpy as np

from experiments import cp11_two_way as c11


def test_counts_rows_sum_to_n():
    W = c11.counts(np.random.default_rng(1), 7, 50)
    assert W.shape == (50, 7) and (W.sum(1) == 7).all()


def test_expand_repeats_whole_blocks():
    starts, sizes = np.array([0, 2, 5]), np.array([2, 3, 1])
    rows = c11.expand(np.array([2, 0, 1]), starts, sizes)
    assert rows.tolist() == [0, 1, 0, 1, 5]
    assert c11.expand(np.ones(3), starts, sizes).tolist() == list(range(6))


def test_m_matrix_counts_and_seed_average():
    Xs = np.array([[1.0, 1.0], [3.0, 0.0], [2.0, 2.0]])   # rows: source 0 = rows 0-1, source 1 = row 2
    thr = np.array([[2.0, 1.0], [0.0, 5.0]])              # targets x seeds
    M = c11.m_matrix(Xs, np.array([0, 2]), thr)
    # target 0: seed0 accepts rows 1,2; seed1 accepts rows 0,2 -> source0 (1+1)/2, source1 (1+1)/2
    # target 1: seed0 accepts all; seed1 none -> source0 2/2, source1 1/2
    assert np.allclose(M, [[1.0, 1.0], [1.0, 0.5]])


def test_two_way_unit_weights_and_one_way_forms():
    rng = np.random.default_rng(3)
    M = rng.integers(0, 5, size=(6, 9)).astype(float)
    n = M.max(0) + rng.integers(0, 3, size=9)
    est = M.sum() / (6 * n.sum())
    W, V = np.ones((1, 6)), np.ones((1, 9))
    assert np.isclose(((W @ M) * V).sum(1)[0] / (W.sum(1)[0] * (V @ n)[0]), est)
    reps = c11.two_way(M, n, 1000, np.random.default_rng(1), np.random.default_rng(2))
    assert all(len(v) == 1000 and np.isfinite(v).all() for v in reps.values())
    # targets-only replicate = mean of resampled per-target shares
    per_t = M.sum(1) / n.sum()
    Wt = c11.counts(np.random.default_rng(1), 6, 1000)
    assert np.allclose(reps["targets"], (Wt @ per_t) / Wt.sum(1))
    jt, js = c11.two_way_jack(M, n)
    assert np.isclose(jt[0], (M.sum() - M[0].sum()) / (5 * n.sum()))
    assert np.isclose(js[0], (M.sum() - M[:, 0].sum()) / (6 * (n.sum() - n[0])))


def test_within_groups_stay_inside_sources():
    src = np.array(["a"] * 7 + ["b"] * 3 + ["c"] * 5)
    grp, gsrc = c11.within_groups(src, 3)
    assert grp.tolist() == [[0, 1, 2], [3, 4, 5], [7, 8, 9], [10, 11, 12]]
    assert gsrc.tolist() == [0, 0, 1, 2]


def test_regroup_share_matches_direct_median_rule():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(23, 2))
    thr = np.array([[0.0, 0.1], [-0.5, 0.3]])
    share = c11.regroup_share(X, 5, thr)
    g = X[:20].reshape(4, 5, 2)
    med = np.median(g, axis=1)
    direct = [np.mean([(med[:, c] >= thr[t, c]).mean() for c in range(2)]) for t in range(2)]
    assert np.allclose(share, direct)
