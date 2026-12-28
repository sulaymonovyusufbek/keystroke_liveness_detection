"""E1 metric helpers: user-averaged window FRR (seed-averaged), bootstrap draws, k = 5 sampling."""
import numpy as np
import pandas as pd

from experiments.e1_analysis import Draws, k5_scores, user_frr


def test_user_frr_weights_users_equally_and_averages_seeds():
    df = pd.DataFrame({"user_id": ["a"] * 4 + ["b"], "D4/seed42": [0, 0, 0, 1, 1.0], "D4/seed43": [0, 1, 1, 1, 0.0]})
    thr = {"15": {"D4/seed42": {"tau5": 0.5}, "D4/seed43": {"tau5": 0.5}}}
    u = user_frr(df, "D4", "15", thr, "tau5")
    assert u["a"] == (0.75 + 0.25) / 2 and u["b"] == (0 + 1) / 2
    assert u.mean() == 0.5          # window-pooled FRR would be 5/10 here too, but a: 4 windows, b: 1 -> users weigh 1:1


def test_draws_are_deterministic_and_within_group():
    g = {"control": np.array(["a", "b"]), "pd": np.array(["c", "d", "e"])}
    d1, d2 = Draws(g), Draws(g)
    assert all(np.array_equal(d1.idx[k], d2.idx[k]) for k in g)
    m, reps = d1.stat("pd", pd.Series({"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0, "e": 0.0}))
    assert m == 0 and np.all(reps == 0)


def test_k5_excludes_users_with_fewer_than_5_windows():
    df = pd.DataFrame({"user_id": ["a"] * 7 + ["b"] * 4, "x": np.arange(11.0)})
    k = k5_scores(df, ["x"])
    assert list(k.index) == ["a"] and 0 <= k.loc["a", "x"] <= 6
