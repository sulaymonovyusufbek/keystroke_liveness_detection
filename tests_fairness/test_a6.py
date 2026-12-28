"""A6 bot (core/a6.py): fit recovers simple synthetic statistics; generation is deterministic and well-formed."""
import numpy as np

from core import a6


def _synthetic(n_win=400, L=15, seed=0):
    rng = np.random.default_rng(seed)
    tok = rng.integers(1001, 1004, size=n_win * L)
    hold = rng.lognormal(np.log(100), 0.2, size=n_win * L)
    pp = rng.lognormal(np.log(200), 0.3, size=n_win * L)
    pause = rng.random(n_win * L) < 0.05
    pp[pause] = 800.0
    pp[L - 1::L] = np.nan
    return tok, hold, pp, np.arange(n_win + 1) * L


def test_fit_recovers_scale_and_pauses():
    st = a6.fit(*_synthetic())
    assert abs(np.exp(st.mu_global) - 200) < 10
    assert abs(st.phi) < 0.1 and 0.2 < st.sigma < 0.4
    assert 0.03 < st.pause_share_pool.mean() < 0.07
    assert abs(np.median(st.hold_all) - 100) < 5


def test_generate_deterministic_and_valid():
    tok, hold, pp, off = _synthetic()
    st = a6.fit(tok, hold, pp, off)
    h1, p1 = a6.generate(st, tok[:15], np.random.default_rng(42))
    h2, p2 = a6.generate(st, tok[:15], np.random.default_rng(42))
    assert np.array_equal(h1, h2) and np.array_equal(p1, p2, equal_nan=True)
    assert np.isnan(p1[-1]) and np.all(p1[:-1] >= 1) and np.all((h1 >= 1) & (h1 <= 2000))
