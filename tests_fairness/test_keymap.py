"""Unit tests of core/keymap.py (--key-mode {key,hand}, QWERTY L/R/S map); synthetic data only."""
import argparse

import numpy as np
import pytest

from core.keymap import (HAND_PSEUDO, KEY_MODES, QWERTY_HAND, UNKNOWN_PSEUDO, add_key_mode_argument, encoder_for_mode,
                         hand_coverage, hand_encoder, hand_of_keycode, hand_pseudo_codes, seqset_for_mode)
from kl.phase3b.sequences import Encoder, SeqSet


def key_encoder():
    return Encoder(np.array([8, 32, 65, 66, 74], dtype="int64"), 4.6, 0.4, 5.2, 0.8, 6, {})


def seqset():
    kc = np.array([72, 73, 32, 16, 74, 8, 65], dtype="int32")      # H I space Shift J Backspace A
    return SeqSet("t", "test", "human", None, np.array(["a", "b"]), np.array([1, 2]), np.array([0, 3, 7]),
                  kc, np.array([90.0, 70.0, 110.0, 130.0, 85.0, 95.0, 60.0]),
                  np.array([120.0, 100.0, np.nan, 80.0, 150.0, 110.0, np.nan]))


def test_letter_split():
    left = {chr(c) for c, h in QWERTY_HAND.items() if h == "L" and 65 <= c <= 90}       # letter keycodes = ASCII A-Z
    right = {chr(c) for c, h in QWERTY_HAND.items() if h == "R" and 65 <= c <= 90}
    assert left == set("QWERTASDFGZXCVB")
    assert right == set("YUIOPHJKLNM")
    assert left | right == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def test_digits_space_and_ambiguous_keys():
    assert list(hand_of_keycode([ord(d) for d in "1234567890"])) == list("LLLLLRRRRR")
    assert list(hand_of_keycode([32, 8, 13, 46])) == ["S", "R", "R", "R"]
    assert list(hand_of_keycode([16, 17, 18, 91, 999])) == [None] * 5


def test_pseudo_codes_and_encoder():
    assert list(hand_pseudo_codes(["L", "R", "S", None, "x"])) == [1001, 1002, 1003, UNKNOWN_PSEUDO, UNKNOWN_PSEUDO]
    k = key_encoder()
    h = hand_encoder(k)
    assert h.vocab_size == 5
    assert list(h.key_ids(np.array([1001, 1002, 1003, UNKNOWN_PSEUDO, 65]))) == [2, 3, 4, 1, 1]
    assert (h.mu_h, h.sd_h, h.mu_p, h.sd_p, h.max_len) == (k.mu_h, k.sd_h, k.mu_p, k.sd_p, k.max_len)
    assert encoder_for_mode("key", k) is k
    with pytest.raises(ValueError):
        encoder_for_mode("finger", k)


def test_seqset_for_mode():
    s = seqset()
    assert seqset_for_mode("key", s) is s
    h = seqset_for_mode("hand", s)
    assert list(h.keycode) == [1002, 1002, 1003, UNKNOWN_PSEUDO, 1002, 1002, 1001]
    assert list(s.keycode) == [72, 73, 32, 16, 74, 8, 65]          # original untouched
    np.testing.assert_array_equal(h.hold, s.hold)
    # dataset hand labels (Tappy) take precedence; None falls back to the QWERTY map
    t = seqset_for_mode("hand", s, np.array(["L", None, "S", "R", None, None, None], dtype=object))
    assert list(t.keycode) == [1001, 1002, 1003, 1002, 1002, 1002, 1001]
    with pytest.raises(ValueError):
        seqset_for_mode("hand", s, np.array(["L"], dtype=object))


def test_hand_coverage_sums_to_one():
    c = hand_coverage(seqset())
    assert abs(sum(c.values()) - 1) < 1e-12 and abs(c["unknown"] - 1 / 7) < 1e-12


def test_cli_option():
    ap = argparse.ArgumentParser()
    add_key_mode_argument(ap)
    assert ap.parse_args([]).key_mode == "key"
    assert ap.parse_args(["--key-mode", "hand"]).key_mode == "hand"
    with pytest.raises(SystemExit):
        ap.parse_args(["--key-mode", "finger"])
    assert KEY_MODES == ("key", "hand") and set(HAND_PSEUDO) == {"L", "R", "S"}


def test_frozen_d4_and_d6_run_in_hand_mode():
    torch = pytest.importorskip("torch")
    from kl.phase3b.nets import D4Model, d4_session_scores
    from kl.phase4_d6 import D6Model, steps_from_seqset
    enc = hand_encoder(key_encoder())
    s = seqset_for_mode("hand", seqset())
    m = D4Model(enc.vocab_size).eval()
    sc = d4_session_scores(m, enc.encode(s), 8, torch.device("cpu"))
    assert sc.shape == (2,) and np.isfinite(sc).all()
    st = steps_from_seqset(s, enc)
    d6 = D6Model.fit(st, enc.vocab_size)
    assert np.isfinite(d6.session_scores(st, "gauss")).all()
