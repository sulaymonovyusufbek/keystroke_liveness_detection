"""Unit tests of core/schema.py (synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from core.schema import (SchemaError, hold_time_check, quality_report, to_seqset, validate_events, validate_sessions,
                         validate_users)


def events(**over):
    d = {"dataset": ["x"] * 5, "user_id": ["7", "7", "7", "8", "8"], "session_id": ["b", "b", "a", "c", "c"],
         "event_id": [2, 1, 1, 1, 2], "press_ms": [100.0, 100.0, 50.0, 10.0, 200.0],
         "release_ms": [180.0, 170.0, 140.0, 90.0, 260.0], "keycode": [65, 66, 32, 74, 8], "hand": [None] * 5}
    d.update(over)
    return pd.DataFrame(d)


def test_validate_events_coerces_types():
    ev = validate_events(events())
    assert str(ev["keycode"].dtype) == "Int64" and str(ev["user_id"].dtype) == "string"
    assert list(ev.columns) == ["dataset", "user_id", "session_id", "event_id", "press_ms", "release_ms", "keycode", "hand"]


@pytest.mark.parametrize("bad", [
    lambda e: e.drop(columns="press_ms"),
    lambda e: e.assign(hand=["L", "X", None, None, None]),
    lambda e: e.assign(keycode=[None, 66, 32, 74, 8], hand=[None] * 5),
    lambda e: e.assign(user_id=["7", "9", "7", "8", "8"]),     # session b belongs to two users
    lambda e: e.assign(press_ms=[None, 1.0, 2.0, 3.0, 4.0]),
])
def test_validate_events_rejects(bad):
    with pytest.raises(SchemaError):
        validate_events(bad(events()))


def test_hand_only_rows_are_valid():
    ev = validate_events(events(keycode=[None] * 5, hand=["L", "R", "S", "L", "R"]))
    assert ev["keycode"].isna().all()


def test_users_and_sessions():
    u = pd.DataFrame({"dataset": ["x", "x"], "user_id": ["1", "2"], "group": ["pd", "control"], "age": [70, None],
                      "sex": ["F", None], "updrs3": [21.0, None], "source_group": [None, None]})
    assert len(validate_users(u)) == 2
    with pytest.raises(SchemaError):
        validate_users(u.assign(group=["pd", "PD"]))
    with pytest.raises(SchemaError):
        validate_users(pd.concat([u, u]))
    s = pd.DataFrame({"dataset": ["x"], "user_id": ["1"], "session_id": ["a"], "target_text": [None], "typed_text": ["hi"]})
    assert len(validate_sessions(s)) == 1
    with pytest.raises(SchemaError):
        validate_sessions(pd.concat([s, s]))


def test_to_seqset_order_and_timing():
    s, users, hands = to_seqset(events(), "t")
    assert list(s.session_ids) == ["a", "b", "c"]
    assert list(s.offsets) == [0, 1, 3, 5]
    # session b: equal press times -> event_id order (66 first, then 65)
    assert list(s.keycode) == [32, 66, 65, 74, 8]
    np.testing.assert_allclose(s.hold, [90, 70, 80, 80, 60])
    np.testing.assert_allclose(s.pp, [np.nan, 0, np.nan, 190, np.nan])
    assert list(s.user_ids) == [7, 7, 8] and users == {7: "7", 8: "8"}
    assert len(hands) == 5


def test_to_seqset_string_users_and_missing_keycode():
    ev = events(user_id=["u2", "u2", "u2", "u1", "u1"], keycode=[None] * 5, hand=["L", "R", "S", "L", "R"])
    s, users, hands = to_seqset(ev, "t")
    assert users == {0: "u1", 1: "u2"} and list(s.user_ids) == [1, 1, 0]
    assert set(s.keycode) == {-1}
    assert list(hands) == ["S", "R", "L", "L", "R"]      # same order as the keystrokes


def test_to_seqset_equals_frozen_builder():
    from kl.phase3b.sequences import seqset_from_frame
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"session_id": rng.choice(["s1", "s2", "s10", "x"], n), "PARTICIPANT_ID": 0,
                       "PRESS_TIME": rng.integers(0, 5000, n).astype(float), "KEYSTROKE_ID": rng.permutation(n),
                       "KEYCODE": rng.integers(8, 222, n)})
    df["RELEASE_TIME"] = df["PRESS_TIME"] + rng.integers(20, 300, n)
    df["PARTICIPANT_ID"] = df["session_id"].map({"s1": 1, "s2": 1, "s10": 2, "x": 3})
    ref = seqset_from_frame(df, "ref", "test", "human", None)
    ev = pd.DataFrame({"dataset": "aalto", "user_id": df["PARTICIPANT_ID"].astype(str), "session_id": df["session_id"],
                       "event_id": df["KEYSTROKE_ID"], "press_ms": df["PRESS_TIME"], "release_ms": df["RELEASE_TIME"],
                       "keycode": df["KEYCODE"], "hand": None})
    got, _, _ = to_seqset(ev, "got", "test")
    for f in ("session_ids", "user_ids", "offsets", "keycode"):
        np.testing.assert_array_equal(getattr(got, f), getattr(ref, f))
    np.testing.assert_array_equal(got.hold, ref.hold)
    np.testing.assert_array_equal(got.pp, ref.pp)


def test_hold_time_check_detects_seconds():
    ev = validate_events(events())
    assert hold_time_check(ev)["plausible_ms"]
    secs = ev.assign(press_ms=ev["press_ms"] / 1000, release_ms=ev["release_ms"] / 1000)
    assert not hold_time_check(secs)["plausible_ms"]


def test_quality_report_counts():
    ev = validate_events(events(release_ms=[90.0, 170.0, 140.0, 90.0, None]))
    q = quality_report(ev)
    assert q["n_negative_hold"] == 1 and q["n_missing_release"] == 1 and q["n_sessions"] == 3
