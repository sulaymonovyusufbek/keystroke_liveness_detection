"""Common schema for every keystroke dataset of the fairness audit (Aalto, neuroQWERTY, Tappy, KVC).

Three tables. Each dataset adapter (``adapters/<dataset>.py``) produces them; everything downstream (windowing,
encoding, scoring) reads only these.

EVENTS — one row per key press
    dataset     str       dataset name ("aalto", "nqmitcsxpd", "tappy", "kvc")
    user_id     str       participant id as given by the dataset (string even if numeric)
    session_id  str       one typing session (Aalto: one sentence = one TEST_SECTION_ID; others: see the adapter)
    event_id    Int64     tie-breaker for equal press times (dataset order); <NA> if the dataset has none
    press_ms    float64   key-down time in MILLISECONDS (any origin; only differences within a session are used)
    release_ms  float64   key-up time in milliseconds (same origin as press_ms)
    keycode     Int64     JavaScript keycode (as in Aalto); <NA> where the dataset has no key identity (Tappy)
    hand        str       "L" / "R" / "S" or <NA>: the dataset's own hand label (Tappy); otherwise <NA>
                          (key mode "hand" derives it from ``keycode`` with :mod:`core.keymap`)

SESSIONS — one row per session (optional columns may be <NA>)
    dataset, user_id, session_id   as above
    target_text  str      text the participant was asked to type (Aalto SENTENCE); <NA> for free typing
    typed_text   str      text actually produced (Aalto USER_INPUT); <NA> if unknown

USERS — one row per participant
    dataset, user_id
    group        str      "control" | "pd" | "unknown"   (Aalto: "unknown"; no diagnosis available)
    age          float64  years, <NA> if unknown
    sex          str      "F" | "M" | <NA>
    updrs3       float64  UPDRS part III (motor) score, <NA> if not available
    source_group str      the dataset's own label, kept verbatim (e.g. Tappy "Parkinsons": True)

Times are milliseconds in every table; adapters must convert (e.g. seconds -> ms) and :func:`hold_time_check`
reports whether typical holds look like milliseconds (median roughly 50–300 ms).
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

EVENT_COLUMNS: dict[str, str] = {
    "dataset": "string", "user_id": "string", "session_id": "string", "event_id": "Int64",
    "press_ms": "float64", "release_ms": "float64", "keycode": "Int64", "hand": "string",
}
SESSION_COLUMNS: dict[str, str] = {
    "dataset": "string", "user_id": "string", "session_id": "string", "target_text": "string", "typed_text": "string",
}
USER_COLUMNS: dict[str, str] = {
    "dataset": "string", "user_id": "string", "group": "string", "age": "float64", "sex": "string",
    "updrs3": "float64", "source_group": "string",
}
GROUPS: tuple[str, ...] = ("control", "pd", "unknown")
HANDS: tuple[str, ...] = ("L", "R", "S")
SEXES: tuple[str, ...] = ("F", "M")


class SchemaError(ValueError):
    """A table does not follow the common schema."""


def _coerce(df: pd.DataFrame, cols: Mapping[str, str], table: str) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaError(f"{table}: missing columns {missing}")
    out = df[list(cols)].copy()
    for c, t in cols.items():
        try:
            out[c] = out[c].astype(t)
        except (TypeError, ValueError) as e:
            raise SchemaError(f"{table}.{c}: cannot convert to {t}: {e}") from e
    return out.reset_index(drop=True)


def _check_in(s: pd.Series, allowed: tuple[str, ...], name: str) -> None:
    bad = sorted(set(s.dropna().unique()) - set(allowed))
    if bad:
        raise SchemaError(f"{name}: values {bad[:10]} not in {allowed}")


def validate_events(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` coerced to EVENTS; raise :class:`SchemaError` on structural problems.

    Structural = missing columns, impossible types, missing ids / press times, unknown hand labels, a row with neither
    keycode nor hand, a session spread over several users or datasets. Data-quality issues (negative holds, long
    gaps) are NOT errors here: see :func:`quality_report`."""
    out = _coerce(df, EVENT_COLUMNS, "events")
    for c in ("dataset", "user_id", "session_id", "press_ms"):
        if out[c].isna().any():
            raise SchemaError(f"events.{c}: {int(out[c].isna().sum())} missing values")
    _check_in(out["hand"], HANDS, "events.hand")
    if (out["keycode"].isna() & out["hand"].isna()).any():
        raise SchemaError("events: rows with neither keycode nor hand")
    per = out.groupby("session_id", sort=False)[["user_id", "dataset"]].nunique()
    if (per > 1).any().any():
        raise SchemaError("events: a session_id belongs to more than one user or dataset")
    return out


def validate_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` coerced to SESSIONS (one row per session_id)."""
    out = _coerce(df, SESSION_COLUMNS, "sessions")
    if out["session_id"].duplicated().any():
        raise SchemaError("sessions: duplicate session_id")
    return out


def validate_users(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` coerced to USERS (one row per (dataset, user_id))."""
    out = _coerce(df, USER_COLUMNS, "users")
    if out.duplicated(["dataset", "user_id"]).any():
        raise SchemaError("users: duplicate (dataset, user_id)")
    if out["group"].isna().any():
        raise SchemaError("users.group: missing values (use 'unknown')")
    _check_in(out["group"], GROUPS, "users.group")
    _check_in(out["sex"], SEXES, "users.sex")
    return out


def sort_events(ev: pd.DataFrame) -> pd.DataFrame:
    """Keystroke order used everywhere: session_id (lexicographic), press time, event_id (as the frozen Phase 3b code)."""
    tie = ev["event_id"].astype("float64").fillna(np.inf)
    order = np.lexsort((tie.to_numpy(), ev["press_ms"].to_numpy(dtype="float64"), ev["session_id"].to_numpy(dtype=object).astype("U")))
    return ev.iloc[order].reset_index(drop=True)


def quality_report(ev: pd.DataFrame) -> dict[str, float]:
    """Counts a dataset report needs: rows, sessions, users, negative / missing holds, missing keycodes / hands."""
    hold = ev["release_ms"] - ev["press_ms"]
    return {"n_events": int(len(ev)), "n_sessions": int(ev["session_id"].nunique()), "n_users": int(ev["user_id"].nunique()),
            "n_negative_hold": int((hold < 0).sum()), "n_missing_release": int(ev["release_ms"].isna().sum()),
            "n_missing_keycode": int(ev["keycode"].isna().sum()), "n_missing_hand": int(ev["hand"].isna().sum())}


def hold_time_check(ev: pd.DataFrame, lo_ms: float = 50.0, hi_ms: float = 300.0) -> dict[str, float | bool]:
    """Median hold time and whether it lies in [lo_ms, hi_ms] (a wrong time unit shows up as x1000 or x0.001)."""
    hold = (ev["release_ms"] - ev["press_ms"]).to_numpy(dtype="float64")
    hold = hold[np.isfinite(hold) & (hold >= 0)]
    med = float(np.median(hold)) if len(hold) else float("nan")
    return {"median_hold_ms": med, "p05_hold_ms": float(np.percentile(hold, 5)) if len(hold) else float("nan"),
            "p95_hold_ms": float(np.percentile(hold, 95)) if len(hold) else float("nan"), "plausible_ms": bool(lo_ms <= med <= hi_ms)}


def to_seqset(ev: pd.DataFrame, name: str, split: str = "external", kind: str = "human",
              keycode_fill: int = -1):
    """Frozen-format :class:`kl.phase3b.sequences.SeqSet` from EVENTS (same ordering and timing rules as Phase 3b).

    Sessions are sorted by session_id; inside a session by press time then event_id; ``hold = release - press``,
    ``pp`` = next press - this press (NaN at the session's last key). Missing keycodes become ``keycode_fill`` (they
    map to UNK in key mode; hand mode uses the ``hand`` column instead, see :func:`core.keymap.seqset_for_mode`).

    Returns ``(seqset, user_codes, hands)``: ``user_codes`` maps the integer user ids of the SeqSet back to the
    schema's ``user_id`` strings (numeric ids are kept as their integer value); ``hands`` is the flat ``hand``
    column in SeqSet order (object array of "L"/"R"/"S"/None)."""
    from core.paths import ensure_kl_importable
    ensure_kl_importable()
    from kl.phase3b.sequences import SeqSet

    ev = sort_events(validate_events(ev))
    sid = ev["session_id"].to_numpy(dtype=object).astype("U")
    first = np.r_[True, sid[1:] != sid[:-1]]
    last = np.r_[sid[1:] != sid[:-1], True]
    starts = np.flatnonzero(first)
    press = ev["press_ms"].to_numpy(dtype="float64")
    release = ev["release_ms"].to_numpy(dtype="float64")
    pp = np.r_[np.diff(press), np.nan] if len(press) else np.zeros(0)
    pp[last] = np.nan
    uid = ev["user_id"].astype(str).to_numpy()[starts]
    if all(u.lstrip("-").isdigit() for u in uid):
        users = uid.astype("int64")
        user_codes = {int(u): u for u in np.unique(uid)}
    else:
        codes, uniq = pd.factorize(pd.Series(uid), sort=True)
        users = codes.astype("int64")
        user_codes = {i: str(u) for i, u in enumerate(uniq)}
    keycode = ev["keycode"].fillna(keycode_fill).to_numpy(dtype="int64").astype("int32")
    s = SeqSet(name, split, kind, None, sid[starts], users, np.r_[starts, len(sid)].astype("int64"), keycode, release - press, pp)
    hands = ev["hand"].astype(object).where(ev["hand"].notna(), None).to_numpy(dtype=object)
    return s, user_codes, hands
