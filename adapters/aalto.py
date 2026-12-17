"""Aalto 136M Keystrokes -> common schema (core/schema.py), from the reproduced Phase 1 outputs.

Source: ``outputs_repro/<mode>/interim/sessions.parquet`` (cleaned sessions of the sampled users, frozen Phase 1
code) + the split manifest + ``metadata_participants.txt`` (for AGE / GENDER). Timings are already milliseconds.
One session = one TEST_SECTION_ID (``session_id`` as built by Phase 1). Aalto has no diagnosis: group = "unknown".

Missing KEYCODE (4 keystrokes in the full test split) -> 0, the value the frozen Phase 3b code ends up with
(NaN -> int64 -> int32 gives 0); keycode 0 is the JS "unidentified key" and maps to UNK, as in THMS.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from core.demographics import clean_age
from core.paths import DATA_RAW, load_yaml, repro_dir
from core.schema import validate_events, validate_sessions, validate_users

DATASET = "aalto"
_COLS = ["session_id", "PARTICIPANT_ID", "KEYSTROKE_ID", "PRESS_TIME", "RELEASE_TIME", "KEYCODE", "SENTENCE", "USER_INPUT"]


def split_users(mode: str = "full") -> dict[str, list[int]]:
    """User ids per split (train / val / test / attacker_pool) from the reproduced split manifest."""
    m = json.loads((repro_dir(mode) / "results" / "split_manifest.json").read_text())
    return {k: [int(u) for u in v] for k, v in m["users"].items()}


def load_split(mode: str = "full", split: str = "test") -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(events, sessions)`` of the cleaned sessions of one split, in the common schema."""
    users = split_users(mode)[split]
    ds = pads.dataset(repro_dir(mode) / "interim" / "sessions.parquet", format="parquet")
    df = ds.to_table(columns=_COLS, filter=pads.field("PARTICIPANT_ID").isin(users)).to_pandas()
    ev = pd.DataFrame({
        "dataset": DATASET, "user_id": df["PARTICIPANT_ID"].astype(str), "session_id": df["session_id"],
        "event_id": df["KEYSTROKE_ID"], "press_ms": df["PRESS_TIME"], "release_ms": df["RELEASE_TIME"],
        "keycode": df["KEYCODE"].fillna(0), "hand": pd.Series(pd.NA, index=df.index, dtype="string"),
    })
    first = df.drop_duplicates("session_id")
    ses = pd.DataFrame({"dataset": DATASET, "user_id": first["PARTICIPANT_ID"].astype(str), "session_id": first["session_id"],
                        "target_text": first["SENTENCE"], "typed_text": first["USER_INPUT"]})
    return validate_events(ev), validate_sessions(ses)


def load_users(mode: str = "full", split: str | None = None) -> pd.DataFrame:
    """USERS table of the sampled users (all splits, or one) with AGE / GENDER from the corpus metadata.

    AGE outside [10, 90] -> unknown (NaN), core.demographics.clean_age (CP4 decision)."""
    sp = split_users(mode)
    ids = sorted(u for k, v in sp.items() if split in (None, k) for u in v)
    cfg = load_yaml("config.yaml")
    meta_path = DATA_RAW / "files" / cfg["paths"]["metadata_file"]
    meta = pd.read_csv(meta_path, sep="\t", encoding="latin-1", quoting=3, usecols=["PARTICIPANT_ID", "AGE", "GENDER"])
    meta = meta.drop_duplicates("PARTICIPANT_ID").set_index("PARTICIPANT_ID").reindex(ids)
    sex = meta["GENDER"].astype("string").str.strip().str.lower().map({"female": "F", "male": "M"})
    age = pd.Series(clean_age(meta["AGE"]), index=meta.index)
    return validate_users(pd.DataFrame({
        "dataset": DATASET, "user_id": [str(u) for u in ids], "group": "unknown", "age": age.to_numpy(dtype="float64"),
        "sex": sex.to_numpy(dtype=object), "updrs3": np.nan, "source_group": pd.NA}))
