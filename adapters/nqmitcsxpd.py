"""neuroQWERTY MIT-CS1PD / MIT-CS2PD (PhysioNet nqmitcsxpd 1.0.0) -> common schema (core/schema.py).

Raw format (checked in CP4, scripts/cp4_inspect_nq.py): one CSV per typing session, no header, 4 fields
    key (X11 keysym name, quoted), hold time, RELEASE time, PRESS time      -- seconds
(the authors' nqDataLoader.py reads f2 as release and f3 as press; HT == release - press in every row).
Rows are written in release order: 2 % have a press earlier than the previous row's, 99.9 % of those overlap the
previous key (rollover), so they are kept and ordered by press time downstream. The first row of 21 files is broken
(negative press time).

Mapping:
* user_id = pID of the ground-truth CSV; stream_id = data file name (one file = one free-typing session);
  event_id = row number in the file; times x1000 -> ms.
* drop (removed + stream break in core.windows): mouse events, and the rows the authors' sanityCheck() drops
  (press <= 0, release <= 0, hold < 0, hold >= 5 s).
* keycode: the keysym is converted to the JS keyCode of the same PHYSICAL key on a US QWERTY keyboard (the subjects
  typed Spanish on a Spanish ISO layout: ñ, ¡, ç, º, dead accents), so core.keymap's position-based hand map applies;
  letters / digits -> ASCII codes, shifted symbols -> their base key; keypad (P_*), media and unknown keys -> 0 (UNK).
* USERS: group = pd if gt is True else control; updrs3 = updrs108 (UPDRS-III); no age / sex in the dataset;
  source_group = "<cohort> gt=<value>".
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from core.schema import validate_users

DATASET = "nqmitcsxpd"
ROOT = Path.home() / "kl" / "data" / "raw" / "nqmitcsxpd" / "extracted" / "neuroQWERTY"

_NAMED = {
    "space": 32, "BackSpace": 8, "Tab": 9, "Return": 13, "Shift_L": 16, "Shift_R": 16, "Control_L": 17, "Control_R": 17,
    "Alt_L": 18, "[65027]": 18,  # ISO_Level3_Shift = AltGr
    "Caps_Lock": 20, "Escape": 27, "End": 35, "Home": 36, "Left": 37, "Up": 38, "Right": 39, "Down": 40, "Insert": 45,
    "Delete": 46, "Super_L": 91, "Menu": 93, "Num_Lock": 144,
    # Spanish ISO layout -> physical key -> US keyCode
    "comma": 188, "semicolon": 188, "period": 190, "colon": 190, "minus": 191, "underscore": 191,
    "apostrophe": 189, "question": 189, "exclamdown": 187,
    "masculine": 192, "[65104]": 219, "grave": 219, "plus": 221,
    "ntilde": 186, "[65105]": 222, "acute": 222, "ccedilla": 220, "less": 226,
    "exclam": 49, "quotedbl": 50, "periodcentered": 51, "parenleft": 56, "parenright": 57,
}


def keysym_to_keycode(k: str) -> int:
    """JS keyCode (US position) of an X11 keysym name; 0 = unknown / keypad / media."""
    if len(k) == 1 and k.isascii() and k.isalpha():
        return ord(k.upper())
    if len(k) == 1 and k.isdigit():
        return ord(k)
    return _NAMED.get(k, 0)


def data_files() -> list[Path]:
    return sorted(ROOT.glob("MIT-CS*PD/data_MIT-CS*PD/*.csv"))


def load_users() -> tuple[pd.DataFrame, dict[str, str]]:
    """``(USERS, file name -> user_id)`` from both ground-truth CSVs."""
    rows, file_user = [], {}
    for g in sorted(ROOT.glob("MIT-CS*PD/GT_DataPD_*.csv")):
        cohort = g.parent.name
        for r in csv.DictReader(open(g, newline="")):
            uid = str(int(r["pID"]))
            gt = r["gt"].strip()
            rows.append({"dataset": DATASET, "user_id": uid, "group": "pd" if gt == "True" else "control", "age": np.nan,
                         "sex": pd.NA, "updrs3": float(r["updrs108"]) if r["updrs108"] else np.nan,
                         "source_group": f"{cohort} gt={gt}"})
            for k, v in r.items():
                if k.startswith("file_") and v:
                    file_user[v] = uid
    return validate_users(pd.DataFrame(rows)), file_user


def load_events() -> pd.DataFrame:
    """EVENTS (+ ``stream_id``, ``drop``, ``key_name``) of every data file; input for core.windows.make_windows."""
    _, file_user = load_users()
    out = []
    for f in data_files():
        d = pd.read_csv(f, header=None, names=["key", "ht", "rel", "pr"], dtype={"key": str}, keep_default_na=False)
        key = d["key"].astype(str)
        drop = key.str.startswith("mouse") | (d["pr"] <= 0) | (d["rel"] <= 0) | (d["ht"] < 0) | (d["ht"] >= 5)
        out.append(pd.DataFrame({
            "dataset": DATASET, "user_id": file_user[f.name], "session_id": f.stem, "stream_id": f.stem,
            "event_id": np.arange(len(d)), "press_ms": d["pr"] * 1000.0, "release_ms": d["rel"] * 1000.0,
            "keycode": key.map(keysym_to_keycode).astype("Int64"), "hand": pd.Series(pd.NA, index=d.index, dtype="string"),
            "drop": drop.to_numpy(), "key_name": key}))
    return pd.concat(out, ignore_index=True)
