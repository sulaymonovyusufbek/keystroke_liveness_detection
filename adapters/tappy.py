"""Tappy Keystroke Data (PhysioNet tappy 1.0.0) -> common schema (core/schema.py).

Raw format (checked in CP4 on all 622 files, scripts/cp4_inspect_tappy.py; differs from the PhysioNet description):
tab-separated with a trailing tab, CRLF, no header, 8 positional fields
    UserKey, Date (YYMMDD), Timestamp (HH:MM:SS.mmm = key RELEASE time), Hand (L / R / S), Hold time (ms),
    Direction (previous key's hand + this hand), Latency (press-to-press, ms), Flight (release-to-press, ms)
No key identity: S = the space bar (keymap's S class), L / R = left- / right-hand keys. A file does NOT contain every
keystroke: Latency / Flight / Direction always refer to the true previous key, which is often missing from the file.

Stream rule (PROVISIONAL, awaiting user approval in CP4): a row continues the stream of the row above it ("chained")
iff it is in the same file and date and
    |Latency - Flight - prevHold| <= 0.2 ms  AND  Direction == prevHand + Hand  AND
    |dTimestamp - (Latency + Hold - prevHold)| <= 2 ms;
otherwise it starts a new stream. Corrupt rows (wrong field count, Hand not L/R/S, unparsable numbers) are dropped
and break the stream. Within a stream press times are rebuilt from the device-measured latencies
(press_0 = Timestamp_0 - Hold_0, press_i = press_{i-1} + Latency_i; release = press + Hold), i.e. 0.1 ms resolution.
Only streams with >= ``min_len`` rows are returned (shorter ones cannot form a window).

USERS: user_id = UserKey; group = pd if "Parkinsons: True" else control; age = first recording year - BirthYear
(cleaned with core.demographics.clean_age); sex from Gender; updrs3 = NA (the file's "UPDRS" is a 1–4 value,
"Don't know" for 219 of 227 users); source_group = "Parkinsons: <value>".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.demographics import clean_age
from core.schema import validate_users

DATASET = "tappy"
ROOT = Path.home() / "kl" / "data" / "raw" / "tappy" / "extracted"
DATA = ROOT / "Archived-Data" / "Tappy Data"
USERS = ROOT / "Archived-users" / "Archived users"
_COLS = ["user", "date", "ts", "hand", "hold", "dir", "lat", "fl"]
CONTIG_TOL_MS, TS_TOL_MS = 0.2, 2.0


def data_files() -> list[Path]:
    return sorted(DATA.glob("*.txt"))


def read_file(path: Path) -> pd.DataFrame:
    """Raw rows of one data file (strings), with ``row`` = position in the file and ``ok`` = row parsed."""
    d = pd.read_csv(path, sep="\t", header=None, usecols=range(8), names=_COLS, dtype=str, quoting=3,
                    encoding="latin-1", keep_default_na=False, on_bad_lines="skip", engine="c")
    d["row"] = np.arange(len(d))
    for c in ("hold", "lat", "fl"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    hms = d["ts"].str.extract(r"^(\d{2}):(\d{2}):(\d{2}\.\d+)$").astype(float)
    d["t"] = (hms[0] * 3600 + hms[1] * 60 + hms[2]) * 1000.0
    d["ok"] = (d["hand"].isin(["L", "R", "S"]) & d["date"].str.fullmatch(r"\d{6}") & d[["hold", "lat", "fl", "t"]].notna().all(axis=1)
               & (d["user"] == path.name.split("_")[0]))
    return d


def chain_flags(d: pd.DataFrame) -> np.ndarray:
    """True where a row continues the stream of the previous row (see module docstring)."""
    p = d.shift(1)
    contig = (d["lat"] - d["fl"] - p["hold"]).abs() <= CONTIG_TOL_MS
    dmatch = d["dir"] == p["hand"].fillna("") + d["hand"]
    ts_ok = ((d["t"] - p["t"]) - (d["lat"] + d["hold"] - p["hold"])).abs() <= TS_TOL_MS
    same = (d["date"] == p["date"]) & d["ok"] & p["ok"].fillna(False).astype(bool)
    return (same & contig & dmatch & ts_ok).to_numpy(dtype=bool)


def file_streams(path: Path, min_len: int = 10) -> tuple[pd.DataFrame, dict[str, int]]:
    """EVENTS (+ ``stream_id``) of the chained streams with >= min_len rows of one file, and row counts."""
    d = read_file(path)
    chained = chain_flags(d)
    run = np.cumsum(~chained)
    ok = d["ok"].to_numpy()
    size = pd.Series(run[ok]).map(pd.Series(run[ok]).value_counts()).to_numpy()
    keep = np.zeros(len(d), bool)
    keep[np.flatnonzero(ok)[size >= min_len]] = True
    k = d[keep].copy()
    k["run"] = run[keep]
    first = k.groupby("run")["row"].transform("min") == k["row"]
    step = np.where(first, k["t"] - k["hold"], k["lat"])
    k["press_ms"] = pd.Series(step, index=k.index).groupby(k["run"]).cumsum()
    ev = pd.DataFrame({"dataset": DATASET, "user_id": k["user"], "session_id": path.stem + "/" + k["run"].astype(str),
                       "event_id": k["row"], "press_ms": k["press_ms"], "release_ms": k["press_ms"] + k["hold"],
                       "keycode": pd.Series(pd.NA, index=k.index, dtype="Int64"), "hand": k["hand"]})
    ev["stream_id"] = ev["session_id"]
    counts = {"rows": int(len(d)), "rows_corrupt": int((~ok).sum()), "rows_chained_to_prev": int(chained.sum()),
              "streams_kept": int(k["run"].nunique()), "rows_kept": int(len(k))}
    return ev.reset_index(drop=True), counts


def load_users(first_year: dict[str, int] | None = None) -> pd.DataFrame:
    """USERS from the user files; ``first_year`` = user -> first recording year (for age)."""
    rows = []
    for f in sorted(USERS.glob("User_*.txt")):
        kv = {}
        for line in f.read_text(encoding="latin-1").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = v.strip()
        uid = f.stem[len("User_"):]
        by = pd.to_numeric(kv.get("BirthYear", ""), errors="coerce")
        yr = (first_year or {}).get(uid)
        age = float(yr - by) if yr is not None and np.isfinite(by) else np.nan
        pk = kv.get("Parkinsons", "")
        rows.append({"dataset": DATASET, "user_id": uid, "group": "pd" if pk == "True" else "control",
                     "age": clean_age([age])[0], "sex": {"Female": "F", "Male": "M"}.get(kv.get("Gender", ""), pd.NA),
                     "updrs3": np.nan, "source_group": f"Parkinsons: {pk}"})
    return validate_users(pd.DataFrame(rows))
