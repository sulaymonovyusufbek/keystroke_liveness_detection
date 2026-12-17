"""Age cleaning and age bands of the fairness audit (decided by the user in CP4).

* Aalto AGE is self-reported and contains implausible values (0, 120, ...): ages outside [10, 90] -> unknown (NaN).
* Bands: 10–19, 20–29, 30–39, 40–49, 50–59, 60+; the coarser "50+" band is reported as well when 60+ has fewer than
  ~200 test users (decision at analysis time, CP7).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AGE_MIN, AGE_MAX = 10.0, 90.0
BANDS: tuple[str, ...] = ("10-19", "20-29", "30-39", "40-49", "50-59", "60+")
SMALL_60PLUS = 200


def clean_age(age: pd.Series | np.ndarray) -> np.ndarray:
    """Ages as float64; values outside [AGE_MIN, AGE_MAX] or non-numeric -> NaN."""
    a = pd.to_numeric(pd.Series(np.asarray(age)), errors="coerce").to_numpy(dtype="float64")
    return np.where((a >= AGE_MIN) & (a <= AGE_MAX), a, np.nan)


def age_band(age: pd.Series | np.ndarray, merge_50plus: bool = False) -> pd.Series:
    """Band label per age ("unknown" for NaN); ``merge_50plus`` puts 50–59 and 60+ into "50+"."""
    a = clean_age(age)
    idx = np.clip((np.floor(np.nan_to_num(a, nan=0.0) / 10) - 1).astype(int), 0, len(BANDS) - 1)
    lab = np.array(BANDS, dtype=object)[idx]
    if merge_50plus:
        lab = np.where(np.isin(lab, ["50-59", "60+"]), "50+", lab)
    return pd.Series(np.where(np.isnan(a), "unknown", lab), dtype="string")


def band_counts(age: pd.Series | np.ndarray) -> dict[str, int]:
    """Counts per band (+ "50+" and "unknown"), in band order."""
    b = age_band(age)
    out = {k: int((b == k).sum()) for k in BANDS}
    out["50+"] = out["50-59"] + out["60+"]
    out["unknown"] = int((b == "unknown").sum())
    return out
