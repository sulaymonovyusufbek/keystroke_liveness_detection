"""Locations used by the fairness-audit wrapper layer, and safe import of the frozen ``kl`` package.

Rules: ``outputs/`` (frozen THMS results) is read-only for this layer; reproduced THMS artefacts live in
``outputs_repro/<mode>/`` and new fairness results in ``outputs_fairness/``. The wrapper layer never calls
``kl.config.load_settings`` (it creates directories under ``outputs/``); it reads the configs directly instead.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

REPO: Path = Path(__file__).resolve().parents[1]
SRC: Path = REPO / "src"
OUTPUTS_FROZEN: Path = REPO / "outputs"            # read-only
OUTPUTS_REPRO: Path = REPO / "outputs_repro"       # THMS reproduction (CP2)
OUTPUTS_FAIRNESS: Path = REPO / "outputs_fairness"  # new results of the fairness audit
DATA_RAW: Path = REPO / "data" / "raw"
DOCS: Path = REPO / "docs"


def ensure_kl_importable() -> None:
    """Put ``src/`` on ``sys.path`` (no-op if ``kl`` is already importable from an identical frozen tree)."""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


def repro_dir(mode: str = "full") -> Path:
    """``outputs_repro/<mode>`` (must exist: produced by experiments/thms_repro/run_stages.sh)."""
    if mode not in ("full", "quick"):
        raise ValueError(f"mode must be 'full' or 'quick', got {mode!r}")
    return OUTPUTS_REPRO / mode


def load_yaml(name: str) -> dict[str, Any]:
    """A root config file (``config.yaml``, ``config_phase3b.yaml``, ...), read without side effects."""
    with open(REPO / name, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
