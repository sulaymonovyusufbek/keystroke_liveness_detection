"""CP12 shared helpers: deviation-note hash check, output folders, labels (deviations/CP12_robustness.md, local only)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.paths import OUTPUTS_FAIRNESS  # noqa: E402

NOTE = REPO / "deviations" / "CP12_robustness.md"
NOTE_SHA_FILE = REPO / "deviations" / "CP12_robustness.sha256"
LABEL_C = "CP12 robustness, extended training"
LABEL_D = "CP12 exploratory, A6-T"


def note_sha() -> str:
    """SHA-256 recorded in the tracked sidecar; the local note must match it (raises SystemExit otherwise)."""
    rec = NOTE_SHA_FILE.read_text().split()[0]
    if not NOTE.exists():
        raise SystemExit(f"{NOTE.relative_to(REPO)} is missing (local-only file; its SHA-256 is {rec})")
    got = hashlib.sha256(NOTE.read_bytes()).hexdigest()
    if got != rec:
        raise SystemExit(f"{NOTE.relative_to(REPO)} does not match its recorded SHA-256 ({got} != {rec})")
    return rec


def out_dirs(mode: str = "full") -> tuple[Path, Path]:
    """(outputs_fairness/<mode>/cp12, results/paper/cp12), created if needed."""
    o, p = OUTPUTS_FAIRNESS / mode / "cp12", REPO / "results" / "paper" / "cp12"
    o.mkdir(parents=True, exist_ok=True)
    p.mkdir(parents=True, exist_ok=True)
    return o, p


def sidecar(path: Path) -> str:
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_name(path.name + ".sha256").write_text(f"{h}  {path.name}\n")
    return h
