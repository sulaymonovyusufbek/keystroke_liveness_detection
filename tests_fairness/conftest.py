"""Fairness-audit tests (run with: pytest tests_fairness). The frozen THMS suite in tests/ is not touched."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
