"""Installs the reconstruction-mode guards (core/guards.py) in every Python process of a THMS reproduction.

Active only when KL_REPRO_GUARDS=1 and KL_REPRO_ROOT points at the repro root (set by scripts/repro/run_stage.sh).
It imports ``kl`` from the repro root (the same files the frozen scripts put first on sys.path) and patches the four
exempted checks before any frozen script runs. Without the variables this file does nothing.
"""
import os
import sys

if os.environ.get("KL_REPRO_GUARDS") == "1":
    _root = os.environ["KL_REPRO_ROOT"]
    _repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(_root, "src"))
    sys.path.append(_repo)
    from core.guards import install as _install
    _install()
    sys.path.remove(os.path.join(_root, "src"))   # the frozen script re-inserts it itself
