"""Reconstruction-mode freeze guards for THMS reproductions (fairness audit, approved by the user 2026-12-17).

The original spec files were lost (see docs/SPECS_RECONSTRUCTED.md). The frozen guards in ``kl.*`` hash them and
therefore cannot pass on any machine now. This module replaces exactly four checks, and only for those files:

    EXEMPTIONS (hard-coded; nothing else may be exempted):
      1. kl.phase3b.guard.verify_prereg          -> docs/PHASE3B_PREREGISTRATION.md
      2. kl.phase3c.guard.verify_phase3b (src)   -> docs/PHASE3B_PREREGISTRATION.md
      3. kl.phase4_guard.verify_phase3c (src)    -> docs/PHASE3C_SPEC.md
      4. kl.phase4_guard.verify_spec             -> docs/PHASE4_SPEC.md

Rules
* An exemption applies only while the file is ABSENT. If a file exists under a lost name it is hashed strictly
  (and will fail, since its content cannot match), so nothing can be "restored" by writing a new file there.
* Every other entry of every record is verified exactly as the frozen code does (same records, same frozen
  ``sha256_file`` / ``verify_files`` / record readers). Any other mismatch raises ``FrozenViolation``.
* Every use of an exemption appends one line to ``outputs_repro/GUARD_EXEMPTIONS.log``
  (timestamp, phase, check, file exempted, process, script).
* ``src/kl`` is never edited: :func:`install` replaces the four module attributes in memory, in the current process
  only. Child processes get it through ``core/inject/sitecustomize.py`` (enabled by ``KL_REPRO_GUARDS=1``).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXEMPTION_LOG = REPO / "outputs_repro" / "GUARD_EXEMPTIONS.log"

PREREG_3B = "docs/PHASE3B_PREREGISTRATION.md"
SPEC_3C = "docs/PHASE3C_SPEC.md"
SPEC_4 = "docs/PHASE4_SPEC.md"
#: (phase, frozen check, file) — the complete, fixed list
EXEMPTIONS: tuple[tuple[str, str, str], ...] = (
    ("3b", "kl.phase3b.guard.verify_prereg", PREREG_3B),
    ("3c", "kl.phase3c.guard.verify_phase3b:source_files", PREREG_3B),
    ("4", "kl.phase4_guard.verify_phase3c:source_files", SPEC_3C),
    ("4", "kl.phase4_guard.verify_spec", SPEC_4),
)

_INSTALLED = False


def _log(phase: str, check: str, file: str) -> None:
    EXEMPTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    script = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "-"
    line = (f"{_dt.datetime.now().isoformat(timespec='seconds')}\tphase={phase}\tcheck={check}\texempted={file}"
            f"\tpid={os.getpid()}\tscript={script}\n")
    with open(EXEMPTION_LOG, "a", encoding="utf-8") as fh:
        fh.write(line)


def _exempt(check: str, file: str, root: Path) -> bool:
    """True (and logged) iff (check, file) is one of the four exemptions AND the file is absent."""
    for phase, c, f in EXEMPTIONS:
        if c == check and f == file:
            if (root / file).exists():
                return False                     # present -> strict hash check (will fail)
            _log(phase, check, file)
            return True
    return False


def _verify_sources_except(check: str, expected: dict, root: Path) -> None:
    """Frozen ``verify_files`` on every entry except an absent, exempted lost spec file."""
    from kl.phase2.guard import verify_files
    verify_files({p: h for p, h in expected.items() if not _exempt(check, p, root)}, root)


def install() -> None:
    """Replace the four frozen checks in memory (idempotent). Must run before any frozen guard is called."""
    global _INSTALLED
    if _INSTALLED:
        return
    import kl.phase3b.guard as g3b
    import kl.phase3c.guard as g3c
    import kl.phase4_guard as g4
    from kl.config import ROOT
    from kl.phase2.guard import FrozenViolation, sha256_file

    if (REPO / "src" / "kl").resolve() == (ROOT / "src" / "kl").resolve():
        raise RuntimeError("reconstruction guards must not be installed for the repo itself; use the repro root")

    def verify_prereg(path: Path = g3b.PREREG_RECORD, root: Path = ROOT) -> dict:
        rec = g3b.read_prereg_record(path)
        for f, h in (("prereg_file", "prereg_sha256"), ("config_file", "config_sha256")):
            if f == "prereg_file" and _exempt("kl.phase3b.guard.verify_prereg", rec[f], root):
                continue
            if sha256_file(root / rec[f]) != rec[h]:
                raise FrozenViolation(f"pre-registered file {rec[f]} changed since {rec['recorded_at']}")
        return rec

    def verify_phase3b(st, record_path: Path = g3c.PHASE3B_RECORD, root: Path = ROOT) -> None:
        rec = json.loads(Path(record_path).read_text(encoding="utf-8"))
        _verify_sources_except("kl.phase3c.guard.verify_phase3b:source_files", rec["source_files"], root)
        mode = "quick" if st.quick else "full"
        bad = [p for p, h in rec["modes"][mode]["output_files"].items() if not (root / p).exists() or sha256_file(root / p) != h]
        if bad:
            raise FrozenViolation(f"frozen Phase 3b outputs changed: {bad[:10]}{' ...' if len(bad) > 10 else ''}")

    def verify_phase3c(st, record_path: Path = g4.PHASE3C_RECORD, root: Path = ROOT) -> None:
        rec = json.loads(record_path.read_text(encoding="utf-8"))
        _verify_sources_except("kl.phase4_guard.verify_phase3c:source_files", rec["source_files"], root)
        mode = "quick" if st.quick else "full"
        bad = [p for p, h in rec["modes"][mode]["output_files"].items() if sha256_file(root / p) != h]
        if bad:
            raise FrozenViolation(f"Phase 3c outputs changed ({mode}): {bad}")

    def verify_spec(path: Path = g4.PHASE4_RECORD, root: Path = ROOT) -> dict:
        rec = g4.read_record(path)
        if _exempt("kl.phase4_guard.verify_spec", rec["spec_file"], root):
            return rec
        got = sha256_file(root / rec["spec_file"])
        if got != rec["spec_sha256"]:
            raise FrozenViolation(f"{rec['spec_file']} changed since it was recorded ({got} != {rec['spec_sha256']})")
        return rec

    g3b.verify_prereg = verify_prereg
    g3c.verify_phase3b = verify_phase3b
    g4.verify_phase3c = verify_phase3c
    g4.verify_spec = verify_spec
    _INSTALLED = True


def verify_phase3b_inputs(st, names: list[str]) -> None:
    """Byte-check specific deterministic Phase 3b outputs (e.g. step-30 sequences) against the THMS freeze record.

    Used by wrappers that read step-30 outputs but not the retrained networks. Strict: any mismatch raises."""
    from kl.config import ROOT
    from kl.phase2.guard import FrozenViolation, sha256_file
    import kl.phase3c.guard as g3c
    rec = json.loads(g3c.PHASE3B_RECORD.read_text(encoding="utf-8"))
    mode = "quick" if st.quick else "full"
    outs = rec["modes"][mode]["output_files"]
    bad = []
    for n in names:
        p = f"outputs/{mode}/phase3b/{n}"
        if p not in outs:
            raise FrozenViolation(f"{p} is not in the Phase 3b freeze record")
        if not (ROOT / p).exists() or sha256_file(ROOT / p) != outs[p]:
            bad.append(p)
    if bad:
        raise FrozenViolation(f"Phase 3b step-30 outputs differ from the THMS record: {bad}")
    _verify_sources_except("kl.phase3c.guard.verify_phase3b:source_files", rec["source_files"], ROOT)


# ---- THMS freeze records as reference hashes for files in outputs_repro/ (used by adapters and regression tests) ----
_RECORD_FILES = ("phase2_frozen_hashes.json", "phase3a_frozen_hashes.json", "phase3b_frozen_hashes.json",
                 "phase3c_frozen_hashes.json")


def thms_record_hash(mode: str, rel: str) -> str | None:
    """SHA-256 the THMS freeze records hold for ``outputs/<mode>/<rel>`` (None if no record covers that file)."""
    docs = REPO / "docs"
    if rel in ("model/model.joblib", "model/thresholds.json"):
        rec = json.loads((docs / "phase1_frozen_hashes.json").read_text(encoding="utf-8"))["modes"][mode]
        return rec["model_joblib_sha256" if rel.endswith("joblib") else "thresholds_json_sha256"]
    key = f"outputs/{mode}/{rel}"
    for name in _RECORD_FILES:
        rec = json.loads((docs / name).read_text(encoding="utf-8"))
        h = rec.get("modes", {}).get(mode, {}).get("output_files", {}).get(key)
        if h:
            return h
    return None


class ReproMismatch(RuntimeError):
    """A reproduced artefact differs from the THMS freeze record."""


def verify_repro_file(mode: str, rel: str, required: bool = True) -> bool:
    """Check ``outputs_repro/<mode>/<rel>`` against the THMS record.

    Returns True if it matches; raises :class:`ReproMismatch` if it differs. If no record covers the file, returns
    False, or raises when ``required``."""
    import hashlib
    want = thms_record_hash(mode, rel)
    path = REPO / "outputs_repro" / mode / rel
    if want is None:
        if required:
            raise ReproMismatch(f"no THMS freeze record covers outputs/{mode}/{rel}")
        return False
    s = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            s.update(b)
    if s.hexdigest() != want:
        raise ReproMismatch(f"{path} differs from the THMS record of outputs/{mode}/{rel}")
    return True
