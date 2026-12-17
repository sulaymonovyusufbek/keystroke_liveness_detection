"""The frozen THMS detectors behind one interface, loaded from the reproduction in ``outputs_repro/<mode>/``.

Every adapter returns scores with the THMS convention "higher = more human" and carries the frozen validation-human
thresholds ``tau5`` / ``tau10`` (rejected iff ``score < tau``). Only frozen ``kl`` code does the work:

    D1   kl.phase2.detectors.d1_from_model(LivenessModel)       input: Phase 1 feature frame
    D4   kl.phase3b.nets.D4Model + d4_session_scores            input: SeqSet (score = -mean step NLL)
    D6   kl.phase4_d6.D6Model (refit, deterministic)            input: SeqSet (score = -mean step NLL)

Every artefact read from ``outputs_repro`` is first checked against the THMS freeze records
(:func:`core.guards.verify_repro_file`); hand-mode models (CP5) have no THMS record and are checked against their own
SHA-256 sidecar instead.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.guards import verify_repro_file
from core.keymap import check_mode, encoder_for_mode, seqset_for_mode
from core.paths import OUTPUTS_FAIRNESS, ensure_kl_importable, load_yaml, repro_dir

ensure_kl_importable()
from kl.phase3b.runner import load_scores, score_path  # noqa: E402
from kl.phase3b.sequences import Encoder, SeqSet  # noqa: E402

D4_VARIANTS = ("D4", "D4-nokey", "D4-20k")
D6_VARIANTS = ("gauss", "hist", "gauss-speed")


def thresholds_from_val(val_human_scores: np.ndarray) -> dict[str, float]:
    """Frozen Phase 4 rule: tau5 / tau10 = 5 % / 10 % BPCER on validation humans."""
    from kl.phase4_bootstrap import thresholds
    return thresholds(np.asarray(val_human_scores, dtype="float64"))


def load_encoder(mode: str = "full", verify: bool = True) -> Encoder:
    """The frozen Phase 3b encoder (step 30)."""
    rel = "phase3b/interim/encoder.json"
    if verify:
        verify_repro_file(mode, rel)
    return Encoder.from_json(json.loads((repro_dir(mode) / rel).read_text(encoding="utf-8")))


def load_seqset(mode: str, stem: str, verify: bool = True) -> SeqSet:
    """A step-30 sequence set, e.g. ``human_test``, ``human_val``, ``bot_A2_test``."""
    rel = f"phase3b/interim/{stem}.npz"
    if verify:
        verify_repro_file(mode, rel)
    return SeqSet.load(repro_dir(mode) / rel)


@dataclass
class D1Adapter:
    """Frozen One-Class SVM (never refitted)."""

    detector: Any
    name: str = "D1"

    @classmethod
    def from_repro(cls, mode: str = "full", verify: bool = True) -> "D1Adapter":
        from kl.model import LivenessModel
        from kl.phase2.detectors import d1_from_model
        if verify:
            verify_repro_file(mode, "model/model.joblib")
            verify_repro_file(mode, "model/thresholds.json")
        return cls(d1_from_model(LivenessModel.load(repro_dir(mode) / "model")))

    @property
    def thresholds(self) -> dict[str, float]:
        return dict(self.detector.thresholds)

    def score_features(self, features) -> np.ndarray:
        """Scores of a Phase 1 feature frame (``kl.features`` columns)."""
        return np.asarray(self.detector.score(features), dtype="float64")


@dataclass
class D4Adapter:
    """One trained D4 network (one variant, one seed, one key mode)."""

    variant: str
    seed: int
    key_mode: str
    encoder: Encoder
    model: Any
    device: Any
    thresholds: dict[str, float] = field(default_factory=dict)
    eval_batch_size: int = 1024

    @property
    def name(self) -> str:
        return f"{self.variant}{'' if self.key_mode == 'key' else '-hand'}/seed{self.seed}"

    @classmethod
    def from_repro(cls, variant: str = "D4", seed: int = 42, mode: str = "full", key_mode: str = "key",
                   device: str | None = None, verify: bool = True) -> "D4Adapter":
        import torch
        from kl.phase3b import nets
        check_mode(key_mode)
        if variant not in D4_VARIANTS:
            raise ValueError(f"unknown D4 variant {variant!r}")
        p3 = load_yaml("config_phase3b.yaml")
        mc, vcfg = p3["model"], p3["d4_variants"][variant]
        key_enc = load_encoder(mode, verify)
        enc = encoder_for_mode(key_mode, key_enc)
        if key_mode == "key":
            weights = repro_dir(mode) / "phase3b" / "models" / f"{variant}_seed{seed}.pt"
            scores = score_path(repro_dir(mode) / "phase3b", f"{variant}/seed{seed}")
            if verify:
                verify_repro_file(mode, f"phase3b/models/{weights.name}")
                verify_repro_file(mode, f"phase3b/scores/{scores.name}")
        else:   # hand-mode models are trained in CP5 (no THMS record): check their own SHA-256 sidecar
            base = OUTPUTS_FAIRNESS / mode / "d4_hand"
            weights, scores = base / "models" / f"{variant}-hand_seed{seed}.pt", base / "scores" / f"{variant}-hand_seed{seed}.npz"
            if not weights.exists():
                raise FileNotFoundError(f"no hand-mode model {weights} (trained in CP5)")
            if verify:
                for f in (weights, scores):
                    _check_sidecar(f)
        dev = torch.device(device) if device else nets.pick_device()
        model = nets.D4Model(enc.vocab_size, int(mc["embedding_dim"]), int(mc["hidden"]), int(mc["num_layers"]), float(mc["dropout"]),
                             int(mc["mixture_components"]), float(mc["sigma_floor"]), bool(vcfg["use_keys"]))
        model.load_state_dict(torch.load(weights, map_location=dev, weights_only=True))
        model.to(dev).eval()
        z = load_scores(scores)
        taus = {"tau5": float(z["tau5_primary"]), "tau10": float(z["tau10_primary"])}
        return cls(variant, seed, key_mode, enc, model, dev, taus, int(p3["training"]["eval_batch_size"]))

    def nll(self, s: SeqSet, hands: np.ndarray | None = None) -> np.ndarray:
        """Mean per-step NLL of every session (lower = more human-like)."""
        from kl.phase3b import nets
        return nets.d4_session_scores(self.model, self.encoder.encode(seqset_for_mode(self.key_mode, s, hands)),
                                      self.eval_batch_size, self.device)

    def score(self, s: SeqSet, hands: np.ndarray | None = None) -> np.ndarray:
        """THMS score (higher = more human) = -mean NLL."""
        return -self.nll(s, hands)


@dataclass
class D6Adapter:
    """D6 key-pair lookup model, refitted deterministically on the training humans (frozen code; THMS Phase 4)."""

    variant: str
    key_mode: str
    encoder: Encoder
    model: Any
    thresholds: dict[str, float]

    @property
    def name(self) -> str:
        return f"D6-{self.variant}{'' if self.key_mode == 'key' else '-hand'}"

    @classmethod
    def fit_on_repro(cls, variant: str = "gauss", mode: str = "full", key_mode: str = "key", verify: bool = True) -> "D6Adapter":
        from kl.phase4_d6 import D6Model, assert_train_only, steps_from_seqset
        check_mode(key_mode)
        if variant not in D6_VARIANTS:
            raise ValueError(f"unknown D6 variant {variant!r}")
        enc = encoder_for_mode(key_mode, load_encoder(mode, verify))
        tr, val = load_seqset(mode, "human_train_all", verify), load_seqset(mode, "human_val", verify)
        if tr.kind != "human" or tr.split != "train":
            raise AssertionError("D6 must be fitted on training humans")
        manifest = json.loads((repro_dir(mode) / "results" / "split_manifest.json").read_text())
        others = [u for sp in ("val", "test", "attacker_pool") for u in manifest["users"][sp]]
        assert_train_only(np.unique(tr.user_ids), manifest["users"]["train"], others)
        model = D6Model.fit(steps_from_seqset(seqset_for_mode(key_mode, tr), enc), enc.vocab_size)
        val_scores = -model.session_scores(steps_from_seqset(seqset_for_mode(key_mode, val), enc), variant)
        return cls(variant, key_mode, enc, model, thresholds_from_val(val_scores))

    def score(self, s: SeqSet, hands: np.ndarray | None = None) -> np.ndarray:
        """THMS score (higher = more human)."""
        from kl.phase4_d6 import steps_from_seqset
        return -self.model.session_scores(steps_from_seqset(seqset_for_mode(self.key_mode, s, hands), self.encoder), self.variant)


def _check_sidecar(path: Path) -> None:
    """``<file>.sha256`` must hold the file's SHA-256 (written when the file was created)."""
    side = path.with_name(path.name + ".sha256")
    if not side.exists():
        raise FileNotFoundError(f"missing checksum {side}")
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if side.read_text().split()[0] != got:
        raise RuntimeError(f"{path} does not match {side}")
