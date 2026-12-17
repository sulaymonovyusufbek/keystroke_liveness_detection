"""Key modes for the sequence detectors: ``key`` (frozen THMS: JS keycode identity) and ``hand`` (L / R / S only).

Hand mode exists because some datasets (Tappy) record only which hand pressed a key, and to test how much of D4's
power comes from fine key identity. It reuses the FROZEN encoder, D4 network and D6 code unchanged:

* every keystroke gets a pseudo-keycode: L -> 1001, R -> 1002, S -> 1003, unknown -> 1000;
* :func:`hand_encoder` is a frozen-class :class:`kl.phase3b.sequences.Encoder` whose vocabulary is exactly
  {1001, 1002, 1003} (ids 2, 3, 4; PAD = 0, UNK = 1, so ``vocab_size`` = 5) and whose time standardisation and
  ``max_len`` are copied from the frozen key-mode encoder (same Aalto training humans, same timing inputs).

QWERTY map (standard touch-typing assignment; JS keycodes as recorded by the Aalto corpus):
    L: ` 1 2 3 4 5  Q W E R T  A S D F G  Z X C V B, Tab, CapsLock, Esc
    R: 6 7 8 9 0 - =  Y U I O P [ ] \\  H J K L ; '  N M , . /, Enter, Backspace, Delete, arrows, Home/End/PgUp/PgDn, Insert
    S: space (32)
    unknown (-> UNK): Shift (16), Ctrl (17), Alt (18), Meta (91/92/93), anything else: these are pressed with either
    hand and the corpus does not say which (Aalto has one keycode for both Shift keys).
ASSUMPTIONS: the digit split 5|6 and B on the left hand follow the most common touch-typing chart; typists vary.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Sequence

import numpy as np

KEY_MODES: tuple[str, ...] = ("key", "hand")
HAND_PSEUDO: dict[str, int] = {"L": 1001, "R": 1002, "S": 1003}
UNKNOWN_PSEUDO: int = 1000


def _codes(chars: str) -> list[int]:
    return [ord(c) for c in chars]


_LEFT = (_codes("12345QWERTASDFGZXCVB")
         + [192,            # ` (backquote)
            9, 20, 27])     # Tab, CapsLock, Esc
_RIGHT = (_codes("67890YUIOPHJKLNM")
          + [189, 173,      # -  (Chrome / Firefox)
             187, 61,       # =  (Chrome / Firefox)
             219, 221, 220,  # [ ] \
             186, 59,       # ;  (Chrome / Firefox)
             222,           # '
             188, 190, 191,  # , . /
             13, 8, 46,     # Enter, Backspace, Delete
             37, 38, 39, 40,  # arrows
             33, 34, 35, 36, 45])  # PgUp, PgDn, End, Home, Insert
_SPACE = [32]

QWERTY_HAND: dict[int, str] = {**{k: "L" for k in _LEFT}, **{k: "R" for k in _RIGHT}, **{k: "S" for k in _SPACE}}


def hand_of_keycode(keycode: Sequence[int] | np.ndarray) -> np.ndarray:
    """"L" / "R" / "S" per keycode, None where the hand is unknown (object array)."""
    kc = np.asarray(keycode, dtype="int64")
    return np.array([QWERTY_HAND.get(int(k)) for k in kc], dtype=object)


def hand_pseudo_codes(hands: Sequence[str | None] | np.ndarray) -> np.ndarray:
    """Pseudo-keycodes (int32) for hand labels; None / anything else -> UNKNOWN_PSEUDO."""
    return np.array([HAND_PSEUDO.get(h, UNKNOWN_PSEUDO) if isinstance(h, str) else UNKNOWN_PSEUDO for h in hands], dtype="int32")


def hand_encoder(key_encoder):
    """Hand-mode encoder: vocabulary {L, R, S}, timing standardisation and max_len of the frozen ``key_encoder``."""
    from core.paths import ensure_kl_importable
    ensure_kl_importable()
    from kl.phase3b.sequences import Encoder
    info = {"key_mode": "hand", "pseudo_codes": dict(HAND_PSEUDO), "unknown_pseudo": UNKNOWN_PSEUDO,
            "timing_and_max_len_from": "frozen Phase 3b key-mode encoder"}
    return Encoder(np.array(sorted(HAND_PSEUDO.values()), dtype="int64"), key_encoder.mu_h, key_encoder.sd_h,
                   key_encoder.mu_p, key_encoder.sd_p, key_encoder.max_len, info)


def encoder_for_mode(mode: str, key_encoder):
    """The encoder to use for ``mode`` ("key": the frozen encoder itself)."""
    check_mode(mode)
    return key_encoder if mode == "key" else hand_encoder(key_encoder)


def seqset_for_mode(mode: str, s, hands: np.ndarray | None = None):
    """``s`` unchanged in key mode; in hand mode a copy whose keycodes are hand pseudo-codes.

    ``hands`` (flat, SeqSet order): the dataset's own hand labels (Tappy); where they are None the QWERTY map of the
    keycode is used. Without ``hands`` the QWERTY map is used for every keystroke."""
    check_mode(mode)
    if mode == "key":
        return s
    h = hand_of_keycode(s.keycode)
    if hands is not None:
        hands = np.asarray(hands, dtype=object)
        if len(hands) != len(s.keycode):
            raise ValueError(f"hands has {len(hands)} entries, the SeqSet {len(s.keycode)} keystrokes")
        h = np.where(np.array([x is not None for x in hands]), hands, h)
    return replace(s, keycode=hand_pseudo_codes(h), name=f"{s.name}[hand]")


def hand_coverage(s) -> dict[str, float]:
    """Share of keystrokes mapped to L, R, S and unknown by the QWERTY map."""
    h = hand_of_keycode(s.keycode)
    n = max(len(h), 1)
    out = {k: float(np.sum(h == k)) / n for k in ("L", "R", "S")}
    out["unknown"] = float(np.sum([x is None for x in h])) / n
    return out


def check_mode(mode: str) -> None:
    if mode not in KEY_MODES:
        raise ValueError(f"key mode must be one of {KEY_MODES}, got {mode!r}")


def add_key_mode_argument(parser: argparse.ArgumentParser, default: str = "key") -> None:
    """``--key-mode {key,hand}`` for every CLI of the wrapper layer."""
    parser.add_argument("--key-mode", choices=KEY_MODES, default=default,
                        help="key: JS keycode identity (frozen THMS D4/D6); hand: QWERTY L/R/S map (core/keymap.py)")
