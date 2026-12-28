#!/usr/bin/env python3
"""Encode a step-30 sequence set in key or hand mode and report vocabulary use (read-only; writes nothing).

    python experiments/encode_sequences.py [--mode full|quick] [--key-mode key|hand] [--sets human_test human_val ...]

Per set: sessions, keystrokes, share of keystrokes mapped to UNK, truncated sessions (> max_len keys), and the
QWERTY hand coverage (L / R / S / unknown) that hand mode relies on.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from adapters.thms import load_encoder, load_seqset  # noqa: E402
from core.keymap import add_key_mode_argument, encoder_for_mode, hand_coverage, seqset_for_mode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("full", "quick"), default="full")
    add_key_mode_argument(ap)
    ap.add_argument("--sets", nargs="+", default=["human_test"])
    args = ap.parse_args()
    enc = encoder_for_mode(args.key_mode, load_encoder(args.mode))
    out = {"key_mode": args.key_mode, "vocab_size": enc.vocab_size, "max_len": enc.max_len, "sets": {}}
    for stem in args.sets:
        s = load_seqset(args.mode, stem)
        sm = seqset_for_mode(args.key_mode, s)
        ids = enc.key_ids(sm.keycode)
        e = enc.encode(sm)
        out["sets"][stem] = {"n_sessions": int(s.n_sessions), "n_keystrokes": int(len(s.keycode)),
                             "unk_share": float(np.mean(ids == 1)), "n_truncated": int(e.n_truncated),
                             "hand_coverage": hand_coverage(s)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
