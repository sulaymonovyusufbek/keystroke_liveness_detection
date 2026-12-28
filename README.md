# Keystroke liveness detection: human typing vs. synthetic and replayed typing

Can a detector tell **a real person typing** from **typing that a program generated or replayed**, using only key
press and release times? This repository contains the complete, leak-free evaluation pipeline:
- the data preparation;
- six attackers, from simple Gaussian bots to replays of real recordings;
- six detectors: a one-class SVM, an Isolation Forest, a Random Forest, an autoregressive GRU density model, a
  supervised BiGRU and a key-pair lookup model;
- the diagnostics and the bootstrap confidence intervals.

The human data is the Aalto **136M Keystrokes** corpus (Dhakal et al., CHI 2018). The corpus is **not** included here,
see [Data](#data).

Everything is deterministic (one global seed, 42). Every design decision was written down
**before** it was run. Phases 3b and 4 were pre-registered by SHA-256 hash.

---

## Contents

| phase | what it does | scripts |
|---|---|---|
| 1 | Data sampling and cleaning, user-disjoint split, 23 session features, **D1** One-Class SVM trained on humans only, attack-free hyper-parameter selection, single test-split evaluation, sanity check vs. Gaussian bot A1, replica of the leaky "legacy" protocol | `scripts/01…07`, `99` |
| 2 | Attackers **A1–A5b** fitted on a disjoint attacker pool; detectors **D2** (Isolation Forest) and **D3** (Random Forest); experiments E1 open set, E2 cross-attack, E3 leave-one-attacker-out | `scripts/10…13` |
| 3a | Diagnostics: centrality, feature-group ablation, permutation importance, per-user consistency (ICC) | `scripts/20…21` |
| 3b | Sequence detectors **D4** (autoregressive GRU mixture density, humans only) and **D5** (supervised BiGRU), 3 seeds; E4–E6 | `scripts/30…33`, `run_phase3b.py` |
| 3c | Post-hoc artefact check of D4/D5 (keycode realism, key/timing swap, identical-key pairs, letters-only score) | `scripts/40…41` |
| 4 | User-cluster bootstrap CIs for all headline numbers, identical-key subset with CIs, new detector **D6** (key-pair timing lookup) | `scripts/phase4_run.py`, `phase4_report.py` |

**Attackers:**
- A1: independent Gaussian timings.
- A2: per-digraph empirical timings.
- A3: A2 plus a per-session speed factor.
- A4: A3 plus pauses, typos with Backspace corrections and Shift overlap.
- A5a: verbatim replay of a real recording.
- A5b: a real session's timing transplanted onto the target sentence.

---

## What is in this repository and what is not

| included | not included (regenerate with the pipeline) |
|---|---|
| all source code (`src/kl/`), scripts, tests, configs | the Aalto corpus (`data/`, 18 GB; licence, see below) |
| freeze records and hash files (`docs/`) | keystroke / session / feature parquet files (derived from the corpus) |
| result tables, figures and small JSON files under `outputs/` | encoded keystroke sequences (`outputs/*/phase3b/interim/*.npz`, raw corpus timings) |
| | model weights (`*.pt`, `*.joblib`), per-session score files (`*.npz`), logs |
| | Markdown specs, notes and reports (`*.md`, kept private) |

Because the bulky files are not published, the **freeze guards** (which hash every output file) fail on a fresh clone
until you have rerun the pipeline. On a fresh clone `pytest` gives 135 passed, 6 skipped: the 6 tests that read
saved scores or model weights skip until those files exist.

---

## Setup

Tested with Python 3.11.16, PyTorch 2.11.0 + CUDA 12.8, on Ubuntu 26.04 with an NVIDIA RTX 3050 Laptop GPU (6 GB),
12 CPU cores and 14 GB RAM. Exact versions: `docs/environment/requirements-lock.txt`, `docs/environment/environment.txt`.

```bash
git clone https://github.com/sulaymonovyusufbek/keystroke_liveness_detection.git
cd keystroke_liveness_detection
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r docs/environment/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
#   (or the minimum versions: python -m pip install -r requirements.txt)
pytest -q                     # unit tests on synthetic data; no dataset needed
```

Phases 1–3a and 4 run on the CPU. Phase 3b (training D4/D5) needs a CUDA GPU in practice; it also runs on the CPU, but
much more slowly.

## Data

1. Download the **136M Keystrokes** dataset from Aalto University (<https://userinterfaces.aalto.fi/136Mkeystrokes/>).
   It is free for **non-commercial** research; cite Dhakal et al. (2018), see below.
2. Unpack it so that the participant files are at `data/raw/files/`. You should have 168,593 `*_keystrokes.txt` files
   plus `metadata_participants.txt` and `readme.txt`.
3. Optional check: `sha256sum data/raw/files/metadata_participants.txt` should be
   `3ba22e2c23dbcbb5645197b9dd68c17e9ef68a1be7170e1bc1f0cd869a68ac6d` (`docs/environment/dataset.txt`).

Traps in the corpus, all of which the code handles:
- The files are latin-1, not UTF-8.
- Fields are unquoted, so quotes inside sentences are literal (`quoting=3`).
- `LETTER` is unreliable for special keys. Keys are identified by `KEYCODE`: 8/46 are corrections, 16 is Shift.
- The metadata layout column is `LAYOUT`, and the keyboard types are `full`, `laptop`, `small` and `on-screen`.

## Reproducing the results

Every script takes `--quick` for a smoke run on 2,000 users (outputs in `outputs/quick/`). Without it, the full run
on 20,000 users writes to `outputs/full/`. Run the quick mode first; it takes a few minutes per phase.

```bash
source .venv/bin/activate

# Phase 1 (CPU, ~10 min full)
for s in 01_sample_and_parse 02_clean_and_sessionize 03_split_users 04_extract_features \
         05_select_hyperparams 06_final_test 07_a1_sanity_check 99_legacy_protocol; do
  python scripts/$s.py            # add --quick for the smoke run
done

# Phase 2 (CPU, ~5 min full)
python scripts/10_fit_attackers.py && python scripts/11_generate_bots.py \
  && python scripts/12_run_experiments.py && python scripts/13_report_phase2.py

# Phase 3a (CPU)
python scripts/20_run_diagnostics.py && python scripts/21_report_diagnostics.py

# Phase 3b (GPU, ~3 h full on an RTX 3050; 39 models)
python scripts/30_build_sequences.py
nohup python scripts/run_phase3b.py > outputs/full/phase3b/launcher.out 2>&1 &
#   always use the launcher: it runs D4 (E4), D5 (E5, E6) and the report strictly in sequence,
#   holds locks, skips finished runs and refuses to touch the test split twice

# Phase 3c (GPU, ~4 min full)
python scripts/40_run_phase3c.py && python scripts/41_report_phase3c.py

# Phase 4 (CPU + a short GPU check, ~6 min full)
python scripts/phase4_run.py && python scripts/phase4_report.py
```

Notes:
- **One test-split use per model.** `06_final_test.py` and the Phase 3b training scripts refuse a second evaluation of
  the test split (`--allow-rerun` overrides; use it only for a fresh reproduction). `phase4_run.py` keeps its own
  ledger for D6.
- **Freeze guards.** Each phase checks, by SHA-256, that the sources, configs and outputs of the earlier phases are
  unchanged (`docs/phase*_frozen_hashes.json`, `docs/phase3b_prereg_hash.txt`, `docs/phase4_prereg_hash.txt`).
  - In your own reproduction the recorded **output** hashes describe the original run. Model training and attacker
    generation are seeded and deterministic, so a match is expected where the computation is deterministic, and the
    guards tell you where it is not (e.g. a different GPU or library version).
  - If you change code or configs on purpose, the guards will stop you. That is their job: record new hashes for your
    own variant.
- **Expected numbers** for comparison: for example, D4-primary accepts 0.6% [0.5, 0.6] of A2 bots at τ10, and D1
  accepts 5.8% [5.6, 6.0] of A1 bots.

## Repository layout

```
config.yaml, config_phase2.yaml, config_phase3a.yaml, config_phase3b.yaml   # all tunables (Phase 1 config is hashed)
src/kl/            io_aalto, sessions, split, features, model, selection, evaluate, report, config   (Phase 1)
src/kl/attacks/    A1–A5b generators + attacker-pool statistics                                    (Phase 2)
src/kl/phase2/ phase3a/ phase3b/ phase3c/   per-phase logic, evaluation, reports, freeze guards
src/kl/phase4_{guard,bootstrap,d6}.py       Phase 4
scripts/           thin command-line wrappers, numbered in run order
tests/             pytest suite (synthetic data; tests needing saved outputs skip when they are absent)
docs/              freeze records and hash files
outputs/full/      result tables and figures of the full run (bulky files not published)
outputs/quick/     the same for the 2,000-user smoke run
outputs/phase4/    Phase 4 tables
```

## Protocol in brief

- **User-disjoint split:** 60 / 15 / 15 / 10% of users go to train / validation / test / attacker pool. No person
  appears in two splits.
- **Attack-free model selection:**
  - Thresholds τ5 / τ10 are set on validation humans only, so that 5% / 10% of them are rejected.
  - No attack data is used to select or threshold the one-class detectors; the code raises an error if it is given
    any.
- **Attackers** are fitted only on attacker-pool users and fixed before any detector is run.
- **Metrics:**
  - APCER = attacks accepted.
  - BPCER = humans rejected.
  - ROC-AUC with humans as the positive class.
  - 95% CIs from a 1,000-replicate test-user cluster bootstrap (seed 42); each user carries their sessions and the
    bots matched to them.
- **Disclosures:**
  - Phase 1's selection rule was revised twice after quick-mode runs. Revision 2 was made with post-hoc A1 results
    known.
  - Phase 3c is post hoc.
  - D6 was pre-registered but designed after the main evaluation.

## Fairness audit (neuroQWERTY, Tappy)

The fairness audit (branch `fairness-audit`, tag `v4.1-paper`) asks whether the frozen detectors reject real
people with Parkinson's disease (PD) more often than controls. It reuses the frozen Phase 1–4 pipeline unchanged.
The new code is in `experiments/`, `core/`, `adapters/` and `tests_fairness/`, and the outputs go to
`outputs_fairness/` (not published, see below).

**What the experiments do**
- **Reproduction (CP2):** the frozen pipeline is re-run from a clean copy, and its detectors are checked against the
  frozen results.
- **New detector variant D4-hand (CP5):** D4 with hand labels (left / right / space) instead of key codes, so that it
  can score Tappy, which records hands only.
- **Common windows (CP4, CP6):** neuroQWERTY and Tappy are converted to one schema and cut into windows of exactly
  L = 10 / 15 / 25 / 47 keys. Thresholds τ5 / τ10 are set per L on Aalto validation windows. A clock-resolution
  check covers coarse 15.625 ms timers.
- **E1, false rejection by group:** user-averaged window false-rejection rate (FRR) of PD vs control users
  (neuroQWERTY, Tappy) and of older vs younger Aalto users. It also reports FRR vs UPDRS-III, a
  difference-in-differences test, and a decision rule based on 5 windows per user.
- **E3, security–fairness trade-off:** how far τ5 must be loosened until PD users are rejected no more often than
  controls, and how many bots are then accepted. The bots are the frozen A4 and a new mimicry bot A6, fitted on PD
  users' timing statistics.
- **E4, mitigations:** per-user calibration, population-specific thresholds and multi-window decisions. Each is
  measured by both FRR and bot acceptance.
- **Robustness, added after the results and labelled as such:** user-weighted calibration, 20,000-replicate and BCa
  intervals, and permutation tests (CP10), plus a two-way cluster bootstrap for bot acceptance (CP11).

**Download the PhysioNet datasets** (both are free, ODC-By 1.0):

```bash
python -I scripts/download_datasets.py            # neuroQWERTY (nqmitcsxpd 1.0.0) and Tappy (tappy 1.0.0)
```

The script downloads <https://physionet.org/content/nqmitcsxpd/1.0.0/> and
<https://physionet.org/content/tappy/1.0.0/> into `~/kl/data/raw/<name>/`. It checks every file against PhysioNet's
`SHA256SUMS.txt`, extracts the zip archives, and links them as `data/raw/nqmitcsxpd` and `data/raw/tappy`. The Aalto
corpus is also needed, see [Data](#data).

**Reproduction order** (`--mode quick` gives a smoke run; the scoring scripts refuse to score a held-out set twice,
and `--allow-rerun` overrides this only for a fresh reproduction):

```bash
# 0. reproduce the frozen pipeline in a separate root: ~/kl/thms_repro_root = git archive of the frozen
#    baseline commit fba4287, with its outputs/ linked to <repo>/outputs_repro/
nohup experiments/thms_repro/run_stages.sh > outputs_repro/logs/driver.log 2>&1 &   # Phases 1-4 + CP2 check
# 1. datasets in the common schema (CP4) and D4-hand (CP5, GPU)
python scripts/cp4_build_datasets.py
nohup experiments/run_d4_hand.sh > outputs_fairness/logs/run_d4_hand_full.driver.log 2>&1 &   # train + cp5_report
# 2. windows, thresholds, timing resolution (CP6)
python experiments/cp6_timing_resolution.py && python experiments/cp6_setup.py
# 3. E1
python experiments/e1_score_targets.py && python experiments/e1_analysis.py && python experiments/e1_tappy_age_check.py
# 4. E3 / E4 (+ exploratory X1 / X2)
python experiments/e3e4_score.py && python experiments/e3e4_analysis.py && python experiments/e3e4_exploratory.py
# 5. robustness (CP10, CP11)
python experiments/cp10_a6_describe.py && python experiments/cp10_robustness.py
python experiments/cp11_two_way.py
# 6. figures, tables and methods notes (written to results/paper/, local only)
python experiments/cp9_paper_package.py && python experiments/cp11_table_s2.py
pytest -q tests_fairness
```

**Pre-specified plans, hash records and deviation notes**
- **Plans and deviation notes are not in this repository** (like every Markdown file except this README). The plans
  are `docs/E1_ANALYSIS_PLAN.md` and `docs/E3_E4_ANALYSIS_PLAN.md`; the deviation notes are
  `docs/DEVIATIONS_AND_ROBUSTNESS.md` (CP10) and `deviations/CP11_two_way_bootstrap.md` (CP11). Each was fixed
  before the data or analysis it covers.
- **Their SHA-256 hashes are in the code.** The scoring and analysis scripts (`e1_*`, `e3e4_*`, `cp10_*`,
  `cp11_two_way.py`) re-check the hash before running and stop if the file is missing or different. To re-run them,
  place the exact files at those paths.
- **The two deviation notes** are included in the derived-outputs archive on Zenodo.
- **Single-use access ledgers:** `outputs_fairness/**/test_access.json`, `target_access.json` and `access.json`.
  They record when each held-out set was scored and the SHA-256 of the plan in force.
- **Freeze records of the baseline pipeline:** `docs/*_frozen_hashes.json` and `docs/*_prereg_hash.txt`.

**Licence**
- **Code:** MIT, see `LICENSE`.
- **Derived outputs** (window-level scores, thresholds, result tables, figures and notes): published on Zenodo under
  CC BY-NC 4.0. The Aalto corpus may be used only for non-commercial research, with attribution, so the derived
  data carry the same restriction.
- **Not published:** raw keystroke data, anything that rebuilds keystrokes, model weights, and participant metadata
  (UPDRS-III, age). Get these from the original datasets.
- **Zenodo DOI:** to be added.

## Citation and licence

The code in this repository is released under the MIT licence (`LICENSE`).

If you use the data, cite:

> Vivek Dhakal, Anna Maria Feit, Per Ola Kristensson, and Antti Oulasvirta. 2018. Observations on Typing from
> 136 Million Keystrokes. In *Proceedings of the 2018 CHI Conference on Human Factors in Computing Systems (CHI '18)*.
> ACM. https://doi.org/10.1145/3173574.3174220

The corpus is distributed by Aalto University for **non-commercial** use only; this repository does not redistribute
it or any keystroke sequences derived from it.
