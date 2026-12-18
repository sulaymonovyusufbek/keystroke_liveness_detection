#!/usr/bin/env bash
# Pre-push check for the PUBLIC GitHub repo: fails if anything that must stay local would be published.
#
#   usage: scripts/check_publishable.sh [base]        (base default: origin/main)
#
# Checks (a) every file tracked at HEAD and (b) every file ADDED by a commit in base..HEAD (history is published too,
# even if the file was deleted later). Forbidden: manuscript PDFs (any *.pdf, docs/manuscript/), data (data/, raw
# corpora, *.parquet, *.npz, *.csv.gz), weights / model files (*.pt, *.pth, *.ckpt, *.joblib, *.safetensors),
# reconstructed specs (*SPECS_RECONSTRUCTED*), lost-spec names, outputs_repro/, anything under outputs_fairness/ except
# the access ledgers (access.json, test_access.json, target_access.json), any *.md other than README.md,
# CHANGELOG_fairness.md and results/E1_SUMMARY.md, docs/E1_ANALYSIS_PLAN.md, docs/E3_E4_ANALYSIS_PLAN.md, results/E3_E4_SUMMARY.md, docs/DEVIATIONS_AND_ROBUSTNESS.md, docs/PAPER_METHODS_EXTRACT.md, deviations/CP11_two_way_bootstrap.md, and any file larger than 5 MB.
# Exit 0 = OK to push; exit 1 = forbidden files listed.
set -uo pipefail
cd "$(dirname "$0")/.."
BASE="${1:-origin/main}"
git rev-parse --verify -q "$BASE" > /dev/null || { echo "base $BASE not found"; exit 2; }

PATTERN='(\.pdf$|^docs/manuscript/|^data/|/raw/|\.parquet$|\.npz$|\.csv\.gz$|\.pt$|\.pth$|\.ckpt$|\.joblib$|\.safetensors$|SPECS_RECONSTRUCTED|PHASE[0-9A-Z]*_SPEC\.md$|PHASE3B_PREREGISTRATION\.md$|PROJECT_STATE\.md$|^outputs_repro/)'
MD_OK='^(README\.md|CHANGELOG_fairness\.md|results/E1_SUMMARY\.md|docs/E1_ANALYSIS_PLAN\.md|docs/E3_E4_ANALYSIS_PLAN\.md|results/E3_E4_SUMMARY\.md|docs/DEVIATIONS_AND_ROBUSTNESS\.md|docs/PAPER_METHODS_EXTRACT\.md|deviations/CP11_two_way_bootstrap\.md)$'

tracked=$(git ls-files)
added=$(git log --format= --name-only --diff-filter=A "$BASE"..HEAD | sort -u)
all=$(printf "%s\n%s\n" "$tracked" "$added" | sed '/^$/d' | sort -u)

fail=0
hits=$(printf "%s\n" "$all" | grep -E "$PATTERN")
mds=$(printf "%s\n" "$all" | grep -E '\.md$' | grep -Ev "$MD_OK")
fair=$(printf "%s\n" "$all" | grep -E '^outputs_fairness/' | grep -Ev '/(access|test_access|target_access)\.json$')
big=$(git ls-files -z | xargs -0 -I{} sh -c '[ -f "{}" ] && [ $(stat -c %s "{}") -gt 5242880 ] && echo "{}"')
for label in hits mds fair big; do
  v="${!label}"
  if [ -n "$v" ]; then
    fail=1
    echo "FORBIDDEN ($label):"; printf "  %s\n" $v
  fi
done
echo "checked: $(printf "%s\n" "$tracked" | wc -l) tracked files, $(printf "%s\n" "$added" | sed '/^$/d' | wc -l) files added in $BASE..HEAD"
[ "$fail" = 0 ] && echo "OK: nothing forbidden would be published" || echo "NOT OK: do not push"
exit "$fail"
