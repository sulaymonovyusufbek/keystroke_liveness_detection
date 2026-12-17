#!/usr/bin/env bash
# THMS reproduction driver (CP2). Runs the FROZEN scripts from the repro root (~/kl/thms_repro_root, whose outputs/ is a
# symlink to <repo>/outputs_repro), strictly one stage after another, with the reconstruction-mode guards
# (core/guards.py, injected via core/inject/sitecustomize.py).
#
#   usage: run_stages.sh [--quick] [--from STAGE] [--only STAGE]
#   launch so it survives a closed terminal:
#     nohup experiments/thms_repro/run_stages.sh > outputs_repro/logs/driver.log 2>&1 &
#
# Per stage: log  outputs_repro/logs/<mode>/<stage>.log, GNU time report <stage>.time, a line in status.tsv
# (start, end, seconds, exit code, peak system memory used, peak swap used, max single-process RSS).
# Memory watchdog: if MemAvailable drops below 10% of MemTotal the stage is stopped (exit 99) and the driver ends.
# No automatic restarts: a failed stage stops the driver.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="$HOME/kl/thms_repro_root"
PY="$REPO/.venv/bin/python"
MODE=full; Q=""; FROM=""; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) MODE=quick; Q="--quick" ;;
    --from) FROM="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac; shift
done
LOGDIR="$REPO/outputs_repro/logs/$MODE"; mkdir -p "$LOGDIR"
STATUS="$LOGDIR/status.tsv"
[ -f "$STATUS" ] || printf "stage\tstart\tend\tseconds\texit\tpeak_used_GiB\tpeak_swap_GiB\tmax_rss_GiB\tmem_total_GiB\n" > "$STATUS"
export KL_REPRO_GUARDS=1 KL_REPRO_ROOT="$ROOT" PYTHONPATH="$REPO/core/inject"
[ "$(readlink -f "$ROOT/outputs")" = "$REPO/outputs_repro" ] || { echo "repro root outputs is not outputs_repro"; exit 2; }

STAGES=(
  "p1_01|scripts/01_sample_and_parse.py $Q"
  "p1_02|scripts/02_clean_and_sessionize.py $Q"
  "p1_03|scripts/03_split_users.py $Q"
  "p1_04|scripts/04_extract_features.py $Q"
  "p1_05|scripts/05_select_hyperparams.py $Q"
  "p1_06|scripts/06_final_test.py $Q --allow-rerun"
  "p1_07|scripts/07_a1_sanity_check.py $Q"
  "p1_99|scripts/99_legacy_protocol.py $Q"
  "p2_10|scripts/10_fit_attackers.py $Q"
  "p2_11|scripts/11_generate_bots.py $Q"
  "p2_12|scripts/12_run_experiments.py $Q"
  "p2_13|scripts/13_report_phase2.py $Q"
  "p3a_20|scripts/20_run_diagnostics.py $Q"
  "p3a_21|scripts/21_report_diagnostics.py $Q"
  "p3b_30|scripts/30_build_sequences.py $Q"
  "p3b_e4|scripts/run_phase3b.py $Q --parts e4"
  "cp2_score|$REPO/experiments/thms_repro/cp2_score.py $Q --allow-rerun"
)

gib() { awk -v k="$1" 'BEGIN{printf "%.2f", k/1048576}'; }
meminfo() { awk -v f="$1" '$1==f":"{print $2}' /proc/meminfo; }

run_stage() {
  local name="$1" cmd="$2" log="$LOGDIR/$1.log" tfile="$LOGDIR/$1.time"
  local total; total=$(meminfo MemTotal)
  local start; start=$(date -Iseconds); local t0; t0=$(date +%s)
  echo "[driver $(date -Iseconds)] START $name: $cmd"
  ( cd "$ROOT" && exec setsid /usr/bin/time -v -o "$tfile" "$PY" $cmd ) > "$log" 2>&1 &
  local pid=$! peak_used=0 peak_swap=0 rc stopped=0
  while kill -0 "$pid" 2>/dev/null; do
    local avail swapused used
    avail=$(meminfo MemAvailable); swapused=$(( $(meminfo SwapTotal) - $(meminfo SwapFree) )); used=$(( total - avail ))
    [ "$used" -gt "$peak_used" ] && peak_used=$used
    [ "$swapused" -gt "$peak_swap" ] && peak_swap=$swapused
    if [ "$avail" -lt $(( total / 10 )) ]; then
      echo "[driver $(date -Iseconds)] MEMORY STOP $name: MemAvailable $(gib "$avail") GiB < 10% of $(gib "$total") GiB"
      pkill -TERM -s "$(ps -o sid= -p "$pid" | tr -d ' ')" 2>/dev/null; sleep 20
      pkill -KILL -s "$(ps -o sid= -p "$pid" | tr -d ' ')" 2>/dev/null; stopped=1
    fi
    sleep 5
  done
  wait "$pid"; rc=$?
  [ "$stopped" = 1 ] && rc=99
  local end; end=$(date -Iseconds); local secs=$(( $(date +%s) - t0 ))
  local rss; rss=$(awk -F': ' '/Maximum resident set size/{print $2}' "$tfile" 2>/dev/null); rss=${rss:-0}
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$start" "$end" "$secs" "$rc" "$(gib $peak_used)" "$(gib $peak_swap)" "$(gib $rss)" "$(gib $total)" >> "$STATUS"
  echo "[driver $(date -Iseconds)] END $name: exit $rc after ${secs}s; peak used $(gib $peak_used) GiB, swap $(gib $peak_swap) GiB, max RSS $(gib $rss) GiB"
  return "$rc"
}

started=0; [ -z "$FROM" ] && started=1
echo "[driver $(date -Iseconds)] mode $MODE; repo $REPO; root $ROOT; $(free -h | awk '/Mem:/{print "MemTotal "$2}')"
for s in "${STAGES[@]}"; do
  name="${s%%|*}"; cmd="${s#*|}"
  [ "$name" = "$FROM" ] && started=1
  [ "$started" = 1 ] || continue
  [ -n "$ONLY" ] && [ "$name" != "$ONLY" ] && continue
  if ! run_stage "$name" "$cmd"; then
    echo "[driver $(date -Iseconds)] STOPPED after failure of $name (no automatic restart)"; exit 1
  fi
done
echo "[driver $(date -Iseconds)] ALL STAGES DONE"
