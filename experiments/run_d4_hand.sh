#!/usr/bin/env bash
# CP5 driver: train D4-hand (experiments/train_d4_hand.py), then the CP5 AUC report, in the background.
#
#   nohup experiments/run_d4_hand.sh [--quick] > outputs_fairness/logs/run_d4_hand_<mode>.driver.log 2>&1 &
#
# Per stage: log outputs_fairness/logs/<mode>/<stage>.log, GNU time report <stage>.time, a line in status.tsv
# (start, end, seconds, exit code, peak system memory used, peak swap, max RSS). Memory watchdog as in CP2: the stage
# is stopped (exit 99) if MemAvailable drops below 10 % of MemTotal. A failed stage stops the driver; no restarts.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="$REPO/.venv/bin/python"
MODE=full; Q="--mode full"
[ "${1:-}" = "--quick" ] && { MODE=quick; Q="--mode quick"; }
LOGDIR="$REPO/outputs_fairness/logs/$MODE"; mkdir -p "$LOGDIR"
STATUS="$LOGDIR/status.tsv"
[ -f "$STATUS" ] || printf "stage\tstart\tend\tseconds\texit\tpeak_used_GiB\tpeak_swap_GiB\tmax_rss_GiB\n" > "$STATUS"
cd "$REPO"

meminfo() { awk '/^MemTotal/{t=$2}/^MemAvailable/{a=$2}/^SwapTotal/{st=$2}/^SwapFree/{sf=$2}END{print t, a, st-sf}' /proc/meminfo; }

run_stage() {
  local name="$1"; shift
  local start; start=$(date +%s)
  echo "$(date '+%F %T') start $name: $*"
  /usr/bin/time -f "%e s elapsed, max RSS %M KB" -o "$LOGDIR/$name.time" "$PY" "$@" > "$LOGDIR/$name.log" 2>&1 &
  local pid=$! peak=0 pswap=0 rc
  while kill -0 "$pid" 2>/dev/null; do
    read -r tot avail swap < <(meminfo)
    local used=$((tot - avail)); [ "$used" -gt "$peak" ] && peak=$used; [ "$swap" -gt "$pswap" ] && pswap=$swap
    if [ "$avail" -lt $((tot / 10)) ]; then echo "MemAvailable < 10%: stopping $name"; pkill -P "$pid"; kill "$pid"; wait "$pid"; rc=99; break; fi
    sleep 5
  done
  [ -z "${rc:-}" ] && { wait "$pid"; rc=$?; }
  local end; end=$(date +%s)
  local rss; rss=$(grep -o 'max RSS [0-9]*' "$LOGDIR/$name.time" 2>/dev/null | awk '{print $3}')
  printf "%s\t%s\t%s\t%s\t%s\t%.2f\t%.2f\t%.2f\n" "$name" "$(date -d @"$start" '+%F %T')" "$(date -d @"$end" '+%F %T')" $((end - start)) "$rc" \
    "$(echo "$peak/1048576" | bc -l)" "$(echo "$pswap/1048576" | bc -l)" "$(echo "${rss:-0}/1048576" | bc -l)" >> "$STATUS"
  echo "$(date '+%F %T') end $name: exit $rc, $((end - start)) s"
  return "$rc"
}

run_stage train_d4_hand experiments/train_d4_hand.py $Q || exit 1
run_stage cp5_report experiments/cp5_report.py $Q || exit 1
echo "$(date '+%F %T') all stages done"
