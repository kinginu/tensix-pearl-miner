#!/bin/bash
# run_box.sh TAG MINUTES STAGGER_S CHIP... [-- MINER_ARGS]: offline mining on several chips at once, one process per
# chip, with telemetry, host monitor and thermal watchdog. Logs go to logs/bench/TAG. Refuses busy chips.
. "$(dirname "$0")/../env.sh"
B=$ROOT/miner/bench
TAG=$1; MIN=$2; STAG=$3; shift 3
CHIPS=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do CHIPS+=("$1"); shift; done; [ "${1:-}" = "--" ] && shift
D=$ROOT/logs/bench/$TAG; mkdir -p "$D"
device_busy "${CHIPS[@]}" || exit 99
# Four loaded chips draw over 1 kW at the board inputs: more than one chip needs an explicit opt-in.
if [ ${#CHIPS[@]} -gt 1 ] && [ "${ALLOW_MULTI_CHIP:-}" != 1 ]; then echo "more than one chip needs ALLOW_MULTI_CHIP=1"; exit 4; fi
STOP=$D/STOP; DONE=$D/DONE; rm -f "$STOP" "$DONE"
echo "$(date -u +%FT%TZ) start $TAG chips ${CHIPS[*]} minutes $MIN args $*" >> "$D/../events.log"
"$B/telemetry.sh" "$D/telemetry.txt" "$DONE" & "$B/hostmon.sh" "$D/host.txt" "$DONE" & "$B/watchdog.sh" "$STOP" "$D/HALT" &
( while [ ! -e "$DONE" ]; do sync "$D"/*.txt "$D"/chip*/*.jsonl "$D"/chip*/run.log 2>/dev/null; sleep 5; done ) &   # fsync every 5 s
sleep 5
pids=()
for c in "${CHIPS[@]}"; do
  TMO=$(( ${MIN%.*} * 60 + 900 )) "$B/run_chip.sh" "$c" "$D/chip$c" --mode "${MODE:-mine}" --tag "${MODE:-mine}" --minutes "$MIN" \
      --stop-file "$STOP" --run-seed $((1000 + c)) "$@" &
  pids+=($!); sleep "$STAG"
done
rcs=(); for p in "${pids[@]}"; do wait "$p"; rcs+=($?); done
touch "$STOP"; sleep 5; touch "$DONE"; wait
echo "$(date -u +%FT%TZ) end $TAG rcs ${rcs[*]} $( [ -e "$D/HALT" ] && cat "$D/HALT" )" >> "$D/../events.log"
echo "rcs ${rcs[*]}"
for c in "${CHIPS[@]}"; do
  grep -E "HANG|Traceback|Error|^device|^closed|rc " "$D/chip$c/run.log" | grep -v "compile failure -- cmd" | tail -5
done
for r in "${rcs[@]}"; do [ "$r" -ne 0 ] && { echo "NONZERO rc: check for a hang and reset the pair before any open"; exit 1; }; done
exit 0
