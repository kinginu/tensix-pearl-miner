#!/bin/bash
# kernel_ab.sh CHIP OUT MINUTES ARM... : offline mining on one unit, one run per ARM in the order given, with KMD
# telemetry, for comparing kernel versions on the same chip. ARM is NAME or NAME:VAR=VALUE,VAR=VALUE (environment of
# that run), e.g. v010:PB_KERNEL=0.1.0 v020. Logs: OUT/NAME/. Evaluate with py/kernel_ab_summary.py.
# Only one chip of the machine should be loaded while this runs; it refuses a busy board.
. "$(dirname "$0")/../env.sh"
B=$ROOT/miner/bench
CHIP=$1; OUT=$2; MIN=$3; shift 3
NOMINAL=$([ "$ARCH" = blackhole ] && echo 90 || echo 27)
mkdir -p "$OUT"
for arm in "$@"; do
  name=${arm%%:*}; envs=(); [ "$name" != "$arm" ] && IFS=, read -ra envs <<< "${arm#*:}"
  D=$OUT/$name; mkdir -p "$D"
  device_busy "$CHIP" || exit 99
  rm -f "$D/DONE"
  echo "$(date -u +%FT%TZ) start chip $CHIP arm $name env ${envs[*]}" >> "$OUT/events.log"
  "$B/telemetry.sh" "$D/telemetry.txt" "$D/DONE" &
  env "${envs[@]}" TMO=$(( ${MIN%.*} * 60 + 900 )) "$B/run_chip.sh" "$CHIP" "$D" --mode mine --tag mine --minutes "$MIN" \
      --job-seconds 190 --check-every 100 --nominal-tmacs "$NOMINAL" --run-seed $((1000 + CHIP))
  rc=$?
  touch "$D/DONE"; wait
  echo "$(date -u +%FT%TZ) end chip $CHIP arm $name rc $rc" >> "$OUT/events.log"
  [ $rc -ne 0 ] && { echo "chip $CHIP arm $name rc $rc: stop (rc 124 is a hang: reset before any other open)"; exit $rc; }
done
exit 0
