#!/bin/bash
# long_run.sh MINUTES [TAG]: sustained offline mining run on Wormhole chip TT_CHIP (default 0) with hwmon telemetry of
# /dev/tenstorrent/TEL_DEV (default 0; only the L chip of a board has hwmon) and an 85 C stop file; logs in logs/TAG.
WH=$(cd "$(dirname "$0")/.." && pwd); ROOT=$(dirname "$WH"); min=${1:-12}; tag=${2:-long}; D=$WH/logs/$tag; mkdir -p "$D"
STOP=$D/STOP; rm -f "$STOP"
STOP=$STOP "$WH/tools/sample_telemetry.sh" $(( min * 60 + 240 )) "$D/telemetry.txt" "${TEL_DEV:-0}" &
tp=$!
# shellcheck disable=SC2086
PEARL_ARCH=wormhole TMO=$(( min * 60 + 600 )) "$ROOT/miner/pearl-miner" offline "${TT_CHIP:-0}" --mode mine --minutes "$min" \
  --job-seconds 190 --check-every 25 --nominal-tmacs "${NOMINAL:-28}" --logdir "$D" --tag mine --stop-file "$STOP" $EXTRA > "$D/run.log" 2>&1
rc=$?
kill $tp 2>/dev/null
"${PEARL_PY:-$ROOT/.venv/bin/python}" "$ROOT/miner/py/summarize.py" "$D" > "$D/summary.txt" 2>&1; tail -30 "$D/summary.txt"
exit $rc
