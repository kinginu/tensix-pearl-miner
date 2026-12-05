#!/bin/bash
# run.sh BIN ARGS...: runs a probe binary on chip $TT_CHIP (default 0) with a private JIT cache.
# Refuses to start if the chip or its board partner is busy; on timeout sends SIGINT, never SIGKILL.
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../../miner/env.sh"
DIR=$HERE
need_tt_metal
export TT_CHIP=${TT_CHIP:-0}
export TT_VISIBLE_DEVICES=$TT_CHIP TT_DEV=0
export TT_METAL_CACHE=${TT_METAL_CACHE:-$DIR/.jitcache}
export PROBE_HOME=$DIR/probe
device_busy "$TT_CHIP" || exit 99
mkdir -p "$HERE/logs"
LOG=${RUN_LOG:-$HERE/logs/last_run.log}
timeout -s INT ${TMO:-120} "$@" > $LOG 2>&1
rc=$?
grep -E "^res|error:|TIMEOUT|FATAL|what\(\)|inputs not|round trip|bad blocking|short read" $LOG | head -20
[ $rc -ne 0 ] && echo "rc $rc (log $LOG)"
exit $rc
