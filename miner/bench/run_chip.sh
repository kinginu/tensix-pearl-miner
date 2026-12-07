#!/bin/bash
# run_chip.sh CHIP LOGDIR ARGS...: one offline miner process (py/miner.py) on one unit (Blackhole: PCIe chip CHIP;
# Wormhole: n300 board CHIP as a 1 x 2 mesh, see env.sh), opening only that unit, with its own JIT cache, log dir and
# nonce tag. On timeout it sends SIGINT only; rc 124 means a hang: reset before any other open.
. "$(dirname "$0")/../env.sh"
need_tt_metal
CHIP=$1; LOGDIR=$2; shift 2
case "$CHIP" in ''|*[!0-9]*) echo "bad chip $CHIP"; exit 2;; esac
chip_env "$CHIP"
export PEARL_CHIP_TAG=$CHIP
export TT_METAL_CACHE=${PEARL_JIT_CACHE:-$ROOT/.jitcache}/bench-chip$CHIP
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
mkdir -p "$LOGDIR" "$TT_METAL_CACHE"
timeout -s INT "${TMO:-1800}" "$PY" "$ROOT/miner/py/miner.py" --lib "$LIB" --logdir "$LOGDIR" "$@" > "$LOGDIR/run.log" 2>&1
rc=$?
echo "chip $CHIP rc $rc" >> "$LOGDIR/run.log"
exit $rc
