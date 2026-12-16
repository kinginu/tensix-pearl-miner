#!/bin/bash
# run_chip.sh CHIP LOGDIR [ARGS...]: one pool miner process on unit CHIP (numbering: all_chips in env.sh; Wormhole: a board), opening only that unit, with its own
# JIT cache and nonce tag. Started by the supervisor; ARGS go to py/pool_miner.py.
. "$(dirname "$0")/env.sh"
need_tt_metal
CHIP=$1; LOGDIR=$2; shift 2
case "$CHIP" in ''|*[!0-9]*) echo "bad chip $CHIP"; exit 2;; esac
chip_env "$CHIP"
resolve_dispatch || exit 6   # a PB_DISPATCH_ETH value other than auto, 1 or 0 is a configuration error
export PEARL_CHIP_TAG=$CHIP
export TT_METAL_CACHE=${PEARL_JIT_CACHE:-$ROOT/.jitcache}/pool-chip$CHIP$(jit_suffix)
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
mkdir -p "$LOGDIR" "$TT_METAL_CACHE"
exec "$PY" "$ROOT/miner/py/pool_miner.py" --logdir "$LOGDIR" --lib "$LIB" "$@"
