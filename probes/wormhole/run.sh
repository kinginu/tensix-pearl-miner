#!/bin/bash
# run.sh BIN ARGS...: runs a Wormhole probe binary on chip TT_CHIP (default 0) with a
# private JIT cache. Refuses to start if any process holds a Tenstorrent device or a hang marker exists; on timeout
# sends SIGINT only (send SIGTERM by hand if INT is ignored) and leaves a hang marker that blocks every later run
# until the board is reset with tt-smi.
WH=$(cd "$(dirname "$0")" && pwd); mkdir -p "$WH/logs"
: "${TT_METAL_HOME:?set TT_METAL_HOME to a built tt-metal tree}"
export TT_METAL_RUNTIME_ROOT=${TT_METAL_RUNTIME_ROOT:-$TT_METAL_HOME} TT_METAL_SKIP_ETH_CORES_WITH_RETRAIN=1
export TT_DEV=${TT_CHIP:-0}
[ -n "$TT_PCI" ] && export TT_VISIBLE_DEVICES=$TT_PCI
export TT_METAL_CACHE=${TT_METAL_CACHE:-$WH/.jitcache}
export PROBE_HOME=${PROBE_HOME:-$WH/exact-matmul}
if [ -e $WH/HANG_MARKER ]; then echo "HANG MARKER present: reset the board first"; cat $WH/HANG_MARKER; exit 98; fi
if fuser /dev/tenstorrent/* 2>/dev/null | grep -q '[0-9]'; then
    echo "DEVICE BUSY:"; fuser -v /dev/tenstorrent/* 2>&1; exit 99
fi
LOG=${RUN_LOG:-$WH/logs/last_run.log}
timeout -s INT ${TMO:-300} "$@" > $LOG 2>&1
rc=$?
[ $rc -eq 124 ] && echo "$(date -u +%FT%TZ) timeout rc 124: $*" > $WH/HANG_MARKER
grep -E "^res|^grid|^chk|^info|error:|TIMEOUT|FATAL|what\(\)|inputs not|round trip|bad blocking|does not fit" $LOG | grep -v "compile failure -- cmd" | head -50
[ $rc -ne 0 ] && echo "rc $rc (log $LOG)"
exit $rc
