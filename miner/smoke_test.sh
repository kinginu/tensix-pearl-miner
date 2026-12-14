#!/bin/bash
# smoke_test.sh [CHIP]: on-device check of a fresh build on one chip (default 0; on Wormhole one board), about 5 minutes.
#   1. bfp8 encoder vs tt-metal's packer (host only)
#   2. golden mode: every hash tile of 3 nonces vs the CPU reference model, through the full device path
#   3. 2 minutes of offline mining on synthetic headers: every share through the official verifier, plus
#      completeness checks every 25th nonce
# Needs: TT_METAL_HOME, miner/pearl-miner build, the .venv with the official binding. Refuses a busy chip.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"
CHIP=${1:-0}
# expected rate, sets the share rate: Blackhole per worker core (the grid comes from the device), Wormhole per unit
# (the whole n300 board as a 1 x 2 mesh)
NOMINAL=$(if [ "$ARCH" = blackhole ]; then echo "--nominal-tmacs-core 0.818"; else chip_env "$CHIP"; [ -n "${PEARL_MESH:-}" ] && echo "--nominal-tmacs 54" || echo "--nominal-tmacs 27"; fi)
OUT=${PEARL_SMOKE_DIR:-$ROOT/logs/smoke-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
step() { echo "== $*"; }
fail() { echo "SMOKE TEST FAILED: $*"; echo "logs: $OUT"; exit 1; }

step "1/3 bfp8 encoder selftest"
"$HERE/pearl-miner" offline "$CHIP" --mode selftest --logdir "$OUT" || fail "selftest"
step "2/3 golden mode (every hash tile vs the reference model)"
TMO=900 "$HERE/pearl-miner" offline "$CHIP" --mode golden --m 256 --panels 4 --tag golden --logdir "$OUT" \
    > "$OUT/golden.out" 2>&1
rc=$?; tail -5 "$OUT/golden.out"
[ $rc = 124 ] && fail "device hang (rc 124): reset the board pair before any other open"
[ $rc = 0 ] || fail "golden mode rc $rc"
step "3/3 two minutes of offline mining with share verification"
TMO=900 "$HERE/pearl-miner" offline "$CHIP" --mode mine --minutes 2 --job-seconds 60 --check-every 25 \
    $NOMINAL --tag mine --logdir "$OUT" > "$OUT/mine.out" 2>&1
rc=$?
[ $rc = 124 ] && fail "device hang (rc 124): reset the board pair before any other open"
[ $rc = 0 ] || fail "mining rc $rc"
"$PY" "$ROOT/miner/py/summarize.py" "$OUT" | tee "$OUT/summary.txt"
echo "smoke test done; compare summary.txt with results/single-chip/summary-smoke.txt (Blackhole) (logs: $OUT)"
