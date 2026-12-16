#!/bin/bash
# mine.sh: one-command start of the Pearl miner on this host's Tenstorrent chips (Blackhole or Wormhole).
#
#   ./mine.sh PAYOUT_ADDRESS [OPTIONS]   set up what is missing, check one chip, then mine on all chips
#   ./mine.sh status                     one-screen status
#   ./mine.sh stop                       clean stop (miners drain and close their chips)
#   ./mine.sh --version                  print the version
#
# The address may also come from PEARL_ADDRESS. Options (environment variable in brackets):
#   --pool-host HOST    pool endpoint (PEARL_POOL_HOST; default: the pool host in miner/config.example.json)
#   --pool-port PORT    (PEARL_POOL_PORT; default from miner/config.example.json)
#   --worker NAME       worker name shown by the pool (PEARL_WORKER; default: rig1)
#   --chips "0 1"       chips to mine on (PEARL_CHIPS; default: every chip found). On Wormhole the numbers are boards:
#                       one process drives both chips of an n300 board
#   --dispatch-eth      Blackhole: tt-metal dispatch on Ethernet cores, so its Tensix dispatch column mines too
#                       (PB_DISPATCH_ETH=1; needs the tt-metal patch in patches/README.md). Wormhole: the default
#   --ramp-ms MS        Blackhole: start the grid rows one after the other for MS milliseconds (PB_RAMP_MS; default
#                       off). Experimental; no reduction of the start-up power rise was visible in telemetry
#   --undervolt         Blackhole, experimental, off by default: run each chip at the lowered core voltage of its
#                       profile (PEARL_UNDERVOLT=profile, or a set value in mV; profiles come from
#                       `miner/undervolt profile CHIP`). Read "Under-volting" in blackhole/README.md first: the
#                       firmware's voltage message is unchecked and a bad write could damage a chip
#   --skip-selfcheck    do not run the on-device self-check before mining (it runs once per code revision)
#   --dry-run           detect, write the config and print every command without building or opening a device
#   --dram-banks N      Blackhole: place the miner's DRAM buffers on N banks (PB_DRAM_BANKS; default 2 where GDDR
#                       parking is on; 8 = stock placement). See "GDDR bank subset and parking" in blackhole/README.md
#   --no-gddr-park      Blackhole: stock placement on all banks and no GDDR parking (PB_GDDR_PARK=0)
# Requires TT_METAL_HOME: a built tt-metal tree. Everything else is created on the first run.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
MINER="$ROOT/miner/pearl-miner"
UPSTREAM_COMMIT=94aaa613ec8196894869c2eff9216460c240eb87

die() { echo "mine.sh: $*" >&2; exit 2; }
say() { echo "== $*"; }
# run CMD...: execute, or only print in --dry-run
run() {
    if [ "$DRY" = 1 ]; then printf '[dry-run]'; printf ' %q' "$@"; echo; else "$@"; fi
}

# status reads the configuration mine.sh wrote (for the pool-side statistics of the payout address)
if [ -z "${PEARL_POOL_CONFIG:-}" ] && [ -f "$ROOT/miner/config.local.mine.json" ]; then export PEARL_POOL_CONFIG="$ROOT/miner/config.local.mine.json"; fi
case "${1:-}" in
status) shift; exec "$MINER" status "$@" ;;
stop) shift; exec "$MINER" stop "$@" ;;
--version) echo "tensix-pearl-miner $(cat "$ROOT/VERSION")"; exit 0 ;;
-h|--help|help) awk 'NR > 1 && !/^#/ {exit} NR > 1 {sub(/^# ?/, ""); print}' "$0"; exit 0 ;;
esac

ADDR=${PEARL_ADDRESS:-}
HOST=${PEARL_POOL_HOST:-}
PORT=${PEARL_POOL_PORT:-}
WORKER=${PEARL_WORKER:-rig1}
CHIPS=${PEARL_CHIPS:-}
DRY=0
SKIP_CHECK=0
while [ $# -gt 0 ]; do
    case "$1" in
    --pool-host) HOST=${2:?}; shift 2 ;;
    --pool-port) PORT=${2:?}; shift 2 ;;
    --worker) WORKER=${2:?}; shift 2 ;;
    --chips) CHIPS=${2:?}; shift 2 ;;
    --dispatch-eth) export PB_DISPATCH_ETH=1; shift ;;
    --ramp-ms) export PB_RAMP_MS=${2:?}; shift 2 ;;
    --undervolt) export PEARL_UNDERVOLT=profile; shift ;;
    --skip-selfcheck) SKIP_CHECK=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --dram-banks) export PB_DRAM_BANKS=${2:?}; shift 2 ;;
    --no-gddr-park) export PB_GDDR_PARK=0; shift ;;
    -*) die "unknown option $1 (see ./mine.sh --help)" ;;
    *) [ -z "$ADDR" ] || [ "$ADDR" = "$1" ] || die "two payout addresses given ($ADDR and $1)"; ADDR=$1; shift ;;
    esac
done

# 1. Payout address: required, a Pearl mainnet address (prl1p..., bech32m checksum).
[ -n "$ADDR" ] || die "no payout address. Usage: ./mine.sh prl1p... (or set PEARL_ADDRESS; ./mine.sh --help for options). A wallet can be created with miner/wallet_create.sh."
case "$ADDR" in prl1p*) ;; *) die "the payout address must start with prl1p (a Pearl mainnet address); got '$ADDR'" ;; esac
python3 -I - "$ADDR" <<'PY' || die "'$ADDR' is not a valid Pearl address (bad characters or checksum); copy it again from your wallet"
import sys
a = sys.argv[1]
cs = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
hrp, data = a[:a.rfind("1")], a[a.rfind("1") + 1:]
if a.lower() != a or len(a) > 90 or len(data) < 7 or any(c not in cs for c in data):
    sys.exit(1)
def polymod(v):
    g = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
    c = 1
    for x in v:
        b = c >> 25
        c = (c & 0x1FFFFFF) << 5 ^ x
        for i in range(5):
            c ^= g[i] if (b >> i) & 1 else 0
    return c
v = [ord(x) >> 5 for x in hrp] + [0] + [ord(x) & 31 for x in hrp] + [cs.index(c) for c in data]
sys.exit(0 if polymod(v) == 0x2BC830A3 else 1)
PY

# 2. Board type and chips (sysfs only; no device is opened).
USER_ARCH=${PEARL_ARCH:-}
# shellcheck source=miner/env.sh
. "$ROOT/miner/env.sh"
if [ -z "$USER_ARCH" ]; then
    ARCH=$(detect_arch) || die "no supported Tenstorrent board found (is the tt-kmd driver loaded? ls /dev/tenstorrent)"
    export PEARL_ARCH=$ARCH
    LIB=$ROOT/$ARCH/build/libpbminer.so
fi
# --ramp-ms / PB_RAMP_MS: digits with an optional fraction (the grammar of miner/py/pbcommon.py), Blackhole only
if [ -n "${PB_RAMP_MS:-}" ]; then
    [[ "$PB_RAMP_MS" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "--ramp-ms / PB_RAMP_MS must be a non-negative number of milliseconds, not '$PB_RAMP_MS'"
    [ "$ARCH" = blackhole ] || die "--ramp-ms / PB_RAMP_MS is a Blackhole option; the $ARCH device library has no staged start"
fi
# --undervolt / PEARL_UNDERVOLT: off, profile, or a set value in mV (the range of miner/undervolt), Blackhole only
UV=${PEARL_UNDERVOLT:-off}
if [ "$UV" != off ]; then
    [ "$ARCH" = blackhole ] || die "--undervolt / PEARL_UNDERVOLT is a Blackhole option"
    [ "$UV" = profile ] || { [[ "$UV" =~ ^[0-9]+$ ]] && [ "$UV" -ge 670 ] && [ "$UV" -le 700 ]; } || die "PEARL_UNDERVOLT must be off, profile or a set value from 670 to 700 (mV), not '$UV'"
fi
FOUND=$(all_chips | paste -sd' ')
CHIPS=${CHIPS:-$FOUND}
[ -n "${CHIPS// /}" ] || die "no chips found"
cards=$(for d in $(devs); do card_type "$d"; done | sort | uniq -c | awk '{printf "%s%s x %s", sep, $1, $2; sep=", "}')
UNIT=$([ "$ARCH" = wormhole ] && echo board || echo chip)
say "tensix-pearl-miner $(cat "$ROOT/VERSION")"
say "board: $ARCH ($cards), ${UNIT}s found: $FOUND; mining on: $CHIPS"
[ "$ARCH" = blackhole ] && say "dispatch: $([ "${PB_DISPATCH_ETH:-0}" = 0 ] && echo "Tensix (default)" || echo Ethernet); staged start: $([ -n "${PB_RAMP_MS:-}" ] && echo "${PB_RAMP_MS} ms" || echo off)"
[ "$UV" != off ] && say "under-volting: $UV (EXPERIMENTAL; unchecked firmware voltage message, see blackhole/README.md; chips without a profile run at defaults)"
if [ "$DRY" = 1 ]; then
    for c in $CHIPS; do
        (chip_env "$c"; echo "[dry-run] $UNIT $c: TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES TT_DEV=$TT_DEV${PEARL_MESH:+ PEARL_MESH=$PEARL_MESH}${PB_PSPLIT:+ PB_PSPLIT=$PB_PSPLIT}, board device /dev/tenstorrent/$(chip_devs "$c" | paste -sd,)")
    done
fi

# 3. tt-metal and host tools.
need_tt_metal
say "tt-metal: $TT_METAL_HOME"
PY="$ROOT/.venv/bin/python"
VENV_OK=0
[ -x "$PY" ] && "$PY" -c "import numpy, blake3, pearl_mining" 2>/dev/null && VENV_OK=1
missing=""
tools="cmake ninja tmux git ${CXX:-clang++-20}"
[ "$VENV_OK" = 1 ] || tools="python3.12 cargo $tools"   # only needed to create the Python environment
for t in $tools; do command -v "$t" >/dev/null 2>&1 || missing="$missing $t"; done
if [ -n "$missing" ]; then
    msg="missing host tools:$missing (see Requirements in README.md; Rust via https://rustup.rs)"
    if [ "$DRY" = 1 ]; then echo "warning: $msg"; else die "$msg"; fi
fi

# 4. Python environment with the official Pearl binding (first run only).
if [ "$VENV_OK" = 1 ]; then
    say "Python environment: ready"
else
    say "Python environment: creating .venv and building the official Pearl binding (first run, a few minutes)"
    if [ ! -d "$ROOT/upstream/.git" ]; then
        run git clone https://github.com/pearl-research-labs/pearl "$ROOT/upstream"
    fi
    run git -C "$ROOT/upstream" checkout --quiet "$UPSTREAM_COMMIT"
    [ -x "$PY" ] || run python3.12 -m venv "$ROOT/.venv"
    run "$ROOT/.venv/bin/pip" install --quiet -r "$ROOT/requirements.txt"
    if [ "$DRY" = 1 ]; then
        echo "[dry-run] (cd $ROOT/upstream/py-pearl-mining && VIRTUAL_ENV=$ROOT/.venv $ROOT/.venv/bin/maturin develop --release)"
    else
        (cd "$ROOT/upstream/py-pearl-mining" && VIRTUAL_ENV="$ROOT/.venv" "$ROOT/.venv/bin/maturin" develop --release)
    fi
fi

# 5. Device library (first run, or after a source change).
newer=$(find "$ROOT/$ARCH" "$ROOT/common" -maxdepth 1 -newer "$LIB" \( -name '*.cpp' -o -name '*.h' -o -name CMakeLists.txt \) 2>/dev/null | head -1 || true)
if [ -f "$LIB" ] && [ -z "$newer" ]; then
    say "device library: $LIB"
else
    say "device library: building $ARCH/build/libpbminer.so"
    run "$MINER" build
fi

# 6. Pool configuration (regenerated on every start; a hand-written PEARL_POOL_CONFIG is used as it is).
if [ -n "${PEARL_POOL_CONFIG:-}" ] && [ "$PEARL_POOL_CONFIG" != "$ROOT/miner/config.local.mine.json" ]; then
    CFG=$PEARL_POOL_CONFIG
    say "pool configuration: $CFG (from PEARL_POOL_CONFIG, not modified)"
else
    CFG="$ROOT/miner/config.local.mine.json"
    (umask 077; python3 -I - "$ROOT/miner/config.example.json" "$CFG" "$ADDR" "$HOST" "$PORT" "$WORKER" <<'PY'
import json, sys
src, dst, addr, host, port, worker = sys.argv[1:]
c = json.load(open(src))
c["wallet"] = addr
c["host"] = host or c["host"]
c["port"] = int(port or c["port"])
c["worker"] = worker or c["worker"]
json.dump(c, open(dst, "w"), indent=2)
open(dst, "a").write("\n")
PY
    )
    export PEARL_POOL_CONFIG=$CFG
    say "pool configuration: $CFG (pool $(python3 -I -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["host"] + ":" + str(c["port"]) + (" TLS" if c.get("tls") else "") + ", worker " + c["worker"])' "$CFG"))"
fi

# 7. Self-check on one chip: once per code revision and architecture (about 5 minutes).
REV=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
# the grid differs with the dispatch type, so each dispatch type gets its own self-check
ETH_MARK=""; [ "$ARCH" = blackhole ] && [ "${PB_DISPATCH_ETH:-0}" != 0 ] && ETH_MARK=-eth
MARK="$ROOT/logs/selfcheck-ok-$ARCH-$REV$ETH_MARK"
first=${CHIPS%% *}
if [ "$SKIP_CHECK" = 1 ]; then
    say "self-check: skipped (--skip-selfcheck)"
elif [ -e "$MARK" ]; then
    say "self-check: passed earlier for revision $REV"
else
    say "self-check on $UNIT $first (about 5 minutes; nothing is sent to the pool)"
    run "$ROOT/miner/smoke_test.sh" "$first"
    [ "$DRY" = 1 ] || { mkdir -p "$ROOT/logs"; date -u +%FT%TZ > "$MARK"; }
fi

# 8. Mine on all chips under the supervisor (tmux session pearl-miner).
nb=$(( $(nproc) / 2 )); [ "$nb" -le 8 ] || nb=8; [ "$nb" -ge 2 ] || nb=2
export PEARL_CHIPS=$CHIPS
say "starting the miner on ${UNIT}s $CHIPS"
[ "$DRY" = 1 ] && echo "[dry-run] environment: PEARL_ARCH=$PEARL_ARCH PEARL_CHIPS='$PEARL_CHIPS' PEARL_POOL_CONFIG=$PEARL_POOL_CONFIG${PB_DISPATCH_ETH:+ PB_DISPATCH_ETH=$PB_DISPATCH_ETH}${PB_RAMP_MS:+ PB_RAMP_MS=$PB_RAMP_MS}${PEARL_UNDERVOLT:+ PEARL_UNDERVOLT=$PEARL_UNDERVOLT}"
run "$MINER" start --check-every 2000 --b-threads "$nb"
cat <<EOF

The miner runs in the background (tmux session pearl-miner); it restarts chips itself and stops on overheating.
  status:  ./mine.sh status        (first shares after a few minutes; the pool's site shows them under your address)
  stop:    ./mine.sh stop          (waits until every chip has closed cleanly; never kill the processes)
  logs:    $PEARL_LOGDIR
EOF
