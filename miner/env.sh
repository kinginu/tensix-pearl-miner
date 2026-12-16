# Sourced by the miner scripts. Sets ROOT, ARCH, PY, LIB, PEARL_LOGDIR and the tt-metal runtime environment.
# Required: TT_METAL_HOME (a built tt-metal tree). Optional: PEARL_ARCH (default: detected), PEARL_PY, PEARL_LOGDIR,
# PEARL_ALLOWED_HOLDERS, PEARL_PSPLIT and PEARL_N300_CHIP (Wormhole), PEARL_SYSFS (default /sys/class/tenstorrent; another directory simulates a host in tests).
# shellcheck shell=bash

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SYSFS=${PEARL_SYSFS:-/sys/class/tenstorrent}
# shellcheck disable=SC2034
PY=${PEARL_PY:-$ROOT/.venv/bin/python}
PEARL_LOGDIR=${PEARL_LOGDIR:-$ROOT/logs/pool}
export PEARL_LOGDIR

# detect_arch: blackhole or wormhole from the PCI device id of the first Tenstorrent device (sysfs only, no open).
detect_arch() {
    local d id
    for d in "$SYSFS"/tenstorrent!*; do
        [ -e "$d/device/device" ] || continue
        id=$(cat "$d/device/device")
        case "$id" in
        0xb140) echo blackhole; return 0 ;;
        0x401e) echo wormhole; return 0 ;;
        *) echo "unknown Tenstorrent PCI device id $id in $d" >&2; return 1 ;;
        esac
    done
    echo "no Tenstorrent device found under $SYSFS" >&2
    return 1
}

# devs: /dev/tenstorrent indices in PCI address order (the order tt-metal's TT_VISIBLE_DEVICES counts boards in).
devs() {
    local d
    for d in "$SYSFS"/tenstorrent!*; do
        [ -e "$d/device/uevent" ] || continue
        printf '%s %s\n' "$(sed -n 's/^PCI_SLOT_NAME=//p' "$d/device/uevent")" "${d##*!}"
    done | sort | awk '{print $2}'
}

# card_type DEV: the board type the driver reports for /dev/tenstorrent/DEV (p300c, n300, n150, ...).
card_type() { cat "$SYSFS/tenstorrent!$1/tt_card_type" 2>/dev/null || echo unknown; }

# all_chips: the units that get one miner process each. Blackhole: one chip per PCIe device (/dev index; a P300 board
# is two devices, chips 2i and 2i+1). Wormhole: one per board, numbered in PCI address order; the process drives both
# chips of an n300 as a 1 x 2 mesh (two processes cannot share an n300).
all_chips() {
    local d b=0
    if [ "$ARCH" = blackhole ]; then
        for d in $(devs); do echo "$d"; done | sort -n
    else
        for d in $(devs); do echo $b; b=$((b + 1)); done
    fi
}

# chip_devs CHIP...: the /dev/tenstorrent indices a unit's board occupies (Blackhole: the board pair).
chip_devs() {
    local c
    for c in "$@"; do
        if [ "$ARCH" = blackhole ]; then
            echo $((c / 2 * 2)); echo $((c / 2 * 2 + 1))
        else
            devs | sed -n "$((c + 1))p"
        fi
    done
}

# psplit_w6_warning BOARD: one warning line when an odd PB_PSPLIT share turns off the default PB_W6 (Wormhole)
psplit_w6_warning() {
    local s
    [ -n "${PB_PSPLIT:-}" ] && [ -z "${PB_W6:-}" ] && [ -z "${PB_KERNEL:-}" ] || return 0
    for s in ${PB_PSPLIT//,/ }; do
        if [ $((s % 2)) = 1 ]; then
            echo "warning: board $1: PEARL_PSPLIT share $PB_PSPLIT has an odd panel count, so the 1 x 6 block (PB_W6) is off on this board; use even shares, e.g. $1=30,34" >&2
            return 0
        fi
    done
}

# chip_env CHIP: exports the tt-metal variables that make a process open only this unit. Wormhole n300: both chips as
# a 1 x 2 mesh with Ethernet dispatch (64 workers each); PEARL_PSPLIT="BOARD=L,R ..." sets that board's panels per chip.
chip_env() {
    local e
    if [ "$ARCH" = blackhole ]; then
        export TT_VISIBLE_DEVICES=$1 TT_DEV=0
        unset PEARL_NCORES_SRC   # a PEARL_NCORES of the user stays an expectation
        return
    fi
    export TT_VISIBLE_DEVICES=$1 TT_DEV=0
    unset PEARL_MESH PB_PSPLIT PEARL_NCORES PEARL_NCORES_SRC
    case "$(card_type "$(chip_devs "$1")")" in
    n150*) ;;
    *)
        # PEARL_N300_CHIP=L or R: only that chip of the board (measurements; the other chip stays idle)
        case "${PEARL_N300_CHIP:-}" in
        L) export TT_DEV=0 PEARL_NCORES=64 PEARL_NCORES_SRC=env ;;
        R) export TT_DEV=1 PEARL_NCORES=64 PEARL_NCORES_SRC=env ;;
        *) export PEARL_MESH=1x2 PEARL_NCORES=128 PEARL_NCORES_SRC=env ;;
        esac ;;
    esac
    for e in ${PEARL_PSPLIT:-}; do
        [ "${e%%=*}" = "$1" ] && [ -n "${PEARL_MESH:-}" ] && export PB_PSPLIT=${e#*=}
    done
    psplit_w6_warning "$1"
    return 0
}

ARCH=${PEARL_ARCH:-}
if [ -z "$ARCH" ]; then ARCH=$(detect_arch 2>/dev/null) || ARCH=blackhole; fi
export PEARL_ARCH=$ARCH
# shellcheck disable=SC2034
LIB=$ROOT/$ARCH/build/libpbminer.so

need_tt_metal() {
    if [ -z "${TT_METAL_HOME:-}" ] || [ ! -d "$TT_METAL_HOME/tt_metal" ]; then
        cat >&2 <<EOF
TT_METAL_HOME is not set or does not point to a tt-metal source tree.
Build tt-metal (https://github.com/tenstorrent/tt-metal, see its INSTALLING.md), then for example:
    export TT_METAL_HOME=\$HOME/tt-metal
and run this command again.
EOF
        exit 2
    fi
    export TT_METAL_RUNTIME_ROOT=${TT_METAL_RUNTIME_ROOT:-$TT_METAL_HOME}
    export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0
    if [ "$ARCH" = blackhole ]; then
        # P300 chips are opened one per process, each as a single-chip (p150-style) mesh.
        export TT_MESH_GRAPH_DESC_PATH=${TT_MESH_GRAPH_DESC_PATH:-$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto}
    else
        # Ethernet dispatch: the R chip of an n300 needs it, and it gives 8 x 8 worker cores on both chips.
        export PB_DISPATCH_ETH=${PB_DISPATCH_ETH:-1} TT_METAL_SKIP_ETH_CORES_WITH_RETRAIN=1
    fi
}

# resolve_dispatch: Blackhole only. Exports PB_DISPATCH_ETH (1 or 0) for the next open, PEARL_DISPATCH_AUTO (1: a
# refusal of Ethernet dispatch falls back to Tensix) and PEARL_DISPATCH_WHY (miner/py/dispatch.py). Wormhole: nothing.
resolve_dispatch() {
    local r
    [ "$ARCH" = blackhole ] || return 0
    r=$("$PY" "$ROOT/miner/py/dispatch.py" resolve) || return 2
    eval "export $r"
}

# jit_suffix: the JIT cache directory is kept apart per dispatch type on Blackhole (Wormhole: always Ethernet, no suffix).
jit_suffix() {
    [ "$ARCH" = blackhole ] && [ "${PB_DISPATCH_ETH:-0}" = 1 ] && echo -eth
    return 0
}

# device_busy CHIP...: exits non-zero (99) if a process other than an allowed holder has the board of one of these
# chips open. PEARL_ALLOWED_HOLDERS: comma-separated command-line substrings to ignore.
device_busy() {
    local files="" d pid others="" h ok
    for d in $(chip_devs "$@"); do files="$files /dev/tenstorrent/$d"; done
    # shellcheck disable=SC2086
    for pid in $(fuser $files 2>/dev/null); do
        ok=0
        IFS=, read -ra hs <<< "${PEARL_ALLOWED_HOLDERS:-}"
        for h in "${hs[@]}"; do grep -qF -- "$h" "/proc/$pid/cmdline" 2>/dev/null && ok=1; done
        [ $ok = 1 ] || others="$others $pid"
    done
    if [ -n "$others" ]; then
        echo "DEVICE BUSY:$others" >&2
        # shellcheck disable=SC2086
        fuser -v $files >&2 2>&1
        return 99
    fi
    return 0
}
