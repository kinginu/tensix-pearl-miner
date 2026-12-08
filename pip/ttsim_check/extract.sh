#!/bin/sh
# Copy fpu_align_term, fpu_accum_normalize_encode, fpu_exp_prod_adj and mvmul verbatim out of ttsim's
# tensix.cpp (each from its "static ... name(" line through the first line that is exactly "}"), then build
# harness.cpp against the copy. Usage: extract.sh [tensix.cpp] [build dir]
set -eu
SRC=${1:?usage: extract.sh path/to/ttsim/src/tensix.cpp [build dir]}
OUT=${2:-/tmp/pip_ttsim}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
INC="$OUT/ttsim_fpu_extract.inc"
: > "$INC"
for f in fpu_align_term fpu_accum_normalize_encode fpu_exp_prod_adj mvmul; do
    start=$(grep -n "^static.* $f(" "$SRC" | cut -d: -f1)
    [ "$(echo "$start" | wc -l)" = 1 ] && [ -n "$start" ] || { echo "cannot locate $f" >&2; exit 1; }
    end=$(awk -v s="$start" 'NR > s && $0 == "}" { print NR; exit }' "$SRC")
    echo "// $f: $SRC lines $start-$end" >> "$INC"
    sed -n "${start},${end}p" "$SRC" >> "$INC"
    echo "extracted $f: lines $start-$end"
done
echo "tensix.cpp sha256 $(sha256sum "$SRC" | cut -d' ' -f1)"
g++ -std=c++20 -O2 -Wall -DTT_ARCH_VERSION=1 -I"$OUT" "$HERE/harness.cpp" -o "$OUT/ttsim_mvmul"
echo "built $OUT/ttsim_mvmul"
