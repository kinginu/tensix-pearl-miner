#!/bin/bash
# WH P2 exactness set (the probes/transcript set): golden vectors, CT 1..3, input formats, T1 and T2 schemes, controls.
WH=$(cd "$(dirname "$0")/.." && pwd); ROOT=$(cd "$WH/../.." && pwd); mkdir -p "$WH/logs"; PY=${PEARL_PY:-$ROOT/.venv/bin/python}; V=$ROOT/probes/transcript/vecs; L=$WH/logs/p2_exact.log
cd $ROOT/probes/transcript || exit 1
for a in "1 64 96 4160" "2 64 96 4160" "3 256 192 4160" "4 64 96 16448" "5 64 96 4224" "6 64 96 65536"; do set -- $a
  d=$V/s$1_$2x$4x$3; [ -e $d/vec.bin ] || $PY $ROOT/probes/transcript/tools/genvec.py --m $2 --n $3 --k $4 --seed $1 --frac 0.03 --out $d | tail -1
done
cd $WH || exit 1
one() { TMO=400 transcript/one.sh "$@" | cut -c1-900 || exit 1; }
one TR1 $L $V/s3_256x4160x192 --tr 1 --dumpc
one TR1 $L $V/s1_64x4160x96 --tr 1 --dumpc
one TR1 $L $V/s2_64x4160x96 --tr 1 --dumpc
one TR1 $L $V/s4_64x16448x96 --tr 1 --dumpc
one TR1 $L $V/s5_64x4224x96 --tr 1 --dumpc
one TR1_k65536 $L $V/s6_64x65536x96 --tr 1 --dumpc
one TR2_serial $L $V/s2_64x4160x96 --tr 2 --dumpc
one TR2_serial $L $V/s5_64x4224x96 --tr 2
one TR1_ct1 $L $V/s1_64x4160x96 --tr 1 --ct 1
one TR1_ct2 $L $V/s3_256x4160x192 --tr 1 --ct 2
one TR1_bf16bf16 $L $V/s1_64x4160x96 --tr 1 --fmtb bf16
one TR1_bfp8bfp8 $L $V/s3_256x4160x192 --tr 1 --fmta bfp8
one CTRL_perturb_5_100 $L $V/s1_64x4160x96 --tr 1 --perturb 5,100
one CTRL_perturb_40_4000 $L $V/s3_256x4160x192 --tr 1 --perturb 40,4000
one CTRL_perturb_200_1000 $L $V/s3_256x4160x192 --tr 1 --perturb 200,1000
echo P2EX_DONE
