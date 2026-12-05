#!/bin/bash
# WH P1 timing: compute-only slope between Kt 256 and 1024 (2 x 4 block, --nodram --drop) for bf16 / bfp8 HiFi2,
# LoFi and HiFi4, plus a wall-clock calibration run (ticks vs host time over 100 launches).
WH=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$WH/logs"; L=$WH/logs/p1_timing.log
cd $WH || exit 1
for cfg in "bf16 2" "bfp8 2" "bf16 1" "bf16 4"; do set -- $cfg
  for kt in 256 1024; do
    r=$(RUN_LOG=$WH/logs/p1t_run.log ./run.sh exact-matmul/build/probe --fmt $1 --fid $2 --mt 2 --nt 4 --kt $kt --nodram --drop | grep ^res) || exit 1
    echo "T $1 fid$2 kt$kt | $r" | tee -a $L
  done
done
r=$(RUN_LOG=$WH/logs/p1t_run.log ./run.sh exact-matmul/build/probe --fmt bfp8 --fid 2 --mt 2 --nt 4 --kt 32768 --nodram --drop --reps 100 | grep ^res); echo "CAL | $r" | tee -a $L
