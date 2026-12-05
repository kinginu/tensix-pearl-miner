#!/bin/bash
# WH P2 timing: compute-only slopes per transcript scheme (the probes/transcript timing set), and writer busy time per hash tile
# with and without BLAKE3 (no DRAM writes).
WH=$(cd "$(dirname "$0")/.." && pwd); ROOT=$(cd "$WH/../.." && pwd); mkdir -p "$WH/logs"; L=$WH/logs/p2_timing.log; V=$ROOT/probes/transcript/vecs
cd $WH || exit 1
transcript/timing.sh GEMM_ct4 $L --tr 0 --ct 4 || exit 1
transcript/timing.sh GEMM_ct3 $L --tr 0 --ct 3 || exit 1
transcript/timing.sh TR1_T2 $L --tr 1 --ct 3 || exit 1
transcript/timing.sh TR2_T1serial $L --tr 2 --ct 3 || exit 1
transcript/timing.sh TR3_T2_alone $L --tr 3 --ct 3 || exit 1
transcript/timing.sh TR4_samehalf $L --tr 4 --ct 3 || exit 1
for h in 0 1; do
  r=$(PROBE_HOME=$WH/transcript RUN_LOG=$WH/logs/p2t_run.log ./run.sh transcript/build/probe --vec $V/s3_256x4160x192/vec.bin --tr 1 --hash $h --drop | grep ^res) || exit 1
  echo "WRITER_hash$h | $r" | tee -a $L
done
echo P2T_DONE
