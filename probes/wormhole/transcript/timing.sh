#!/bin/bash
# timing.sh TAG LOGFILE PROBE_ARGS...: compute-only timing (random data, --nodram, no hashing) at Kt 256 and 1024 (one
# 2 x CT block); cycles per tile-matmul = slope of the last state page tick, so launch and fill cancel (probes/transcript/timing.sh).
WH=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$WH/logs"
tag=$1; log=$2; shift 2
ct=3; for ((i=1;i<=$#;i++)); do [ "${!i}" = "--ct" ] && { j=$((i+1)); ct=${!j}; }; done
r1=$(PROBE_HOME=$WH/transcript RUN_LOG=$WH/logs/timing_1.log $WH/run.sh $WH/transcript/build/probe --rand --mt 2 --nt $ct --kt 256 --nodram --hash 0 "$@" | grep ^res) || exit 1
r2=$(PROBE_HOME=$WH/transcript RUN_LOG=$WH/logs/timing_2.log $WH/run.sh $WH/transcript/build/probe --rand --mt 2 --nt $ct --kt 1024 --nodram --hash 0 "$@" | grep ^res) || exit 1
t1=$(echo "$r1" | sed 's/.*ticks_last=\([0-9]*\).*/\1/'); t2=$(echo "$r2" | sed 's/.*ticks_last=\([0-9]*\).*/\1/')
slope=$(python3 -c "print(f'{($t2 - $t1) / (2 * $ct * 768):.3f}')")
echo "$tag | $* | ticks_last Kt256=$t1 Kt1024=$t2 | cycles_per_tile_matmul=$slope cycles_per_device_tile_per_chunk=$(python3 -c "print(f'{4 * $slope:.1f}')")" | tee -a $log
