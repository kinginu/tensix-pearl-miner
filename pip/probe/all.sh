#!/bin/bash
# all.sh MODE [DIR...]: runs every input directory (default work/*) through run.sh MODE (sim or si) and writes
# C_<TAG>.bin next to the inputs (TAG default ttsim / si); EXTRA holds extra probe args (e.g. --pin).
# With a TAG, the config readback goes to cfg_<TAG>.bin. One line per run in logs/MODE_runs.log; stops at the first failure.
P=$(cd "$(dirname "$0")" && pwd)
mode=$1; shift
dirs=("$@"); [ ${#dirs[@]} -eq 0 ] && dirs=($P/work/*/)
tag=${TAG:-$([ "$mode" = si ] && echo si || echo ttsim)}
for d in "${dirs[@]}"; do
  d=${d%/}; n=$(basename $d)
  s=$(date +%s.%N)
  r=$(RUN_LOG=$P/logs/${mode}_${tag}_$n.log TMO=${TMO:-120} $P/run.sh $mode $P/build/probe --in $d --out $d/C_$tag.bin --cfg $d/cfg_$tag.bin $EXTRA); rc=$?
  echo "$(date -u +%FT%TZ) tag=$tag $n rc=$rc wall_s=$(echo "$(date +%s.%N) - $s" | bc) $(echo "$r" | tr '\n' ' ')" | tee -a $P/logs/${mode}_runs.log
  [ $rc -ne 0 ] && exit $rc
done
exit 0
