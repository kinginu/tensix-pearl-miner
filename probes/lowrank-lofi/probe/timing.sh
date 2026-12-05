#!/bin/bash
# timing.sh TAG LOG FID S KT1 KT2 [EXTRA]: compute-only slope (--nodram --drop, overlapped snapshots every S K tiles)
# for one 2 x 4 block; prints cycles per tile-matmul and per device tile per chunk (S tiles).
DIR=$(cd "$(dirname "$0")/.." && pwd)
tag=$1; log=$2; fid=$3; S=$4; k1=$5; k2=$6; shift 6
r=()
for kt in $k1 $k2; do
  o=$($DIR/probe/run.sh $DIR/probe/build/probe --mt 2 --nt 8 --rt 2 --ct 4 --kt $kt --kb $S --snap $S --ovl --fid $fid --nodram --drop "$@") || { echo "$tag RUN FAILED"; exit 1; }
  r+=($(echo "$o" | grep ^res | sed 's/.*ticks_last=\([0-9]*\).*/\1/'))
done
python3 -c "
t1,t2=$((${r[0]})),$((${r[1]})); tiles=lambda k: 2*8*k
c=(t2-t1)/(tiles($k2)-tiles($k1))
print(f'$tag | fid $fid S $S kt $k1,$k2 | ticks {t1},{t2} | cycles/tile-matmul {c:.2f} | cycles per device tile per chunk {c*$S:.1f}')" | tee -a $log
