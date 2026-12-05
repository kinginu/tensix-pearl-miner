#!/bin/bash
# one.sh TAG LOGFILE VECDIR PROBE_ARGS...: one probe run on a golden vector + the bit-exact check; appends "TAG | args | res | chk".
DIR=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DIR/logs"
PY=${PEARL_PY:-$(cd "$(dirname "$0")/../.." && pwd)/.venv/bin/python}
tag=$1; log=$2; vd=$3; shift 3
d=$(mktemp -d)
out=$(RUN_LOG=$d/run.log $DIR/run.sh $DIR/probe/build/probe --vec $vd/vec.bin "$@" --out $d); rc=$?
if [ $rc -eq 0 ]; then chk=$($PY $DIR/tools/check.py $vd $d | tr '\n' ' '); else chk="RUN FAILED rc $rc"; cp $d/run.log $DIR/logs/fail_"$(date +%s)".log; fi
echo "$tag | vec $(basename $vd) $* | $(echo "$out" | grep ^res) | $chk" | tee -a $log
rm -rf $d
[ $rc -eq 99 ] && exit 99
exit $rc
