#!/bin/bash
# one.sh TAG LOGFILE VECDIR [EXTRA PROBE ARGS]: one probe run on a generated vector with --dump, then compare.py.
DIR=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$DIR/logs"
PY=${PEARL_PY:-$(cd "$(dirname "$0")/../../.." && pwd)/.venv/bin/python}
tag=$1; log=$2; v=$3; shift 3
d=$(mktemp -d)
args="--in $v $(cat $v/args.txt) $*"
out=$(RUN_LOG=$d/run.log $DIR/probe/run.sh $DIR/probe/build/probe $args --dump $d); rc=$?
if [ $rc -eq 0 ]; then chk=$($PY $DIR/probe/compare.py $d $v); else chk="RUN FAILED rc $rc"; cp $d/run.log $DIR/logs/fail_"$(date +%s)".log; fi
echo "$tag | $(basename $v) $args | $(echo "$out" | grep ^res) | $chk" | tee -a $log
rm -rf $d
exit $rc
