#!/bin/bash
# one.sh TAG LOGFILE PROBE_ARGS...: one P1 probe run with --dump and the numpy check; appends "TAG | args | res | chk".
WH=$(cd "$(dirname "$0")/.." && pwd); ROOT=$(cd "$WH/../.." && pwd); mkdir -p "$WH/logs"; PY=${PEARL_PY:-$ROOT/.venv/bin/python}
tag=$1; log=$2; shift 2
d=$(mktemp -d)
out=$(RUN_LOG=$d/run.log $WH/run.sh $WH/exact-matmul/build/probe "$@" --dump $d); rc=$?
if [ $rc -eq 0 ]; then chk=$($PY $WH/exact-matmul/check.py $d | tr '\n' ' '); else chk="RUN FAILED rc $rc"; cp $d/run.log $WH/logs/fail_"$(date +%s)".log; fi
echo "$tag | $* | $(echo "$out" | grep ^res) | $chk" | tee -a $log
rm -rf $d
[ $rc -ne 0 ] && exit $rc
exit 0
