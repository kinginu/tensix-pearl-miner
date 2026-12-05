#!/bin/bash
# one.sh TAG LOGFILE PROBE_ARGS...: one probe run with --dump and the numpy check; appends "TAG | res | chk" to LOGFILE.
DIR=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DIR/logs"
PY=${PEARL_PY:-$(cd "$(dirname "$0")/../.." && pwd)/.venv/bin/python}
tag=$1; log=$2; shift 2
d=$(mktemp -d)
out=$(RUN_LOG=$d/run.log $DIR/run.sh $DIR/probe/build/probe "$@" --dump $d); rc=$?
if [ $rc -eq 0 ]; then chk=$($PY $DIR/probe/check.py $d | tr '\n' ' '); else chk="RUN FAILED rc $rc"; cp $d/run.log $DIR/logs/fail_"$(date +%s)".log; fi
echo "$tag | $* | $(echo "$out" | grep ^res) | $chk" | tee -a $log
rm -rf $d
[ $rc -eq 99 ] && exit 99
exit 0
