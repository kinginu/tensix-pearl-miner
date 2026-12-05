#!/bin/bash
# gone.sh TAG LOGFILE GRID_ARGS...: one grid run with --dump and the full numpy check; appends "TAG | args | res | chk".
DIR=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DIR/logs"
PY=${PEARL_PY:-$(cd "$(dirname "$0")/../.." && pwd)/.venv/bin/python}
tag=$1; log=$2; shift 2
d=$(mktemp -d)
out=$(RUN_LOG=$d/run.log TMO=${TMO:-600} $DIR/run.sh $DIR/grid/build/grid "$@" --dump $d); rc=$?
if [ $rc -eq 0 ]; then chk=$($PY $DIR/grid/check_grid.py $d | tr '\n' ' '); else chk="RUN FAILED rc $rc"; cp $d/run.log $DIR/logs/gridfail_"$(date +%s)".log; fi
echo "$tag | $* | $(echo "$out" | grep ^res) | $chk" | tee -a $log
grep "^grid" $d/run.log >> $log
rm -rf $d
[ $rc -eq 99 ] && exit 99
exit $rc
