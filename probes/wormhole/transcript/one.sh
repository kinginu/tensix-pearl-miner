#!/bin/bash
# one.sh TAG LOGFILE VECDIR PROBE_ARGS...: one WH P2 probe run on a golden vector + the bit-exact check (probes/transcript/tools/check.py).
WH=$(cd "$(dirname "$0")/.." && pwd); ROOT=$(cd "$WH/../.." && pwd); mkdir -p "$WH/logs"; PY=${PEARL_PY:-$ROOT/.venv/bin/python}
tag=$1; log=$2; vd=$3; shift 3
d=$(mktemp -d)
out=$(PROBE_HOME=$WH/transcript RUN_LOG=$d/run.log $WH/run.sh $WH/transcript/build/probe --vec $vd/vec.bin "$@" --out $d); rc=$?
if [ $rc -eq 0 ]; then chk=$($PY $ROOT/probes/transcript/tools/check.py $vd $d | tr '\n' ' '); else chk="RUN FAILED rc $rc"; cp $d/run.log $WH/logs/fail_"$(date +%s)".log; fi
echo "$tag | vec $(basename $vd) $* | $(echo "$out" | grep ^res) | $chk" | tee -a $log
rm -rf $d
exit $rc
