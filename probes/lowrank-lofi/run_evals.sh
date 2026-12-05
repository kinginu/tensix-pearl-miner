#!/bin/bash
# run_evals.sh OUT [SEEDS]: every model evaluation at m = n = 256, 32 chunks, three processes at a time.
cd "$(dirname "$0")" || exit 1
mkdir -p logs; out=${1:-logs/model_eval.log}; seeds=${2:-"1 2 3"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: > $out
for s in $seeds; do
  for e in baseline_hifi2 baseline_lofi cap1 cap2 cap2_class cap2_shift cap2_hifi2 cap2_no32 uncapped pcm pcm_ee twin \
           swap_cap2_lofi swap_cap4_hifi2 dropcols_pcm_lofi dropcols_pcm_hifi2; do
    echo "${PEARL_PY:-../../.venv/bin/python} model_eval.py $e --seed $s"
  done
done | xargs -P 3 -I{} sh -c '{} >> '$out' 2>&1'
