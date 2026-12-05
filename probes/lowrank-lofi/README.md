# lowrank-lofi: using the low-rank noise to cut MVMUL issues

The miner commits A = B = 0, so per chunk `A'_c B'_c = Y BR` with `BR` the 128 x n uniform factor in [-32, 31]. Merging the A' columns that pair with the same `BR` row could replace 128 HiFi2 phase issues per output tile per chunk with fewer LoFi issues. The probe tests such schemes for exactness (model and silicon) and speed.

- `fpu_model.py`: the matrix-unit arithmetic model (FP32 DST), ported from the functional model in Tenstorrent's ISA documentation (`MatrixUnitArithmetic.md`, LaneSumOfProducts and LanePairResult); scalar and vectorised ports, self-test against the silicon results of `exact-matmul`.
- `identities.py`: int64 proofs of every regrouping against the golden per-chunk products.
- `model_eval.py`, `run_evals.sh`, `summarize.py`: every scheme through the model end to end (bias, 32 chunks).
- `probe/`: the exact-matmul single-core probe plus `--in DIR` (operands from files); `gen.py` writes vectors and the model's predictions, `compare.py` compares silicon with int64 and with the model.

```
../../.venv/bin/python fpu_model.py                                # model self-test
../../.venv/bin/python identities.py --seeds 1,2,3 --bseeds 400
./run_evals.sh logs/model_eval.log "1"; ../../.venv/bin/python summarize.py logs/model_eval.log
../../.venv/bin/python probe/gen.py $PWD/probe/vecs                # vectors + predictions
probe/one.sh U logs/probe.log probe/vecs/u2_b32
probe/timing.sh T logs/timing.log 1 7 896 3584                     # FID S KT1 KT2
```

Results ([docs/NEGATIVE-RESULTS.md](../../docs/NEGATIVE-RESULTS.md), `results/lowrank-lofi/`): the device equals the model bit for bit on every element of every snapshot in all 16 compared runs, including the runs where both are wrong. The 2-hit merge is inexact exactly as the lane rule predicts; the parity-class merge is exact and takes 125.1 cycles per device tile per chunk against 139.0 for HiFi2, but a power test of the same issue shape was 3 % slower than HiFi2 under the 125 W cap. Not used in the miner.
