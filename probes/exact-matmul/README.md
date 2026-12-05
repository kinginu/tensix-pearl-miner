# exact-matmul: bit-exact integer GEMM on the Tensix FPU

- `probe/`: one core. The reader streams A (in0, to SrcB) and B (in1, to SrcA) in chunks of KB K tiles; the compute keeps an RT x CT block of fp32 (or int32) DST tiles over all of K without a reset; the writer stores snapshots (`--snap S`: every S K tiles; `--ovl`: overlapped snapshots, one DST half per block row). `check.py` compares every element of every snapshot with an int64 numpy reference.
- `grid/`: full chip, 11 x 10 cores, 2D multicast, output-stationary 8 x 8 tile blocks, running sums in L1. `check_grid.py` checks the whole output (float64 BLAS cast to int64, exact because all partial sums are integers below 2^53).
- `sweep_p1.sh` (single-core exactness + must-fail controls), `sweep_p4.sh` (full chip + controls), `one.sh` / `gone.sh` (one run + check + a log line).

```
./sweep_p1.sh                                        # -> logs/p1.log (about 4 min)
./one.sh P2OVL logs/p2_ovl.log --fmt bf16 --fid 2 --mt 4 --nt 8 --rt 2 --ct 4 --kt 128 --snap 4 --ovl
./run.sh probe/build/probe --mt 2 --nt 4 --kt 1024 --fid 2 --nodram --drop    # timing (slope between two K)
./sweep_p4.sh                                        # -> logs/p4.log (about 10 min)
```

Results (Blackhole, 1350 MHz): [docs/RESULTS.md](../../docs/RESULTS.md) section 2, `results/exact-matmul/`.

| configuration | range | exact? | 1-core cycles per 32x32x32 tile | full chip TH/s (K 2048 / 4096) |
|---|---|---|---:|---:|
| bf16 x bf16, HiFi2 | [-63, 63] | yes | 34.24 | 79.8 / - |
| bf16 A x bfp8 B, HiFi2 | [-63, 63] | yes | 34.26 | 96.9 / 115.5 |
| bfp8 x bfp8, HiFi2 | [-63, 63] | yes | 34.26 | 103.7 / - |
| split B = 32 hi + lo, LoFi | [-127, 127] | yes | 36.12 per logical tile | 62.2-66.6 |
| Int8, Int32 DST, HiFi4 | [-127, 127] | yes | 66.25 | 65.9 / 67.3 |
| bf16 HiFi2 / HiFi4 | [-127, 127] | no (bit-identical errors) | | |
| bf16 LoFi | [-63, 63] | no | 18.07 | |
| Int8 HiFi2 / HiFi3 / LoFi | [-127, 127] | no | | |

Known issue: grid runs with B DRAM pages of 512 KiB hung in the second launch; pages of at most 256 KiB never did (`--maxpage` uses one-tile pages for longer rows). Root cause not investigated.
