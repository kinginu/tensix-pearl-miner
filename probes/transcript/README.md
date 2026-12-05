# transcript: the V3 hash transcript on the device

- `proto/transcript.py`: numpy model of the device algorithm (bias, per-lane fix-up, jackpot pre-rotation), checked bit for bit against `golden/pearl_golden.py`.
- `common/`: `transcript.h` (the SFPU transcript in raw Tensix instructions), `blake3_1block.h` (one keyed BLAKE3 compression, device and host), `hashing.h` (per hash tile readout, hash, compare, hits).
- `probe/`: one core. `grid/`: 110 cores (the design the miner uses).
- `tools/genvec.py` (small golden vectors), `tools/genbig.py` (large vectors with a fast exact reference; `--selftest` proves it equal to the golden model), `tools/check.py`, `tools/check_grid.py` (bit-exact checks).

No device needed:

```
(cd proto && CHECK_KERNEL_SCHEME=1 ../../../.venv/bin/python transcript.py --seeds 1,2,3)
../../.venv/bin/python tools/genbig.py --selftest
```

On a device:

```
../../.venv/bin/python tools/genvec.py --m 256 --n 192 --k 4160 --seed 3 --frac 0.03 --out vecs/s3_256x4160x192
../../.venv/bin/python tools/genbig.py --m 8192 --n 10560 --k 4160 --seed 21 --out vecs/g8192_k4160
./one.sh TR1 logs/exact_probe.log vecs/s3_256x4160x192 --tr 1 --dumpc
./one.sh CTRL logs/exact_probe.log vecs/s3_256x4160x192 --tr 1 --perturb 200,1000     # must fail in hash row 12 only
./timing.sh TR1 logs/timing_probe.log --tr 1 --ct 3                                   # --tr 0|1|2|3|4
./gone.sh G logs/grid.log vecs/g8192_k4160 --vstride 1 --reps 0 --ncf --hsplit          # full verification
./gone.sh G logs/grid.log vecs/g8192_k4160 --vstride 0 --reps 5 --ncf --hsplit          # timing, hits checked
```

`--tr`: 0 GEMM only, 1 transcript on the pack thread (other DST half), 2 transcript on the math thread (serial), 3 transcript alone, 4 transcript on the half math is writing (timing only).

Results: [docs/RESULTS.md](../../docs/RESULTS.md) sections 1-3, `results/transcript/`.

| k | mechanism | cycles per tile-matmul | chip TH/s steady (1350 MHz) | overhead |
|---|---|---:|---:|---:|
| 4160 | GEMM only | 35.01 | 139.01 | 0 |
| 4160 | + SFPU transcript | 35.29 | 137.89 | +0.8 % |
| 4160 | full (transcript + BLAKE3 + hits) | 35.42 | 137.39 | +1.2 % |
| 16448 | full | 35.74 | 136.14 | +0.5 % |

Single core: transcript on the pack thread 35.01-35.02 cycles per tile-matmul vs 35.00-35.04 without; on the math thread (serial) 60.74 (+73 %). BLAKE3: 909 cycles per compression on NCRISC.
