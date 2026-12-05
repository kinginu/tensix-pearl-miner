# probes: the experiments that justify the design

Each probe is a small tt-metal host program plus kernels, with scripts that run it on one chip and check every output element against an exact reference. They are not needed to mine.

| probe | what it measures | result |
|---|---|---|
| [`exact-matmul/`](exact-matmul/) | which FPU matmul configurations give a bit-exact integer product with a running accumulation over K, and their speed | bf16/bfp8 operands in [-63, 63] at HiFi2 into fp32 DST: exact on every element; Int8 needs HiFi4 and runs at half speed |
| [`transcript/`](transcript/) | exactness and cost of the V3 hash transcript on the device next to the exact GEMM | exact; +1.2 % with the transcript on the pack thread's SFPU and BLAKE3 on the data-movement RISCs; 137.4 TH/s burst |
| [`lowrank-lofi/`](lowrank-lofi/) | exactness and speed of LoFi schemes that use the low-rank noise structure to cut MVMUL issues | the 2-hit merge is inexact (lane rule); the parity-class merge is exact and 10 % fewer cycles, but slower under the power cap |
| [`wormhole/`](wormhole/) | the exact-matmul and transcript single-core probes on Wormhole | exact; transcript +0.2 %; BLAKE3 1381 cycles per compression (no Zbb) |
| [`zk-proof-cost/`](zk-proof-cost/) | cost of a ZK certificate per share (official gateway pool mode) | 5.5-6.9 s and 6 GB per share on 16 threads; public pools take plain proofs instead |

Build (any probe directory `D` with a `CMakeLists.txt`):

```
B=$TT_METAL_HOME/build/lib/cmake S=$TT_METAL_HOME/build/share/cmake
cmake -S D -B D/build -G Ninja -DCMAKE_CXX_COMPILER=clang++-20 -Dtt-metalium_DIR=$B/tt-metalium -Dfmt_DIR=$B/fmt \
  -Dnlohmann_json_DIR=$S/nlohmann_json -Dspdlog_DIR=$B/spdlog -Dtt-logger_DIR=$B/tt-logger -Dumd_DIR=$B/umd
cmake --build D/build
```

Every `run.sh` opens one chip (`TT_CHIP`, default 0), refuses to start if the chip or its board partner is held by another process, uses a private JIT cache, and on timeout sends SIGINT only. Logs go to `logs/` inside the probe. The step names P1..P4 in the scripts are: P1 single-core exactness, P2 accumulation snapshots, P3 wider ranges (split, Int8), P4 full chip.
