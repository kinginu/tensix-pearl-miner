# probes/wormhole: the single-core probes on Wormhole

The Wormhole versions of [`exact-matmul/probe`](../exact-matmul/) and [`transcript/probe`](../transcript/). Build each directory as described in [probes/README.md](../README.md); `run.sh` runs a probe binary on chip `TT_CHIP` (default 0) with the same guards as the Blackhole probes.

| path | role |
|---|---|
| `exact-matmul/` | single-core exactness and timing: `sweep_p1.sh` (bf16 / bfp8, HiFi2, [-63, 63], must-fail controls), `timing_p1.sh` |
| `transcript/` | the transcript on one core against golden vectors from `probes/transcript/tools/`: `exact_p2.sh`, `timing_p2.sh`; the kernels use `wormhole/transcript_wh.h` |

Results: [docs/RESULTS.md](../../docs/RESULTS.md) section 7.
