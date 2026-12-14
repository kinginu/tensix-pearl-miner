# blackhole: device side for Blackhole (P300c)

The Blackhole device library and kernels. Build, run and pool mining go through the shared entry point (`../mine.sh`, `miner/pearl-miner`); the host side is in [`miner/`](../miner/), the parts shared with Wormhole in [`common/`](../common/). How it works: [docs/DESIGN.md](../docs/DESIGN.md).

| path | role |
|---|---|
| `dev.cpp` | device side as a C library: program setup, two command queues, two slots, parameter and hit pages, optional second B' buffer |
| `kernels/compute.cpp` | exact GEMM + SFPU transcript on the pack thread |
| `kernels/fold_mop.h` | the matmul MOPs of `PB_FOLD` (one MOP per K-step or per row-chunk) |
| `kernels/w6.h` | block schedule and B' panel order of `PB_W6` |
| `kernels/t1hash.h` | TRISC1 hashing with per-face claims (`PB_T1H`, off by default) |
| `kernels/reader.cpp` | A' stream (row multicast), BLAKE3 on the BRISC |
| `kernels/writer.cpp` | B' panels from DRAM, BLAKE3 on the NCRISC |
| `transcript.h` | the SFPU transcript in raw Tensix instructions |

Each chip is opened by its own process as a single-chip mesh, with 110 worker cores (11 x 10, Tensix dispatch).

## Kernel switches

Environment variables read when the device is opened (`pb_open`). An unset switch takes its default, which is the version 0.2.0 kernel. `PB_KERNEL=0.1.0` sets the default of every switch below to off, which gives the version 0.1.0 kernel (`0.2.0` or unset: the defaults; any other value makes `pb_open` fail); a switch set explicitly still wins, so single changes can be compared. The switches in effect are printed at start and stored in the `start` and `config` records of the run logs. How each change works: [docs/DESIGN.md](../docs/DESIGN.md) section 11.

| switch | 0.2.0 default | 0.1.0 | effect |
|---|---|---|---|
| `PB_FOLD` | 4 | 0 | matmul MOP: 0 stock LLK, 1 end op folded into the last MVMUL, 2 one MOP per K-step, 3 one MOP per row-chunk, 4 the same with the Dst half switched by the MOP |
| `PB_HO` | 1 | 0 | no math stall before the hand-over to the pack thread |
| `PB_DEFER` | 1 | 0 | state tile packed at the next visit of its Dst half |
| `PB_BSTG` | 1 | 0 | staggered B' page loads on an absolute, capped schedule |
| `PB_ONERECT` | 1 | 0 | one A' multicast rectangle per grid row |
| `PB_W6` | 1 if P is even | 0 | exact 1 x 6 block: three B' panel slots, half-size A' ring; needs an even P (`pb_open` returns -7 otherwise) |
| `PB_T1H`, `PB_T1HN` | 0 | 0 | TRISC1 hashes 1 or 2 faces per device tile for the NCRISC on row leaders / other cores (needs `PB_FOLD` 3 or 4) |
| `PB_NBH` | 2 | 2 | faces a non-leader NCRISC hashes (its BRISC the rest) |

Example, the old kernel on chip 1: `PB_KERNEL=0.1.0 miner/pearl-miner offline 1 --mode golden --m 256 --panels 4`. Both versions are golden-exact; `miner/bench/kernel_ab.sh` runs them one after the other on one chip and `miner/bench/py/kernel_ab_summary.py` compares them.

Negative control: `PB_BMASK=-2` corrupts B' on the host (every E_B value made even); a golden check must then fail on every tile.
