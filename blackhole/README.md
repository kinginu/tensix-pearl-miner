# blackhole: device side for Blackhole (P300c)

The Blackhole device library and kernels. Build, run and pool mining go through the shared entry point (`../mine.sh`, `miner/pearl-miner`); the host side is in [`miner/`](../miner/), the parts shared with Wormhole in [`common/`](../common/). How it works: [docs/DESIGN.md](../docs/DESIGN.md).

| path | role |
|---|---|
| `dev.cpp` | device side as a C library: program setup, two command queues, two slots, parameter and hit pages, optional second B' buffer |
| `kernels/compute.cpp` | exact GEMM + SFPU transcript on the pack thread |
| `kernels/reader.cpp` | A' stream (row multicast), BLAKE3 on the BRISC |
| `kernels/writer.cpp` | B' panels from DRAM, BLAKE3 on the NCRISC |
| `transcript.h` | the SFPU transcript in raw Tensix instructions |

Each chip is opened by its own process as a single-chip mesh, with 110 worker cores (11 x 10, Tensix dispatch).
