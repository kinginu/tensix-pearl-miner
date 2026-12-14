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

Each chip is opened by its own process as a single-chip mesh.

## Worker grid

The grid is whatever tt-metal reports for the chip (`compute_with_storage_grid_size()`); nothing in the device library, the kernels or the host side assumes a core count. The width of a pass is n = cores x 3 x 32 x panels, so a larger grid does more work per pass in about the same time. At open the library prints the layout it chose, for example `11 x 10 = 110 workers (device grid 11 x 10), Tensix dispatch, NoC columns 1..7,10..13, A' multicast: one rectangle per row over columns 1..13 (non-Tensix columns 8,9 between the runs)`; the same text is in the `start` and `config` records of the run logs. `PEARL_NCORES`, if set, must equal the device's count, otherwise the miner closes the device and stops with a message.

| board (Blackhole) | Tensix dispatch (default) | Ethernet dispatch (`PB_DISPATCH_ETH=1`) |
|---|---|---|
| 2 harvested columns (P300c) | 11 x 10 = 110 | 12 x 10 = 120 in tt-metal's core descriptor; refused by tt-metal on the P300c, see below |
| 1 harvested column | 12 x 10 = 120 | 13 x 10 = 130 |
| no harvested column | 13 x 10 = 130 | 14 x 10 = 140 |

Tested on 110 workers and on reduced grids made with `PB_GRID_NX` / `PB_GRID_NY` (10 x 10, 9 x 10, 8 x 10, 7 x 10, 11 x 7, 9 x 9; [results/grids/blackhole.txt](../results/grids/blackhole.txt)); 120, 130 and 140 follow the same code path and are untested.

- **Dispatch** (`PB_DISPATCH_ETH=1`, `./mine.sh --dispatch-eth`, `miner.py --dispatch-eth`): tt-metal's dispatch runs on Ethernet cores, so the Tensix column it otherwise keeps becomes a worker column. With the tt-metal version tested, the P300c refuses it at open (`No core coordinate found at location: (0, 12, ETH, LOGICAL)`: the core descriptor lists 14 Ethernet dispatch cores, the chip has 12); the miner then stops with that message and the default stays Tensix dispatch.
- **Multicast rectangles**: each grid row's leader (logical x 0, the leftmost column) multicasts A' to its row. The worker columns form at most two runs in NoC coordinates (the Tensix columns on both sides of the DRAM and router columns). With `PB_ONERECT=1` one rectangle covers both runs, but only if every column between them holds no Tensix core in tt-metal's soc descriptor (`tt_metal/soc_descriptors/blackhole_140_arch.yaml`, or the file in `PB_SOC_DESC`); otherwise the library falls back to one rectangle per run and says why.
- **DRAM**: B' grows with the core count (1.47 GB at 110 cores and 32 panels, 1.87 GB at 140). `pb_open` checks that the buffers fit the free DRAM before allocating them and otherwise stops with the number of panels that would fit.
- **Smaller grid**: `PB_GRID_NX`, `PB_GRID_NY` take the first columns / rows of the grid (power experiments, tests). The hashes stay exact.

## Staged start

`PB_RAMP_MS=MS` (`./mine.sh --ramp-ms MS`, `--ramp-ms` of the miners; default off) starts the grid rows of a pass one after the other instead of all at once, for MS milliseconds after the first pass (and again after the chip was idle for more than 2 s). Each row leader delays its row's A' stream by y x step cycles (row y). With T the time of one row's work, the host sets step = T (1 - f) / (f NY) at the elapsed fraction f of MS (at most T): one row at a time at first, all rows running together by f = 1/2, then the stagger shrinks to 0. Only the start time of rows changes, not what they compute (golden-exact).

What it does and does not do, measured on a P300c chip with the firmware's power telemetry (about 8 samples per second; [results/grids/blackhole.txt](../results/grids/blackhole.txt)): during the ramp the load rises one grid row (a tenth of the chip) at a time, rows joining about 150 ms apart at first and less than 1 ms apart near the end, instead of all 110 cores within microseconds. At the telemetry's time scale it does not smooth the start: every pass still climbs from one row to its peak within about 150 ms, the largest rise between two samples stays at about 110 W (107 W without), and because the clock stays at 1350 MHz until the power limit acts, the peak sample is higher (171-173 W against 147-189 W without) and the chip reaches its steady 125 W after 6 s (5 s ramp) or 11 s (10 s ramp) instead of about 2 s. Whether it helps a supply that trips on the start-up step has to be checked on that supply.

## Kernel switches

Environment variables read when the device is opened (`pb_open`). An unset switch takes its default, which is the version 0.2.0 kernel. `PB_KERNEL=0.1.0` sets the default of every switch below to off, which gives the version 0.1.0 kernel (`0.2.0` or unset: the defaults; any other value makes `pb_open` fail); a switch set explicitly still wins, so single changes can be compared. The switches in effect are printed at start and stored in the `start` and `config` records of the run logs. How each change works: [docs/DESIGN.md](../docs/DESIGN.md) section 11.

| switch | 0.2.0 default | 0.1.0 | effect |
|---|---|---|---|
| `PB_FOLD` | 4 | 0 | matmul MOP: 0 stock LLK, 1 end op folded into the last MVMUL, 2 one MOP per K-step, 3 one MOP per row-chunk, 4 the same with the Dst half switched by the MOP |
| `PB_HO` | 1 | 0 | no math stall before the hand-over to the pack thread |
| `PB_DEFER` | 1 | 0 | state tile packed at the next visit of its Dst half |
| `PB_BSTG` | 1 | 0 | staggered B' page loads on an absolute, capped schedule |
| `PB_ONERECT` | 1 | 0 | one A' multicast rectangle per grid row, where the soc descriptor shows only non-Tensix columns between the worker runs (otherwise one per run) |
| `PB_W6` | 1 if P is even | 0 | exact 1 x 6 block: three B' panel slots, half-size A' ring; needs an even P (`pb_open` returns -7 otherwise) |
| `PB_T1H`, `PB_T1HN` | 0 | 0 | TRISC1 hashes 1 or 2 faces per device tile for the NCRISC on row leaders / other cores (needs `PB_FOLD` 3 or 4) |
| `PB_NBH` | 2 | 2 | faces a non-leader NCRISC hashes (its BRISC the rest) |

Example, the old kernel on chip 1: `PB_KERNEL=0.1.0 miner/pearl-miner offline 1 --mode golden --m 256 --panels 4`. Both versions are golden-exact; `miner/bench/kernel_ab.sh` runs them one after the other on one chip and `miner/bench/py/kernel_ab_summary.py` compares them.

Negative control: `PB_BMASK=-2` corrupts B' on the host (every E_B value made even); a golden check must then fail on every tile.

## Other boards (P150 and others)

The miner was developed on the P300c. On another Blackhole board, check in this order:

1. Look at the `layout:` line printed at start: worker count, dispatch, NoC columns, and which multicast rectangles were chosen.
2. Run golden mode on one chip before mining: `miner/pearl-miner offline CHIP --mode golden --m 256 --panels 4` (the self-check of `./mine.sh` does this too). It must report `"ok": true` for every nonce.
3. If golden mode fails or hangs, run it again with `PB_ONERECT=0` (one rectangle per run of columns, no reliance on the firmware's multicast opt-out); if that passes, mine with `PB_ONERECT=0` and report the board.
4. If the supply trips when the chips start, try `--ramp-ms` (for example 5000; see "Staged start" for what it does and does not change), or start the chips one at a time (`--chips`).

