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

The grid is whatever tt-metal reports for the chip (`compute_with_storage_grid_size()`); nothing in the device library, the kernels or the host side assumes a core count. The width of a pass is n = cores x 3 x 32 x panels. At open the library prints the layout it chose, for example `11 x 10 = 110 workers (device grid 11 x 10), Tensix dispatch, NoC columns 1..7,10..13, A' multicast: one rectangle per row over columns 1..13 (non-Tensix columns 8,9 between the runs)`; the same text is in the `start` and `config` records of the run logs. `PEARL_NCORES`, if set by the user (not 0), must equal the device's count; otherwise the miner closes the device and exits with code 6 (configuration error).

**Tested** (P300c; [results/grids/blackhole.txt](../results/grids/blackhole.txt), [results/patches/blackhole.txt](../results/patches/blackhole.txt)): 110 workers with Tensix dispatch; 120 workers with Ethernet dispatch on a patched tt-metal (golden-exact on 4 chips, +1.2 % offline at the same power, mean over 4 chips); reduced grids made with `PB_GRID_NX` / `PB_GRID_NY` (10 x 10, 9 x 10, 8 x 10, 7 x 10, 11 x 7, 9 x 9) in golden mode. **Not run**: 130 and 140 workers, which are what tt-metal's core descriptors (`tt_metal/core_descriptors/blackhole_140_arch*.yaml`) give for their `unharvested` entry, a grid of 14 Tensix columns (130 with Tensix dispatch, 140 with Ethernet dispatch, which needs the patch), and 120 with Tensix dispatch for their `1xharvested` entry (13 columns).

| descriptor grid (`tt_metal/core_descriptors/blackhole_140_arch*.yaml`) | Tensix dispatch (default) | Ethernet dispatch (`PB_DISPATCH_ETH=1`) |
|---|---|---|
| 12 Tensix columns (`2xharvested`; the P300c) | 11 x 10 = 110, tested | 12 x 10 = 120, tested with the tt-metal patch |
| 13 Tensix columns (`1xharvested`) | 12 x 10 = 120 per the descriptor, not run | 13 x 10 = 130 per the descriptor, needs the patch, not run |
| 14 Tensix columns (`unharvested`) | 13 x 10 = 130 per the descriptor, not run | 14 x 10 = 140 per the descriptor, needs the patch, not run |

- **Dispatch** (`PB_DISPATCH_ETH=1`; accepted by `./mine.sh --dispatch-eth`, `miner.py --dispatch-eth` and `pool_miner.py --dispatch-eth`): asks tt-metal to run dispatch on Ethernet cores, so the Tensix column it otherwise keeps becomes a worker column. It needs a patched tt-metal: stock tt-metal cannot open a Blackhole chip with Ethernet dispatch, for two independent reasons that apply to every Blackhole board with Ethernet: tt-metal's Ethernet-dispatch core descriptor (`tt_metal/core_descriptors/blackhole_140_arch_eth_dispatch.yaml`) lists logical Ethernet cores 0..13, while UMD numbers logical Ethernet cores over the enabled channels only (`translate_eth_coords` in UMD's `device/coordinates/blackhole_coordinate_manager.cpp`) and the public firmware's harvesting code leaves at most 12 of the 14 Ethernet tiles enabled (tt-zephyr-platforms `lib/tenstorrent/bh_arc/harvesting.c`); and the link budget for kernels on idle Ethernet cores (24 KiB, shared with the firmware text) is too small for the dispatch kernels. [patches/README.md](../patches/README.md) has a two-part patch for both and how to apply it. Without it the open fails with `No core coordinate found at location: (0, 12, ETH, LOGICAL)` and the miner stops with that message, a pointer to the patch and exit code 6. With it, one P300c chip opened with 12 x 10 = 120 workers: golden-exact with kernel 0.2.0 and 0.1.0 at two shapes and with `PB_ONERECT` on and off, the must-fail control failed, and offline mining ran 1.2 % faster than Tensix dispatch at the same core power (mean over 4 chips; the clock drops by about 7 %, cycles per pass unchanged). At 120 workers a P300c chip runs close to its 800 MHz clock floor (`asic_fmin: 800` in tt-zephyr-platforms `boards/tenstorrent/tt_blackhole/spirom_data_tables/P300C_L/fw_table.txt`) with core power still at about 125 W, so the extra cores only partly turn into rate. Other boards were not run.
- **Multicast rectangles**: each grid row's leader (logical x 0, the leftmost column) multicasts A' to its row. On the tested layouts the worker columns form at most two runs in NoC coordinates (the Tensix columns on both sides of the DRAM and router columns). With `PB_ONERECT=1` one rectangle covers both runs, but only if every column between them holds no Tensix core in tt-metal's soc descriptor (`tt_metal/soc_descriptors/blackhole_140_arch.yaml`, or the file in `PB_SOC_DESC`). Otherwise the library uses one rectangle per run, the switch string shows `PB_ONERECT=0`, and the reason is logged and stored in the run logs (`onerect_fallback`). The check compares against tt-metal's static descriptor; it cannot detect how a particular board's firmware treats multicast to the columns in between. The library accepts up to three rectangles per row, but no tested layout uses the third.
- **DRAM**: B' grows with the core count (1.47 GB at 110 cores and 32 panels; 1.87 GB at 140 by the same formula). `pb_open` checks that the buffers fit the free DRAM before allocating them and otherwise stops with the number of panels that would fit.
- **Smaller grid**: `PB_GRID_NX`, `PB_GRID_NY` (positive integers) take the first columns / rows of the grid, for power experiments and tests. The hashes stayed exact on every Blackhole grid tested; on Wormhole they are not re-tested by this change.
- **Configuration errors** (exit code 6): a core-count mismatch, an invalid switch, `PB_GRID_NX` / `PB_GRID_NY` or `PB_RAMP_MS` value, buffers too large for DRAM, or a dispatch type tt-metal refuses (Ethernet dispatch without the patch). The supervisor disables the chip at once and shows the message in `./mine.sh status` instead of restarting it.

## tt-metal patches (optional)

Two more patches in [patches/](../patches/README.md) lower the power the chip spends outside the miner's work, so the clock at the power limit rises: **Dest clock gating** (tt-metal's firmware turns off the Dst register-file clock gaters that the hardware enables from reset; +1.8 % at 110 workers, +1.9 % at 120, mean over 4 chips) and **L2CPU off** (tt-metal's UMD keeps the chip's X280 CPU clocks running while the device is open; +0.4 %). With all three patches, 120 workers and Ethernet dispatch, a P300c chip mined 3.7 % faster than the defaults on stock tt-metal (mean over 4 chips). None of this is in upstream tt-metal, nothing in this repository applies the patches, and the miner does not detect them: run golden mode after applying them. The Dest clock-gating patch takes effect only after tt-metal's precompiled firmware is regenerated (patches/README.md).

## Staged start (experimental)

`PB_RAMP_MS=MS` (accepted by `./mine.sh --ramp-ms MS` and `--ramp-ms` of the miners; a non-negative number, default off; Blackhole only) delays the start of grid row y of a pass by y x step cycles, for MS milliseconds after the first pass and again after the chip was idle for more than 2 s. With T the time of one row's work, the host sets step = T (1 - f) / (f NY) at the elapsed fraction f of MS (at most T, and clamped so a pass stays within the 32-bit cycle counter). Only the start time of rows changes, not what they compute (golden-exact).

Measured on a P300c chip with the firmware's power telemetry, about 8 samples per second ([results/grids/blackhole.txt](../results/grids/blackhole.txt)):

| run | largest rise between samples | peak sample | steady at 125 W after |
|---|---:|---:|---:|
| no ramp (two 3-minute runs) | 107 W | 147 W | 2.2 s |
| no ramp (start of a 5-minute run) | 151 W | 189 W | 5.4 s |
| `PB_RAMP_MS=5000` | 108 W | 171 W | 6.4 s |
| `PB_RAMP_MS=10000` | 109 W | 173 W | 11.1 s |

No reduction of the rise or the peak is visible at this resolution; the telemetry cannot show the load steps within a pass. The rate after the ramp is unchanged; the cost of ramps after idle gaps during pool mining was not measured.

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

## Other boards

Not tested on any Blackhole board other than the P300c. On another board, check in this order:

1. Look at the `layout:` line printed at start: worker count, dispatch, NoC columns, and which multicast rectangles were chosen.
2. Run golden mode on one chip before mining: `miner/pearl-miner offline CHIP --mode golden --m 256 --panels 4` (the self-check of `./mine.sh` does this too). It must report `"ok": true` for every nonce.
3. If golden mode fails or hangs, run it again with `PB_ONERECT=0` (one rectangle per run of columns); if that passes, mine with `PB_ONERECT=0`.

