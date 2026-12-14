# Changelog

Rates are in TH/s (10^12 int7 multiply-accumulates per second). Kernel versions are compared with the reference metric defined in [docs/RESULTS.md](docs/RESULTS.md) section 8: every chip of a machine measured on its own (one chip loaded at a time, offline mining, 8-minute runs, the first 2 minutes discarded), then averaged over the chips.

## Unreleased

Blackhole boards with any worker grid. The kernel and its results on the P300c are unchanged.

- **The worker grid comes from the device.** The host side derives the core count, the pass width n, the panel arithmetic and the default offline share-bound rate from the opened chip; nothing assumes 110 cores any more. `PEARL_NCORES`, if set, must equal the device's count or the miner closes the chip and stops with a message. The layout chosen at open (grid, dispatch, NoC columns, multicast rectangles) is printed and stored in the run logs; the status screen shows the cores per chip.
- **Supported grids**: whatever tt-metal reports, 110, 120, 130 or 140 workers on Blackhole depending on harvesting and dispatch. Tested on 110 (golden mode of both kernels, the must-fail control, a 5-minute mining run at the 0.2.0 cycle count) and on reduced grids made with `PB_GRID_NX` / `PB_GRID_NY` (10 x 10, 9 x 10, 8 x 10, 7 x 10, 11 x 7, 9 x 9; golden-exact with both kernels, `PB_W6` and `PB_ONERECT` on and off). 120, 130 and 140 follow the same code path and are untested ([results/grids/blackhole.txt](results/grids/blackhole.txt); tt-metal 159280f0, firmware 19.15.0.0).
- **Ethernet dispatch option** (`PB_DISPATCH_ETH=1`, `./mine.sh --dispatch-eth`, `--dispatch-eth` of the miners): one more worker column where tt-metal allows it. With the tt-metal version tested, the P300c refuses it at open (its core descriptor lists 14 Ethernet dispatch cores, the chip has 12); the miner reports tt-metal's message and stops.
- **Self-checking one-rectangle multicast**: `PB_ONERECT=1` merges a row's two worker runs into one multicast rectangle only if every column between them holds no Tensix core in tt-metal's soc descriptor; otherwise it falls back to one rectangle per run and logs why. Up to three rectangles per row are supported.
- **Staged start** (`PB_RAMP_MS=MS`, `./mine.sh --ramp-ms MS`; off by default): for MS milliseconds at start and after an idle period, the grid rows of each pass start one after the other, so the load rises one row at a time instead of all cores at once. Golden-exact. At the firmware telemetry's time scale (about 8 samples per second) it does not lower the start-up rise on a P300c (about 110 W between two samples with and without) and the peak sample is higher (171-173 W against 147-189 W) because the clock stays high until the power limit acts; whether it helps a supply that trips on the load step has to be checked on that supply ([blackhole/README.md](blackhole/README.md), "Staged start").
- `pb_open` checks that the buffers fit the free DRAM (B' grows with the core count) and closes the device on its own error returns; the miners name the failing check.
- `pearl-miner start` passes `PB_*` variables on to the miners. Offline: `--nominal-tmacs-core` (default 1.249 T MAC/s per core on Blackhole) when `--nominal-tmacs` is not given.
- Note for P150 and other boards: check the `layout:` line, run golden mode on one chip first, and if it fails use `PB_ONERECT=0` ([blackhole/README.md](blackhole/README.md), "Other boards").

## 0.2.0 (2026-12-14)

Blackhole kernel. The Wormhole kernel is unchanged by default.

- **Blackhole kernel about 7 % faster at the same power: 91.3 -> 97.7 TH/s per chip** (mean over the 4 chips of a QuietBox, one chip loaded at a time, offline, 8-minute runs; paired gain per chip +7.0 %, median +6.9 %, range +6.6 to +7.5 %). A pass takes 10 % fewer device cycles (227.9 -> 205.1 M). The chips stay at their 125 W core-rail limit (124.4 W in both versions) and the firmware clock drops a little (920 -> 885 MHz), so the energy per multiply-accumulate falls by 6.5 % (1.36 -> 1.27 pJ on the core rail).
  - One matmul MOP per row-chunk and a hand-over to the pack thread without a stall (`PB_FOLD=4`, `PB_HO=1`, `PB_DEFER=1`).
  - Staggered B' page loads, so the 110 cores no longer read the same page at once (`PB_BSTG=1`).
  - One multicast rectangle per grid row instead of two (`PB_ONERECT=1`).
  - Exact 1 x 6 block: each A' tile is used for twice as many tile-matmuls, halving A' traffic (`PB_W6=1`; needs an even panel count, which the miner uses).
  - How they work: [docs/DESIGN.md](docs/DESIGN.md) section 11. All are switches; `PB_KERNEL=0.1.0` runs the 0.1.0 kernel for comparison ([blackhole/README.md](blackhole/README.md)).
- Stability: two chips mined on a pool with the 0.2.0 kernel for 50.4 h: 3,912 shares accepted, 0 rejected, 0 locally invalid, 783 of 783 completeness checks equal, no hangs or restarts ([results/pool/stability-v020-50h.txt](results/pool/stability-v020-50h.txt)).
- Optional TRISC1 hashing (`PB_T1H`, off) with per-face claims, so the pack thread can never wait on TRISC1.
- A pass the device refuses to start makes the miner close the chip and exit with code 5, which the supervisor counts as a failure (exit code 3 stays reserved for a pool halt).
- Version shown by `./mine.sh --version`, `miner.py --version` and at start; run logs record the version and the kernel switches (on Wormhole the three ported switches).
- Golden mode: `--nonces N`. Negative control `PB_BMASK=-2` (corrupts B' on the host; a golden check must fail).
- Measurement tools: `miner/bench/kernel_ab.sh` and `miner/bench/py/kernel_ab_summary.py` (the reference metric above).
- Wormhole: tested with the 0.2.0 host code (golden mode exact on one n300 chip, must-fail control fails; the 1 x 2 mesh mode was not re-run). `PB_HO`, `PB_DEFER` and `PB_BSTG` are ported to the Wormhole kernel behind switches, off by default (exact, rate not yet measured); `PB_FOLD` and `PB_W6` are not ported; `PB_ONERECT` is not needed there ([wormhole/README.md](wormhole/README.md)). `PEARL_N300_CHIP=L|R` runs one chip of an n300 alone.
- Summaries now use the all-chip average for per-chip kernel figures; whole-machine pool results of 0.1.0 stay as measured.

## 0.1.0 (2026-12-07)

First release: Pearl V3 miner for Tenstorrent Blackhole (P300c) and Wormhole (n300). Exact int7 NoisyGEMM on the Tensix FPU (HiFi2, bfp8 operands, fp32 Dst with a bias), the hash transcript on the SFPU of the pack thread, BLAKE3 on the data-movement RISCs, one-command start (`./mine.sh`), pool client, supervisor, local verification of every share and completeness checks. Measured with this kernel: a QuietBox (4 Blackhole chips) at 341 TH/s effective on a pool, two n300 boards at 109 TH/s on a pool (README, [docs/RESULTS.md](docs/RESULTS.md)).
