# Changelog

Rates are in TH/s (10^12 int7 multiply-accumulates per second). Kernel versions are compared with the reference metric defined in [docs/RESULTS.md](docs/RESULTS.md) section 8: every chip of a machine measured on its own (one chip loaded at a time, offline mining, 8-minute runs, the first 2 minutes discarded), then averaged over the chips.

## Unreleased

Blackhole: the worker grid comes from the device instead of being fixed at 110 cores. Tested on a P300c with 110 workers and with reduced grids (below); 120, 130 and 140 workers are the counts tt-metal's core descriptors give for other harvesting and dispatch settings, and were not run. The kernel and its results on the P300c are unchanged.

- **Worker grid from the device.** The host side derives the core count, the pass width n, the panel arithmetic and the default offline share-bound rate from the opened chip. `PEARL_NCORES`, if the user sets it (not 0), must equal the device's count; otherwise the miner closes the chip and exits with the configuration-error code. On Wormhole the value `env.sh` exports is not treated as an expectation, as in 0.2.0. The layout chosen at open (grid, dispatch, NoC columns, multicast rectangles) is printed and stored in the run logs; the status screen shows the cores per chip.
- **Tested** ([results/grids/blackhole.txt](results/grids/blackhole.txt); one P300c chip, firmware 19.15.0.0, tt-metal `b0eb80aa` with one unrelated ttnn kernel fix):
  - 110 workers: golden mode of kernel 0.2.0 and 0.1.0 at two shapes, the must-fail control, a 5-minute offline mining run (205.1 M cycles per pass, as with 0.2.0), a 15-minute pool run.
  - Reduced grids with `PB_GRID_NX` / `PB_GRID_NY`, golden mode: 10 x 10 and 9 x 10 with kernel 0.2.0 and 0.1.0; 10 x 10 with `PB_W6=0`; 9 x 10 with 3 panels (W6 off) and with `PB_ONERECT=0`; 8 x 10, 7 x 10, 11 x 7 and 9 x 9 with the 0.2.0 defaults only; the must-fail control at 9 x 10.
  - Not run: 120, 130 and 140 workers, Ethernet dispatch (refused on the P300c, below), and layouts that need three multicast rectangles per row.
- **Ethernet dispatch option** (`PB_DISPATCH_ETH=1`, `./mine.sh --dispatch-eth`, `--dispatch-eth` of the miners): meant to turn tt-metal's Tensix dispatch column into workers. With the tt-metal version tested the P300c refuses it at open (its core descriptor lists 14 Ethernet dispatch cores, the chip has 12); the miner reports tt-metal's message and exits with the configuration-error code. It has not opened a device here.
- **Self-checking one-rectangle multicast**: `PB_ONERECT=1` merges a row's two worker runs into one multicast rectangle only if every column between them holds no Tensix core in tt-metal's soc descriptor; otherwise it uses one rectangle per run, reports `PB_ONERECT=0` in the switch string and records the reason in the run logs. The check reads tt-metal's static descriptor and cannot detect board-specific multicast behaviour. The code accepts up to three rectangles per row; no tested layout needs more than two.
- **Staged start, experimental** (`PB_RAMP_MS=MS`, `./mine.sh --ramp-ms MS`; off by default): for MS milliseconds at start and after an idle period, each grid row of a pass starts a little later than the one before. Golden-exact, and the mining rate after the ramp is unchanged. On a P300c no reduction of the start-up power rise or peak is visible at the firmware telemetry's resolution (about 8 samples per second): the largest rise between samples was 108-109 W with it and 107-151 W without, the peak sample 171-173 W with it and 147-189 W without. Any benefit for a supply that trips on the load step is unproven ([blackhole/README.md](blackhole/README.md), "Staged start").
- **Configuration errors stop instead of looping**: a core-count mismatch, an invalid switch or `PB_RAMP_MS` value, buffers that do not fit DRAM, or a dispatch type tt-metal refuses make the miners exit with code 6; the supervisor then disables the chip at once and shows the miner's message in the status. `pb_open` checks that the buffers fit the free DRAM (the hint respects the even panel count of W6) and closes the device on its own error returns.
- `pearl-miner start` passes the documented device switches (`PB_DISPATCH_ETH`, `PB_RAMP_MS`, the kernel switches, `PB_GRID_NX` / `PB_GRID_NY`, `PB_SOC_DESC`) to the miners and prints them. Offline: `--nominal-tmacs-core` (default 1.249 T MAC/s per core on Blackhole) when `--nominal-tmacs` is not given.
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
