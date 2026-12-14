# Changelog

Rates are in TH/s (10^12 int7 multiply-accumulates per second). Kernel versions are compared with the reference metric defined in [docs/RESULTS.md](docs/RESULTS.md) section 8: every chip of a machine measured on its own (one chip loaded at a time, offline mining, 8-minute runs, the first 2 minutes discarded), then averaged over the chips.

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
