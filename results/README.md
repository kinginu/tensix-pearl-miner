# results: the files behind the numbers in the documentation

Since version 0.2.0 the summaries quote per-chip kernel figures as the all-chip average (each chip measured alone, docs/RESULTS.md section 8); older single-chip files below stay as historical data.

| file | backs |
|---|---|
| `tenstorrent_measured.csv` | the Tenstorrent bars in the README figures, and the other headline measurements; column `basis`: `measured`, `extrapolated` (not measured), or `input power estimated` (rate measured, input power derived from the whole-box reading) |
| `gpu_reference.csv` | third-party GPU hashrate and power, one row per source, with URL and fetch date |
| `network.csv` | difficulty, block reward, price used for the revenue figure and the README's revenue line |
| `kernel-versions/blackhole.txt` | the reference metric: kernel 0.1.0 and 0.2.0 on each of 4 Blackhole chips, per-chip table and averages |
| `grids/blackhole.txt` | Blackhole grids: Ethernet dispatch (stock tt-metal's failure, 120 workers with the patch: golden mode and offline mining against 110), golden mode on 110 cores and on reduced grids (both kernels, `PB_W6`, `PB_ONERECT` and its fallback, must-fail controls), offline mining at 110 cores against the 0.2.0 reference, the staged start's power trace |
| `patches/blackhole.txt` | the optional tt-metal patches on 4 Blackhole chips: Dest clock gating at 110 and 120 workers, L2CPU off, all three patches against the defaults on stock tt-metal, Ethernet dispatch against Tensix dispatch, the measurement-conditions note (an idle-chip power effect of a telemetry logger), levers measured and not adopted |
| `undervolt/blackhole.txt` | Blackhole under-volting (experimental): firmware curves of four chips, rate and exactness per set voltage, paired comparisons against the defaults with 110 and 120 workers, soaks, four chips at once, the failures at lower voltage (message silence, board leaving the bus, light-load error map); the supervisor's over-voltage reaction on hardware (both branches) |
| `kernel-versions/golden.txt` | golden mode of both kernel versions on Blackhole, and of the 0.2.0 host code and the ported switches on one Wormhole chip, with the must-fail control |
| `kernel-versions/wormhole.txt`, `wormhole-port-ab.txt`, `wormhole-mesh-pool.txt` | Wormhole kernel 0.2.0 against 0.2.1: the reference metric on 8 chips, same-chip runs of each change, one board as a mesh offline and on a pool |
| `pool/stability-v020-50h.txt` | kernel 0.2.0 on a pool for 50.4 h on two chips: shares, completeness checks |
| `gddr/blackhole.txt` | Blackhole GDDR bank subset and parking: golden mode, the exit paths, re-parking after a foreign power message, feature on against off, two chips through the supervisor; four chips with under-volting on a pool for an hour against both features off |
| `defaults/blackhole.txt` | the default path of release 0.3.0 on two Blackhole chips: Ethernet dispatch refused and the fallback to Tensix dispatch on stock tt-metal (with GDDR parking), Ethernet dispatch on the patched tree, the quick under-volting verification and mode auto through the supervisor, the start-up question at a pseudo-terminal |
| `single-chip/summary-12min.txt` | historical (kernel 0.1.0, one chip): 92.3 TH/s over 12 min, 256 / 256 shares, completeness checks |
| `single-chip/summary-smoke.txt` | a 2.5-minute run of the same kind (reference for the smoke test) |
| `multi-chip/summaries.txt` | 348 TH/s for four chips, board input power, power model, fewer-cores sweep, fidelity power test |
| `pool/pool-run-24h.txt` | 23 h 48 min pool run: 328.8 TH/s, 3,172 / 3,175 shares accepted |
| `pool/stages.txt` | the shorter pool stages before the continuous run |
| `pool/second-box.txt` | a second, independent QuietBox: 340.8 TH/s on the pool, per chip, board input power |
| `pool/job-switch.txt` | 341.3 TH/s on the pool after the faster job switches, per chip, with the windows before |
| `wormhole/n300.txt` | Wormhole n300: single chips, a board as a 1 x 2 mesh (52.88 / 54.50 TH/s timing), pool runs (53.55 TH/s one board, 109.1 two boards), core-count sweep, power fit, the earlier sequential-run correction |
| `transcript/grid_timing.log`, `grid.log` | 137.4 TH/s burst, +1.2 % transcript overhead, full-chip exactness |
| `transcript/timing_probe.log`, `blake3_probe.log` | single-core transcript overlap and BLAKE3 cost |
| `exact-matmul/p4.log`, `p4_modes.log`, `p2_exact.log` | full-chip exactness and throughput of each FPU configuration, snapshot exactness |
| `lowrank-lofi/` | model evaluation table, silicon probe and timing of the low-rank schemes |

Raw per-pass logs, telemetry traces and wire logs are not included. These summaries were printed by the scripts in `miner/py/summarize.py`, `miner/bench/py/box_summary.py` and `miner/py/stage_summary.py`; host-specific paths and board serial suffixes were removed.
