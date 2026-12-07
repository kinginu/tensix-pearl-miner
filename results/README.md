# results: the files behind the numbers in the documentation

| file | backs |
|---|---|
| `tenstorrent_measured.csv` | the Tenstorrent bars in the README figures, and the other headline measurements; column `basis` marks the one extrapolated row |
| `gpu_reference.csv` | third-party GPU hashrate and power, one row per source, with URL and fetch date |
| `network.csv` | difficulty, block reward, price used for the revenue figure and the README's revenue line |
| `single-chip/summary-12min.txt` | 92.3 TH/s sustained on one chip, 256 / 256 shares, completeness checks |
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
