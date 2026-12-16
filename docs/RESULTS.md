# Measured results

Blackhole numbers were measured in 2026-11/12 on one host with two Tenstorrent P300c boards (four Blackhole ASICs, a QuietBox; firmware bundle 19.15.0.0, KMD 2.11.0, 16-thread x86 host CPU, about 250 GB RAM), with a second, independent QuietBox in section 5, Wormhole numbers on n300 boards (section 7), unless marked estimated, modelled or extrapolated. Hashrate is in MAC/s: one Pearl "hash" is one int7 x int7 multiply-accumulate (PROTOCOL.md section 20), so 1 TH/s = 10^12 MAC/s. "Effective" rates count hash tiles fully processed x 256 x 4096 MAC divided by wall time, including job switches, share checks and every other overhead. The files behind each table are in `results/`.

**How we measure kernel versions (the reference metric).** Per-chip kernel figures (rate, cycles per pass, clock, power, efficiency) come from every chip of a machine measured on its own: one chip loaded at a time, the other chips idle, offline mining with share verification and completeness checks (`miner/bench/kernel_ab.sh`), the same tree and shape for every version (m 16384, 32 panels, a new job every 190 s), 8 minutes per version and chip, versions alternated in order from chip to chip, the first 2 minutes of each run discarded. Each quantity is averaged over the chips: the mean, and with 5 or more chips the trimmed mean without the lowest and the highest chip, with fewer chips the median. Version gains are paired per chip (new / old - 1) and averaged the same way (`miner/bench/py/kernel_ab_summary.py`). These figures describe one loaded chip and are not full-machine rates; whole-machine results (several chips at once, pool runs) are a separate quantity and are labelled as such. Earlier single-chip figures are replaced by this metric; the raw files stay in `results/`. Measurement conditions: the kernel-version figures below were taken while a telemetry logger on the test host held every chip open in a way that kept the idle chips' power flags on; that warms the loaded chip and lowers its one-chip-loaded rate by about 1-1.7 %. Gains measured as pairs under the same conditions are not affected; the tt-metal-patch figures at the end of section 8 were taken without that effect ([results/patches/blackhole.txt](../results/patches/blackhole.txt), section 4).

**The comparison figures in the README.** The Blackhole and Wormhole chip bars are this metric, one bar per kernel version (Blackhole: 4 chips of one QuietBox; Wormhole: 8 chips of four n300 boards). The board and box bars are whole machines on a pool (Blackhole kernel 0.1.0, Wormhole kernel 0.1.0-0.2.0); the Wormhole box is an extrapolation and drawn as an estimate. GPU bars are third-party figures (WhatToMine's GPU table and the READMEs of two open-source GPU miners, one row per source in `results/gpu_reference.csv`); where sources disagree the bar shows the range. Power is the device's input power: the board 12 V input for Blackhole (firmware telemetry of the whole QuietBox with 4 loaded chips; a quarter of it per chip for both kernel versions, so the per-chip input efficiency combines a one-chip-loaded rate with a four-chip input share and is drawn as an estimate), the board power the source reports for the GPUs; Wormhole input power was not measured, only its core rail (marker). Host power is not included anywhere. Revenue uses the difficulty, block reward and price in `results/network.csv`. Data: `results/tenstorrent_measured.csv`; regenerate with `.venv/bin/python tools/make_figures.py`.

## 1. Headline

| quantity | value | conditions | file |
|---|---:|---|---|
| per chip, kernel 0.2.0 | **97.7 TH/s** | reference metric: mean over the 4 chips of a QuietBox, one chip loaded at a time, offline, 8-minute runs; 885 MHz, 124.4 W VCORE, 205.1 M cycles per pass | `results/kernel-versions/blackhole.txt` |
| per chip, kernel 0.1.0 | 91.3 TH/s | same method; 920 MHz, 124.4 W, 227.9 M cycles per pass | same |
| kernel 0.2.0 against 0.1.0 | **+7.0 %** per chip (range +6.6 to +7.5 %) | paired per chip, same power | same |
| transcript + hashing overhead | **+1.2 %** (k 4160), +0.5 % (k 16448) | vs the same exact GEMM without transcript (kernel 0.1.0) | `results/transcript/grid_timing.log` |
| sustained, 4 chips at once (kernel 0.1.0) | **348.1 TH/s** | 16 min offline mining, 6 jobs per chip, ASICs 71-76 C | `results/multi-chip/summaries.txt` (s4_all4) |
| sustained, 4 chips, on a pool (kernel 0.1.0) | **341.3 TH/s** | 1.02 h on HeroMiners after the faster job switches and the previous-job policy (miner/README.md) | `results/pool/job-switch.txt` |
| sustained, 4 chips, on a pool, long run | **328.8 TH/s** | 23 h 48 min on HeroMiners with the previous job-switch code, a new job every ~31 s | `results/pool/pool-run-24h.txt` |
| pool shares | **3,172 accepted of 3,175 submitted**; 0 rejected as invalid, 1 rejected as stale, 2 unanswered | the 23 h 48 min run | same |
| VCORE power per chip | 123.7-124.9 W | the per-ASIC TDP limit is 125 W | |
| board input power, 4 chips | **1,054 W** mean (1,156 W max) | firmware INPUT_POWER of both boards, 10 Hz | `results/multi-chip/summaries.txt` |
| efficiency, core rail | **0.79 TH/s per W** per chip with kernel 0.2.0, 0.73 with 0.1.0 (reference metric, ASIC about 59 C); 0.70 for the 4-chip box at 71-76 C (0.1.0) | VCORE telemetry only | `results/kernel-versions/blackhole.txt` |
| efficiency, board input | **0.33 TH/s per W** offline, 0.32 on the pool | 348.1 / 1,054 W and 341.3 / 1,054 W; host not included | |
| second QuietBox, 4 chips, on a pool (kernel 0.1.0) | **340.8 TH/s** | one steady hour, firmware 19.17.1.0, 232 / 232 shares accepted; the first box did 337.4 in the same hour | `results/pool/second-box.txt` |
| Wormhole n300 board, both chips, on a pool | **53.55 TH/s** | one 1 x 2 mesh process, 28 min, 84 + 84 W chip power (section 7) | `results/wormhole/n300.txt` |
| two n300 boards on a pool | **109.1 TH/s** (53.4 + 55.7) | 29 min, 336 W chip power, 26 shares accepted, 0 rejected, 0 invalid | same |

Power definitions. *VCORE* is the KMD hwmon `power1_input`, the core-rail power the firmware throttles against (TDP). *Board input* is the firmware INPUT_POWER reading of each P300c board's 12 V input, logged at 10 Hz by a separate reader; it includes both ASICs, memory and board losses. Neither includes the host. No wall meter was available, so host power was not measured.

## 2. Exactness (silicon)

| test | scope | result | file |
|---|---|---|---|
| bf16/bfp8 x bf16/bfp8, fp32 DST, HiFi2, [-63, 63], one core | K 32..4096, 5 data patterns, 225 runs | 0 mismatches | (probe sweep) |
| same, full chip | 8192 x 2048 x 8192, every output element | 0 / 67.1 M | `results/exact-matmul/p4.log` |
| controls: [-127, 127] at HiFi2/HiFi4, LoFi at [-63, 63], A perturbed by one | | all fail as predicted (perturbation: exactly one output row) | same |
| transcript, one core, vs reference model | k 4160 .. 65536, CT 1..3, 3 operand format pairs | jackpots, hashes and hit lists all equal | `results/transcript/` |
| transcript, full chip | k 4160 (m 8192, n 10560) and k 16448 | 0 / 337,920 and 0 / 225,280 hash tiles wrong; hit lists equal | `results/transcript/grid.log` |
| miner golden mode | 3 shapes x 3 nonces, both slots, paced and unpaced panel loads | 0 bad of 31,680 / 42,240 / 63,360 tiles per nonce | (offline driver) |
| kernel 0.1.0 and 0.2.0 golden mode, this tree | 0.2.0 defaults at 4 shapes (m 256 to 1024, P 4 to 8) and odd P, TRISC1 hashing, 0.1.0 at 2 shapes | 0 bad tiles, hit lists equal; the B'-corruption control fails on every tile | `results/kernel-versions/golden.txt` |
| kernel comparison runs (8 x 8 min, 4 chips) | every device share | 1,368 / 1,368 accepted by the official verifier; 166 / 166 completeness checks equal; 139 / 139 control shares rejected | `results/kernel-versions/blackhole.txt` |
| 50.4 h pool run, kernel 0.2.0, 2 chips | every device share | 3,912 accepted, 0 rejected, 0 locally invalid; 783 / 783 completeness checks equal | `results/pool/stability-v020-50h.txt` |
| 16 min, 4 chips | every device share | 1,195 / 1,195 verified; 149 / 149 completeness checks equal | `results/multi-chip/summaries.txt` |
| 23 h 48 min pool run | every device share | 3,228 / 3,228 verified locally before submission; 163 / 163 controls rejected; 874 / 874 completeness checks equal over the whole pool deployment | `results/pool/pool-run-24h.txt` |

## 3. Speed per chip

Reference metric (section 8): mean over the 4 chips of one QuietBox, one chip loaded at a time, offline, 8-minute runs.

| quantity | kernel 0.1.0 | kernel 0.2.0 |
|---|---:|---:|
| effective rate | 91.3 TH/s | **97.7 TH/s** |
| device cycles per pass (22.7 T MAC) | 227.9 M | 205.1 M |
| cycles per 32x32x32 tile-matmul per core | 36.23 | 32.59 |
| aiclk at the 125 W limit | 920 MHz | 885 MHz |
| VCORE | 124.4 W | 124.4 W |
| energy per MAC, core rail | 1.36 pJ | 1.27 pJ |

Peak for reference (estimated from 16 cycles per fidelity phase per tile): HiFi2 = 1024 MAC/cycle/core, 32 cycles per tile-matmul. Kernel 0.2.0 reaches 98.2 % of it per core in mining (0.1.0: 88.3 %). Uncapped, at the full 1350 MHz over launches of about 10 ms (shorter than the power-limit time constant), kernel 0.1.0 ran at 137.4 TH/s on one chip (`results/transcript/grid_timing.log`); this burst figure was not re-measured as an all-chip average.

## 4. Multi-chip (whole machine, kernel 0.1.0)

| run | chips | wall | TH/s (sum of per-chip) | shares verified | VCORE W (sum) | board input W | TH/s per W (VCORE / board) |
|---|---:|---:|---:|---|---:|---:|---|
| two chips, one board | 2 | 5 min | 180.9 | 196 / 196 | 248.6 | not logged | 0.728 / - |
| **four chips** | 4 | 16 min | **348.1** | **1,195 / 1,195** | 495.3 | **1,054** | 0.703 / **0.330** |
| four chips (cut short by a host power loss) | 4 | 13.7 min | 346.8 | 1,001 / 1,001 | 496.0 | not logged | 0.699 / - |

Each ASIC sits at its own 125 W VCORE limit; neighbours change only the temperature. With all four chips loaded the ASICs run at 71-78 C instead of about 59 C with one chip loaded, and the clock at 125 W falls accordingly (leakage), so the box rate per chip is below the reference metric of section 3. Idle boards read about 230-250 W each; one chip at 125 W VCORE adds about 145 W of board input. The board inputs averaged 523 and 531 W against the firmware's 550 W `board_power_limit`: close, but it did not bind.

Host load in the 4-chip run: 1.7 cores per miner process; RAM in use rose by 36 GB.

## 5. Pool operation (whole machine)

All rows are kernel 0.1.0 except the stability run of kernel 0.2.0 at the end of this section.

| stage | chips | wall | accepted / rejected / pool-stale | effective TH/s |
|---|---:|---:|---|---:|
| per-chip B' generation | 4 | 31 min | 61 / 0 / 0 | 311.3 |
| shared B', lazy checker (final code) | 4 | 5 min | 18 / 0 / 0 | 342.7 |
| shared B', continuous | 4 | **23 h 48 min** | **3,172 / 0 / 1** (+ 2 unanswered) | **328.8** |
| same code, 10.6 h window | 4 | 10.6 h | | 331.0 |
| notify-driven job switch | 4 | 0.5 h | | 339.3 |
| notify-driven job switch + previous-job policy (current) | 4 | 1.0 h | | **341.3** |
| second QuietBox, current code (independent machine) | 4 | 1.0 h | 232 / 0 / 0 since its start | **340.8** |

Second box (firmware bundle 19.17.1.0, same limits: 125 W per ASIC, 550 W per board): 70.9-75.5 C; board input 1,077 W mean (1,207 W max), of which about 470 W is drawn idle with the devices open. Its kernels were built with a newer tt-metal (`b3101d25`, which already contains the `[[nodiscard]]` fix). The first box ran 337.4 TH/s in the same hour.

Totals to date: the first box has mined on the pool since 2026-12-03 with every submitted share verified locally first. Pool counters for the wallet across all machines at 2026-12-06: 9,515 good, 0 invalid, 8 stale.

The pool (HeroMiners, PPS+, 1 % fee) issues a new header about every 31-35 s with a static share difficulty of 2^21 (one share per 2^53 MAC). In the 23 h 48 min run each new header cost a drain of two in-flight passes and a new B' (1.4 s with four chips sharing one B'); the current code starts B' at notify and re-checks the job before queuing each pass (0.74 s per switch), and the previous-job policy follows every second same-height refresh (+1.35 % per chip). Over the 23 h 48 min run, job setup took 2.4-2.5 % of each chip's time and 1.7 % of passes finished after their job had changed. Median submit-to-accept latency was 0.16 s; one connection for the whole run. Pool client: 0.7 % of a core and 40 MB; share check per share: 50 ms proof build and 3 ms verify in a side process.

Kernel 0.2.0, stability on the pool: two chips of one QuietBox mined for 50.4 h (2026-12-11 to 12-13) with an earlier build of the 0.2.0 kernel: 194.7 TH/s effective for the two chips together, 3,932 shares found, 3,912 accepted, 0 rejected, 0 locally invalid, 783 of 783 completeness checks equal, no hangs, restarts or resets (`results/pool/stability-v020-50h.txt`). This is a stability statement for those two chips, not a kernel comparison (section 8).

## 6. Power model

Kernel 0.1.0. Fit over 14 operating points (6 grid sizes, 1-4 chips, 51-78 C), rms 3.1 W:

    P_VCORE = 1.86 mW/(core MHz V^2) x cores x f x V^2 + 79.7 W/V^2 x V^2

About 1.6 W per active core at 1350 MHz / 0.80 V plus 37 W at 685 mV (51 W at 0.80 V) independent of the core count. Vcore follows the firmware V/F curve with a floor of about 685 mV below roughly 950 MHz.

| aiclk MHz | vcore mV | W (VCORE) | TH/s | TH/s per W | |
|---:|---:|---:|---:|---:|---|
| 600 | 685 | 95 | 60 | 0.63 | model |
| 800 | 685 | 114 | 80 | 0.69 | model |
| 920 | 685 | 124.4 | 91.3 | 0.73 | **measured, at the 125 W cap, kernel 0.1.0** (section 3) |
| 885 | | 124.4 | 97.7 | 0.79 | measured, at the 125 W cap, kernel 0.2.0 (section 3; outside the 0.1.0 fit) |
| 1037 | 697 | 142 | 103 | 0.72 | model |
| 1191 | 730 | 173 | 118 | 0.69 | model |
| 1350 | 805 | ~230 | 134 | 0.58 | model |

The operating point at the cap is already at the efficiency optimum. A higher TDP would raise throughput but not efficiency, and the 550 W board limit would bind first (two chips at ~230 W each plus the board's own draw).

Temperature: at the cap each +1 C of ASIC temperature lowers the clock by 3.6-5.6 MHz and the rate by 0.36-0.63 T MAC/s per chip (0.42-0.76 %), about 1.9 T MAC/s per C for the box (10-minute blocks of the pool run, 70-77 C). The test box's liquid loop already ran its pump and radiator fans at 100 %.

## 7. Wormhole (n300)

The table rows are kernel 0.1.0-0.2.0 (the Wormhole kernel of releases 0.1.0 and 0.2.0): whole boards and earlier development measurements. Per-chip figures are in section 8 (the reference metric, 8 chips). Kernel 0.2.1 on one board as a 1 x 2 mesh, the normal mode: offline 55.8 TH/s against 52.7 with kernel 0.1.0-0.2.0 on the same board (+6.0 %, equal panel split, 10 minutes per run, both orders), 56.4 with a 30 / 34 split; on a pool a 15-minute smoke test gave 53.5 TH/s effective with warm-up and job switches, 4 of 4 shares accepted, 0 invalid, 10 of 10 completeness checks equal (`results/kernel-versions/wormhole-mesh-pool.txt`).

Measured on n300 boards (tt-metal `36e13683`, firmware bundle 19.16.0.0), 2026-12-02 to 2026-12-05 with an earlier, unpublished state of this code and on 2026-12-07 with this repository's tree (build, tests, `mine.sh --dry-run`, `smoke_test.sh`, offline bench, pool start and stop; rows marked "this tree"). File: `results/wormhole/n300.txt`.

| quantity | result |
|---|---|
| exactness, one core, bf16 and bfp8, HiFi2, [-63, 63] | exact (150 runs), controls fail as on Blackhole |
| transcript, one core, vs reference model | all exact (k 4160 .. 65536, CT 1..3, T1 and T2 schemes) |
| transcript overhead, one core | +0.2 % |
| BLAKE3 per compression (no Zbb on Wormhole) | about 1381 cycles (Blackhole 909) |
| full chip, golden mode | 0 bad tiles of every nonce, hit lists equal, on each chip (8 x 7 and 8 x 8 grids; Ethernet dispatch for 8 x 8) |
| full board, golden mode, 1 x 2 mesh | exact: 73,728 hash tiles per nonce, equal and uneven panel split |
| firmware limits | TDP 85 W, TDC 160 A, throttle 75 C, aiclk max 1000 MHz |
| under full load | every chip at 84-85 W, 109-111 A, 770-780 mV: the per-ASIC TDP binds (TDC and the thermal limit do not) |
| one board, 1 x 2 mesh, timing mode | 52.88 TH/s with an equal panel split; **54.50 TH/s** with an uneven split |
| **one board on a pool** (L + R mesh) | **53.55 TH/s** effective over 28 min, 84 + 84 W, ASIC 48 / 45 C |
| **two boards on a pool** (4 chips) | **109.1 TH/s** effective (53.4 + 55.7) over 29 min, 4 x 84 W = 336 W chip power, ASIC at most 50 C; 26 shares accepted, 0 rejected, 0 invalid |
| one board offline, this tree | 54.32 TH/s (53.88 valid tiles only), 20 min, 442 / 442 shares verified, completeness 25 / 25; 599-640 MHz, 84.4 W per chip, ASIC 44.5-48.7 C |
| two boards offline, this tree | 110.94 TH/s (54.29 + 56.65), 5 min, 220 / 220 shares verified, completeness 14 / 14 |
| one board on a pool, this tree | 53.48 TH/s over 4 min after warm-up, per-minute 53.1-53.6, 2 / 2 shares accepted |
| two boards on a pool, this tree | **109.02 TH/s** (53.31 + 55.71) over 4.2 min after warm-up, per-minute 52.4-56.0 per board, 4-5 job switches per board (1 new block), 4 / 4 shares accepted; host 4.5 of 32 CPU threads busy |
| four boards (8 chips), *extrapolated* | *about 218 TH/s, range 208-224* (2 x the two-board pool rate; low end 4 x the slower board less 2 % for thermal coupling, high end 4 x the faster board); offline basis 221.9 |
| four boards (8 chips) | not measured: started, but the run was cut short by a power interruption |
| efficiency | 0.32-0.33 TH/s per W on the core rail (TDP reading); board input power is not available from this firmware |

Correction: an earlier version of this section gave 57.3 TH/s for "L + R together". Those two chip runs were sequential, not simultaneous: two processes cannot share one n300 board (the second waits on the device lock). Both chips of a board must be driven by one process as a 1 x 2 mesh, which couples them to the slower chip; a per-chip panel split (`PEARL_PSPLIT`, miner/README.md) balances the two (with the current kernel use even shares: an odd one turns `PB_W6` off).

Core-count sweep at the 85 W limit (one chip, Tensix dispatch): 56 cores 26.49 TH/s at 628 MHz, 48 cores 26.19 at 721 MHz, 40 cores 25.45 at 838 MHz, 32 cores 22.08 at 909 MHz. All cores at the throttled clock win, as on Blackhole. Power fit: P = 2.96 mW/(core MHz V^2) x cores x f x V^2 + 40.4 W/V^2 x V^2 (rms 1.5 W), with a voltage floor of 775 mV up to about 840 MHz.

Cycle efficiency at the cap: the configuration with the row leader's NCRISC hashing 3 faces runs 8.6 % more MACs per cycle and 0.8 % more MACs per second, because the firmware lowers the clock by almost as much; removing BLAKE3 completely (a diagnostic, wrong hashes) gains 1.7 %.

Operations: on the four-board host, a reset of one n300 left that board unable to open (Ethernet heartbeat timeout) and only a reset of all boards recovered it, so the supervisor stops every board and resets all of them after a hang.

Power (2026-12-07; wall power was not measured, and firmware 19.16 publishes no board input or 12 V rail reading). Measured chip core-rail power: about 72 W for all eight chips idle with the devices closed, 44-47 W per board with the device opened and idle (the clock goes to 1000 MHz), 168-170 W per loaded board, 680 W for eight loaded chips (read for 50 s on 2026-12-05). Estimated: 195-215 W per loaded board at its input and 50-70 W idle (voltage-regulator losses, GDDR6, Ethernet, fans), 100-150 W for the host idle plus 10-30 W loaded, 92 % power-supply efficiency; wall power about 330-470 W idle, 530-700 W with one loaded board, 740-920 W with two, **1,130-1,350 W with four (11.3-13.5 A at 100 V)**. Two wall-meter readings would settle it: idle with the devices closed, and two boards mining; per board = (P_two_boards - P_idle) / 2, four boards about P_idle + 4 x per board.

Not measured: four boards mining at once, pool mining over many hours, board input power.

## 8. Kernel versions

The reference metric (defined at the top of this document): each chip measured alone, offline, 8 minutes per version, first 2 minutes discarded, then averaged over the chips. Blackhole: the 4 chips of one QuietBox (firmware bundle 19.15.0.0, 125 W per ASIC), this repository's tree, kernel 0.1.0 = `PB_KERNEL=0.1.0`, kernel 0.2.0 (also in release 0.2.1) = the defaults; 2026-12-14. Kernels are named by the releases that shipped them; the unchanged original Wormhole kernel of releases 0.1.0 and 0.2.0 is kernel 0.1.0-0.2.0. With 4 chips the average is the mean, with the median beside it.

| quantity (mean over 4 chips; median) | kernel 0.1.0 | kernel 0.2.0 | paired change per chip |
|---|---:|---:|---:|
| effective rate, TH/s | 91.3 (90.3) | **97.7** (96.3) | **+7.0 %** (median +6.9 %, range +6.6 to +7.5 %) |
| device cycles per pass, M | 227.9 (228.0) | 205.1 (205.1) | -10.0 % |
| aiclk, MHz | 920 (909) | 885 (873) | -3.8 % |
| VCORE, W | 124.4 (124.4) | 124.4 (124.4) | 0.0 % |
| ASIC temperature, C | 58.6 (59.0) | 58.7 (58.8) | |
| core-rail efficiency, TH/s per W | 0.73 | 0.79 | +7.0 % |
| energy per MAC, core rail | 1.36 pJ | 1.27 pJ | -6.5 % |

Every share of these runs passed the official verifier (1,368 / 1,368), every completeness check was equal (166 / 166), every control was rejected. The per-chip table is in `results/kernel-versions/blackhole.txt`; golden-mode results of both versions in `results/kernel-versions/golden.txt`.

Board input power was not logged per chip in these runs. Both kernels hold every chip at the same 125 W core-rail limit (124.4 W measured in both), so the efficiency figures at input power use the measured whole-box input power of kernel 0.1.0 (1,054 W for 4 chips) for both versions; for 0.2.0 that is an assumption, not a measurement.

Blackhole with the optional tt-metal patches ([patches/README.md](../patches/README.md)): the same 4 chips, kernel 0.2.0, one later session without the logger effect above, the defaults on stock tt-metal (release 0.2.1, 110 workers, Tensix dispatch) against all three patches (120 workers, Ethernet dispatch), order alternated between chips ([results/patches/blackhole.txt](../results/patches/blackhole.txt)).

| quantity (mean over 4 chips; median) | defaults, stock tt-metal | with the three patches | paired change per chip |
|---|---:|---:|---:|
| effective rate, TH/s | 100.1 (99.2) | **103.9** (102.6) | **+3.7 %** (median +3.6 %, range +3.4 to +4.5 %) |
| device cycles per pass, M | 205.1 | 204.7 | -0.2 % |
| aiclk, MHz | 907 (900) | 861 (851) | |
| VCORE, W | 124.2 | 124.5 | +0.2 % |
| ASIC temperature, C | 51.2 | 51.4 | |
| energy per MAC, core rail | 1.24 pJ | 1.20 pJ | -3.4 % |

Single patches, paired on the same chips: Dest clock gating +1.8 % at 110 workers and +1.9 % at 120 (mean over 4 chips, pairs whose arms differ by more than 1.5 C dropped); L2CPU off +0.4 % (2 chips); 120 workers with Ethernet dispatch against 110 with Tensix dispatch +1.2 % (4 chips). Every share of these runs passed the official verifier and every completeness check was equal.

Wormhole: the 8 chips of four n300 boards (firmware bundle 19.16.0.0, 85 W per ASIC), this repository's tree, kernel 0.1.0-0.2.0 (`PB_KERNEL=0.2.0`, the Wormhole kernel of releases 0.1.0 and 0.2.0) against kernel 0.2.1, the port of the same changes; 8 chips, so the trimmed mean (without the lowest and highest chip) beside the mean.

| quantity (mean over 8 chips; trimmed mean) | kernel 0.1.0-0.2.0 | kernel 0.2.1 | paired change per chip |
|---|---:|---:|---:|
| effective rate, TH/s | 28.3 (28.5) | **29.8** (29.9) | **+5.3 %** (trimmed +5.2 %, range +4.9 to +6.4 %) |
| device cycles per pass, M | 290.1 (290.1) | 237.3 (237.3) | -18.2 % |
| aiclk, MHz | 637 (639) | 548 (550) | -14.1 % |
| core power (TDP reading), W | 84.7 (84.7) | 84.8 (84.8) | unchanged |
| ASIC temperature, C | 44.5 (44.6) | 44.7 (44.7) | |
| energy per MAC, core rail | 2.99 pJ | 2.84 pJ | -5.0 % |

Every share of these runs passed the official verifier (2,724 / 2,724), every completeness check was equal (178 / 178), every control was rejected. Before an all-board reset one board of the host computed wrong hashes with the release kernel too; after the reset all 8 chips were exact and that board's two chips were measured again (`results/kernel-versions/wormhole.txt`, part C). Same-chip runs of each change: `results/kernel-versions/wormhole-port-ab.txt`.


## 9. Release 0.3.0

Blackhole only; Wormhole has no new measurement in 0.3.0. One QuietBox (2 x P300c, chips 0-3), firmware bundle 19.15.0.0, tt-metal with the three patches of [patches/README.md](../patches/README.md), Ethernet dispatch, 120 workers, kernel 0.2.0.

Whole machine on a pool, one hour, 10-minute windows 2-6, against the same tree with GDDR parking and under-volting off for 10 minutes right after (not paired; [results/gddr/blackhole.txt](../results/gddr/blackhole.txt) section 7):

| quantity | both features on | both off | change |
|---|---:|---:|---:|
| rate, sum of the 4 chips' 10-minute rates, TH/s | **397.4** | 385.0 | +3.2 % |
| board input, W (firmware telemetry, both boards) | **885.7** | 1,048.2 | -162.5 W (-15.5 %) |
| rate per board W, TH/s per W | 0.449 | 0.367 | +22 % |

GDDR parking on all four chips (banks 0-1, instances 2-7 parked, no re-park in the hour); chips 1 and 2 at 685 mV set, mode force, from their profiles; chip 0 at defaults (firmware curve above the floor), chip 3 at defaults (profile disabled by the over-voltage exercise). Per chip with both on: 95.9 / 105.9 / 100.4 / 95.2 TH/s; temperatures up to 71.2 C (77.5 C with both off). 154 of 154 shares accepted, 33 of 33 completeness checks equal, no supervisor event.

Per chip, each chip measured alone (paired 8-minute runs, both orders, first 2 minutes discarded; [results/undervolt/blackhole.txt](../results/undervolt/blackhole.txt) section 9), the 3 chips whose firmware curve sits on the 700 mV floor:

| quantity (mean over 3 chips) | firmware voltage | 685 mV, mode force | paired change per chip |
|---|---:|---:|---:|
| effective rate, TH/s | 102.6 | **108.5** | **+5.7 %** (range +5.6 to +5.8 %) |
| aiclk, MHz | 852 | 900 | |
| VCORE, W | 124.3 | 124.3 | |
| energy per MAC, core rail | 1.21 pJ | 1.15 pJ | -5.4 % |

The fourth chip's curve lies above the floor (710 mV at 800 MHz); it is not under-volted and not in these means. GDDR parking alone, one chip, paired: 40.3 W less board input, +0.7 % rate ([results/gddr/blackhole.txt](../results/gddr/blackhole.txt) section 4). Kernel 0.2.0 with the three patches, the 4 chips alone: 103.9 TH/s (section 8). The default path of 0.3.0 (dispatch fallback, the start-up question, the quick verification at 685 mV) on two chips: [results/defaults/blackhole.txt](../results/defaults/blackhole.txt).
