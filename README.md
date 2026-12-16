# tensix-pearl-miner

A mining megakernel for [Pearl](https://github.com/pearl-research-labs/pearl) (PRL) on Tenstorrent Blackhole and Wormhole cards: it computes the Pearl V3 int7 NoisyGEMM proof of work bit-exactly on the Tensix FPU, hashes on the same cores, and mines on a public pool with one command.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hashrate-dark.png">
  <img alt="Hashrate per device: Blackhole chip 91 with kernel 0.1.0 and 98 with kernel 0.2.0 (mean of 4 chips, one at a time), 104 with kernel 0.2.0 and the three tt-metal patches (120 workers, mean of 4, one at a time), 108 with the patches and 685 mV (mean of the 3 chips at the voltage floor, one at a time), P300 board 168-173, QuietBox 341 (kernel 0.1.0, pool), QuietBox 397 with 0.3.0 (pool, GDDR parked, 2 chips at 685 mV), Wormhole chip 28 with kernel 0.1.0-0.2.0 and 30 with kernel 0.2.1 (mean of 8 chips, one at a time), n300 board 53-56 TH/s (kernel 0.1.0-0.2.0, pool; 55.8 with kernel 0.2.1 offline, in the table below), Wormhole box of 4 n300 about 208-224 TH/s extrapolated (kernel 0.1.0-0.2.0); RTX 5090 415-444, RTX 4090 235-330, RTX 4070 Ti 142-168, RTX 3090 110-125, RTX 4070 105-115 TH/s" src="docs/img/hashrate-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/efficiency-dark.png">
  <img alt="Efficiency at device input power in TH/s per W: Blackhole chip 0.35 with kernel 0.1.0 and 0.37 with 0.2.0 (0.73 and 0.79 on the core rail alone), 0.83 and 0.87 on the core rail alone with the patches and with 685 mV (input power not measured), boxes 0.32 with kernel 0.1.0 and 0.45 with 0.3.0 (885.7 W board input); Wormhole input power not measured (0.33-0.35 per chip and 0.32 per board on the core rail); GPUs 0.62-0.89 at reported power" src="docs/img/efficiency-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/revenue-dark.png">
  <img alt="Gross revenue per day and per kWh of device input power at the difficulty and price of 2026-12-06; QuietBox with 0.3.0 4.99 USD per day, 0.23 USD per kWh" src="docs/img/revenue-light.png">
</picture>

Tenstorrent bars are per-chip averages by kernel version (each chip of a machine measured alone, offline) and whole machines on a pool; GPU bars are third-party figures. Details and sources: [docs/RESULTS.md](docs/RESULTS.md).

## Comparison with NVIDIA GPUs

| device | TH/s | power (W) | TH/s per W | gross USD/day |
|---|---:|---:|---:|---:|
| Blackhole chip, kernel 0.2.0 (mean of 4, one loaded at a time, offline) | 97.7 | ~264 input (124 core rail) | 0.37 (0.79 core) | 1.23 |
| Blackhole chip, kernel 0.1.0 (same method) | 91.3 | ~264 input (124 core rail) | 0.35 (0.73 core) | 1.15 |
| Blackhole chip, kernel 0.2.0 with the tt-metal patches, 120 workers (same method, measured later under the conditions noted below) | 103.9 | input not measured (124.5 core rail) | - (0.83 core) | 1.30 |
| P300 board (2 ASICs), kernel 0.1.0, pool | 168-173 | 527 input (248 core rail) | 0.32-0.33 (0.69 core) | 2.11-2.18 |
| QuietBox (4 ASICs), kernel 0.1.0, pool | 341 | 1,054 input (495 core rail) | 0.32 (0.69 core) | 4.28 |
| Blackhole chip with the patches and 685 mV, 120 workers (mean of the 3 chips at the voltage floor, one loaded at a time, offline) | 108.5 | input not measured (124.3 core rail) | - (0.87 core) | 1.36 |
| QuietBox (4 ASICs), 0.3.0, pool (patches, 120 workers, GDDR parked on 4, chips 1 and 2 at 685 mV) | 397 | 886 input | 0.45 | 4.99 |
| Wormhole chip, kernel 0.1.0-0.2.0 (mean of 8, one loaded at a time, offline) | 28.3 | input not measured (84.7 core rail) | - (0.33 core) | 0.36 |
| Wormhole chip, kernel 0.2.1 (same method) | 29.8 | input not measured (84.8 core rail) | - (0.35 core) | 0.37 |
| n300 board (2 ASICs), kernel 0.1.0-0.2.0, pool | 53.3-55.7 | input not measured (168 core rail) | - (0.32 core) | 0.67-0.70 |
| Wormhole box, 4 x n300 (8 ASICs), kernel 0.1.0-0.2.0, *extrapolated* | *about 218 (208-224)* | input not measured (680 core rail; wall estimate 1,130-1,350 with host) | - (0.32 core) | *about 2.74 (2.61-2.81)* |
| RTX 5090 | 415-444 | 560-571 | 0.74-0.79 | 5.21-5.57 |
| RTX 4090 | 235-330 | 370-450 | 0.73-0.89 | 2.95-4.14 |
| RTX 4070 Ti | 142-168 | 190-256 | 0.66-0.75 | 1.78-2.11 |
| RTX 3090 | 110-125 | 200 | 0.62 | 1.38-1.57 |
| RTX 4070 | 105-115 | 130 | 0.88 | 1.32-1.44 |

The row with the tt-metal patches ([patches/README.md](patches/README.md): Ethernet dispatch, Dest clock gating, L2CPU off; optional, not in upstream tt-metal) was measured against the defaults on stock tt-metal on the same 4 chips in the same session: 100.1 TH/s for the defaults there, +3.7 % for the patches (median +3.6 %). That session ran cooler than the earlier rows: a telemetry logger on the test host had kept every idle chip powered during the earlier measurements, which depressed one-chip-loaded rates by about 1-1.7 % ([results/patches/blackhole.txt](results/patches/blackhole.txt), section 4).

The Wormhole box row is an extrapolation, not a measurement: 2 x the measured two-board pool rate (109.0 TH/s with this repository's tree), range 4 x the slower board less 2 % to 4 x the faster board; the offline basis gives 2 x 110.9 = 221.9. The four-board configuration was started but not measured: the run was cut short by a power interruption.

Revenue: PRL/day = H x 86400 x R / (D x 2^48), with H in MAC/s, difficulty D = 68,794,495 and block reward R = 2,115.1 PRL (WhatToMine, 2026-12-06), price 1.33 USD (HeroMiners API, same day). Gross, before pool fee and electricity ([results/network.csv](results/network.csv), [PROTOCOL.md](docs/PROTOCOL.md) section 20). No public Pearl figures were found for data-centre GPUs, and no public list price for the P300c, so cost per TH/s is left out.

In short: one RTX 5090 is faster than a whole QuietBox, and per watt of input power the GPUs are about twice as efficient. On the core rail alone a Blackhole ASIC is in the GPU range (0.79 TH/s per W with kernel 0.2.0), but each P300c board draws about 240 W on top of its two ASICs. The 0.2.0 kernel uses 98 % of the FPU's HiFi2 cycle peak per core; the power limit sets the sustained rate (see below). A QuietBox with kernel 0.2.0 has not been measured as a whole; the per-chip gain of about 7 % suggests about 365 TH/s on a pool (341 x 1.07, an estimate).

## Headline results

- **Blackhole kernel 0.2.0: 97.7 TH/s per chip, +7.0 % over 0.1.0 (91.3) at the same 125 W power limit** (mean over the 4 chips of a QuietBox, each chip measured alone, offline, 8-minute runs). A pass takes 10 % fewer device cycles.
- **QuietBox (4 Blackhole ASICs, 2 x P300c): 341 TH/s effective on a public pool** with kernel 0.1.0 (337.4 and 340.8 TH/s on two boxes in the same hour), every share checked by the official verifier before it is sent. Kernel 0.2.0 ran on two chips of a box for 50.4 h on the pool: 3,912 shares accepted, 0 rejected, 0 invalid.
- **Wormhole n300 board: 53.3-55.7 TH/s effective on a public pool** (both chips as one process); two boards 109.0-109.1 TH/s; a full box of four boards about 218 TH/s (extrapolated, range 208-224).
- **Expected gross revenue of one QuietBox: about 3.2 PRL, or 4.28 USD, per day** at the measured 341 TH/s (kernel 0.1.0) and the difficulty, block reward and price of 2026-12-06 (before pool fee and electricity). It moves with network difficulty and price.

1 TH/s = 10^12 int7 multiply-accumulates per second, the unit pools and the network use.

## Pearl V4 (FP8 hard fork) and a Tensix device proposal

Pearl's FP8 hard fork (V4, [PIP-3](https://github.com/pearl-research-labs/pips/blob/main/PIPS/pip-0003.md)) accepts only proofs whose matmul output is bit-identical to an arithmetic model of NVIDIA Hopper (H100) or Blackwell (B200), so the V3 miner in this repository stops being useful at the fork.

We have drafted a PIP that adds the Blackhole Tensix FPU as a third Device: one LoFi `MVMUL` per 16 products, E4M3 operands loaded as BF16, FP32 `Dst` accumulation, verified by CPU replay like the existing devices. Status: draft, not submitted. The model agrees bit for bit with the ttsim simulator and with one Blackhole core on 2,168,832 output cells (one core of one P300c board, firmware 19.15.0.0; no other chip or firmware version measured). The STARK circuit is implemented in a fork of the reference implementation (Tensix proofs produced and verified, the H100 and B200 verifier cache unchanged byte for byte, the device not enabled), with a Lean 4 proof of its matmul AIR's soundness; there is no V4 miner kernel yet. The proposal, its evidence and how to reproduce it: [`tensix/` on the `tensix-pip` branch of kinginu/pearl](https://github.com/kinginu/pearl/tree/tensix-pip/tensix).

## Quick start

```
git clone https://github.com/kinginu/tensix-pearl-miner tensix-pearl-miner && cd tensix-pearl-miner
export TT_METAL_HOME=/path/to/tt-metal       # a built tt-metal tree
./mine.sh prl1p...                           # your Pearl payout address
```

`mine.sh` detects the board type (Blackhole or Wormhole) and the chips, creates the Python environment and builds the device library on the first run (a few minutes), writes the pool configuration, checks one chip against the reference model (about 5 minutes, once per version), then mines on every chip in the background.

On Blackhole the first run also asks one question, once: whether to under-volt the chips (below). It explains the gain, the hazard and the tested boards on one screen and takes only the full word `yes`; the answer is remembered. After a yes, each chip without a profile is verified at 685 mV before it mines (a few minutes per chip, once; if the terminal closes meanwhile, the chip is returned to its defaults and nothing starts). Without a terminal nothing is asked and the chips run at the firmware's defaults. By default the miner also tries Ethernet dispatch and falls back to Tensix dispatch when tt-metal refuses it (stock tt-metal does), and, on P100, P150 and P300 boards, parks the GDDR instances it does not use. At start it prints, per chip, what it chose and why; `./mine.sh status` shows the same. Afterwards:

```
./mine.sh status        # rates, temperatures, accepted shares
./mine.sh stop          # every chip drains and closes cleanly
```

Options: `--pool-host HOST` (default `de.pearl.herominers.com`; HeroMiners also has `fi`, `ca`, `us`, `us2`, `sg`, `hk`, `jp` and other regional hosts), `--worker NAME` (default `rig1`; give each machine its own), `--chips "0 1"`, `--dry-run` (shows what would run without building or opening a device), `--ramp-ms MS` (Blackhole, experimental: start the grid rows one after the other for MS milliseconds; no effect on the start-up power rise was visible in the firmware telemetry, see [blackhole/README.md](blackhole/README.md)), `--dispatch-eth` / `--no-dispatch-eth` (Blackhole: insist on Ethernet dispatch, which needs the tt-metal patch in [patches/README.md](patches/README.md) and gives one more worker column, or use Tensix dispatch only; the default tries Ethernet and falls back), `--no-undervolt`, `--accept-undervolt-risk` (unattended machines: under-volting without the question), `--undervolt-ask`, `--no-gddr-park`, `./mine.sh --help` for the rest. A payout address comes from a Pearl wallet: `miner/wallet_create.sh` creates one with the official `oyster` binary (keep the seed offline).

**Under-volting (Blackhole, experimental, asked once).** After a yes to the question of the first start, each chip runs at a core voltage below the firmware's 700 mV floor: from its profile, or, for a chip without one, at 685 mV after a quick verification (mode `auto`). `miner/undervolt profile CHIP` measures a full profile (about 45 minutes per chip, the chip closed); `--undervolt` uses existing profiles only. Measured on the four chips of one machine with 120 workers at 685 mV. One chip at a time, paired 8-minute runs in both orders: +5.6 to +5.8 % rate on three chips. All four at once, one 10-minute run at defaults against one 30-minute run with profiles (not paired): +2 to +4 % on those three and +1.8 % for the machine; in that run the chips reached 70.7-75.7 C at defaults and 73.0-78.4 C with the profiles (54-61 C alone; 78.4 C is 1.6 C below the 80 C from which the trip policy skips the re-test) and three of them ran 804-808 MHz at defaults. One of the four chips could not be under-volted because its firmware voltage curve lies above the floor. Earlier runs with 110 workers on three of these chips are in [blackhole/README.md](blackhole/README.md). The firmware passes the voltage message to the regulator without a range check and a lower regulator maximum could not be set, so a corrupted write could command an over-voltage and damage a chip. What the code does about it: the tool writes only to a closed, idle chip, after a message-path check, one message per step, only values from 670 to 700 mV, each at most 5 mV from the value on record (one exception: after a record was dropped, the first step of the next `apply`, to 695 mV, can be a larger step upward: at worst from 670 mV, or from 650 mV with the expert floor; never above 700 mV). It reads the result from the driver's hwmon in a sample newer than the write. A SIGINT or SIGTERM between the message and that sample does not skip it. Above 760 mV, or with no such sample, it marks the chip, disables its profile until it is profiled again, resets the board and verifies the reset (reset command returned 0, heartbeat counter restarted, default readback); if that cannot be confirmed it exits with code 7 and every later command on the chip refuses. Any other reading that does not follow the write stops all writing. While one of its miners runs on an under-volted chip, the supervisor compares the chip's reading with 760 mV every second; above it, it stops both miners of the board, resets it, verifies the reset on both chips and leaves the board stopped and blocked, verified or not; until a reset is verified it keeps comparing and repeats the reset at most once a minute. Not covered: a user of the command line who ignores a non-zero exit code; another user's idle process holding the chip (not counted as a holder unless `PEARL_UNDERVOLT_STRICT_HOLDERS=1`); a SIGKILL of the tool, a crash or a power loss between a voltage message and its sample (that write is then checked only by the next command's samples, or by the supervisor's comparison once one of its miners runs on the chip); a killed supervisor, whose miners keep running under-volted with nothing comparing their readings with 760 mV; and the supervisor's over-voltage reaction has run once on hardware, with a false reading fed to it on purpose and no voltage raised (both branches, [results/undervolt/blackhole.txt](results/undervolt/blackhole.txt) section 10); the tool's own reaction and the re-test after a thermal trip are unit-tested with a fake driver only. The risk is not zero and is yours. Not tested on any board other than the P300c (firmware 19.15.0.0, driver 2.11.0); other boards and firmware are refused without an explicit flag. It needs tt-smi 3.1.1 for the board reset, or `PEARL_UNDERVOLT_RESET_CMD`, and a driver that shows the firmware's heartbeat counter (`tt_heartbeat`). What it does, what failure looks like and how to recover (a board reset): [blackhole/README.md](blackhole/README.md), "Under-volting".

## Requirements

- **Hardware**: Tenstorrent Blackhole or Wormhole cards (tested: Blackhole P300c, Wormhole n300). On Blackhole the worker grid is whatever tt-metal reports for the chip. Tested on a P300c: 110 workers with Tensix dispatch, 120 workers with Ethernet dispatch, and reduced grids. The miner tries Ethernet dispatch first and falls back to Tensix dispatch when tt-metal refuses it. Ethernet dispatch needs a patched tt-metal: stock tt-metal cannot open any Blackhole chip with Ethernet dispatch, because its core descriptor lists logical Ethernet cores 0..13 while UMD numbers only the enabled ones and the public firmware leaves at most 12 enabled ([patches/README.md](patches/README.md) cites the files), and the link budget for kernels on idle Ethernet cores is too small for the dispatch kernels; the patch and how to apply it are in [patches/README.md](patches/README.md). With it, 120 workers mined 1.2 % faster than 110 at the same power (mean over 4 chips, golden-exact). 130 and 140 workers (the 14-column `unharvested` grid of tt-metal's `tt_metal/core_descriptors/blackhole_140_arch*.yaml`, with Tensix and with Ethernet dispatch) were not run. Not tested on any board other than the P300c: run golden mode on one chip first and see "Other boards" in [blackhole/README.md](blackhole/README.md).
- **GDDR parking (Blackhole, on by default on P100, P150 and P300 boards; off on Galaxy boards, whose public firmware turned the same power-down off there, and on other card types)**: the miner keeps its buffers on 2 of the 8 GDDR instances and powers the other six down while it mines (measured: 40 W less board input per chip at +0.7 % rate on a P300c chip with firmware 19.15.0.0; tested on the P300c only, other Blackhole boards are not tested). It falls back to all instances awake on any failed check. Turn it off with `./mine.sh --no-gddr-park` or `PB_GDDR_PARK=0`; what it writes and how it is supervised: [blackhole/README.md](blackhole/README.md), "GDDR bank subset and parking".
- **tt-metal**: built from source, with `TT_METAL_HOME` pointing at it. Tested with upstream tt-metal `b0eb80aa`, `b3101d25` and `4c605266` on Blackhole and `36e13683` on Wormhole. Optional patches for Blackhole (Ethernet dispatch, Dest clock gating, L2CPU off), not part of upstream tt-metal and never applied by this repository's scripts, are in [patches/README.md](patches/README.md); together they made a P300c chip 3.7 % faster at the same power (mean over 4 chips).
- **Host**: x86-64 Linux with the Tenstorrent driver (tt-kmd), clang++-20, CMake, Ninja, Python 3.12, git, tmux, and a Rust toolchain from rustup (for the official Pearl binding; distribution cargo 1.75 is too old). Per chip about 1.5-1.7 CPU cores and 3 GB of RAM; a 16-thread host runs four chips. `tt-smi` for board resets after a hang.
- **Power**: four loaded Blackhole chips draw about 1,050-1,080 W at the board inputs (up to about 1,210 W peak), plus the host; a loaded n300 board draws 2 x 85 W of chip power plus its own losses (estimated 195-215 W at its input); a box of four loaded n300 boards with its host is estimated at 1.13-1.35 kW at the wall (not measured; see [results/wormhole/n300.txt](results/wormhole/n300.txt)). Size the circuit for it, and bring several machines up one at a time.

Tested on (0.2.1, Blackhole grid changes): one Blackhole P300c chip, firmware bundle 19.15.0.0, tt-metal `b0eb80aa` plus one local change outside the files the miner uses: golden mode at 110 workers and on reduced grids, offline mining and a 15-minute pool run at 110 workers; with the tt-metal patch of [patches/](patches/), golden mode and offline mining at 120 workers ([results/grids/blackhole.txt](results/grids/blackhole.txt)). Tested on (0.2.0): Blackhole P300c, firmware bundle 19.15.0.0, tt-metal `b0eb80aa` plus one local change outside the files the miner uses: golden mode of both kernels on one chip, offline mining with both kernels on each of the 4 chips of one box; Wormhole n300: the 0.2.0 host code in golden mode on one L chip (the 1 x 2 mesh path and pool mining were not re-run for 0.2.0). Tested on (0.1.0): Blackhole P300c, 1 to 4 chips per box on two boxes, firmware bundles 19.15.0.0 and 19.17.1.0; Wormhole n300, firmware bundle 19.16.0.0: exactness, the transcript, a single chip, and one and two boards offline and on the pool with this repository's tree (`mine.sh --dry-run`, `smoke_test.sh`, the offline bench and `pearl-miner start`/`stop`), with both chips of a board driven by one process as a 1 x 2 mesh. Four Wormhole boards mining at once have not been measured.

Tested on (0.3.0 defaults): the new defaults (the under-volting question, mode `auto`, dispatch `auto` with its fallback, the summary) are unit-tested with fake drivers and a fake tool (`miner/tests/test_defaults.py`) and were run on two P300c chips: the refusal of Ethernet dispatch and the fallback on stock tt-metal, Ethernet dispatch on the patched tree, the quick verification and 15 minutes of mining in mode `auto`, the question at a pseudo-terminal ([results/defaults/blackhole.txt](results/defaults/blackhole.txt)). Wormhole behaviour is unchanged; it was not re-run on a Wormhole board.

Tested on (0.3.0, tt-metal patches): the 4 chips of one QuietBox (2 x P300c), firmware bundle 19.15.0.0, upstream tt-metal `4c605266` with the three patches: golden mode of both kernels with Tensix and Ethernet dispatch and the must-fail control on each chip, offline mining with and without Dest clock gating on each chip in both orders, with and without the L2CPU patch on two chips, all three patches against the defaults on stock `b0eb80aa` on each chip, a 30-minute run at 120 workers; `b0eb80aa` with the Ethernet-dispatch and Dest clock-gating patches: golden mode on one chip ([results/patches/blackhole.txt](results/patches/blackhole.txt)).

Tested on (0.2.1, Wormhole kernel): four n300 boards (8 chips), firmware bundle 19.16.0.0, tt-metal `36e13683`: golden mode on one chip with each switch and with all of them, and of the defaults on one board as a 1 x 2 mesh, with the must-fail control; offline mining with kernel 0.1.0-0.2.0 and kernel 0.2.1 on each of the 8 chips, one chip at a time; one board as a 1 x 2 mesh offline with both kernels and on a pool for 15 minutes through `pearl-miner start` and `stop`. Several boards mining at once were not run with kernel 0.2.1.

## Measured results

### Per chip, by kernel version (the reference metric)

Mean over the 4 chips of one QuietBox; each chip measured alone (one chip loaded at a time), offline mining, 8 minutes per version, the first 2 minutes discarded ([results/kernel-versions/blackhole.txt](results/kernel-versions/blackhole.txt)).

| Blackhole, per chip | kernel 0.1.0 | kernel 0.2.0 |
|---|---:|---:|
| effective rate | 91.3 TH/s | **97.7 TH/s** (+7.0 %, per chip +6.6 to +7.5 %) |
| device cycles per pass | 227.9 M | 205.1 M (-10.0 %) |
| AI clock at the power limit | 920 MHz | 885 MHz |
| core-rail power | 124.4 W | 124.4 W |
| energy per MAC, core rail | 1.36 pJ | 1.27 pJ |

With the optional tt-metal patches ([patches/README.md](patches/README.md)), kernel 0.2.0, measured on the same 4 chips with the same method in one later session, both arms in that session ([results/patches/blackhole.txt](results/patches/blackhole.txt)):

| Blackhole, per chip (mean of 4) | defaults, stock tt-metal, 110 workers | kernel 0.2.0 with the tt-metal patches, 120 workers |
|---|---:|---:|
| effective rate | 100.1 TH/s | **103.9 TH/s** (+3.7 %, median +3.6 %) |
| device cycles per pass | 205.1 M | 204.7 M |
| AI clock at the power limit | 907 MHz | 861 MHz |
| core-rail power | 124.2 W | 124.5 W |
| energy per MAC, core rail | 1.24 pJ | 1.20 pJ |

Under-volting in 0.3.0, the same stack (three patches, 120 workers), the 3 of the 4 chips whose firmware curve sits on the 700 mV floor, each measured alone, paired 8-minute runs against the defaults, both orders ([results/undervolt/blackhole.txt](results/undervolt/blackhole.txt), section 9; the fourth chip is not under-volted):

| Blackhole, per chip (mean of 3) | firmware voltage | 685 mV, mode force |
|---|---:|---:|
| effective rate | 102.6 TH/s | **108.5 TH/s** (+5.7 %, per chip +5.6 to +5.8 %) |
| AI clock at the power limit | 852 MHz | 900 MHz |
| core-rail power | 124.3 W | 124.3 W |
| energy per MAC, core rail | 1.21 pJ | 1.15 pJ |

The defaults read 100.1 TH/s here against 97.7 above because the earlier measurements ran warmer (a telemetry logger kept the idle chips powered; see the note in the results file). Dest clock gating alone: +1.8 % at 110 workers, +1.9 % at 120 (mean over 4 chips, paired); L2CPU off: +0.4 % (2 chips).

| Wormhole, per chip (mean of 8 chips of four n300 boards) | kernel 0.1.0-0.2.0 | kernel 0.2.1 |
|---|---:|---:|
| effective rate | 28.3 TH/s | **29.8 TH/s** (+5.3 %, per chip +4.9 to +6.4 %) |
| device cycles per pass | 290.1 M | 237.3 M (-18.2 %) |
| AI clock at the power limit | 637 MHz | 548 MHz |
| core-rail power | 84.7 W | 84.8 W |
| energy per MAC, core rail | 2.99 pJ | 2.84 pJ |

Before an all-board reset one n300 board of the test host computed wrong hashes with kernel 0.1.0-0.2.0 too; the miner's share verification and completeness checks caught it, and after the reset all 8 chips were exact. The Wormhole rows below are whole boards with kernel 0.1.0-0.2.0 unless labelled ([results/kernel-versions/wormhole.txt](results/kernel-versions/wormhole.txt)).

### Whole machines

Several chips at once; kernels as labelled (Blackhole rows without a label: kernel 0.1.0).

| quantity | value | conditions |
|---|---:|---|
| QuietBox on a pool (4 Blackhole chips) | **341.3 TH/s** effective | HeroMiners, 1 h after the job-switch improvements; ASICs at 70-75 C |
| QuietBox on a pool, long run | **328.8 TH/s** | 23 h 48 min continuous with an earlier job-switch code; 3,172 of 3,175 submitted shares accepted, 0 invalid, 1 stale |
| QuietBox offline | 348.1 TH/s | 16 min, 1,195 / 1,195 shares verified |
| QuietBox power | 495 W core rail, **1,054 W** board input | firmware telemetry; host not included |
| QuietBox on a pool, 0.3.0 (4 Blackhole chips, kernel 0.2.0) | **397.4 TH/s** at **885.7 W** board input | 1 h, Ethernet dispatch (120 workers), tt-metal with the three patches of [patches/](patches/README.md); GDDR parking on all four chips; chips 1 and 2 under-volted to 685 mV from their profiles, chip 0 at defaults (curve above the floor), chip 3 at defaults (profile disabled); 154 of 154 shares accepted, 33 of 33 completeness checks equal. The same tree with both features off, 10 min right after (not paired): 385.0 TH/s at 1,048.2 W ([results/gddr/blackhole.txt](results/gddr/blackhole.txt) section 7) |
| second QuietBox on a pool | **340.8 TH/s** effective | independent machine, firmware 19.17.1.0; one steady hour, 232 of 232 shares accepted; 1,077 W board input (1,207 W max) |
| two Blackhole chips on a pool, kernel 0.2.0 | stable for 50.4 h | 3,912 shares accepted, 0 rejected, 0 locally invalid, 783 of 783 completeness checks equal, no hangs or restarts |
| n300 board, kernel 0.2.1, 1 x 2 mesh offline | **55.8 TH/s** (52.7 with kernel 0.1.0-0.2.0 on the same board, +6.0 %) | equal panel split, 10 minutes per run, both orders; every share and completeness check exact |
| n300 board, kernel 0.2.1, on a pool | 53.5 TH/s effective over 15 min, warm-up and job switches included | smoke test through `pearl-miner start` and `stop`: 4 of 4 shares accepted, 0 rejected, 0 invalid, 10 of 10 completeness checks equal |
| Wormhole n300 board on a pool, kernel 0.1.0-0.2.0 | **53.55 TH/s** effective | both chips as one 1 x 2 mesh process, 28 min, 84 + 84 W chip power, ASIC 48 / 45 C |
| two n300 boards on a pool | **109.1 TH/s** effective (53.4 + 55.7) | 29 min, 4 x 84 W = 336 W chip power, ASIC at most 50 C; 26 shares accepted, 0 rejected, 0 invalid |
| two n300 boards, this repository's tree | **109.0 TH/s** on the pool (53.3 + 55.7), 110.9 offline | pool: 4.2 min after warm-up, per-minute 52.4-56.0 per board, 4 of 4 shares accepted; offline: 5 min, 220 of 220 shares verified, completeness 14 of 14 |
| one n300 board offline, this repository's tree | 54.3 TH/s | 20 min, 442 of 442 shares verified, completeness 25 of 25, 84 + 84 W chip power, ASIC 49 / 45 C |

Every share is verified locally with the official verifier before submission (3,228 of 3,228 in the long pool run). Conditions, full tables and the files behind each number: [docs/RESULTS.md](docs/RESULTS.md), [results/](results/).

### How we measure

Kernel versions are compared per chip with one rule, so later versions can be compared the same way: every chip of a machine is measured on its own (the other chips idle), offline mining with share verification and completeness checks, the same shape for every version, 8 minutes per version and chip with the order alternated between chips, the first 2 minutes discarded. Each quantity is averaged over the chips: the mean, plus the trimmed mean without the lowest and highest chip when there are 5 or more chips, otherwise the median; the version gain is paired per chip (new / old - 1) and averaged the same way. Tools: `miner/bench/kernel_ab.sh` and `miner/bench/py/kernel_ab_summary.py`. These are not full-machine rates: with all chips loaded the ASICs run warmer and the clock at the power limit is lower. Details: [docs/RESULTS.md](docs/RESULTS.md) section 8.

## Why the sustained rate is set by power

Exact mining keeps every FPU busy, and on Tenstorrent cards that saturates the per-ASIC power limit (TDP): the firmware lowers the AI clock until the chip holds it. Sustained hashrate is therefore set by the energy per multiply-accumulate and by temperature (warmer silicon leaks more and gets a lower clock at the same power), not by the kernel's cycle count. This holds on Blackhole (125 W per ASIC, measured on the P300c: 850-950 MHz instead of 1350 MHz) and on Wormhole (85 W per ASIC, measured on the n300: 600-670 MHz instead of 1000 MHz) alike. Fewer active cores at a higher clock do worse ([docs/NEGATIVE-RESULTS.md](docs/NEGATIVE-RESULTS.md)).

Cooling: each +1 C of ASIC temperature costs a Blackhole chip about 0.4-0.8 % of its hashrate at the power limit (0.36-0.63 TH/s per C, measured per chip on the test box). On that box the liquid loop's pump and radiator fans already ran at 100 %, so better cooling there would mean a better loop, not a setting.

**Going beyond the limit (untested, at your own risk).** The limits live in the board firmware tables: a per-ASIC TDP limit (`chip_limits.tdp_limit`) and a board power limit (`chip_limits.board_power_limit`, 550 W on the P300c). The Blackhole firmware documents a persistent override of the per-ASIC TDP limit with its `bh-mod` tool, for example `bh-mod set chip_limits.tdp_limit=N` followed by a chip reset (release notes 19.11 of Tenstorrent's system firmware, [tt-zephyr-platforms](https://github.com/tenstorrent/tt-zephyr-platforms) `doc/release/release-notes-19.11.md`, "Persistent SPI Flash Parameters"; the command form is the one in its `app/smc/pytest/e2e_bh_mod.py`; release 19.17 also exposes `chip_limits.max_tdp_limit`, the upper bound for TDP changes requested at run time). The cited release notes list no override for the board power limit (19.11 exposes only `chip_limits.tdp_limit` to `bh-mod`, 19.17 adds `chip_limits.max_tdp_limit`). We have not tried any of this. The measured power model predicts about 134 TH/s per Blackhole chip at 1350 MHz for about 230 W on the core rail; with both ASICs of a P300c that high, the 550 W board limit binds first (each board already draws 525-536 W at 2 x 125 W). Cooling, the board's voltage regulators and the power supply all have to carry the extra load. We found no documented override for Wormhole.

## Protocol version

This miner implements Pearl's V3 proof of work (certificate version 3, the int7 NoisyGEMM). Pearl's public specification defines a V4 fork with an FP8 proof of work (PIP-3); at the reference-implementation commit pinned in docs/PROTOCOL.md no mainnet height is set for it. V4 is not implemented here; the section on Pearl V4 above describes a proposal to add a Tensix device model. Check the network's current fork status yourself before mining. The pool client stops mining on any job with another certificate version, so it never submits work of the wrong version. Details: [docs/PROTOCOL.md](docs/PROTOCOL.md) sections 14 and 18.

## Safety

- **Thermal**: the supervisor stops every chip when any ASIC of the host passes 85 C on Blackhole or 80 C on Wormhole, or a thermal-trip counter rises, and writes `THERMAL_HALT`, which blocks restarts until a person removes it. The board firmware also throttles at its own limits. `PEARL_WATCH_OWN_BOARDS=1` (supervisor option `--watch-own-boards`, Blackhole) limits the thermal check to the boards in the chip list. What that gives up: an over-temperature or a thermal trip on a board outside the list no longer stops the miner, so nothing in the miner reacts to it. Off by default. In either case the supervisor sends no message and no reset to a board outside its chip list. While the supervisor's own reset command for a Blackhole board runs (after a hang, or after an over-voltage reading with under-volting), the thermal check skips the two chips of that board, whose readings are not valid then; it keeps running for every other board.
- **Never kill a miner process that is stuck in a kernel or in device close.** SIGKILL during a device operation can leave the board wedged. Use `./mine.sh stop`; the scripts only send SIGINT, and the miner's own watchdog exits with rc 124 on a device hang without closing the device.
- **After a hang on Blackhole the supervisor resets only the affected board** (`tt-smi`), at most once per board per hour, and otherwise leaves it stopped. **On Wormhole it stops every board and resets all of them**, at most once per hour: on a four-board host a single-board reset left that board unable to open (Ethernet heartbeat timeout), and only a reset of all boards recovered it.
- The miner refuses to open a chip whose board is held by another process.
- **Under-volting runs only after a yes** to the question of the first start at a terminal, or with `--accept-undervolt-risk`; `--no-undervolt` turns it off for a start. With it, a thermal-trip count that rises on an under-volted chip is decided by a re-test: the board is reset and the chip runs at the firmware's defaults under watch; a second trip is a thermal halt, none attributes the event to the voltage and raises the chip's operating point ([blackhole/README.md](blackhole/README.md), "What happens on a thermal trip"; unit-tested with a fake driver only, it never fired on hardware). Without it, the miner sends a voltage or clock message in one case only: the supervisor restores a chip in its chip list (without a HOLD file) to firmware defaults if an under-volt state file from an earlier run exists for it, at its start and, if that restore was refused for now, again before the chip's later starts. What else changed for a miner that never uses it is listed in the [CHANGELOG](CHANGELOG.md).

## How correctness is guaranteed

- **Exactness by construction**: the noise operands are in [-63, 63], where HiFi2 matmul into fp32 DST is exact by the FPU's arithmetic model and on silicon, and a 2^23 + 2^22 bias keeps every running sum exact and its int32 bit pattern readable ([docs/DESIGN.md](docs/DESIGN.md) sections 2-3).
- **Reference model**: `golden/pearl_golden.py`, an independent implementation of the V3 proof of work, tested against the official binding (57 tests). The self-check compares every hash tile of several nonces with it.
- **Local verification before submit**: every share is turned into an official `PlainProof`, checked with the official verifier at the pool target, and its device hash compared with the reference model; wrong-nonce controls must fail. An invalid share halts mining.
- **Completeness checks**: every Nth nonce, 4 hash rows are recomputed independently and the device's hit set must match exactly, so missed shares are caught too.

## Manual operation

`mine.sh` drives `miner/pearl-miner {build|start|status|stop|offline}`, which can also be used directly with a hand-written pool configuration, an offline benchmark mode and the multi-chip power tools: [miner/README.md](miner/README.md). Several machines on one wallet: see "Running on several machines" there.

Tuning: [docs/TUNING.md](docs/TUNING.md) lists every tuning point, how to tell which ones apply to your chips and how to test each; you can hand it to your coding agent to find the best operating point for your chips.

## Repository map

| path | content |
|---|---|
| [`mine.sh`](mine.sh) | one-command setup and start |
| [`CHANGELOG.md`](CHANGELOG.md), [`VERSION`](VERSION) | release notes and the version number |
| [`miner/`](miner/) | the host side shared by both architectures: entry point, pool client, supervisor, share checks, offline driver, benchmark scripts |
| [`blackhole/`](blackhole/) | Blackhole device library and kernels |
| [`wormhole/`](wormhole/) | Wormhole device library and kernels, measurement tools |
| [`common/`](common/) | code shared by both device sides: BLAKE3, hit records, the host noise generator |
| [`golden/`](golden/) | CPU reference model and its tests against the official implementation |
| [`docs/`](docs/) | [DESIGN](docs/DESIGN.md), [PROTOCOL](docs/PROTOCOL.md), [RESULTS](docs/RESULTS.md), [NEGATIVE-RESULTS](docs/NEGATIVE-RESULTS.md) |
| [`probes/`](probes/) | the exactness and timing experiments behind the design |
| [`results/`](results/) | the summary files behind every number quoted, and the comparison data |
| [`tools/`](tools/) | `make_figures.py` |

## Acknowledgements

- Pearl Research Labs for the Pearl reference implementation, whose code is the specification used here.
- Tenstorrent for tt-metal, the Tensix ISA documentation (including the matrix-unit arithmetic model that the exactness argument rests on) and the board firmware sources.

## Donate

This is a hobby project and donations are entirely optional. If you want to send some anyway, this is a native PRL address on Pearl mainnet (not the bridged token on other chains):

```
prl1plhatu8dj4x0p23ujlzjjczfkhjygn2cx2yg20e7zpsuw8yykzg5qg6z0xw
```

## Licence

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). No third-party source code is included.
