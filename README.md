# tensix-pearl-miner

A mining megakernel for [Pearl](https://github.com/pearl-research-labs/pearl) (PRL) on Tenstorrent Blackhole and Wormhole cards: it computes the Pearl V3 int7 NoisyGEMM proof of work bit-exactly on the Tensix FPU, hashes on the same cores, and mines on a public pool with one command.

## Comparison with NVIDIA GPUs

Tenstorrent bars are measured here; GPU bars are third-party figures (WhatToMine's GPU table and the READMEs of two open-source GPU miners, one row per source in [results/gpu_reference.csv](results/gpu_reference.csv)). Where sources disagree the bar shows the range. Power is the device's input power for every bar: the board 12 V input for Blackhole (firmware telemetry), the board power the source reports for the GPUs. Regenerate with `.venv/bin/python tools/make_figures.py`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hashrate-dark.png">
  <img alt="Hashrate per device: Blackhole chip 79-89, P300 board 168-173, QuietBox 341, n300 board 53-56 TH/s, Wormhole box of 4 n300 about 208-224 TH/s extrapolated; RTX 5090 415-444, RTX 4090 235-330, RTX 4070 Ti 142-168, RTX 3090 110-125, RTX 4070 105-115 TH/s" src="docs/img/hashrate-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/efficiency-dark.png">
  <img alt="Efficiency at device input power in TH/s per W: Blackhole 0.30-0.34 (0.69 on the core rail alone); Wormhole input power not measured (0.32 on the core rail); GPUs 0.62-0.89 at reported power" src="docs/img/efficiency-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/revenue-dark.png">
  <img alt="Gross revenue per day and per kWh of device input power at the difficulty and price of 2026-12-06" src="docs/img/revenue-light.png">
</picture>

| device | TH/s | power (W) | TH/s per W | gross USD/day |
|---|---:|---:|---:|---:|
| Blackhole chip (1 ASIC) | 79-89 | ~264 input (124 core rail) | 0.30-0.34 (0.69 core) | 0.99-1.12 |
| P300 board (2 ASICs) | 168-173 | 527 input (248 core rail) | 0.32-0.33 (0.69 core) | 2.11-2.18 |
| QuietBox (4 ASICs) | 341 | 1,054 input (495 core rail) | 0.32 (0.69 core) | 4.28 |
| n300 board (2 ASICs) | 53.3-55.7 | input not measured (168 core rail) | - (0.32 core) | 0.67-0.70 |
| Wormhole box, 4 x n300 (8 ASICs), *extrapolated* | *about 218 (208-224)* | input not measured (680 core rail; wall estimate 1,130-1,350 with host) | - (0.32 core) | *about 2.74 (2.61-2.81)* |
| RTX 5090 | 415-444 | 560-571 | 0.74-0.79 | 5.21-5.57 |
| RTX 4090 | 235-330 | 370-450 | 0.73-0.89 | 2.95-4.14 |
| RTX 4070 Ti | 142-168 | 190-256 | 0.66-0.75 | 1.78-2.11 |
| RTX 3090 | 110-125 | 200 | 0.62 | 1.38-1.57 |
| RTX 4070 | 105-115 | 130 | 0.88 | 1.32-1.44 |

The Wormhole box row is an extrapolation, not a measurement: 2 x the measured two-board pool rate (109.0 TH/s with this repository's tree), range 4 x the slower board less 2 % to 4 x the faster board; the offline basis gives 2 x 110.9 = 221.9. The four-board configuration was started but could not be measured because the site's electrical circuit could not carry the load.

Revenue: PRL/day = H x 86400 x R / (D x 2^48), with H in MAC/s, difficulty D = 68,794,495 and block reward R = 2,115.1 PRL (WhatToMine, 2026-12-06), price 1.33 USD (HeroMiners API, same day). Gross, before pool fee and electricity ([results/network.csv](results/network.csv), [PROTOCOL.md](docs/PROTOCOL.md) section 20). No public Pearl figures were found for data-centre GPUs, and no public list price for the P300c, so cost per TH/s is left out.

In short: one RTX 5090 is faster than a whole QuietBox, and per watt of input power the GPUs are about twice as efficient. On the core rail alone a Blackhole ASIC is in the GPU range (0.69 TH/s per W), but each P300c board draws about 240 W on top of its two ASICs. The kernel itself runs at 90 % of the FPU's HiFi2 peak per core; the power limit, not the kernel, sets the sustained rate (see below).

## Headline results

- **QuietBox (4 Blackhole ASICs, 2 x P300c): 341 TH/s effective on a public pool** (337.4 and 340.8 TH/s on two boxes in the same hour), every share checked by the official verifier before it is sent.
- **One Blackhole chip: 79-89 TH/s** sustained at its 125 W power limit, depending on the chip (137 TH/s in short bursts at the full 1350 MHz clock).
- **Wormhole n300 board: 53.3-55.7 TH/s effective on a public pool** (both chips as one process); two boards 109.0-109.1 TH/s; a full box of four boards about 218 TH/s (extrapolated, range 208-224).
- **Expected gross revenue of one QuietBox: about 3.2 PRL, or 4.28 USD, per day** at the difficulty, block reward and price of 2026-12-06 (before pool fee and electricity). It moves with network difficulty and price.

1 TH/s = 10^12 int7 multiply-accumulates per second, the unit pools and the network use.

## Pearl V4 (FP8 hard fork) and a Tensix device proposal

Pearl's FP8 hard fork (V4, [PIP-3](https://github.com/pearl-research-labs/pips/blob/main/PIPS/pip-0003.md)) accepts only proofs whose matmul output is bit-identical to an arithmetic model of NVIDIA Hopper (H100) or Blackwell (B200). As of `fp8-scheme` commit `43a6e5f5` (2026-12-07), the activation height is not set on mainnet; pools indicate mid-December 2026 to mid-January 2027. The V3 miner in this repository stops being useful at the fork.

Reproducing the Blackwell 32-product truncating accumulator bit-exactly on Tensix is possible in principle. Our estimate puts it near one tenth of the rate of a comparable GPU, because the products that fall outside the accumulator window need per-term handling, and they cannot be avoided by operand choice.

We therefore propose a PIP that adds the Blackhole Tensix FPU as a third Device: one LoFi `MVMUL` per 16 products, E4M3 operands loaded as BF16, FP32 `Dst` accumulation, verified by CPU replay like the existing devices. Draft: [`pip-9999.md`](pip/pip-9999.md).

The model agrees bit for bit with one Blackhole core on 2,168,832 output cells. The STARK circuit is a skeleton, and there is no V4 miner kernel yet. Details: [status](pip/STATUS.md).

### What we ask of Tenstorrent

1. Confirm that the arithmetic model (the `STEP` pseudocode in [`pip-9999.md`](pip/pip-9999.md)) matches Blackhole hardware.
2. Backing when the proposal goes to the Pearl team.

We assume the arithmetic does not change with firmware or software versions, the same assumption Pearl makes for the NVIDIA profiles.

### For the Pearl team

I believe the network is more resilient when more kinds of hardware can mine it. After the fork, every accepted proof depends on the arithmetic of two architectures from one vendor. Tensix is an inference accelerator, so adding it widens the set of hardware that can do Pearl's useful work. The proposed constants equal Hopper's, and a CPU replay, a manifest of the device runs and a STARK skeleton are in place. What would a device proposal need in order to be accepted?

## Quick start

```
git clone https://github.com/kinginu/tensix-pearl-miner tensix-pearl-miner && cd tensix-pearl-miner
export TT_METAL_HOME=/path/to/tt-metal       # a built tt-metal tree
./mine.sh prl1p...                           # your Pearl payout address
```

`mine.sh` detects the board type (Blackhole or Wormhole) and the chips, creates the Python environment and builds the device library on the first run (a few minutes), writes the pool configuration, checks one chip against the reference model (about 5 minutes, once per version), then mines on every chip in the background. Afterwards:

```
./mine.sh status        # rates, temperatures, accepted shares
./mine.sh stop          # every chip drains and closes cleanly
```

Options: `--pool-host HOST` (default `de.pearl.herominers.com`; HeroMiners also has `fi`, `ca`, `us`, `us2`, `sg`, `hk`, `jp` and other regional hosts), `--worker NAME`, `--chips "0 1"`, `--dry-run` (shows what would run without building or opening a device), `./mine.sh --help` for the rest. A payout address comes from a Pearl wallet: `miner/wallet_create.sh` creates one with the official `oyster` binary (keep the seed offline).

## Requirements

- **Hardware**: Tenstorrent Blackhole or Wormhole cards (tested: Blackhole P300c, Wormhole n300).
- **tt-metal**: built from source, with `TT_METAL_HOME` pointing at it. Tested with upstream tt-metal `b0eb80aa` and `b3101d25` on Blackhole and `36e13683` on Wormhole.
- **Host**: x86-64 Linux with the Tenstorrent driver (tt-kmd), clang++-20, CMake, Ninja, Python 3.12, git, tmux, and a Rust toolchain from rustup (for the official Pearl binding; distribution cargo 1.75 is too old). Per chip about 1.5-1.7 CPU cores and 3 GB of RAM; a 16-thread host runs four chips. `tt-smi` for board resets after a hang.
- **Power**: four loaded Blackhole chips draw about 1,050-1,080 W at the board inputs (up to about 1,210 W peak), plus the host; a loaded n300 board draws 2 x 85 W of chip power plus its own losses (estimated 195-215 W at its input); a box of four loaded n300 boards with its host is estimated at 1.13-1.35 kW at the wall (not measured; see [results/wormhole/n300.txt](results/wormhole/n300.txt)). Size the circuit for it, and bring several machines up one at a time.

Tested on: Blackhole P300c, 1 to 4 chips per box on two boxes, firmware bundles 19.15.0.0 and 19.17.1.0; Wormhole n300, firmware bundle 19.16.0.0: exactness, the transcript, a single chip, and one and two boards offline and on the pool with this repository's tree (`mine.sh --dry-run`, `smoke_test.sh`, the offline bench and `pearl-miner start`/`stop`), with both chips of a board driven by one process as a 1 x 2 mesh. The 8-chip (four-board) Wormhole configuration has not been measured.

## Measured results

| quantity | value | conditions |
|---|---:|---|
| QuietBox on a pool (4 Blackhole chips) | **341.3 TH/s** effective | HeroMiners, 1 h after the job-switch improvements; 84-88 TH/s per chip at 70-75 C |
| QuietBox on a pool, long run | **328.8 TH/s** | 23 h 48 min continuous with the previous release; 3,172 of 3,175 submitted shares accepted, 0 invalid, 1 stale |
| QuietBox offline | 348.1 TH/s | 16 min, 1,195 / 1,195 shares verified |
| one Blackhole chip alone | 92.3 TH/s | 12 min offline, ASIC at most 55 C, clock 932 MHz at 124.9 W |
| one Blackhole chip, burst | 137.4 TH/s | 1350 MHz, GEMM + transcript + hashing, ~10 ms launches |
| transcript overhead | +1.2 % | vs the same exact GEMM without transcript |
| QuietBox power | 495 W core rail, **1,054 W** board input | firmware telemetry; host not included |
| second QuietBox on a pool | **340.8 TH/s** effective | independent machine, firmware 19.17.1.0; one steady hour, 232 of 232 shares accepted; 1,077 W board input (1,207 W max) |
| Wormhole n300 board on a pool | **53.55 TH/s** effective | both chips as one 1 x 2 mesh process, 28 min, 84 + 84 W chip power, ASIC 48 / 45 C |
| two n300 boards on a pool | **109.1 TH/s** effective (53.4 + 55.7) | 29 min, 4 x 84 W = 336 W chip power, ASIC at most 50 C; 26 shares accepted, 0 rejected, 0 invalid |
| two n300 boards, this repository's tree | **109.0 TH/s** on the pool (53.3 + 55.7), 110.9 offline | pool: 4.2 min after warm-up, per-minute 52.4-56.0 per board, 4 of 4 shares accepted; offline: 5 min, 220 of 220 shares verified, completeness 14 of 14 |
| one n300 board offline, this repository's tree | 54.3 TH/s | 20 min, 442 of 442 shares verified, completeness 25 of 25, 84 + 84 W chip power, ASIC 49 / 45 C |
| one Wormhole chip on a pool | 26.1 TH/s effective | L chip alone; 10 of 10 shares accepted |

Every share is verified locally with the official verifier before submission (3,228 of 3,228 in the long pool run). Chips differ: on the second box one chip's leakier silicon holds it at the 800 MHz minimum clock under the same 125 W limit, so it mines about 79 instead of about 86 TH/s. Conditions, full tables and the files behind each number: [docs/RESULTS.md](docs/RESULTS.md), [results/](results/).

## Why the sustained rate is set by power

Exact mining keeps every FPU busy, and on Tenstorrent cards that saturates the per-ASIC power limit (TDP): the firmware lowers the AI clock until the chip holds it. Sustained hashrate is therefore set by the energy per multiply-accumulate and by temperature (warmer silicon leaks more and gets a lower clock at the same power), not by the kernel's cycle count. This holds on Blackhole (125 W per ASIC, measured on the P300c: 850-950 MHz instead of 1350 MHz) and on Wormhole (85 W per ASIC, measured on the n300: 600-670 MHz instead of 1000 MHz) alike. Fewer active cores at a higher clock do worse ([docs/NEGATIVE-RESULTS.md](docs/NEGATIVE-RESULTS.md)).

Cooling: each +1 C of ASIC temperature costs a Blackhole chip about 0.4-0.8 % of its hashrate at the power limit (0.36-0.63 TH/s per C, measured per chip on the test box). On that box the liquid loop's pump and radiator fans already ran at 100 %, so better cooling there would mean a better loop, not a setting.

**Going beyond the limit (untested, at your own risk).** The limits live in the board firmware tables: a per-ASIC TDP limit (`chip_limits.tdp_limit`) and a board power limit (`chip_limits.board_power_limit`, 550 W on the P300c). The Blackhole firmware documents a persistent override of the per-ASIC TDP limit with its `bh-mod` tool, for example `bh-mod set chip_limits.tdp_limit=N` followed by a chip reset (release notes 19.11 of Tenstorrent's system firmware, [tt-zephyr-platforms](https://github.com/tenstorrent/tt-zephyr-platforms) `doc/release/release-notes-19.11.md`, "Persistent SPI Flash Parameters"; the command form is the one in its `app/smc/pytest/e2e_bh_mod.py`; release 19.17 also exposes `chip_limits.max_tdp_limit`, the upper bound for TDP changes requested at run time). The board power limit cannot be overridden. We have not tried any of this. The measured power model predicts about 134 TH/s per Blackhole chip at 1350 MHz for about 230 W on the core rail; with both ASICs of a P300c that high, the 550 W board limit binds first (each board already draws 525-536 W at 2 x 125 W). Cooling, the board's voltage regulators and the power supply all have to carry the extra load. No override is documented for Wormhole.

## Protocol version

This miner implements Pearl's V3 proof of work (certificate version 3, the int7 NoisyGEMM). Pearl has announced a V4 fork with an FP8 proof of work. V4 is not implemented here; the section on Pearl V4 above describes a proposal to add a Tensix device model. Check the network's current fork status yourself before mining. The pool client stops mining on any job with another certificate version, so it never submits work of the wrong version. Details: [docs/PROTOCOL.md](docs/PROTOCOL.md) sections 14 and 18.

## Safety

- **Thermal**: the supervisor stops every chip when any ASIC passes 85 C on Blackhole or 80 C on Wormhole, or a thermal-trip counter rises, and writes `THERMAL_HALT`, which blocks restarts until a person removes it. The board firmware also throttles at its own limits.
- **Never kill a miner process that is stuck in a kernel or in device close.** SIGKILL during a device operation can leave the board wedged. Use `./mine.sh stop`; the scripts only send SIGINT, and the miner's own watchdog exits with rc 124 on a device hang without closing the device.
- **After a hang on Blackhole the supervisor resets only the affected board** (`tt-smi`), at most once per board per hour, and otherwise leaves it stopped. **On Wormhole it stops every board and resets all of them**, at most once per hour: on a four-board host a single-board reset left that board unable to open (Ethernet heartbeat timeout), and only a reset of all boards recovered it.
- The miner refuses to open a chip whose board is held by another process.

## How correctness is guaranteed

- **Exactness by construction**: the noise operands are in [-63, 63], where HiFi2 matmul into fp32 DST is exact by the FPU's arithmetic model and on silicon, and a 2^23 + 2^22 bias keeps every running sum exact and its int32 bit pattern readable ([docs/DESIGN.md](docs/DESIGN.md) sections 2-3).
- **Reference model**: `golden/pearl_golden.py`, an independent implementation of the V3 proof of work, tested against the official binding (57 tests). The self-check compares every hash tile of several nonces with it.
- **Local verification before submit**: every share is turned into an official `PlainProof`, checked with the official verifier at the pool target, and its device hash compared with the reference model; wrong-nonce controls must fail. An invalid share halts mining.
- **Completeness checks**: every Nth nonce, 4 hash rows are recomputed independently and the device's hit set must match exactly, so missed shares are caught too.

## Manual operation

`mine.sh` drives `miner/pearl-miner {build|start|status|stop|offline}`, which can also be used directly with a hand-written pool configuration, an offline benchmark mode and the multi-chip power tools: [miner/README.md](miner/README.md). Several machines on one wallet: see "Running on several machines" there.

## Repository map

| path | content |
|---|---|
| [`mine.sh`](mine.sh) | one-command setup and start |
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

## Licence

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). No third-party source code is included.
