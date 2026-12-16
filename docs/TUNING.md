# Tuning guide

This guide lists every setting that changes the miner's sustained rate or its power, what each one does on the chip, how to tell from the device whether it applies to yours, what it gave where it was measured, and how to test it without risk to the exactness of the shares. It is written so that a person or a coding agent can work through it in order: every lever names the value to read, the command that reads it, the expected size of the effect and the conditions under which to stop.

Every chip differs. Process speed, the number of enabled Tensix columns, the firmware tables of the board and the temperature decide which limit holds the clock down, and the levers act on different limits. A lever that gained several per cent on one chip can gain nothing on the next. Measure on your own chips with the method of section 2.

Scope of the data. All measurements quoted here are from Tenstorrent P300c boards (Blackhole, firmware bundle 19.15.0.0 unless stated) and n300 boards (Wormhole, firmware bundle 19.16.0.0), each with the file that holds them. Any other board, firmware or lever combination is marked "not tested"; for those the guide gives the observable and the test to run instead of a number. Firmware facts are quoted from the public sources of [tenstorrent/tt-zephyr-platforms](https://github.com/tenstorrent/tt-zephyr-platforms) at commit `514761d9`. The board tables and the throttler, voltage, clock and harvesting sources cited below are identical at tag `v19.15.0` (commit `5b0c5bef`, the release of the firmware bundle measured here), apart from one table not used here; the release notes of 19.17 postdate that tag.

Some levers exist only in newer versions of this repository (GDDR bank subset and parking, under-volting). If your checkout of [blackhole/README.md](../blackhole/README.md) has no section with the name a lever points to, your version does not have that lever. Defaults may change between versions: each lever names the README section where its current default is stated, and that section wins over this guide.

## Contents

1. [How to read your device](#1-how-to-read-your-device)
2. [The reference metric and how to compare two settings](#2-the-reference-metric-and-how-to-compare-two-settings)
3. [The levers](#3-the-levers)
4. [Decision procedure](#4-decision-procedure)
5. [Never do](#5-never-do)
6. [What to record](#6-what-to-record)

## 1. How to read your device

### 1.1 Commands

Blackhole: chip N is `/dev/tenstorrent/N`, and the driver (tt-kmd) publishes read-only files for it. Reading them sends no message to the chip.

```
d=/sys/class/tenstorrent/tenstorrent!0; h=$(echo $d/device/hwmon/hwmon*)
cat $d/tt_card_type $d/tt_fw_bundle_ver           # board type (e.g. p300c), firmware bundle
cat $d/tt_aiclk $d/tt_therm_trip_count            # AI clock in MHz, thermal-trip counter
cat $h/power1_input $h/curr1_input $h/in0_input   # core-rail power (uW), current (mA), regulator readback (mV)
cat $h/temp1_input $h/temp1_max                   # ASIC temperature and the driver's maximum (milli-degrees C)
miner/bench/sample_telemetry.sh 0 60 /tmp/t0.txt  # 10 samples per second of the above for 60 s
```

| what | where to read it | notes |
|---|---|---|
| board type, firmware bundle | `tt_card_type`, `tt_fw_bundle_ver` | the firmware table for your board is `boards/tenstorrent/tt_blackhole/spirom_data_tables/<BOARD>/fw_table.txt` in tt-zephyr-platforms (P300c: `P300C_L`, `P300C_R`) |
| workers and dispatch | the summary block the miner prints per chip at start and after each open (also in `./mine.sh status`), and the `layout:` line it prints at open, e.g. `11 x 10 = 110 workers (device grid 11 x 10), Tensix dispatch, ...`; also in the `start` and `config` records of the run logs | run golden mode once (`miner/pearl-miner offline CHIP --mode golden --m 256 --panels 4`) to see it. Ethernet dispatch adds one worker column (section 3.3) |
| enabled Tensix columns | the device grid in the `layout:` line (columns x rows) | the firmware disables at least `tensix_col_disable_count` of the 14 columns, more if the chip's fuses mark them (`lib/tenstorrent/bh_arc/harvesting.c`). Tensix dispatch keeps one column for itself |
| core power limit (TDP) | the firmware table: `chip_limits.tdp_limit`; hwmon `power1_max` | `power1_max` is the driver's copy of telemetry tag `TDP_LIMIT_MAX` (tt-kmd 2.11.0 `blackhole.c`), which the firmware sets to the TDP limit in effect (`UpdateTelemetryTdpLimit` in `lib/tenstorrent/bh_arc/telemetry.c` at tag `v19.15.0`). Under full load the core power settles at it; that plateau in `power1_input` is the observable |
| board power limit | the firmware table: `chip_limits.board_power_limit` | see 1.2 for how the firmware uses it |
| clock limits | the firmware table: `asic_fmin`, `asic_fmax` | P300c: 800 and 1350 MHz. The firmware clamps the clock between them (`lib/tenstorrent/bh_arc/aiclk_ppm.c`) |
| voltage limits | the firmware table: `vdd_min`, `vdd_max` | P300c: 700 and 900 mV. The firmware's voltage target is never below `vdd_min` (`lib/tenstorrent/bh_arc/voltage.c`) |
| core voltage under load | `in0_input` while the chip mines | the readback is the regulator's output: about 16-17 mV below the set value at 185 A, 12-18 mV above it at idle (`results/undervolt/blackhole.txt`). At the 700 mV floor a loaded chip reads about 685 mV |
| the chip's voltage curve | `miner/undervolt status CHIP` (under-volting versions only) | prints the firmware's voltage at 800 to 1350 MHz and the highest clock whose target is still 700 mV (the floor-crossing clock). See 1.1.1 for which messages it sends |
| temperatures | `temp1_input`; `./mine.sh status` (column `ASIC C`) | the supervisor halts at 85 C on Blackhole, 80 C on Wormhole |
| GDDR IO power | the miner's `GDDR` log lines at start and the `GDDR` line per chip in `./mine.sh status` (GDDR parking versions only) | firmware telemetry tags 73 (west) and 74 (east), read by the miner through tt-metal |
| board input power | firmware telemetry tag `INPUT_POWER`; no sysfs or hwmon file (1.1.2) | not read by any tool in this repository |

Wormhole: the board is the unit, its R chip has no hwmon entry, and the driver's `tt_aiclk` reads 0. The miner reads clock, voltage, power, current and temperatures for both chips through tt-metal (`wormhole/tel.cpp`) and shows them in `./mine.sh status`.

`./mine.sh status` shows per chip: state, 10-minute rate, effective rate, shares, ASIC temperature, clock, core power, worker count, and in under-volting versions the set value, the loaded readback and the mode.

### 1.1.1 What `miner/undervolt status` sends

From `Undervolt.status` and `messages_allowed` in `miner/py/undervolt.py`. It reads the driver's telemetry and the tool's records in every case. On top of that it sends only read-only firmware messages, and only under these rules:

- **Another tool command holds the chip's lock:** no message (driver telemetry only).
- **No process holds the chip:** the voltage curve at 800-1350 MHz (`GET_VOLTAGE_CURVE_FROM_FREQ`), the clock for 700 mV (`GET_FREQ_CURVE_FROM_VOLTAGE`), the clock and its mode (`GET_AICLK`), the regulator readback of the core and memory rails (`GET_VOLTAGE`), and the floor-crossing clock (a bisection over curve queries).
- **A process (for example a miner) holds the chip, set value 670 mV or above on record** (or, without a record, a loaded readback consistent with 670 mV or above): the same messages except the regulator readback, which goes only to a closed chip.
- **A process holds the chip below 670 mV set, or with a pending step below it:** no message. The output says `none sent: a miner holds the chip below 670 mV set (driver telemetry only)`.

### 1.1.2 Board input power

The board input power in the results is the firmware's telemetry tag `INPUT_POWER` (tag 54, in watts; `lib/tenstorrent/fw_common/telemetry.h`). The firmware fills it with the power the board's management controller reports plus the table's `additional_board_power` (`Dm2CmSendPowerHandler` in `lib/tenstorrent/bh_arc/cm2dm_msg.c`, tag `v19.15.0`). It is one reading per board: both chips of a P300c carry it, so count it once per board. The firmware also publishes the board power limit in effect as tag `BOARD_POWER_LIMIT` (53).

No device-free method exists with driver 2.11.0. Its hwmon files are `curr1`, `in0`, `power1`, `temp1` and `fan1` (input, label, max), and `power1_input` is the core-rail power, tag `TDP` (7). Its `tt_*` sysfs files carry clocks, identity, versions, heartbeat and the trip counter (`blackhole.c` and `telemetry.h` of tt-kmd 2.11.0, `docs/sysfs-attributes.md`). Neither has `INPUT_POWER`.

A reader has to open the device and read the telemetry table. `tt-smi -s` (snapshot to standard output) does this. tt-smi 6.6.0 reads tag 54 by its id and prints it as a hex string in watts under `smbus_telem` → `INPUT_POWER` for each device (`tt_smi/backend.py`, `tt_smi/log.py`). Whether tt-smi 3.1.1 fills that field was not checked. `miner/bench/py/board_power.py` and `box_summary.py` read a log of such readings (`ttpower-YYYYMMDD.csv`: `timestamp_utc`, one column per board in W, total W); the logger that wrote it is not part of this repository.

Caveat: opening the device to read it changes what you measure. A telemetry logger that held every chip open in a way the driver treats as a request for every power flag kept idle chips at 26-28 W core power instead of 13-15 W. That warmed the loaded chip by 4-6 C and lowered its rate by 1.05 % and 1.74 % (`results/patches/blackhole.txt` section 4, and 3.10). Before trusting a reader, check its open flags while it runs (`grep flags /proc/PID/fdinfo/FD`; `02000` is the power-aware `O_APPEND` open of newer tt-umd). Whether tt-smi 6.6.0 opens power-aware was not checked. Never point a reader at an under-volted chip (section 5).

### 1.2 What the firmware tables say

From the board tables `boards/tenstorrent/tt_blackhole/spirom_data_tables/<BOARD>/fw_table.txt` of tt-zephyr-platforms at commit `514761d9`, with the same values at tag `v19.15.0` (`5b0c5bef`). Only the P300c rows were run with this miner; every other row is not tested.

| table | `tdp_limit` W | `board_power_limit` W | `tdc_limit` A | `thm_limit` C | `vdd_min` mV | `asic_fmin` MHz | `doppler_en` | `tensix_col_disable_count` | run here |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| P300C_L, P300C_R | 125 | 550 | 500 | 90 | 700 | 800 | false | 2 | yes |
| P300A_L, P300A_R | 86 | 450 | 500 | 90 | 700 | 800 | false | 2 | not tested |
| P300B_L, P300B_R | 94 | 450 | 500 | 90 | 700 | 800 | false | 2 | not tested |
| P150A, P150B | 150 | 300 | 200 | 90 | 700 | 800 | true | 2 | not tested |
| P150C | 500 | 450 | 500 | 90 | 700 | 800 | true | 2 | not tested |
| P100A | 150 | 300 | 200 | 90 | 700 | 800 | true | 2 | not tested |
| P100 | 150 | not set | 200 | 90 | 700 | 800 | false | 0 | not tested |
| GALAXY, GALAXY_2, GALAXY_CF, GALAXY_REVC | 130 | not set | 500 | 90 | 700 | 800 | false | 1 | not tested |

How the firmware uses them (`lib/tenstorrent/bh_arc/throttler.c`, `InitThrottlers`, `CalculateThrottlers`, `Dm2CmSetBoardPowerLimit`):

- With `doppler_en: false` the clock is limited by separate throttlers for core power (`tdp_limit`), core current (`tdc_limit`), board input power, ASIC temperature (`thm_limit`) and GDDR temperature. The board-power throttler starts from a default limit of 150 W (`DEFAULT_BOARD_POWER_LIMIT`, set in `InitThrottlers`) until the board's management controller reports a power limit (the cable limit). From then on its limit is that reported value, capped at `board_power_limit` (`Dm2CmSetBoardPowerLimit`).
- With `doppler_en: true` the core-power, core-current and board-power throttlers are disabled. A "Doppler" throttler acts instead on a moving average of the board input power against that same power limit, and inserts kernel no-ops when the clock is at `asic_fmin` and input power is still above the limit. On such a board the core power need not settle at `tdp_limit`. Not tested here.
- The temperature throttlers are always enabled.
- `kernel_throttler_at_floor_en: false` (P300c table) leaves kernel throttling at the clock floor off: at `asic_fmin` the core power can stay at or above `tdp_limit`.

### 1.3 Which limit binds?

Read the values while the chip mines at full load (offline mining or pool, the other chips in the state you will run them in), after the first 2 minutes.

| binding limit | observable signature | measured where | what can help |
|---|---|---|---|
| core power (TDP) | `power1_input` at `tdp_limit` (P300c: 123.7-125 W) and `tt_aiclk` between `asic_fmin` and `asic_fmax` (P300c at defaults: 802-945 MHz in `results/patches/blackhole.txt` sections 3 and 5) | every Blackhole mining run on the P300c; every Wormhole mining run (85 W, 519-683 MHz) | anything that lowers the energy per multiply-accumulate: kernel version, the tt-metal patches, GDDR parking (indirectly, through temperature), lower core voltage, lower temperature |
| clock floor | `tt_aiclk` at or just above `asic_fmin` (P300c: most samples at or below 805 MHz) with `power1_input` still at or above `tdp_limit` | two P300c chips with 120 workers, one chip loaded: 64 % and 90 % of samples at or below 805 MHz (`results/patches/blackhole.txt` section 5); three chips with 120 workers and all four chips loaded: 804-808 MHz (`results/undervolt/blackhole.txt` section 9) | more workers no longer turn into rate. Lower core power per cycle does: lower voltage, lower temperature, fewer power drains outside the kernel |
| voltage floor | `in0_input` under load at about `vdd_min` minus 15 mV (P300c: 685 mV) at defaults, and `miner/undervolt status` shows a floor-crossing clock above the clock the chip runs at | three of four P300c chips (`results/undervolt/blackhole.txt` sections 1 and 9) | under-volting (3.6). A chip whose curve lies above `vdd_min` at every clock (one of four: 710 mV at 800 MHz, 697 mV loaded readback) is not at the floor and cannot use it |
| board input power | input power near the board's power limit while the core power stays below `tdp_limit` | not observed: P300c boards drew 523-536 W against 550 W (`docs/RESULTS.md` sections 4 and 5, `results/pool/job-switch.txt`) | not tested. On `doppler_en: true` boards (1.2) the firmware throttles on input power; not tested |
| core current (TDC) | `curr1_input` near `tdc_limit` | not observed: about 185-200 A against 500 A on the P300c (`results/undervolt/blackhole.txt` section 3); 109-111 A against 160 A on the n300 (`results/wormhole/n300.txt`) | not tested |
| temperature | `temp1_input` near `thm_limit` and the clock falling with core power below `tdp_limit` | not observed: at most 78.4 C on the P300c, 50 C on the n300 | better cooling (3.9). The supervisor halts at 85 C (Blackhole) or 80 C (Wormhole) before the firmware's 90 C |
| none | `tt_aiclk` at `asic_fmax` and core power below `tdp_limit` | only on reduced grids: 33 cores ran 1350 MHz at 104.6 W (`docs/NEGATIVE-RESULTS.md`) | use the full grid: fewer cores lose (3.2) |

Under the core-power limit a change pays only if it lowers the energy per multiply-accumulate. A change that only removes idle cycles raises the power per cycle and the firmware lowers the clock by almost as much (`docs/DESIGN.md` sections 10 and 11).

## 2. The reference metric and how to compare two settings

### 2.1 The metric

One chip loaded at a time, the other chips idle with their devices closed; offline mining with every share through the official verifier and completeness checks; m 16384, 32 panels, a new synthetic job every 190 s; 8 minutes per arm; the first 2 minutes discarded. Rate = hash tiles of the passes finished in the window x 256 x 4096 / window length (`docs/RESULTS.md`, top and section 8).

```
miner/bench/kernel_ab.sh CHIP TOP/chipN 8 base new:VAR=VALUE,VAR2=VALUE2   # one run per arm, logs in TOP/chipN/ARM
.venv/bin/python miner/bench/py/kernel_ab_summary.py TOP base new          # per-chip table and the paired gain
.venv/bin/python miner/py/summarize.py TOP/chipN/new                       # SHARES, controls, COMPLETENESS lines
```

`kernel_ab_summary.py` prints per arm the rate, device cycles per pass, clock, core power and ASIC temperature, then the gain `new / base - 1` per chip and averaged over the chips (mean, and the median with fewer than 5 chips, the trimmed mean with 5 or more).

### 2.2 Rules for a paired comparison

- **Same chip, both orders.** Run `base new` and then `new base`, either on the same chip into two TOP directories or alternated from chip to chip. Average the pairs.
- **Discard the warm-up.** The summary drops the first 120 s by default (`--skip`).
- **Match temperatures.** The patch measurements dropped a pair whose arms differed by more than 1.5 C in mean ASIC temperature (`results/patches/blackhole.txt`). Each +1 C costs 0.42-0.76 % of the rate (3.9), so a 2 C difference is the size of a small lever.
- **One chip loaded, the rest closed.** Idle chips that something else holds open draw 26-28 W instead of 13-15 W and warm the loaded chip by 4-6 C on a shared cooling loop (3.10).
- **Exactness in every arm.** `summarize.py` must show every share accepted by the verifier with the device hash equal to the reference model, every control rejected, and every completeness check equal. An arm that fails this is not a result.
- **Whole machine separately.** The per-chip metric is not a full-machine rate. With all four P300c chips loaded the ASICs ran 71-78 C instead of about 59 C, and the clock at the power limit was lower (`docs/RESULTS.md` section 4). A lever that touches temperature or the clock floor can gain less with all chips loaded (under-volting: +4.3 % per chip alone, +1.8 % for the machine, 3.6). For a decision about production, confirm with all chips mining, for example `ALLOW_MULTI_CHIP=1 miner/bench/run_box.sh` (miner/README.md) or a pool run, and say that the arms were not paired if they were not.
- **Arms that need another tt-metal tree** (the patches, 3.4): `kernel_ab.sh` changes only environment variables per arm. The patch measurements used one JIT cache per arm and, for Dest clock gating, firmware built from source (`TT_METAL_DISABLE_PRECOMPILED_FW=1`). One way to get two arms is two checkouts of this repository, each built against its own tt-metal tree, run alternately.

Noise floor: repeats of the same arm on the same chip differed by 0.01-0.06 % on Wormhole (`results/kernel-versions/wormhole-mesh-pool.txt`). On Blackhole, repeats at matched temperature differed by 0.0-0.3 % (for example 95.42 / 95.42, 99.22 / 99.20 and 97.53 / 97.24 T MAC/s), and by 1.5 % on one chip whose two repeats were 3.8 C apart (`results/patches/blackhole.txt` section 1). A paired gain smaller than the spread of your own repeats is not a gain.

## 3. The levers

Each lever follows the same template. "Measured" is what was run here; anything else is "not tested".

### 3.1 Kernel version and kernel switches

Current default: [blackhole/README.md](../blackhole/README.md) "Kernel switches", [wormhole/README.md](../wormhole/README.md) "Kernel switches".

- **What it changes.** The instruction stream of the matmul, the B' load schedule, the A' multicast and the block shape (docs/DESIGN.md section 11). It removes work, so it lowers the energy per multiply-accumulate.
- **Applies when.** Always. The defaults are the newest kernel.
- **How to switch.** `PB_KERNEL=0.1.0` gives the old kernel (Wormhole: `0.1.0` or `0.2.0`); single switches (`PB_FOLD`, `PB_HO`, `PB_DEFER`, `PB_BSTG`, `PB_ONERECT`, `PB_W6`, `PB_T1H`) override it.
- **Measured.** Blackhole 0.2.0 against 0.1.0: +7.0 % per chip (range +6.6 to +7.5 %, 4 chips, `results/kernel-versions/blackhole.txt`). Wormhole 0.2.1 against 0.1.0-0.2.0: +5.3 % per chip (8 chips, `results/kernel-versions/wormhole.txt`); `PB_HO`, `PB_DEFER`, `PB_BSTG` alone gave -0.02 % (6 chips, `results/kernel-versions/wormhole-port-ab.txt`). `PB_T1H` (TRISC1 hashing) gave nothing measurable once `PB_W6` is on (docs/DESIGN.md section 11).
- **Cost and risk.** None measured. `PB_W6` needs an even panel count; with an odd count it is off by default and refused if requested.
- **Verify.** Golden mode `"ok": true` for every nonce; `PB_BMASK=-2` must fail on every tile.
- **Interactions.** `PB_ONERECT=1` merges the A' multicast rectangle only if tt-metal's soc descriptor shows no Tensix core between the worker runs; otherwise it falls back and logs `onerect_fallback`. On a board other than the P300c, if golden mode fails or hangs, retry with `PB_ONERECT=0` (blackhole/README.md "Other boards").
- **Power-test knobs.** `PB_FIDELITY` and `PB_KREP` give wrong hashes at any non-default value. Never mine with them.

### 3.2 Worker grid size

Current default: the full grid tt-metal reports ([blackhole/README.md](../blackhole/README.md) "Worker grid").

- **What it changes.** `PB_GRID_NX`, `PB_GRID_NY` take the first columns and rows. Fewer cores run at a higher clock and a higher voltage.
- **Measured.** At the 125 W limit (Blackhole, kernel 0.1.0): 110 cores 87.49 TH/s at 886 MHz; 88 cores 82.92 at 1037 MHz; 66 cores 71.89; 44 cores 54.31 (`docs/NEGATIVE-RESULTS.md`, `results/multi-chip/summaries.txt`). Wormhole at 85 W: 56 cores 26.49, 32 cores 22.08 TH/s (`results/wormhole/n300.txt`).
- **Decision.** Mine on the full grid. Use reduced grids only for tests.
- **Verify.** Golden mode was exact on every reduced Blackhole grid tested (`results/grids/blackhole.txt`); not re-tested on Wormhole.

### 3.3 Dispatch type: Ethernet dispatch (Blackhole)

Current default: `auto`, Ethernet dispatch first and Tensix dispatch if tt-metal refuses it ([blackhole/README.md](../blackhole/README.md) "Worker grid"; [patches/README.md](../patches/README.md)).

- **What it changes.** tt-metal runs its dispatch kernels on Ethernet cores, and the Tensix column it otherwise keeps becomes a worker column: 12 x 10 = 120 workers on a P300c chip instead of 11 x 10 = 110.
- **Applies when.** The board has Ethernet cores and the tt-metal tree carries `patches/tt-metal-blackhole-eth-dispatch.patch`. Stock tt-metal cannot open a Blackhole chip with Ethernet dispatch: the open fails with `No core coordinate found at location: (0, 12, ETH, LOGICAL)`. With the default `auto` the miner then exits with code 7 and the chip is opened again with Tensix dispatch (one `DISPATCH:` line; the outcome is kept per tt-metal build, so a stock build is not asked again); with `--dispatch-eth` the miner exits with code 6. On Wormhole Ethernet dispatch is the scripts' default.
- **How to switch.** Nothing to set: after applying the patch, rebuild tt-metal, remove `.jitcache`, rebuild the miner (patches/README.md); the rebuilt tree is tried with Ethernet dispatch at the next start. `--dispatch-eth` (`PB_DISPATCH_ETH=1`) insists on it, `--no-dispatch-eth` (`PB_DISPATCH_ETH=0`) keeps Tensix dispatch. The summary block at start says which dispatch each chip uses and why.
- **Measured.** 4 P300c chips, one at a time: +1.17 % mean (+0.86 to +1.96 %), same core power, same cycles per pass, clock 6-7 % lower (`results/patches/blackhole.txt` section 5). An earlier single-chip pair gave +2.2 and +2.6 % (`results/grids/blackhole.txt` section 6).
- **Clock-floor interaction.** With 120 workers the clock falls toward the 800 MHz `asic_fmin` of the P300c table: two chips spent 64 % and 90 % of samples at or below 805 MHz, and those two gained the least (+0.86 %, +0.91 %; the chip at 811 MHz gained +1.96 %). Once the clock sits at the floor, extra workers turn only partly into rate.
- **Cost and risk.** A patched tt-metal; no wrong result seen. The A' upload took 13.9-14.4 ms instead of 12.5 ms per pass (it overlaps the running pass).
- **Verify.** The `layout:` line must say `12 x 10 = 120 workers ... Ethernet dispatch` (P300c); golden mode exact; must-fail control fails.
- **Not tested.** Boards with 13 or 14 enabled Tensix columns (130 and 140 workers per tt-metal's core descriptors).

### 3.4 tt-metal patches: Dest clock gating and L2CPU off (Blackhole)

Current default: not applied; nothing in this repository applies them ([patches/README.md](../patches/README.md)).

| patch | what it changes physically | applies when | measured | file |
|---|---|---|---|---|
| `tt-metal-blackhole-dest-clock-gating.patch` | tt-metal's BRISC firmware stops turning off the Dst register-file clock gaters that the hardware enables from reset | any Blackhole chip on tt-metal `b0eb80aa` or `4c605266` (tested) | +1.78 % at 110 workers, +1.86 % at 120 (4 chips, paired, both orders); clock +13 to +17 MHz at the same power, cycles per pass unchanged | `results/patches/blackhole.txt` section 1 |
| `tt-umd-blackhole-no-l2cpu-busy-flag.patch` | tt-metal's UMD no longer requests the X280 CPU clocks when it opens the chip; firmware telemetry shows the L2CPU clock at 0 MHz instead of 800 | UMD that opens the device power-aware (tt-metal `4c605266`, UMD `16c7199c`, or newer); it does not apply to `b0eb80aa` | +0.35 % and +0.49 % (2 chips); -0.8 W at idle and 1350 MHz | `results/patches/blackhole.txt` section 2 |
| all three patches with 120 workers, against stock tt-metal at 110 workers | | | +3.74 % mean (+3.38 to +4.50 %, 4 chips): 100.1 to 103.9 TH/s per chip | `results/patches/blackhole.txt` section 3 |

- **Cost and risk.** A rebuilt tt-metal. Golden-exact with both kernels and both dispatch types; a 30-minute run at 120 workers with Dest gating was exact.
- **Pitfall.** tt-metal takes firmware from `tt_metal/pre-compiled/` when it exists. After the Dest gating patch, regenerate it (patches/README.md), or the patch has no effect. Observable: a paired run with no clock rise at the same power means the old firmware is still in use.
- **Verify.** Golden mode and the must-fail control after each rebuild. At start the miner prints a `notice:` line when the source tree in `TT_METAL_HOME` still lacks a patch (blackhole/README.md "tt-metal patches"); it cannot tell whether a patched tree was rebuilt or its precompiled firmware regenerated, so a missing notice is no proof the patch is active.

### 3.5 GDDR bank subset and parking (Blackhole)

Current default: [blackhole/README.md](../blackhole/README.md) "GDDR bank subset and parking".

- **What it changes.** The miner places its DRAM buffers on banks 0 and 1 and powers the other six GDDR instances down while it mines, by writing the PHY power-down opcode into their memory controllers' message registers from the host. At the core-power limit the rate does not depend on DRAM, so the saving is board input power.
- **Applies when.** Blackhole P100, P150 and P300 boards (the default follows the driver's `tt_card_type`). The mining rate is set by the core-power limit, not by DRAM. Board input power matters to you (electricity).
- **Does not apply on Galaxy boards.** The public firmware turned the same power-down off on Galaxy systems (release notes 19.16 and 19.17 of tenstorrent/tt-zephyr-platforms: "Disabling MRISC powerdown policy on Galaxy systems to resolve GDDR issues"; at commit `514761d9`, `lib/tenstorrent/bh_arc/gddr.c` skips the power-down opcode when `bh_chip_info_is_ubb()`); the miner leaves it off there by default, and on any card type it does not know.
- **How to switch.** `PB_GDDR_PARK=0` or `./mine.sh --no-gddr-park` turns it off; `PB_DRAM_BANKS=N` or `--dram-banks N` sets the bank count (8 is the stock placement).
- **Measured.** One P300c chip, 120 workers, 8-minute arms, both orders: board input 282.2 / 283.5 W on against 322.7 / 323.6 W off (-40.3 W), rate +0.7 %, rate per board watt +15.1 %, cycles per pass +0.6 %, clock 6-14 MHz higher, chip 2-4 C cooler (`results/gddr/blackhole.txt` section 4). Two chips of one board through the supervisor for 30 minutes: exact, no wake-up (section 5). Idle with the chip open: 205 W board input awake, 166 W parked (section 1). Four chips on a pool for an hour with parking on all four and two chips under-volted, against the same tree with both features off for 10 minutes (not paired): 162.5 W less board input for the machine, about 40 W per chip, and +3.2 % rate (section 7).
- **Observables.** At start: `GDDR: banks 0-1 of 8 in use, instances 2-7 parked` and the IO power of the parked side (measured 10 W awake, 2-3 W parked). In `./mine.sh status`: `chip N GDDR: banks 0-1 of 8, parked 2-7, parked`, with a re-park count. A line `GDDR parking off: <reason>; all instances awake, mining continues` means the self-check refused and the chip mines at stock power.
- **Cost and risk.** Writes into memory-controller registers that are not a firmware host interface. Every check failure falls back to all instances awake. Data in parked instances is not used; retention was not checked by this code.
- **Verify.** Golden mode with it on and the must-fail control; a paired run with `PB_GDDR_PARK=0`; the `GDDR` lines above.
- **Interactions.** Any power-aware open by another program wakes every instance; the miner re-parks after two readings above the midpoint (3.10). With under-volting the order is apply, open, park; wake, close, restore.
- **Not tested.** Boards other than the P300c, firmware other than 19.15.0.0, bank counts other than 2 with parking, Wormhole (the feature is Blackhole only).

### 3.6 Per-chip under-volting (Blackhole, experimental)

Current default: asked once ([blackhole/README.md](../blackhole/README.md) "Under-volting"). The first `./mine.sh` at a terminal shows the hazard and the measurements and takes only the word `yes`; after a yes the mode is `auto` (each chip's profile; a chip without one is verified once at its quick point before it mines). Without a terminal nothing is asked and nothing is under-volted. Read that section in full before answering.

- **What it changes.** The core voltage is set below the firmware's `vdd_min` (700 mV on the P300c) with the firmware's `SET_VOLTAGE` message. Under the core-power limit a lower voltage buys a higher clock at the same power, or the same clock at less power. A host clock limit (host fmax) is set before the voltage is lowered and kept while it is low. Nothing is stored on the board: a board reset returns the defaults.
- **Hazard.** The firmware handler of the voltage message passes the value to the regulator without a range check (`set_voltage_handler`, `lib/tenstorrent/bh_arc/regulator.c`, tt-zephyr-platforms commit `514761d9`), and the regulator reported a maximum output setting of 2300 mV that a write could not lower. A corrupted voltage word could command an over-voltage and damage the chip. Corrupted host writes into the firmware's message queue were observed at 665 mV set and below under mining load (6 times at 650-665 mV; never in about 20,000 messages at 670 mV and above). The tool's guard rails reduce the risk; they do not remove it (`results/undervolt/blackhole.txt` section 6).
- **Applies when.** All of the following:
  1. Board and firmware are the tested combination (P300c, 19.15.0.0). The tool refuses others without `--board-untested`; mode `auto` leaves them at defaults unless `PEARL_UNDERVOLT_UNTESTED=1`.
  2. The voltage floor binds (1.3): at defaults under load `in0_input` reads about 685 mV, and `miner/undervolt status CHIP` prints a floor-crossing clock above the clock the chip runs at defaults.
  3. The driver shows `tt_heartbeat` (measured with driver 2.11.0) and the reset tool is tt-smi 3.1.1, or `PEARL_UNDERVOLT_RESET_CMD` names the reset command.
- **Does not apply when.** The chip's curve lies above 700 mV at every clock (one of four chips: 710 mV at 800 MHz; the tool refuses it with code 9). If the chip already reaches its floor-crossing clock at defaults, mode `pin` gains no rate and only saves power (one chip at 110 workers: -0.5 % rate, -6.3 % energy per MAC at 680 mV).
- **Modes.** `pin`: host fmax at the floor-crossing clock; the firmware does not rewrite the voltage because its own target does not move. `force`: `FORCE_VDD 700` fixes the firmware's target and host fmax is 20 MHz higher. At 680 mV the two modes gave the same result within the spread between repeats (`results/undervolt/blackhole.txt` section 7).
- **The profile search.** `miner/undervolt profile CHIP [--mode pin|force] [--margin MV]` (about 45 minutes, the chip closed): from 700 mV down to 670 mV in 5 mV steps, each with golden mode at the limited clock and 5 minutes of checked offline mining, stopping at the first wrong tile, failed check, unanswered message, thermal-trip count or hang. The operating point is the lowest clean value plus the margin (default 10 mV), never below 675 mV. Profile each chip in the configuration it will mine in: the profile records the worker count.
- **Measured.**

| configuration | chips | result | file, section |
|---|---|---|---|
| 110 workers, 675 mV, `pin`, paired | 2 | +7.9 %, +8.8 % rate; -8.8 % energy per MAC | `results/undervolt/blackhole.txt` 4 |
| 110 workers, 670 mV, clock allowed 20 MHz higher, paired | 2 | +10.0 % (script method the tool does not use), +10.9 % (`FORCE_VDD 700`) | same, 4 |
| 110 workers, 680 mV, `pin`, chip already at its floor-crossing clock | 1 | -0.5 % rate, -6.3 % energy per MAC (124 to 116 W) | same, 4 |
| 120 workers, 680 mV, either mode, paired | 1 | +6.6 to +6.9 % | same, 7 |
| 120 workers, 685 mV (`--mode force --margin 15`), one chip at a time, paired | 3 of 4 | +5.6, +5.7, +5.8 %; +4.3 % mean of four with the fourth at defaults | same, 9 |
| 120 workers, 685 mV, all four chips at once, not paired | 4 | +1.8 % for the machine (391.1 to 398.2 TH/s); +2.0 to +3.8 % on the three | same, 9 |
| 120 workers, 685 mV on two of four chips, GDDR parking on all four, pool, 1 h, against both features off for 10 min, not paired | 4 | +3.2 % rate for the machine (+8.3 % and +4.8 % on the two), 162.5 W less board input | `results/gddr/blackhole.txt` 7 |

- **Soaks.** 60 minutes at 675 mV on one chip and 20 minutes on another, every share and check exact; at 670 mV a 20-minute soak on one chip, every share exact, 521 of 553 completeness checks evaluated (the checker had a backlog), all equal (`results/undervolt/blackhole.txt` section 5).
- **What failed first, and in which order** (one chip pushed past the tool's range, `results/undervolt/blackhole.txt` section 6):
  1. At light load (golden mode, about 25 W) with a lowered voltage, wrong tiles appeared at 1175 to 1275 MHz, at a clock that falls with the voltage (1175 MHz at 660 mV, 1199 at 670); 1150 MHz was exact everywhere. The host fmax keeps the clock below this.
  2. Under mining load at 665 mV set and below: firmware messages unanswered (corrupted host writes into the message queue). Mining stayed exact.
  3. At 645 mV set (626 mV loaded readback, 61 C): after 254 s of exact mining both chips of the board left the bus and the thermal-trip counter rose by one. The same at 620 mV set at light load.
  No wrong hash was produced under mining load at any voltage. The tool's default floor is 670 mV; `--floor` down to 650 mV is an expert option inside the zone of failure 2.
- **Temperature.** The profiles above were searched one chip at a time at 54-61 C. With all four chips mining the under-volted chips reached 73.0-78.4 C (defaults: 70.7-75.7 C); 78.4 C is 1.6 C below the 80 C from which the trip policy halts without a re-test. A search at the temperature of whole-machine mining was not run.
- **Trip policy.** A rising thermal-trip count on an under-volted chip is decided by a re-test: the board is reset and the chip mines at defaults for 15 minutes under watch. A second trip there is a thermal halt. A trip that does not repeat at defaults raises the chip's operating point by 10 mV for its next start; two more such events disable under-volting for the chip. Within 5 C of the chip's limit (85 C on a P300c) in the minute before the event the halt is immediate. Unit-tested with a fake driver only; no trip occurred on hardware at 670 mV or above.
- **How to switch.** Answer the question of the first start (`./mine.sh --undervolt-ask` asks again). `--no-undervolt` (`PEARL_UNDERVOLT=off`) runs a start at defaults and records nothing. Unattended machines: `--accept-undervolt-risk` (`PEARL_ACCEPT_UNDERVOLT_RISK=1`) enables mode `auto` without the question. `--undervolt` (`PEARL_UNDERVOLT=profile`) uses existing profiles only, `PEARL_UNDERVOLT=MV` one value on all chips (670 to 700); both need a recorded yes, the question at a terminal, or the acknowledgement. The supervisor applies a chip's profile before starting its miner and restores defaults after the miner exits.
- **Quick verification** (mode `auto`, or by hand `miner/undervolt profile CHIP --quick --mode force`): golden mode and 5 minutes of checked offline mining at 685 mV, or at the chip's own earlier operating point if that is higher. It is the shortest check the tool offers, not a search: it does not find a chip's lowest clean value, and it ran with one chip of a board loaded at a time. The full search below remains the way to a chip's own point. A chip whose profile an over-voltage event disabled is never enabled again by `auto`; profile it again by hand.
- **How to verify.** The profile's own steps; then a paired run: `miner/undervolt apply CHIP --profile`, one `kernel_ab.sh` arm, `miner/undervolt restore CHIP`, against an arm at defaults, both orders. `miner/undervolt status CHIP` after `restore` must show defaults. In mining, `./mine.sh status` shows set value, readback and mode.
- **Interactions.** More workers (Ethernet dispatch) lower the default clock and leave more headroom below the floor-crossing clock (one chip: -0.5 % at 110 workers, +6.6 to +6.9 % at 120). At the clock floor (three chips with all four loaded at 120 workers: 804-808 MHz), under-volting lifted the clock to 816-868 MHz. The Dest gating patch was in every arm of the tool's runs. GDDR parking is sequenced around the voltage writes. Any other program that opens an under-volted chip is flagged as `FOREIGN HOLDER` and blocks the restore until it exits.
- **Exit codes and recovery.** The table in blackhole/README.md "Under-volting". Codes 4 and 7 mean an over-voltage reading; after code 7 the board must not be opened until a reset is verified.
- **The over-voltage reaction on hardware.** The supervisor's reaction ran once on board 2,3 with a false 900 mV reading fed to it (no voltage raised): both branches, reset not confirmed (board blocked, reset repeated after 61 s, the recovery by hand worked) and reset verified (records cleared, default readings taken again, the chip's profile disabled) (`results/undervolt/blackhole.txt` section 10). The tool's own reaction to a real over-voltage reading has not occurred.

### 3.7 Mining shape: panel count, m, DRAM bank count

Current default: m 16384, 32 panels per chip (`miner/py/pool_miner.py`, `miner/README.md`); bank count in 3.5.

- **What it changes.** The pass width n = cores x 3 x 32 x panels, the size of B' in DRAM and the time per pass.
- **Measured.** No rate comparison of other panel counts or m was run with the current kernel. The measurements in this guide use m 16384 and 32 panels.
- **Constraints.** `PB_W6` needs an even panel count. The buffers must fit DRAM: `pb_open` stops with the number of panels that fit (`results/grids/blackhole.txt` section 2). With GDDR parking the buffers must fit the banks in use.
- **Wormhole panel split** (3.12).
- **Test, if you want to try it.** A paired run with `--panels` as the only difference, golden mode at the new value first. Not tested here.

### 3.8 Job switches and pool settings

Current default: [miner/README.md](../miner/README.md) "Run on a pool by hand".

- **Built in.** Each miner long-polls the pool client and starts B' at notify: 0.74 s from notify to the new job's passes, against 1.50 s without the long poll; with four chips one chip generates B' into shared memory (`results/pool/job-switch.txt`).
- **Previous-job policy** (`--policy-file FILE`, off by default): keeps mining a job after a same-height refresh. Measured on four P300c chips with `keep_same_height_s` 40 and `prev_max_age` 2: +1.35 % per chip; the pool counted 54 of 54 test shares and 65 of 65 production shares from previous jobs as good (`results/pool/job-switch.txt`). Measured on one pool (HeroMiners); other pools not tested. The pool client never sends a share for a previous block height.
- **`--double-b`** (Blackhole): does not shorten switches, because B' generation ends later than the drain. Off by default.
- **Observables.** In `./mine.sh status`: accepted, rejected, pool-stale and local-stale counts. `summarize.py` on a run prints the time spent in job setup (2.4-2.5 % of each chip's time over a 23 h 48 min run with the earlier code, `results/pool/pool-run-24h.txt`).
- **Not tested.** The effect of the pool region (`--pool-host`) on rate.

### 3.9 Cooling

- **What it changes.** Warmer silicon leaks more, so the clock at the same power is lower.
- **Measured.** At the 125 W limit each +1 C costs 3.6-5.6 MHz and 0.36-0.63 TH/s per chip (0.42-0.76 %), about 1.9 TH/s per C for a box of four (10-minute blocks of a pool run at 70-77 C, `docs/RESULTS.md` section 6). One chip loaded: about 59 C; four loaded: 71-78 C (section 4). The test box's liquid loop ran its pump and radiator fans at 100 %, so no fan setting was left to test.
- **Observable.** `temp1_input` under load. The measured figure is 0.36-0.63 TH/s, or 0.42-0.76 %, per C per chip at the 125 W limit (`docs/RESULTS.md` section 6).
- **Decision.** Better cooling is the only lever here; there is no software setting for it.

### 3.10 Other programs that hold the device open

- **What it changes.** When a program opens a Blackhole chip, the driver can treat the open as a request for the busy power state (L2CPU, Tensix and GDDR PHY on). A telemetry logger that held every chip open this way kept the idle chips powered: 26-28 W core power each instead of 13-15 W.
- **Measured.** That warmed the loaded chip by 4-6 C on the shared cooling loop and lowered the one-chip-loaded rate by 1.05 % and 1.74 % (same chip, both orders, `results/patches/blackhole.txt` section 4). In whole-machine mining every chip is open and requests the busy state itself, so the logger's flags do not change those rates (same file). With GDDR parking, a power-aware open by another program wakes every GDDR instance; the miner logged the wake-up and parked the instances again, at the request and again when that program closed (`results/gddr/blackhole.txt` section 3).
- **Observables.** `power1_input` of a chip that nothing should be using: about 13-15 W is closed and idle, 26-28 W is held busy. `ls -l /proc/*/fd 2>/dev/null | grep tenstorrent` lists holders; `grep flags /proc/PID/fdinfo/FD` shows a holder's open flags (`02000` is `O_APPEND`, the power-aware open of newer UMD; patches/README.md). Whether a holder that opens without that flag keeps L2CPU on was not tested.
- **Decision.** Close every other program that opens the chips while you measure. The miner refuses to open a chip whose board another process holds; `PEARL_ALLOWED_HOLDERS` exempts named programs (for example a read-only power logger), and then their power effect is yours.

### 3.11 Staged start (Blackhole, experimental)

Current default: off ([blackhole/README.md](../blackhole/README.md) "Staged start").

- **What it changes.** `PB_RAMP_MS=MS` (`--ramp-ms MS`) delays the start of each grid row for MS milliseconds after the first pass and after an idle gap.
- **Measured.** No reduction of the start-up power rise or peak at the telemetry's resolution (largest rise 107-151 W without, 108-109 W with; peak 147-189 W without, 171-173 W with); rate after the ramp unchanged (`results/grids/blackhole.txt` section 4). The cost of ramps after idle gaps in pool mining was not measured.
- **Decision.** No measured benefit. Leave it off.

### 3.12 Wormhole specifics

Current default: [wormhole/README.md](../wormhole/README.md).

- **Limit.** The per-ASIC TDP of 85 W binds on every n300 chip measured; TDC (160 A) and the 75 C throttle do not (84-85 W, 109-111 A, 770-780 mV under load, voltage floor 775 mV up to about 840 MHz; `results/wormhole/n300.txt`, `docs/RESULTS.md` section 7).
- **One process per board.** Both chips of an n300 run as a 1 x 2 mesh and finish a pass together, so the board runs at the pace of the slower chip. Observable: with an equal split one chip reads below 85 W (it waits). Measured on one board: 32 / 32 gave 55.8 TH/s with the R chip at 81.2-81.5 W; 30 / 34 (more panels to the chip below its limit) gave 56.45, +1.1 % (`results/kernel-versions/wormhole-mesh-pool.txt`).
- **Panel split.** `PEARL_PSPLIT="BOARD=L,R"`, L + R = 2 x `--panels` (64 by default). Use even shares: an odd share turns `PB_W6` off (31 / 33 gave 55.24, below the equal split). What was measured, on one board: with 32 / 32 the R chip read 81.2-81.5 W, and 30 / 34, which gives the R chip more panels, gave +1.1 % with W6 on (`results/kernel-versions/wormhole-mesh-pool.txt`). Other splits and other boards were not measured; wormhole/README.md states that the best split can differ per board.
- **Fewer cores** lose (3.2). Ethernet dispatch is the default and is needed for the R chip.
- **Resets.** After a hang the supervisor stops and resets all boards: a single-board reset left one board unable to open on a four-board host.
- **Not available on Wormhole.** GDDR parking, under-volting, the tt-metal patches of this repository and the staged start are Blackhole only. Changing the Wormhole power limit was not tested; this guide cites no Wormhole firmware source.

### 3.13 Host settings

- **CPU and RAM.** About 1.5-1.7 cores and 2-3 GB of RAM per chip (`docs/RESULTS.md` section 4: 1.7 cores per miner process with four chips, RAM in use +36 GB; `results/gddr/blackhole.txt`: 1.22 cores for the miner process). A 16-thread host ran four chips.
- **Threads.** `mine.sh` passes `--b-threads` = half the host's threads, between 2 and 8, and `--check-every 2000`. `--a-threads` (default 2) generates A' (34 ms per pass with 2 threads, `docs/DESIGN.md` section 7). Rate effects of other thread counts were not measured.
- **Completeness checks.** Every Nth nonce is recomputed on the host. At every 20th nonce on one chip the checker fell behind (521 of 553 evaluated at the end of a 20-minute run, `results/undervolt/blackhole.txt` section 5). Observable: the COMPLETENESS line of `summarize.py` (evaluated against expected).
- **Load.** Under-volting search steps ran with a host load average of 35-50 on one chip, every share and check exact (`results/undervolt/blackhole.txt` section 2). `summarize.py` prints the median host interval per pass and the miner's CPU use; compare them between arms when you change thread counts. Not tested: the rate effect of host load.

### 3.14 Firmware-table limits (core power, board power, voltage floor, clock floor)

None of this was tried here. The facts below are from the public sources named.

- **Core power limit.** Release notes 19.11 (`doc/release/release-notes-19.11.md`, "Persistent SPI Flash Parameters") document a persistent override of `chip_limits.tdp_limit` with the `bh-mod` tool, followed by a chip reset; the end-to-end test `app/smc/pytest/e2e_bh_mod.py` uses that path. Release 19.17 exposes `chip_limits.max_tdp_limit` to `bh-mod`. The run-time TDP message caps requests at `max_tdp_limit`, raised to at least `tdp_limit` (`set_tdp_limit_handler` in `lib/tenstorrent/bh_arc/throttler.c`); the P300c tables do not set `max_tdp_limit`.
- **Other exposed parameters.** The release notes 19.12 to 19.17 list the kernel-throttler defaults, `eth_property_table.eth_speed_override`, `dram_table.soft_harvest_dram_mask`, `feature_enable.gddr_therm_trip_en`, the PCIe maximum speed and `feature_enable.bypass_cable_fault_detection`. These three are not among them: `board_power_limit`, `vdd_min` and `asic_fmin`.
- **What the power model says, as a model.** About 134 TH/s per P300c chip at 1350 MHz for about 230 W on the core rail; the 550 W board limit would bind before two such chips, since each board already draws 525-536 W at 2 x 125 W (`docs/RESULTS.md` section 6, `docs/NEGATIVE-RESULTS.md`). Cooling, the board's regulators and the power supply would carry the extra load.
- **Lower limits.** A lower TDP on all cores was modelled, not measured: 80 TH/s at 114 W, 60 TH/s at 95 W (`docs/NEGATIVE-RESULTS.md`).

## 4. Decision procedure

Work through the steps in order. Record every result in the template of section 6. After every change, run step 2 again on one chip before the change goes into mining.

**Step 1. Identify.** For each chip: board type, firmware bundle, worker count and dispatch from the `layout:` line, the board's firmware table (1.2) and `power1_max`, and under full load at defaults the clock, core power, readback and temperature (1.1). Classify the binding limit with the table of 1.3. On Blackhole with the under-volting version, run `miner/undervolt status CHIP` on each closed chip and note the floor-crossing clock.

**Step 2. Exactness at defaults.** `miner/pearl-miner offline CHIP --mode golden --m 256 --panels 4` must print `"ok": true` for every nonce; with `PB_BMASK=-2` it must fail. Then one 8-minute `kernel_ab.sh` arm at defaults: every share verified, every control rejected, every completeness check equal. On a board other than the P300c or n300, follow blackhole/README.md "Other boards" first. Do not go on until this passes.

**Step 3. Clean measuring conditions.** No other program holds any chip (3.10); idle chips read about 13-15 W. Note the ASIC temperature at idle and under load.

**Step 4. Free levers.** Keep the default kernel (3.1) and the full grid (3.2). Keep the staged start off (3.11). On Wormhole, tune the panel split per board (3.12).

**Step 5. GDDR parking** (Blackhole). Confirm the `GDDR` start line says the instances are parked; if it says `parking off`, note the reason. Paired run against `PB_GDDR_PARK=0` if board input power can be measured.

**Step 6. Pool policy.** On a pool, try the previous-job policy file (3.8). Compare over at least an hour each; pool rates are not paired runs.

**Step 7. tt-metal patches** (Blackhole), in this order, each with golden mode, the must-fail control and a paired run: Dest clock gating (expect about +1.8 %), L2CPU off if your UMD is new enough (about +0.4 %), Ethernet dispatch (about +1.2 %, less if the clock already sits at `asic_fmin`; tried by default once the tree carries the patch, the summary block shows whether it is used).

**Step 8. Cooling.** If chips run warmer than their neighbours under the same load, fix airflow or the loop first: 0.42-0.76 % per C (3.9).

**Step 9. Under-volting** (Blackhole, experimental, the hazard of 3.6 accepted by the owner of the hardware). Only for chips at the voltage floor. After a yes to the start-up question each such chip runs at its quick point (3.6); for a chip's own point, profile each chip alone in its final configuration (dispatch, worker count, patches), then a paired run against defaults, then a whole-machine run of at least 30 minutes. Measured per chip alone: -0.5 to +10.9 % depending on the chip and the configuration, and less with all chips loaded (3.6).

**Step 10. Whole machine.** Run all chips together (pool or `run_box.sh`) and record the machine rate, temperatures and board input power if you can read it.

Decision rule for keeping a lever: keep it if the paired gain is positive in both orders on every chip it applies to and every exactness check passed; drop it if the gain is within the spread of your repeats (section 2.2) or any check failed.

### 4.1 Stop conditions and recovery

Stop the step at once on any of these. Do not retry the same setting until the cause is understood.

| condition | observable | recovery |
|---|---|---|
| a wrong tile in golden mode | golden mode prints `"ok": false` | go back to the last setting that passed; on another board try `PB_ONERECT=0`; with under-volting, `miner/undervolt restore CHIP` |
| a share not accepted by the local verifier, or a device hash unequal to the reference | `SHARES:` line of `summarize.py`; the pool client halts with `HALT` | stop the chip; check at defaults with golden mode; remove `HALT` only after diagnosis. One n300 board computed wrong hashes until an all-board reset (`results/kernel-versions/wormhole.txt`) |
| a failed completeness check | `COMPLETENESS:` line not equal | as above |
| a wrong-nonce control accepted | `controls:` line | as above |
| an unanswered firmware message | `miner/undervolt` exit code 3, or the profile stops with "unanswered message" | stop the chip's miner (`touch LOGDIR/chipN/HOLD`), stop the board's other chip, reset the board (`tt-smi -r A,B --no_reinit` with tt-smi 3.1.1) |
| a rise of `tt_therm_trip_count` | the counter, `THERMAL_HALT` in the log directory | at defaults: a person inspects cooling before `THERMAL_HALT` is removed. Under-volted: the supervisor's re-test (3.6); by hand, reset the board and raise the value or profile again |
| the board leaves the bus | both chips vanish from `./mine.sh status` and from `/sys/class/tenstorrent` | reset the board; it returns at firmware defaults |
| an over-voltage reading | `undervolt` exit code 4 or 7; `!! board A,B: over-voltage ...` in `./mine.sh status` | do not open either chip of the board; follow the recovery table of blackhole/README.md "Under-volting" |
| a hang | miner exit code 124 | reset the board before the next open (the supervisor does this, at most once per board per hour on Blackhole; all boards on Wormhole) |
| temperature near the limit | `temp1_input` within 5 C of 85 C (Blackhole) or of 80 C (Wormhole) | reduce load or improve cooling; do not run under-volted chips there (the trip policy halts from 80 C on a P300c) |
| configuration error | miner exit code 6 with the message in the status | fix the named setting (core count, switch value, DRAM fit, `PB_DISPATCH_ETH=1` without the patch) |

## 5. Never do

- Never write a core voltage above 700 mV, and never raise the voltage by hand; the tool's `restore` is the only path that steps it back up, to at most 700 mV (or a board reset).
- Never write the memory rail (VCOREM).
- Never force the AI clock. The under-volting tool sets only a host clock limit.
- Never send any firmware message to a chip that mines at a set value below 670 mV.
- Never open an under-volted chip with any other software (tt-smi, telemetry tools, tt-metal programs). Restore it first.
- Never SIGKILL a process that has a device open, and never reopen a chip after a killed or hung process without a board reset. Stop with `./mine.sh stop`, a `HOLD` file or SIGINT.
- Never use a reset tool whose PCI numbering was not verified (tt-smi other than 3.1.1) with under-volting, unless `PEARL_UNDERVOLT_RESET_CMD` names a verified command. On Blackhole reset one board at a time, both of its chips stopped first.
- Never mine without the exactness checks: no `--check-every 0` in production, no skipped share verification, no `PB_FIDELITY` or `PB_KREP`.
- Never change firmware-table limits (`tdp_limit` and the others in section 3.14) following this guide; they are described, not tested here.

## 6. What to record

One block per machine, then one line per lever and chip. Name the files that hold the runs.

```
machine:      board type (tt_card_type) x count, firmware bundle (tt_fw_bundle_ver), driver version,
              tt-metal commit and patches, this repository's commit, host threads and RAM, cooling
per chip:     chip  serial suffix omitted  workers/dispatch (layout line)  tdp_limit  asic_fmin  vdd_min
              defaults under load: MHz  W core  mV readback  C  T MAC/s
              floor-crossing clock (undervolt status)  curve mV at 800 / 950 / 1350 MHz
              binding limit (section 1.3): core power | clock floor | voltage floor | board power | thermal | none
golden:       chip  setting  nonces ok / total  must-fail control failed (yes/no)
lever runs:   lever  chip  order  arm  T MAC/s  M cycles/pass  MHz  W core  C  shares ok/total  checks equal/total  gain
whole machine: setting  minutes  T MAC/s  per-chip MHz and C  board input W (if read)  shares accepted/rejected/stale
stop events:  time  chip  condition (4.1)  recovery taken
```
