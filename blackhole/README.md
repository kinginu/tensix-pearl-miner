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

| descriptor grid (`tt_metal/core_descriptors/blackhole_140_arch*.yaml`) | Tensix dispatch (`PB_DISPATCH_ETH=0`, and the fallback of the default) | Ethernet dispatch (tried first by default; `PB_DISPATCH_ETH=1` insists) |
|---|---|---|
| 12 Tensix columns (`2xharvested`; the P300c) | 11 x 10 = 110, tested | 12 x 10 = 120, tested with the tt-metal patch |
| 13 Tensix columns (`1xharvested`) | 12 x 10 = 120 per the descriptor, not run | 13 x 10 = 130 per the descriptor, needs the patch, not run |
| 14 Tensix columns (`unharvested`) | 13 x 10 = 130 per the descriptor, not run | 14 x 10 = 140 per the descriptor, needs the patch, not run |

- **Dispatch, default `auto`** (`PB_DISPATCH_ETH` unset or `auto`): every open first asks tt-metal for Ethernet dispatch; if tt-metal refuses it with the refusal stock tt-metal gives (`No core coordinate found ... ETH`, `pb_open` code -14), the miner exits with code 7 before anything else is opened, and the chip is opened again in a new process with Tensix dispatch, once (`pearl-miner offline` does this itself; the supervisor does it and then uses Tensix dispatch for every chip for the rest of the run, with one `DISPATCH:` line naming the patch). The outcome is kept per tt-metal build (its path and the size and time of `build/lib/libtt_metal.so`) in `logs/dispatch-auto.json`, a refusal only once the Tensix open that followed it has worked: a build that refused is not asked again, a rebuilt tree is. Any other failure of the open is a configuration error, as before. The self-check mark of `./mine.sh` and the JIT cache directory (suffix `-eth`) follow the dispatch type used. `PB_DISPATCH_ETH=0` (`./mine.sh --no-dispatch-eth`) uses Tensix dispatch only.
- **Ethernet dispatch** (`PB_DISPATCH_ETH=1`; accepted by `./mine.sh --dispatch-eth`, `miner.py --dispatch-eth` and `pool_miner.py --dispatch-eth`; a refusal is then a configuration error): asks tt-metal to run dispatch on Ethernet cores, so the Tensix column it otherwise keeps becomes a worker column. It needs a patched tt-metal: stock tt-metal cannot open a Blackhole chip with Ethernet dispatch, for two independent reasons that apply to every Blackhole board with Ethernet: tt-metal's Ethernet-dispatch core descriptor (`tt_metal/core_descriptors/blackhole_140_arch_eth_dispatch.yaml`) lists logical Ethernet cores 0..13, while UMD numbers logical Ethernet cores over the enabled channels only (`translate_eth_coords` in UMD's `device/coordinates/blackhole_coordinate_manager.cpp`) and the public firmware's harvesting code leaves at most 12 of the 14 Ethernet tiles enabled (tt-zephyr-platforms `lib/tenstorrent/bh_arc/harvesting.c`); and the link budget for kernels on idle Ethernet cores (24 KiB, shared with the firmware text) is too small for the dispatch kernels. [patches/README.md](../patches/README.md) has a two-part patch for both and how to apply it. Without it the open fails with `No core coordinate found at location: (0, 12, ETH, LOGICAL)`; with the default `auto` the chip then mines with Tensix dispatch, with `PB_DISPATCH_ETH=1` the miner stops with that message, a pointer to the patch and exit code 6. With it, one P300c chip opened with 12 x 10 = 120 workers: golden-exact with kernel 0.2.0 and 0.1.0 at two shapes and with `PB_ONERECT` on and off, the must-fail control failed, and offline mining ran 1.2 % faster than Tensix dispatch at the same core power (mean over 4 chips; the clock drops by about 7 %, cycles per pass unchanged). At 120 workers a P300c chip runs close to its 800 MHz clock floor (`asic_fmin: 800` in tt-zephyr-platforms `boards/tenstorrent/tt_blackhole/spirom_data_tables/P300C_L/fw_table.txt`) with core power still at about 125 W, so the extra cores only partly turn into rate. Other boards were not run.
- **Multicast rectangles**: each grid row's leader (logical x 0, the leftmost column) multicasts A' to its row. On the tested layouts the worker columns form at most two runs in NoC coordinates (the Tensix columns on both sides of the DRAM and router columns). With `PB_ONERECT=1` one rectangle covers both runs, but only if every column between them holds no Tensix core in tt-metal's soc descriptor (`tt_metal/soc_descriptors/blackhole_140_arch.yaml`, or the file in `PB_SOC_DESC`). Otherwise the library uses one rectangle per run, the switch string shows `PB_ONERECT=0`, and the reason is logged and stored in the run logs (`onerect_fallback`). The check compares against tt-metal's static descriptor; it cannot detect how a particular board's firmware treats multicast to the columns in between. The library accepts up to three rectangles per row, but no tested layout uses the third.
- **DRAM**: B' grows with the core count (1.47 GB at 110 cores and 32 panels; 1.87 GB at 140 by the same formula). `pb_open` checks that the buffers fit the free DRAM before allocating them and otherwise stops with the number of panels that would fit.
- **Smaller grid**: `PB_GRID_NX`, `PB_GRID_NY` (positive integers) take the first columns / rows of the grid, for power experiments and tests. The hashes stayed exact on every Blackhole grid tested; on Wormhole they are not re-tested by this change.
- **Configuration errors** (exit code 6): a core-count mismatch, an invalid switch, `PB_GRID_NX` / `PB_GRID_NY` or `PB_RAMP_MS` value, buffers too large for DRAM, or a dispatch type tt-metal refuses when it was set explicitly (`PB_DISPATCH_ETH=1` without the patch, or a refusal of the Tensix open that follows the fallback). The supervisor disables the chip at once and shows the message in `./mine.sh status` instead of restarting it.

## tt-metal patches (optional)

Two more patches in [patches/](../patches/README.md) lower the power the chip spends outside the miner's work, so the clock at the power limit rises: **Dest clock gating** (tt-metal's firmware turns off the Dst register-file clock gaters that the hardware enables from reset; +1.8 % at 110 workers, +1.9 % at 120, mean over 4 chips) and **L2CPU off** (tt-metal's UMD keeps the chip's X280 CPU clocks running while the device is open; +0.4 %). With all three patches, 120 workers and Ethernet dispatch, a P300c chip mined 3.7 % faster than the defaults on stock tt-metal (mean over 4 chips). None of this is in upstream tt-metal and nothing in this repository applies the patches. At start (`startup.py prepare`) the miner prints one `notice:` line per patch it can tell is missing, with the measured gain: Ethernet dispatch when this tt-metal build refused it, Dest clock gating when `tt_metal/hw/firmware/src/tt-1xx/brisc.cc` in `TT_METAL_HOME` still writes 0 to `RISCV_DEBUG_REG_DEST_CG_CTRL`, L2CPU when `BUSY_POWER_FLAGS` in the UMD's `tt-umd/src/pcie/power_state.hpp` still contains L2CPU. These are checks of the source tree: a patched tree that was not rebuilt (or, for Dest clock gating, whose precompiled firmware was not regenerated) gets no notice and no effect. Run golden mode after applying them. The Dest clock-gating patch takes effect only after tt-metal's precompiled firmware is regenerated (patches/README.md).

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

## Under-volting (experimental, asked once)

`miner/undervolt` and the miner's mode `auto` (`PEARL_UNDERVOLT=auto|profile|MV|off`) run a chip at a core voltage below the firmware's floor. The P300c firmware tables set `vdd_min: 700` and `tdp_limit: 125` (`boards/tenstorrent/tt_blackhole/spirom_data_tables/P300C_L/fw_table.txt` and `P300C_R/fw_table.txt` in [tenstorrent/tt-zephyr-platforms](https://github.com/tenstorrent/tt-zephyr-platforms)). At that power limit three of the four chips measured ran at the 700 mV floor, so the clock, not the voltage, gave way; at a lower voltage the same power bought a higher clock, or the same clock cost less power. Nothing is stored on the board: a board reset returns a chip to the firmware's defaults.

**Read this first.** The firmware handler of the message that sets the voltage (`TT_SMC_MSG_SET_VOLTAGE`, 0x12 in `include/tenstorrent/smc_msg.h`; `set_voltage_handler` in `lib/tenstorrent/bh_arc/regulator.c`) passes the value to the regulator without a range check. (All firmware source references in this section are as of commit `514761d9` of [tenstorrent/tt-zephyr-platforms](https://github.com/tenstorrent/tt-zephyr-platforms), read after the installed firmware 19.15.0.0 was released.) Read over PMBus on these boards, the regulator reported a maximum output setting (VOUT_MAX) of 2300 mV; a write of 900 mV to that register was acknowledged and the register still read 2300 mV. A voltage word that arrives wrong could therefore command an over-voltage and damage the chip. Such corruption was observed: at 665 mV set and below, under mining load, a host write into the firmware's message queue arrived with one bit flipped (6 times at 650-665 mV; never in about 20,000 messages at 670 mV and above, never at idle down to 600 mV). The tool is built around that hazard, but the risk is not zero and using the feature means accepting it. It was measured on four chips of two P300c boards with firmware 19.15.0.0.

### The default: one question, then mode auto

- **The question.** The first `./mine.sh` (or `miner/pearl-miner start`) on a Blackhole host with a terminal attached shows one screen (`NOTICE` in `miner/py/startup.py`): what under-volting does, the measured gain, the hazard, what the tool does about it and how far its reaction was exercised on hardware, what failure looks like and the recovery, the tested board and firmware. Only the full word `yes` enables it; anything else, Enter or end of input declines. The decision is kept with its date, the notice version and the miner version in `~/.config/tensix-pearl-miner/undervolt/consent.json` (`PEARL_CONFIG_DIR` moves it); a new notice version asks again, `./mine.sh --undervolt-ask` (`PEARL_UNDERVOLT_ASK=1`) too. It is asked before anything long runs and never by the supervisor or a miner. A host none of whose chips is a tested board and firmware is not asked. A dry run neither asks nor records.
- **Without a terminal** and with nothing set: off for that start, with one line saying how to enable it. Unattended machines use `--accept-undervolt-risk` (`PEARL_ACCEPT_UNDERVOLT_RISK=1`), which enables mode `auto` (or the mode of `--undervolt` / `PEARL_UNDERVOLT`) without the question and records nothing. `--undervolt` / `PEARL_UNDERVOLT=profile|MV` without that acknowledgement and without a recorded yes asks at a terminal and otherwise runs at the defaults with that reason. `--no-undervolt` / `PEARL_UNDERVOLT=off` runs at the defaults and records nothing.
- **Mode auto, per chip**, before the supervisor starts (`startup.py prepare`): a chip with a valid profile for its board type and firmware uses it. For a chip without one the entry script first reads its firmware curve (`miner/undervolt status CHIP`, read-only messages to the closed chip); a chip whose curve lies above 700 mV at every clock from 800 MHz does not sit on the floor and mines at the defaults, with no verification. Every other chip is verified once in mode `force` (`miner/undervolt profile CHIP --quick --mode force --minutes 5`: the steps down from 700 mV, golden mode and 5 minutes of checked offline mining at the quick point, then the defaults again), boards in parallel and the chips of one board one after the other (6.7 and 6.8 minutes per chip measured on two P300c chips, [results/defaults/blackhole.txt](../results/defaults/blackhole.txt)); the entry script prints the expected wait, and each chip's progress goes to `LOGDIR/startup-verify-chipN.log`. The quick point is 685 mV (the default floor plus the 15 mV margin used on the four chips measured, above the tool's lowest operating point of 675 mV), or the chip's own earlier operating point from its profile file if that is higher. While the verification mines, the tool compares the chip's reading with 760 mV once a second (driver hwmon, no message; the over-voltage reaction above) and its temperature with the supervisor's limit (85 C, or the driver's hwmon maximum if lower; the verification stops cleanly above it). If the terminal closes (SIGHUP), the tool treats it like Ctrl-C: it stops its offline miner by the stop file (a golden-mode run is waited for), restores the chip, and nothing is started. A clean verification writes the chip's profile; the chip then mines with it. A chip whose verification failed mines at the defaults, and the verification is not repeated by itself. A chip whose profile was disabled by an over-voltage event stays at the defaults: auto never enables it again, and the summary names the command that profiles it again (`miner/undervolt profile N --quick --mode force`, or the full search). A hang during the verification has its board reset by the supervisor before anything mines on it (at most once an hour, as after any hang); an over-voltage reading whose reset was not confirmed leaves the board blocked.
- **Board and firmware gate.** On a board or firmware other than the tested one, `auto` does not under-volt and the summary says so; `PEARL_UNDERVOLT_UNTESTED=1` passes `--board-untested` to the tool.
- **The default reading.** A chip with neither a record nor its default reading on file is refused (exit code 9, below). If its board was reset within the last 10 minutes (heartbeat counter), the verification takes the reading itself, and a chip with a profile but no reading gets `miner/undervolt calibrate` first. Otherwise the summary says what is missing: reset the board (`tt-smi -r A,B --no_reinit`), then start again within 10 minutes. Under-volting never keeps a chip from mining at the defaults.
- **The summary.** For every chip the start prints one block: board type and firmware, workers (Tensix columns x rows), dispatch type and why, GDDR banks and parked instances or why not, and the under-volting value and mode or `at defaults: <reason>`, then one line pointing to docs/TUNING.md. The entry script prints it before the open (workers and GDDR as planned); the supervisor prints it again after each open, from the miner's heartbeat, and keeps it in `supervisor-status.json`, in `LOGDIR/startup.json` and in `./mine.sh status`.

What the tool does to avoid a bad write, and what it does when a reading is too high (every voltage write goes through one function, `write_step` in `miner/py/undervolt.py`; all of it is unit-tested against a fake driver):

- **When a voltage is written.** Only when no other process has the chip's device file open, at idle clock and current (at most 810 MHz and 80 A), with the board's chips and the reset command established, after a message-path check (three arithmetic queries that must agree), and from a recorded value at or above the floor of 670 mV.
- **What is written.** One message per step, only values from 670 to 700 mV, only the core rail (never VCOREM), never a forced clock. Above 700 mV nothing is ever written: the way back to the automatic voltage is `FORCE_VDD 0` after stepping back to 700 mV, or a reset.
- **Step size, and its one exception.** A step is at most 5 mV from the recorded value; it is put on record as pending before the message and confirmed after it. The exception: when the tool drops a record (the heartbeat counter shows a reset, or the readback contradicts the record) it takes the chip to be at 700 mV. If the chip is in fact still lower, the first step of the next `apply` (695 mV) raises the real voltage by more than 5 mV in one message: in the worst case from 670 to 695 mV, or from 650 to 695 mV if the expert floor was used. Such a step is upward and never above 700 mV. `restore` does not make that assumption: without a usable record it takes the set value from the readback, writes that value first, steps up to 700 mV, and only then removes `FORCE_VDD` and the clock limit.
- **After each write** the result is read from the driver's hwmon, not through a message, in a sample newer than the write; a write whose answer was lost is checked in the same way before the tool gives up. A reading above 760 mV, or no such sample, starts the over-voltage reaction. A reading that is not above 760 mV but more than 12 mV from the expected one, in two samples, ends all writing by that command without a reset. Every later sample of a command (after `FORCE_VDD`, after the last step, at the end of `restore`) is compared with 760 mV in the same way. A SIGINT or SIGTERM that arrives between a message that changes the chip (`SET_VOLTAGE`, `FORCE_VDD 700` in mode `force`, `FORCE_VDD 0` and the clock-limit removal at the end of `restore`) and its sample does not skip the sample: the tool takes it first, with further SIGINT and SIGTERM held off and dropped, reacts if the reading calls for it (exit code 4 or 7) and otherwise exits with 130.
- **Over-voltage reaction of the tool.** It writes a marker into the chip's record and the event into its profile file, which disables the profile until the chip is profiled again (`status` shows it); then it runs the board reset command at once, whatever holds the board's other chip, under a lock that allows one reset command per board at a time. The reset counts as confirmed only if the command returned 0 and, within 30 s, the chip's heartbeat counter is below its value before the reset, or shows a restart after the command was started (below 9 counts per second since then, plus 20), and the idle readback lies within 16 mV of the chip's own default reading on file, or from 700 to 755 mV if none is on file. The first rule does not depend on how long the reset command takes; with only the second, a reset command that returns more than about a minute after the chip restarted is not confirmed (this matters for a slow `PEARL_UNDERVOLT_RESET_CMD`). It tries twice. Confirmed: the marker is removed and the exit code is 4. Not confirmed, or interrupted by SIGINT or SIGTERM: the marker stays and the exit code is 7. With the marker on file every command on that chip refuses with code 7, until one finds the telemetry advancing, a heartbeat counter that restarted after the marker, and a default readback; so after a reset by hand, run a tool command soon. The reaction takes at most 500 s (per attempt 30 s for the lock, 180 s plus 10 s for the reset command, 30 s for the verification); the supervisor allows a tool command 660 s. The tool verifies the reset on its own chip only.
- **Over-voltage check of the supervisor.** While one of its miners runs on an under-volted chip, and while the chip's board waits for a verified over-voltage reset, the supervisor compares the chip's hwmon reading with 760 mV every second (twice a second while it waits for the tool or a reset command); any value above it counts, however large. It does not compare a chip whose miner has exited, for example after a failed restore: that chip may be at defaults, where the firmware's own voltage at light load reads 805 to 808 mV. Above 760 mV: it requests the stop of both miners of the board, records the event in the profile file of the chip that read high (disabling the profile until it is profiled again), runs the reset command under the same per-board lock, and verifies the reset as the tool does, on both chips of the board; a verified reset also takes both chips' default readings again. The board stays stopped and is shown as blocked in `./mine.sh status` in either case. Before the reset it writes the tool's marker into the records of both chips, and removes it only after a verified reset, so the tool and a restarted supervisor refuse the board as well. A tool command removes a record at its end only if the record holds no marker, so a marker written while the command ran stays. Until a reset is verified the comparison stays armed and the reset is repeated, at most once a minute; a reset command that returns 0 without that verification counts as failed. The tool's exit code 7, or a tool that ends in any way with its marker on file, blocks both chips of the board in the same way. While a board's own reset command runs, the thermal check skips that board's two chips; every other board stays watched.
- **Known state.** The tool keeps each chip's own idle reading at defaults on file (the chips differ by some mV) and takes a chip without a record as being at defaults only within 8 mV of it: twice the 4 mV spread seen at idle on one chip (714 to 718 mV). The reading on file is taken again whenever the chip is known to be at defaults: after the tool's own verified reset; after the supervisor's verified reset, for both chips; when a command removes a marker on evidence of a reset; when a record is dropped because the heartbeat counter shows a reset and the readback is a default one; when a chip with neither record nor reading on file shows a reset in the last 10 minutes; after `restore` has written the voltage back to 700 mV; at the start of `profile`, which writes 700 mV before its first row; and by `calibrate`. With neither a record nor that reading, a readback inside the window of the measured chips at defaults (703 to 728 mV) is not taken as proof: the tool refuses (exit code 9) unless the heartbeat counter shows a board reset in the last 10 minutes. `miner/undervolt calibrate CHIP`, run within 10 minutes after a board reset, takes the reading again; it sends no message. Without a record, a chip 5 mV below the default cannot be told from one at the default.
- **Reset detection.** The record holds the heartbeat counter and the time of its last update, as the host's boot id and monotonic clock, so a step of the wall clock changes no decision; a record or marker from another boot gives no age, and then only the counter's value counts. A counter below the recorded one, or one that advanced by less than half of what the elapsed time allows, means the chip was reset: the record is dropped. While an under-volted chip mines, the supervisor moves the recorded counter forward every 30 s from the driver's sysfs (no message), and marks the record when it sees the counter restart or below the recorded one; it never moves the recorded counter backward. A host reboot alone decides nothing.
- **Reset command.** The reset is `tt-smi -r A,B --no_reinit` with PCI indices (`PEARL_TT_SMI` names the binary), run under `timeout`. That numbering was verified for tt-smi 3.1.1 only: the tool and the supervisor refuse another version unless `PEARL_UNDERVOLT_RESET_CMD='CMD ... {chips}'` names the reset command (exactly one `{chips}` placeholder; it then also replaces the supervisor's reset after a hang). The chips of a board are those the driver reports with the same board serial; if that cannot be established the tool refuses.
- **One command at a time.** One tool command per chip (a lock file beside the profile); `status` sends no message while another command holds that lock and says so (driver telemetry only). A chip counts as closed only if no other process has its device file open; a process of the same user whose descriptors cannot be read counts as a holder unless its program name is listed in `PEARL_ALLOWED_HOLDERS` (exact file names, comma-separated), and with `PEARL_UNDERVOLT_STRICT_HOLDERS=1` so does any other user's. A process that has exited and not yet been reaped (state Z or X in `/proc/PID/stat`) has closed all its descriptors and is no holder.
- No message at all goes to a chip that a miner holds at a set value below 670 mV (only reachable with the expert option).
- The clock is limited before the voltage is lowered and for as long as it stays low (`TT_SMC_MSG_SET_ASIC_HOST_FMAX`, handled in `lib/tenstorrent/bh_arc/aiclk_ppm.c`): at light load the firmware raises the clock to 1350 MHz; with a lowered voltage wrong tiles were measured from 1175 to 1275 MHz (first at 1175 MHz at 660 mV and at 1199 MHz at 670 mV; 1150 MHz was exact), none at the firmware's own voltage up to 1300 MHz.
- Board type and firmware must be the tested combination (P300c, 19.15.0.0); anything else needs `--board-untested`.
- A chip whose firmware curve (`TT_SMC_MSG_GET_VOLTAGE_CURVE_FROM_FREQ`, `lib/tenstorrent/bh_arc/vf_curve.c`) lies above 700 mV at every clock is refused: it does not run at the floor at defaults. One of the four chips measured is such a chip (710 mV at 800 MHz).

Assumptions and requirements. Two things were measured on firmware 19.15.0.0 only and are assumed by the code; they are part of why other firmware is refused:

- The heartbeat counter the driver shows (`tt_heartbeat`) advances about 10 per second. Fresh samples, reset detection and reset verification rest on it.
- An under-volted chip with the host fmax set does not read above 760 mV on the driver's hwmon. At defaults and light load the firmware itself raises the voltage (its curve asks for 805 to 808 mV at 1350 MHz), so the 760 mV comparison is made only for chips the tool has limited and lowered.

The driver must show `tt_heartbeat`, `tt_serial`, `tt_asic_id`, `tt_card_type`, `tt_fw_bundle_ver`, `tt_aiclk` and `tt_therm_trip_count` in sysfs and the hwmon readings of the core rail; the measurements were made with driver 2.11.0. Without `tt_heartbeat` the tool refuses with exit code 9 and says that the driver does not provide it.

What is not covered:

- A user of the command line who ignores a non-zero exit code. After code 7 the board must not be opened; only the supervisor enforces that, for its own miners.
- Another user's idle process that holds the chip. Its descriptors cannot be read without root, and unless `PEARL_UNDERVOLT_STRICT_HOLDERS=1` is set it does not count as a holder; the idle check (clock and current) is then all that stands in the way of a write.
- The tool's own over-voltage reaction and the re-test policy for thermal trips are unit-tested with a fake driver only; neither has run on hardware. The supervisor's reaction ran once on hardware, on board 2,3 with a false 900 mV reading fed to it through a copy of the driver's sysfs (no voltage was raised) and the real reset command: both branches, reset not confirmed (board blocked, both markers written, the reset repeated after 61 s, the documented recovery by hand cleared the markers) and reset verified (records removed, both default readings taken again, the event recorded and the chip's profile disabled) ([results/undervolt/blackhole.txt](../results/undervolt/blackhole.txt) section 10). In that run the board's two miners, in their close path when the reset came, ended by SIGBUS before their GDDR wake-up was logged; the next opens found every GDDR instance awake.
- A chip that was lowered by something else, or whose record and reading on file were both lost, within the 10 minutes after a board reset in which a default-looking readback is accepted.
- A SIGKILL of the tool, a crash or a power loss between a voltage message and its sample. That write is then checked only by the next command's samples, or by the supervisor's comparison once one of its miners runs on the chip.
- A killed supervisor: the miners it started keep running under-volted, and nothing compares their readings with 760 mV.

Two modes:

| mode | clock limit | voltage | measured |
|---|---|---|---|
| `pin` (default) | host fmax at the highest clock whose firmware voltage target is still 700 mV, read per chip from the firmware's curve (935, 949 and 959 MHz on three chips) | the firmware does not rewrite it, because its own target does not move (`VoltageChange` in `lib/tenstorrent/bh_arc/voltage.c` writes only when the target differs from the last value it set) | 110 workers, 675 mV on two chips: +7.9 % and +8.8 % rate, -8.8 % energy per MAC. 680 mV on a third chip: -0.5 % rate, -6.3 % energy per MAC (see below) |
| `force` | host fmax 20 MHz above that | `FORCE_VDD 700` fixes the firmware's target, so the lower written value stays (`ForceVdd` in `lib/tenstorrent/bh_arc/voltage.c` accepts 0 or a value between the table's `vdd_min` and `vdd_max`) | 110 workers, 670 mV, host fmax 980 MHz, on one chip: +10.9 % rate (messages sent by a measurement script, the method the tool implements). 120 workers, the tool's `force` on three chips: clean from 700 to 670 mV, +5.6 to +5.8 % at 685 mV |

All single-chip figures are paired 8-minute runs against the defaults on the same chip, both orders, every share verified. Not in the table: on another chip, 670 mV with host fmax 955 MHz gave +10.0 % with a script re-applying the voltage after each firmware overwrite, a method the tool does not use. **The gain depends on the chip and on the configuration.** With 110 workers two chips ran 863-886 MHz at defaults, below their floor-crossing clock, and turned the lower voltage into clock. A third already reached its floor-crossing clock at defaults (949 MHz at 124 W, on a tt-metal with the Dest clock gating patch): in mode `pin` it had no clock to gain, and the lower voltage only saved power (124 -> 116 W at 680 mV). `profile` notes this case in the profile file and in `status`. The same chip with 120 workers (Ethernet dispatch) ran 877 MHz at defaults in the search and 882 and 886 MHz in the paired runs, and gained +6.6 to +6.9 % at 680 mV in either mode. All four chips of one machine with 120 workers, each alone: three gained +5.6 to +5.8 % at 685 mV and the fourth is not under-volted, +4.3 % on average; with all four mining at once the three gained +2 to +4 % and the machine +1.8 % (one 10-minute run at defaults against one 30-minute run with profiles, not paired; completeness checks every 20th nonce in the first and every 50th in the second). In the four-chip run the chips reached 70.7-75.7 C at defaults and 73.0-78.4 C with the profiles (54-61 C alone; 78.4 C is 1.6 C below the 80 C from which the trip policy skips the re-test) and three of them ran 804-808 MHz at defaults (`asic_fmin: 800` in the P300C `fw_table.txt`). Profile each chip in the configuration it will mine in (the profile records the worker count).

Limits found on one chip: at 665 mV set and below under load, host writes into the firmware's message queue were corrupted (the driver's message path then blocks until the miner closes; mining itself stayed exact); at 645 mV set, 626 mV loaded readback, 61 C, both chips of the board left the bus after 4 minutes and the chip's thermal-trip counter had risen by one; the same happened at 620 mV set at light load, 48 C. Under load the regulator reads about 17 mV below the set value. No wrong hash was produced under mining load at any voltage. At light load (golden mode, about 25 W) 1150 MHz was exact at every voltage tried; with a lowered voltage wrong tiles appeared at 1175 to 1275 MHz, at a clock that falls with the voltage (1175 MHz at 660 mV, 1199 at 670, 1250 at 680, 1275 at 690); at 700 mV every clock up to 1300 MHz was exact and the run at 1325 MHz hung.

```
miner/undervolt status 1                    # read-only: curve, floor-crossing clock, voltages, applied profile, trip counter
miner/undervolt profile 1                   # about 45 minutes: search, then writes the chip's profile file
miner/undervolt profile 1 --quick --minutes 20     # only verify 685 mV, or the chip's earlier point if higher (--quick-mv: another)
miner/undervolt apply 1 --profile           # or --set 680 [--mode pin|force]; the chip must be closed and idle
miner/undervolt restore 1                   # back to the firmware's defaults
miner/undervolt calibrate 1                 # within 10 minutes after a board reset: take the chip's default reading again
./mine.sh prl1p...                          # asks once; after yes: mode auto (profiles, a quick verification where none exists)
./mine.sh prl1p... --undervolt              # only chips with a profile (PEARL_UNDERVOLT=profile); =675 uses one value for all
```

- **`profile`** steps from 700 mV down to 670 mV in 5 mV steps. At each step: golden mode at the limited clock (every hash tile of 5 + 3 nonces), then 5 minutes of offline mining with every share verified and a completeness check every 20th nonce, with one message a minute as a silence detector. It stops at the first wrong tile, failed check, unanswered message, thermal-trip count or hang, restores the defaults, and writes `~/.config/tensix-pearl-miner/undervolt/SERIAL-ASICID.json` (`PEARL_CONFIG_DIR` moves it): the curve, every step, the lowest clean value, the operating point, mode, date, firmware, worker count, temperatures. The operating point is the lowest clean value + 10 mV (`--margin`) and never below 675 mV. The profile is valid for that chip, board type and firmware only.
- **`--floor MV`** (expert, at least 650) lets `profile` and `apply` go below 670 mV, into the range where corrupted host writes were observed.
- **In the miner** (mode `auto` or `profile`): the supervisor applies a chip's profile right before it starts that chip's miner (the chip is closed and idle then) and restores the defaults when the miner has exited or was stopped; it sends nothing while the chip mines. After a board reset the next start applies it again. At its own start it first restores every chip in its chip list without a HOLD file that still has a recorded under-volt state; chips outside the list, and held chips, get no message. A chip without a profile runs at defaults. With GDDR parking (on by default) the order is: apply, open, park; wake, close, restore. The tool's writes therefore never coincide with a park, a re-park or a wake-up, and `profile` runs its offline miner with the same GDDR setting as mining. `./mine.sh status` shows the set value, the regulator readback and the mode per chip; the miner's logs record what it ran under.

Exit codes of `miner/undervolt`:

| code | meaning | what the supervisor does with it |
|---|---|---|
| 0 | done | |
| 1 | `profile` found no operating point | |
| 2 | refused for now: the chip is held or not idle, another command holds its lock, another mode is applied, or its state is unknown (no record and not a default readback: run `restore`) | at `apply`, if nothing was changed: the chip mines at defaults and `apply` is tried again at its next start; otherwise `restore`, retried every 30 s while it is refused |
| 3 | the message path is unhealthy, or a readback did not follow a write | `restore`; if that fails the chip stays stopped |
| 4 | over-voltage reading; the board was reset and the reset verified; the chip's profile is disabled until it is profiled again | under-volting off for the chip |
| 5 | no usable profile | the chip mines at defaults |
| 7 | over-voltage reading and the reset was not confirmed (also after SIGINT or SIGTERM during the reaction) | both chips of the board stopped and blocked |
| 8 | board gone: the chip's sysfs files or telemetry cannot be read | as 3 |
| 9 | refused, and repeating the command will not change it: reset tool version, untested board or firmware, driver without `tt_heartbeat`, no usable default reading on file, a firmware curve above the floor, a bad mode or value | under-volting off for the chip in this run, the reason in the status; the chip mines at defaults if nothing was changed, and stays stopped if a `restore` is refused this way |
| 10 | the configuration directory cannot be written; nothing further is changed (a step already written stays on record as pending: run `restore` once the directory can be written) | as 3 |
| 11 | another I/O error | as 3 |
| 124 | `profile`: device hang; reset the board before the next open | |
| 130 | interrupted by SIGINT or SIGTERM with no over-voltage marker on file; `profile` first stops its offline miner by its stop file and restores the chip | as 3 |

### What happens on a thermal trip

Without under-volting, and for every chip at firmware defaults, a rise of a thermal-trip counter halts everything for a person (`THERMAL_HALT`), as before. For an under-volted chip the supervisor decides by a re-test, not by a temperature rule:

1. **Evidence.** At the event (the chip's trip counter rose, or its board left the bus) the supervisor logs, for both chips of the board: the temperature just before, its maximum and trend over the last minutes, the distance to the chip's own temperature limit, the under-volt setting and loaded readback, the trip counters, and whether each chip is still on the bus (`undervolt-events.log` in the log directory, one JSON line per decision).
2. **Near the limit: halt.** If an under-volted chip of that board came within 5 C of its own temperature limit in the 60 seconds before the event, it is a thermal halt without a re-test. The limit is the lower of the supervisor's halt temperature (`--max-temp-c`, 85 C on Blackhole) and the maximum the driver reports for the chip (hwmon `temp1_max`, 90 C on the P300c). On a P300c the limit is therefore 85 C, and the halt without a re-test starts at 80 C.
3. **Re-test at defaults.** Otherwise the board's other chip is stopped, the board is reset, and the chip restarts at firmware defaults under watch for 15 minutes of mining. The status screen shows `re-test at defaults after trip, 7 of 15 min`.
4. **Decision.** A trip-count rise in that time is a thermal halt, and the profile stays as it is. A trip-count rise on an under-volted chip that does not repeat at defaults is treated as caused by the voltage: the event is recorded in the chip's profile file with its evidence, and the operating point is raised by 10 mV for the chip's next start (the running miner is not restarted for it). Two more such events at the raised value disable under-volting for the chip until it is profiled again; so does a raise that reaches 700 mV.

Settings (supervisor options, or the environment variable for `mine.sh` / `pearl-miner start`): `--uv-limit-margin-c` (`PEARL_UNDERVOLT_LIMIT_MARGIN_C`, default 5, not negative), `--uv-retest-min` (`PEARL_UNDERVOLT_RETEST_MIN`, default 15, at least 5), `--uv-step-mv` (`PEARL_UNDERVOLT_STEP_MV`, default 10, 1 to 20); other values are refused at start. A re-test that the supervisor does not finish (it was stopped) leaves the profile unchanged. This policy is unit-tested with a fake driver only: it never fired on hardware, and no trip occurred at 670 mV or above.

What failure looks like, and recovery:

| what you see | meaning | what to do |
|---|---|---|
| `undervolt` says the message path is unhealthy, or `restore` fails | messages unanswered or inconsistent; the tool has stopped sending | stop that chip's miner if one runs (`touch LOGDIR/chipN/HOLD`), then reset its board: `tt-smi -r A,B --no_reinit` (both chips of the board; stop the other chip's miner first) |
| both chips of a board vanish (`./mine.sh status` shows no telemetry), thermal-trip counter raised | seen at 645 and 620 mV set on one chip | the supervisor resets the board and re-tests the chip at defaults (above); by hand: reset the board, raise the value or profile again |
| a miner exits with rc 124 | device hang | as always: reset the board before the next open; the reset also restores the defaults |
| the supervisor was killed, or the host lost power, while chips were under-volted | chips keep the low voltage and the clock limit until reset (power loss: defaults). The miners a killed supervisor started keep running under-volted, and nothing compares their readings with 760 mV | stop those miners first (`touch LOGDIR/chipN/STOP` for each); the next supervisor start restores every chip in its chip list without a HOLD file that has a recorded state before it starts a miner, also when under-volting is switched off; by hand: `miner/undervolt restore N`, or reset the boards |
| `!! board A,B: over-voltage ...` in `./mine.sh status`, chips `DISABLED`; or `undervolt` exits with code 7 | a reading above 760 mV was seen; the board was reset, and the line says whether the reset was verified | do not open either chip. Check the board; if the reset was not confirmed, reset it by hand (`tt-smi -r A,B --no_reinit`) and run `miner/undervolt restore N` for both chips before each chip has run as long after the reset as it had run before the reading (the check needs the heartbeat counter below its value at the marker; a chip that had run for an hour or more: within that hour). It removes the marker once it sees the reset (heartbeat counter restarted, default readback). Then restart the supervisor. The chip that read high has its profile disabled: profile it again to use it |
| the marker stays after a board reset by hand, because the chip's idle reading lies outside its window (16 mV around its own default reading on file, or 700 to 755 mV) | the tool cannot confirm the reset from that reading | after the board reset, and only then, remove the chip's record `~/.config/tensix-pearl-miner/undervolt/SERIAL-ASICID.state.json` (`PEARL_CONFIG_DIR` moves it). That states by hand that the board was reset; the chip is then without a record and the tool needs its default reading on file or a reset in the last 10 minutes |
| `under-volt off: refused for good: ...` in `./mine.sh status` | the tool refused with code 9; the chip mines at defaults | remove the cause named in the line (for a missing default reading: reset the board and run `miner/undervolt calibrate N` within 10 minutes), then restart the supervisor |
| `FOREIGN HOLDER ON AN UNDER-VOLTED CHIP` in the supervisor log and in `./mine.sh status` | another program opened a chip while it was under-volted; it runs at the lowered voltage and under the clock limit | stop that program. Nothing can be restored while it holds the chip: the tool refuses, the supervisor logs `UNDER-VOLT RESTORE REFUSED`, keeps the chip stopped and retries before its next start. |

Not tested on any board other than the P300c, nor with any firmware other than 19.15.0.0; the tool refuses other board types and firmware versions unless `--board-untested` is given (`PEARL_UNDERVOLT_UNTESTED=1` for the supervisor). Data: [results/undervolt/blackhole.txt](../results/undervolt/blackhole.txt).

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

## GDDR bank subset and parking (on by default on P100, P150 and P300 boards)

A Blackhole ASIC has 8 GDDR6 instances (one tt-metal DRAM bank each). By default the miner places all of its DRAM
buffers on banks 0 and 1 and powers the other six instances down while it mines; at a 125 W core power limit the
rate does not depend on DRAM, so the saving is board input power. Tested on the P300c only, firmware bundle 19.15.0.0;
other Blackhole boards are not tested. The default follows the card type the driver reports (`tt_card_type`): on for
the P100, P150 and P300 families; off, with the stock placement and one line, on Galaxy boards, whose public firmware
turned the same power-down off on Galaxy systems (release notes 19.16 and 19.17 of tenstorrent/tt-zephyr-platforms: "Disabling MRISC powerdown policy on Galaxy systems to resolve GDDR issues"; at commit `514761d9`, `lib/tenstorrent/bh_arc/gddr.c` skips the power-down opcode when `bh_chip_info_is_ubb()`), and on any other card type. `PB_GDDR_PARK=1` turns it on anyway. Turn it off with `PB_GDDR_PARK=0` or `./mine.sh --no-gddr-park` (stock
placement on all banks, nothing powered down); `PB_DRAM_BANKS=N` / `./mine.sh --dram-banks N` uses banks 0..N-1
(8 is the stock placement).

Measured on chip 2 of one P300c machine (firmware 19.15.0.0, Ethernet dispatch, 120 workers, offline mining, 8 minutes
per arm, the first 2 minutes dropped, both orders; board input from the firmware's telemetry, both chips of the board,
the other chip closed): 

| arm (order on, off, off, on) | T MAC/s | M cycles / pass | aiclk MHz | core W | ASIC C | board input W | GDDR IO west / east W | T MAC/s per board W |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| on: banks 0-1, instances 2-7 parked | 97.74 / 96.85 | 205.9 | 815 / 808 | 124.5 / 124.5 | 61.3 / 62.8 | 282.2 / 283.5 | 9.0 / 2.0 | 0.344 |
| off (`PB_GDDR_PARK=0`): stock placement | 96.58 / 96.58 | 204.7 | 802 / 801 | 124.6 / 125.2 | 64.6 / 65.1 | 322.7 / 323.6 | 12.0 / 12.0 | 0.299 |

On: 40.3 W less board input, +0.7 % rate, +15.1 % rate per board watt; +0.6 % cycles per pass from the two banks, while
the clock ran 6 to 14 MHz higher at the same core power and the chip 2 to 4 C cooler. Every share verified and every
completeness check equal in all four arms (284 and 307 shares, 39 and 38 checks). The A' upload took 12.5 ms per pass
on, 14.5 ms off; host CPU of the miner 1.22 cores in both. No wake-up happened during these arms.

**Placement.** Every DRAM buffer of the miner is spread over the banks in use page by page with tt-metal's
`BufferDistributionSpec` (one page per shard); the kernels read through `TensorAccessor` and are unchanged. The A' and
B' uploads go through a second buffer object at the same address whose pages are cut into equal pieces of at most
30 KB (two per page here), which is the same bytes on the same banks: tt-metal's sharded write path splits a page that
exceeds the dispatch command limit (32 KB with Ethernet dispatch, 128 KB with Tensix dispatch) into partial pages, and
for the last, shorter one it checks the issue queue space with the full partial-page size before shrinking it
(`write_sharded_buffer_to_core` in `tt_metal/impl/buffers/dispatch.cpp`, tt-metal `4c605266`). When the space left at
the queue end lies between the two sizes the host wraps the queue while the prefetcher, which wraps only when a command
does not fit (`read_from_pcie` in `tt_metal/impl/dispatch/kernels/cq_prefetch.cpp`), does not, and the command queue
stops. A stand-alone program hung this way in the 14th 89 MB write with Ethernet dispatch, and in the 43rd write of
133,120-B pages with Tensix dispatch; through the view, 500 of 500. With `PB_GDDR_PARK=0` or 8 banks nothing of this
applies and the buffers are created exactly as before. If the buffers do not fit the default two banks, the miner
opens the chip again with the stock placement and no parking for that run (one line); with a bank count set by
`PB_DRAM_BANKS` the start stops with a configuration error instead.

**What it writes, and that it is not a firmware interface.** Each GDDR instance has a memory-controller RISC-V (MRISC)
with a message register. At tag `v19.15.0` the board firmware's own power path writes opcode 1 (PHY power-down) or 2 (PHY wake-up) into
it for every instance at once and waits until the MRISC clears it (`mrisc_message` and `set_mrisc_power_setting` in
`lib/tenstorrent/bh_arc/gddr.c`; register addresses and opcodes in `lib/tenstorrent/bh_arc/gddr.h`;
[tenstorrent/tt-zephyr-platforms](https://github.com/tenstorrent/tt-zephyr-platforms) tag `v19.15.0`, commit
`5b0c5bef`; later firmware skips the power-down on Galaxy systems, above). The firmware offers the host no message that powers down single instances. The miner writes the same
opcode into the message registers of the unused instances itself, directly from the host through tt-metal's driver
access to the NoC (`blackhole/gddr.cpp`), following the firmware's sequence: register idle (0), opcode, wait until it
reads 0 again, 1 s limit. The MRISC tile of an instance is the NOC2AXI port its firmware runs on (port 2 for instance
0, port 0 for the others, `get_gddr_mrisc_noc2axi_port` in `gddr.c`; port numbering per column in `GetGddrNocCoords`,
`lib/tenstorrent/bh_arc/noc.c`); the miner finds the tiles of each channel from the device and checks that the chosen
tile reports `MRISC_INIT_FINISHED` before it writes anything. Nothing else is written: no other register, no clock, no
voltage, no message to the board firmware.

**Supervision and fallback.** Before the first write the miner checks, for every instance: trained and no error or
BIST failure in the firmware's `GDDR_STATUS` telemetry (bits 2i, 2i+1, 16+2i, 17+2i, `lib/tenstorrent/bh_arc/telemetry.c`
at the tag above), initialisation status `MRISC_INIT_FINISHED`, message register idle; it writes and reads back a
pattern on the banks in use, sends a wake-up to the instances it is about to park (a no-op when they are awake), and
measures the GDDR IO power of the side whose instances will all be parked (telemetry tags 73 and 74, west and east,
`lib/tenstorrent/bh_arc/telemetry.h`). After parking it repeats the pattern check and measures that side again; the two
readings must differ by at least 3 W (measured: 10 W awake, 2 W parked). The driver's power messages wake every
instance (a power-aware open or close of any program; tt-umd requests `TT_POWER_FLAG_MRISC_PHY_WAKEUP` for a busy chip,
`tt-umd/src/pcie/power_state.hpp`, and the firmware then wakes all instances): once a second the miner reads that
side's IO power and, after two readings above the midpoint, parks the six instances again. Any failure of these steps
(a busy or silent register, a status that does not fit, missing telemetry, a pattern that differs, no side that would
be fully parked, readings that cannot tell parked from awake, more than 5 wake-ups in 10 minutes, a re-park that does
not lower the reading, or reads that fail in 3 checks in a row) ends parking for the run: every instance is woken,
one line `GDDR parking off: <reason>; all instances awake, mining continues` is logged, and mining continues on the same
placement. Instances the miner uses are never sent anything. The instance count and the tiles come from the device; on
a chip whose channel numbering does not match the firmware's instance numbering (a harvested instance before the last)
the status check refuses (unit-tested only).

**Exit paths** (each run on chip 2): the miner wakes every parked instance before every device close (normal end,
SIGINT stop, configuration errors after the open, a refused submit), on the hang exit after SIGTERM or a stalled pass
(bounded to 10 s, then it exits without closing as before), and at interpreter exit after an uncaught error; it checks
the result (status trained, IO back at the awake level) and logs `GDDR: wake-up before <reason>: awake`. An instance whose initialisation status does not read `MRISC_INIT_FINISHED` at that moment (its board was reset under the running miner, as the over-voltage reaction of the under-volting does) is sent nothing; the line then says `FAILED` and the next open finds it awake. A process that
dies without that wake-up: when the chip is closed, both sides read 2-3 W and the board 120 W whichever way the process
ended, the same as after a normal close (no open file requests the PHY wake-up flag); the next open of the miner, and
of a plain tt-metal program, found every instance awake and used all 8 banks normally (an interleaved buffer written
and read back over all banks). The miner also sends a wake-up to the instances it will park at each start. Not
covered: a foreign program that already holds the chip open when the miner dies parked gets no new power message
until it closes and reopens (the supervisor refuses to start a miner on a chip that another program holds).

**Retention and what was not tested.** Data in the parked instances is not used by the miner. In earlier measurements
on chip 2 with a separate tool (the same message sequence), patterns written into parked instances were kept over 30
minutes parked (with two wake-ups and re-parks in between) and over every 6-minute parked window; longer was not
tested, and this code does not check retention. Not tested: any board other than the P300c, other firmware,
any bank count other than 2 with parking (4 banks with four instances parked were measured earlier with a separate tool, not with
this code), Wormhole (the feature is Blackhole only).

## Other boards

Not tested on any Blackhole board other than the P300c. On another board, check in this order:

1. Look at the summary block printed for each chip at start (and in `./mine.sh status`) and at the `layout:` line: worker count, dispatch, NoC columns, and which multicast rectangles were chosen. Under-volting stays off on such a board.
2. Run golden mode on one chip before mining: `miner/pearl-miner offline CHIP --mode golden --m 256 --panels 4` (the self-check of `./mine.sh` does this too). It must report `"ok": true` for every nonce.
3. Look at the `GDDR` lines at start: parking on (`instances 2-7 parked`) or off with its reason. GDDR bank subset and parking is on by default and was tested on the P300c only; `PB_GDDR_PARK=0` turns it off.
4. If golden mode fails or hangs, run it again with `PB_ONERECT=0` (one rectangle per run of columns); if that passes, mine with `PB_ONERECT=0`.

