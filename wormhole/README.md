# wormhole: device side for Wormhole (n300, n150)

The Wormhole counterpart of [`blackhole/`](../blackhole/): the same pass schedule, transcript and hashing, built for the Wormhole instruction set and grid. Build, run and pool mining go through the shared entry point (`../mine.sh`, `miner/pearl-miner`), exactly as on Blackhole. Status, kernel 0.1.0-0.2.0: golden mode on each of the 8 chips of the test host (after an all-board reset; before it one board computed wrong hashes with this kernel too, caught by the miner's checks), offline mining on each of 8 chips, and one and two n300 boards mining on a pool. Kernel 0.2.1 (below): golden mode on one chip with each switch and on one board as a 1 x 2 mesh, offline mining on each of the 8 chips one at a time, one board as a 1 x 2 mesh offline with both kernels (55.8 against 52.7 TH/s) and on a pool for 15 minutes (4 of 4 shares accepted, 0 invalid). Several boards mining at once were not run with kernel 0.2.1.

**One process per n300 board.** Two processes cannot share an n300: the second waits on the device lock until the first exits. The miner therefore opens each board once and drives its L (PCIe) and R (Ethernet) chips as a 1 x 2 mesh (`PEARL_MESH=1x2`, set by `miner/env.sh`). On Wormhole, `--chips` / `PEARL_CHIPS` count boards.

## Layout

| path | role |
|---|---|
| `dev.cpp` | device library for the Python driver: program setup, two command queues, two slots; `PB_DISPATCH_ETH=1` (set by the scripts) puts dispatch on Ethernet cores, which the R chip needs and which gives 8 x 8 worker cores on both chips; `PEARL_MESH=1x2` drives both chips of a board from one process; `PB_PSPLIT=L,R` sets the panels per chip of the mesh |
| `tel.cpp` | firmware telemetry (clock, voltage, power, current, temperatures) through tt-metal's own UMD cluster; it also covers the R chip, which has no hwmon entry |
| `kernels/` | `compute.cpp`, `reader.cpp`, `writer.cpp` (same roles as on Blackhole); `fold_mop.h` (row-chunk MOP), `w6.h` (1 x 6 block) |
| `transcript_wh.h` | the SFPU transcript rewritten for the Wormhole instruction set (differences below) |
| `tools/` | measurement scripts: `long_run.sh` (sustained offline run with an 85 C stop file), `clock_vs_grid.sh`, `sweep_grid_cfg.sh`, `sample_telemetry.sh`, `prof.py` |

The exactness and transcript probes for Wormhole are in [`probes/wormhole/`](../probes/wormhole/).

## Measured

Per chip, the reference metric (mean over the 8 chips of four n300 boards, one chip loaded at a time, offline, 8-minute runs; [results/kernel-versions/wormhole.txt](../results/kernel-versions/wormhole.txt)):

| per chip | kernel 0.1.0-0.2.0 | kernel 0.2.1 |
|---|---:|---:|
| effective rate | 28.3 TH/s | **29.8 TH/s** (+5.3 %, per chip +4.9 to +6.4 %) |
| device cycles per pass | 290.1 M | 237.3 M (-18.2 %) |
| AI clock at the 85 W limit | 637 MHz | 548 MHz |
| core-rail power | 84.7 W | 84.8 W (unchanged) |
| energy per MAC, core rail | 2.99 pJ | 2.84 pJ |

One board as a 1 x 2 mesh with kernel 0.2.1 ([results/kernel-versions/wormhole-mesh-pool.txt](../results/kernel-versions/wormhole-mesh-pool.txt)): offline 55.8 TH/s against 52.7 with kernel 0.1.0-0.2.0 on the same board (+6.0 %, equal panel split); on a pool 53.5 TH/s effective over a 15-minute smoke test, 4 of 4 shares accepted, 0 invalid.

Whole boards, with kernel 0.1.0-0.2.0 (an earlier, unpublished state of this code unless noted; [results/wormhole/n300.txt](../results/wormhole/n300.txt)):

| quantity | result |
|---|---|
| exactness | golden mode: every hash tile of 3 nonces equal to the reference model on each chip and on a whole board as a 1 x 2 mesh (73,728 hash tiles per nonce) |
| one board, 1 x 2 mesh, timing mode | 52.88 TH/s with an equal panel split, **54.50 TH/s** with an uneven split |
| one board on a pool | **53.55 TH/s** effective over 28 min, 84 + 84 W chip power, ASIC 48 / 45 C |
| two boards on a pool | **109.1 TH/s** effective (53.4 + 55.7) over 29 min, 4 x 84 W = 336 W, ASIC at most 50 C; 26 shares accepted, 0 rejected, 0 invalid |
| four boards (8 chips) | not measured: the run was cut short by a power interruption |
| limits | per-ASIC TDP 85 W binds; TDC 160 A and the 75 C thermal limit do not; firmware bundle 19.16.0.0 |
| efficiency | 0.32-0.33 TH/s per W on the core rail; board input power is not available from this firmware |
| fewer cores at a higher clock | always slower at the 85 W limit (26.5 TH/s with 56 cores, 22.1 with 32) |

Files: [results/wormhole/n300.txt](../results/wormhole/n300.txt), [docs/RESULTS.md](../docs/RESULTS.md) section 7.

Correction: an earlier version gave 57.3 TH/s for "L + R together". Those runs were sequential, not simultaneous (see above).

In a mesh both chips finish a pass together, so the board runs at the pace of the slower chip; a per-chip panel split (`PEARL_PSPLIT="0=30,34"` for board 0, see [miner/README.md](../miner/README.md)) balances the two; the best split can differ per board. Use even shares: an odd share turns `PB_W6` off, and the miner prints a warning when it does.

Resets: on a four-board host a reset of one n300 left that board unable to open (Ethernet heartbeat timeout), and only a reset of all boards recovered it. After a hang the supervisor therefore stops every board and then resets all of them (`tt-smi -r`), at most once per hour; otherwise everything stays stopped.

## Kernel switches

The 0.2.0 Blackhole kernel changes (docs/DESIGN.md section 11) are ported to Wormhole and are its default since 0.2.1. Environment variables read by `pb_open`; an unset switch takes the default. `PB_KERNEL=0.1.0` or `0.2.0` sets every default to off, kernel 0.1.0-0.2.0 (the Wormhole kernel of those releases, A' transfers of 8 chunks); a switch set explicitly still wins. `PB_KERNEL` names kernel generations, not releases, so its values stay 0.1.0 and 0.2.0 in release 0.2.1.

| switch | default | effect on Wormhole |
|---|---|---|
| `PB_FOLD` | 3 | one matmul MOP per row-chunk (`kernels/fold_mop.h`); MVMUL selects `ADDR_MOD_0..3`, so the phase, tile and K-step end modifiers sit in the upper bank and are reached through the bias bit, as in the stock Wormhole sequence. 0: the stock LLK matmul |
| `PB_HO`, `PB_DEFER` | 1 | as on Blackhole |
| `PB_BSTG` | 1 | staggered B' page loads on the absolute, capped schedule |
| `PB_W6` | 1 if every chip has an even panel count | exact 1 x 6 block (`kernels/w6.h`): three B' panel slots and a half-size A' ring. It fits L1 only with A' transfers of 4 chunks (with 8 the first pass is refused and the miner exits with code 5), so the host uses 4 when W6 is on. An odd `PEARL_PSPLIT` share turns it off; `PB_W6=1` with one is refused (-7) |
| `PB_ONERECT` | - | not used: the worker columns of a Wormhole row are already one multicast rectangle |

Measured: `PB_HO`, `PB_DEFER` and `PB_BSTG` alone give no measurable gain at the 85 W cap (6 chips, -0.02 % trimmed); the row-chunk MOP adds a gain and the 1 x 6 block most of it; over 8 chips the full set gives +5.3 % (table above). Same-chip runs of each step: [results/kernel-versions/wormhole-port-ab.txt](../results/kernel-versions/wormhole-port-ab.txt). All of them are golden-exact on one chip with the must-fail control, and the defaults also on a whole board as a mesh ([results/kernel-versions/golden.txt](../results/kernel-versions/golden.txt)).

`PEARL_N300_CHIP=L` or `R` runs one chip of an n300 alone (measurements only; mining uses both chips as a mesh).

## Wormhole vs Blackhole in the transcript code

1. The SFPLOAD/SFPSTORE address-mode field is 2 bits: `ADDR_MOD_3` (and 7) are programmed to no increment on the pack thread.
2. No arithmetic `SFPSHFT`: `sext23` becomes `(x ^ 2^22) + (-2^22)` (SFPXOR + SFPIADD with constants in LRegs); same instruction count.
3. `SFPSHFT2` shift-right-by-one is unusable: column 0 of each row group is isolated with an AND against a lane mask.
4. No `SFPSHFT` source-register mode: the jackpot rotate copies with `SFPMOV` first (only every 16 chunks).
5. No automatic stall after the lane rotate: an explicit `SFPNOP` follows each.
6. The data-movement RISCs have no Zbb, so BLAKE3 costs about 1381 cycles per compression (Blackhole 909); NCRISC code must fit 16 KB.

## Grid configuration

The pass schedule is the Blackhole one with two settings changed after a configuration sweep: A' moves in transfers of 8 chunks (`--g 8`, Blackhole 4), and the NCRISC of every core hashes 3 of the 4 faces of a tile (the BRISC the fourth). At the power limit, cycle savings buy little: a configuration with 8.6 % more multiply-accumulates per cycle ran 0.8 % faster, because the firmware lowered the clock by almost as much, and removing BLAKE3 entirely (a diagnostic) is worth 1.7 %.
