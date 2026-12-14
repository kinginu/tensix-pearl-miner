# wormhole: device side for Wormhole (n300, n150)

The Wormhole counterpart of [`blackhole/`](../blackhole/): the same pass schedule, transcript and hashing, built for the Wormhole instruction set and grid. Build, run and pool mining go through the shared entry point (`../mine.sh`, `miner/pearl-miner`), exactly as on Blackhole. Status: verified on hardware in the development tree: exactness (each chip, and both chips of a board as a mesh, golden mode), the transcript, a single chip, and one and two n300 boards mining on a pool. The restructured host scripts of this repository (per-board units in `miner/env.sh`, the supervisor's all-board reset) have not yet been re-run on Wormhole hardware; the device code is the one that was measured.

**One process per n300 board.** Two processes cannot share an n300: the second waits on the device lock until the first exits. The miner therefore opens each board once and drives its L (PCIe) and R (Ethernet) chips as a 1 x 2 mesh (`PEARL_MESH=1x2`, set by `miner/env.sh`). On Wormhole, `--chips` / `PEARL_CHIPS` count boards.

## Layout

| path | role |
|---|---|
| `dev.cpp` | device library for the Python driver: program setup, two command queues, two slots; `PB_DISPATCH_ETH=1` (set by the scripts) puts dispatch on Ethernet cores, which the R chip needs and which gives 8 x 8 worker cores on both chips; `PEARL_MESH=1x2` drives both chips of a board from one process; `PB_PSPLIT=L,R` sets the panels per chip of the mesh |
| `tel.cpp` | firmware telemetry (clock, voltage, power, current, temperatures) through tt-metal's own UMD cluster; it also covers the R chip, which has no hwmon entry |
| `kernels/` | `compute.cpp`, `reader.cpp`, `writer.cpp` (same roles as on Blackhole) |
| `transcript_wh.h` | the SFPU transcript rewritten for the Wormhole instruction set (differences below) |
| `tools/` | measurement scripts: `long_run.sh` (sustained offline run with an 85 C stop file), `clock_vs_grid.sh`, `sweep_grid_cfg.sh`, `sample_telemetry.sh`, `prof.py` |

The exactness and transcript probes for Wormhole are in [`probes/wormhole/`](../probes/wormhole/).

## Measured (n300, development tree)

| quantity | result |
|---|---|
| exactness | golden mode: every hash tile of 3 nonces equal to the reference model on the L chip and on the R chip, and on a whole board as a 1 x 2 mesh (73,728 hash tiles per nonce) |
| one chip alone, timing mode | L 27.83 TH/s (618 MHz), R 29.45 TH/s (666 MHz) |
| one board, 1 x 2 mesh, timing mode | 52.88 TH/s with an equal panel split, **54.50 TH/s** with 31 (L) / 33 (R) panels |
| one L chip on a pool | 26.1 TH/s effective, 10 of 10 shares accepted |
| one board on a pool | **53.55 TH/s** effective over 28 min, 84 + 84 W chip power, ASIC 48 / 45 C |
| two boards on a pool | **109.1 TH/s** effective (53.4 + 55.7) over 29 min, 4 x 84 W = 336 W, ASIC at most 50 C; 26 shares accepted, 0 rejected, 0 invalid |
| four boards (8 chips) | not measured: the site's electrical circuit could not carry the additional load |
| limits | per-ASIC TDP 85 W binds; TDC 160 A and the 75 C thermal limit do not; firmware bundle 19.16.0.0 |
| efficiency | 0.32-0.33 TH/s per W on the core rail; board input power is not available from this firmware |
| fewer cores at a higher clock | always slower at the 85 W limit (26.5 TH/s with 56 cores, 22.1 with 32) |

Files: [results/wormhole/n300.txt](../results/wormhole/n300.txt), [docs/RESULTS.md](../docs/RESULTS.md) section 7.

Correction: an earlier version gave 57.3 TH/s for "L + R together". Those runs were sequential, not simultaneous (see above).

The R chip runs about 7 % faster than the L chip at the same 85 W (silicon spread). In a mesh both chips finish a pass together, so the board runs at the pace of the slower chip; giving the R chip more panels (`PEARL_PSPLIT="0=31,33"` for board 0, see [miner/README.md](../miner/README.md)) recovers most of the difference. The best split can differ per board.

Resets: on a four-board host a reset of one n300 left that board unable to open (Ethernet heartbeat timeout), and only a reset of all boards recovered it. After a hang the supervisor therefore stops every board and then resets all of them (`tt-smi -r`), at most once per hour; otherwise everything stays stopped.

## Version 0.2.0 kernel changes on Wormhole

The 0.2.0 kernel changes (docs/DESIGN.md section 11) are Blackhole changes. On Wormhole the shared host code of 0.2.0 runs with the unchanged Wormhole kernel by default. Three of the changes are pure kernel logic without Wormhole-specific instructions and are ported behind switches, off by default:

| switch | status on Wormhole |
|---|---|
| `PB_HO=1`, `PB_DEFER=1` (compute), `PB_BSTG=1` (writer) | ported; golden-exact on one L chip (m 256 / 512, P 3 / 4, 3 nonces each, alone and combined; the `PB_BMASK=-2` control fails on every tile); rate at the 85 W cap not yet measured, so they stay off |
| `PB_ONERECT` | not needed: the 8 worker columns of a Wormhole row are already one multicast rectangle |
| `PB_FOLD` (row-chunk MOP) | not ported: the Blackhole MOP relies on Blackhole's kernel-throttle hooks and its Dst and replay layout; it needs its own Wormhole version and a silicon check |
| `PB_W6` (three B' panel slots) | not ported: three panel slots (1,253,376 bytes) plus the A' ring do not fit the Wormhole L1 with the current ring settings |

Kernel switches are set in the environment, as on Blackhole (`PB_HO=1 PB_DEFER=1 PB_BSTG=1 miner/pearl-miner offline ...`). `PEARL_N300_CHIP=L` or `R` runs one chip of an n300 alone (measurements only; mining uses both chips as a mesh).

## Wormhole vs Blackhole in the transcript code

1. The SFPLOAD/SFPSTORE address-mode field is 2 bits: `ADDR_MOD_3` (and 7) are programmed to no increment on the pack thread.
2. No arithmetic `SFPSHFT`: `sext23` becomes `(x ^ 2^22) + (-2^22)` (SFPXOR + SFPIADD with constants in LRegs); same instruction count.
3. `SFPSHFT2` shift-right-by-one is unusable: column 0 of each row group is isolated with an AND against a lane mask.
4. No `SFPSHFT` source-register mode: the jackpot rotate copies with `SFPMOV` first (only every 16 chunks).
5. No automatic stall after the lane rotate: an explicit `SFPNOP` follows each.
6. The data-movement RISCs have no Zbb, so BLAKE3 costs about 1381 cycles per compression (Blackhole 909); NCRISC code must fit 16 KB.

## Grid configuration

The pass schedule is the Blackhole one with two settings changed after a configuration sweep: A' moves in transfers of 8 chunks (`--g 8`, Blackhole 4), and the NCRISC of every core hashes 3 of the 4 faces of a tile (the BRISC the fourth). At the power limit, cycle savings buy little: a configuration with 8.6 % more multiply-accumulates per cycle ran 0.8 % faster, because the firmware lowered the clock by almost as much, and removing BLAKE3 entirely (a diagnostic) is worth 1.7 %.
