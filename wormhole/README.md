# wormhole: device side for Wormhole (n300, n150)

The Wormhole counterpart of [`blackhole/`](../blackhole/): the same pass schedule, transcript and hashing, built for the Wormhole instruction set and grid. Build, run and pool mining go through the shared entry point (`../mine.sh`, `miner/pearl-miner`), exactly as on Blackhole. Status: exact on silicon (both chips of an n300, golden mode) and measured in offline runs; sustained multi-chip pool mining is still being measured.

## Layout

| path | role |
|---|---|
| `dev.cpp` | device library for the Python driver: program setup, two command queues, two slots; `PB_DISPATCH_ETH=1` (set by the scripts) puts dispatch on Ethernet cores, which the R chip needs and which gives 8 x 8 worker cores on both chips |
| `tel.cpp` | firmware telemetry (clock, voltage, power, current, temperatures) through tt-metal's own UMD cluster; it also covers the R chip, which has no hwmon entry |
| `kernels/` | `compute.cpp`, `reader.cpp`, `writer.cpp` (same roles as on Blackhole) |
| `transcript_wh.h` | the SFPU transcript rewritten for the Wormhole instruction set (differences below) |
| `tools/` | measurement scripts: `long_run.sh` (sustained offline run with an 85 C stop file), `clock_vs_grid.sh`, `sweep_grid_cfg.sh`, `sample_telemetry.sh`, `prof.py` |

The exactness and transcript probes for Wormhole are in [`probes/wormhole/`](../probes/wormhole/).

## Measured (n300, offline)

| quantity | result |
|---|---|
| exactness | golden mode: every hash tile of 3 nonces equal to the reference model on the L chip and the R chip |
| one board, L + R together | **57.3 TH/s** (27.8 + 29.5), 150 s timing runs |
| power | each chip at its firmware TDP of 85 W, 109-111 A, 770-780 mV, 44-46 C; clock 618-666 MHz of 1000 MHz |
| efficiency | 0.33-0.35 TH/s per W on the core rail; board input power not measured |
| fewer cores at a higher clock | always slower at the 85 W limit (26.5 TH/s with 56 cores, 22.1 with 32) |

Files: [results/wormhole/n300.txt](../results/wormhole/n300.txt), [docs/RESULTS.md](../docs/RESULTS.md) section 7.

The R chip runs about 7 % faster than the L chip at the same 85 W (silicon spread), and the L and R chips running together do not slow each other: A' and B' transport over the board's Ethernet link does not limit the R chip.

## Wormhole vs Blackhole in the transcript code

1. The SFPLOAD/SFPSTORE address-mode field is 2 bits: `ADDR_MOD_3` (and 7) are programmed to no increment on the pack thread.
2. No arithmetic `SFPSHFT`: `sext23` becomes `(x ^ 2^22) + (-2^22)` (SFPXOR + SFPIADD with constants in LRegs); same instruction count.
3. `SFPSHFT2` shift-right-by-one is unusable: column 0 of each row group is isolated with an AND against a lane mask.
4. No `SFPSHFT` source-register mode: the jackpot rotate copies with `SFPMOV` first (only every 16 chunks).
5. No automatic stall after the lane rotate: an explicit `SFPNOP` follows each.
6. The data-movement RISCs have no Zbb, so BLAKE3 costs about 1381 cycles per compression (Blackhole 909); NCRISC code must fit 16 KB.

## Grid configuration

The pass schedule is the Blackhole one with two settings changed after a configuration sweep: A' moves in transfers of 8 chunks (`--g 8`, Blackhole 4), and the NCRISC of every core hashes 3 of the 4 faces of a tile (the BRISC the fourth). At the power limit, cycle savings buy little: a configuration with 8.6 % more multiply-accumulates per cycle ran 0.8 % faster, because the firmware lowered the clock by almost as much, and removing BLAKE3 entirely (a diagnostic) is worth 1.7 %.
