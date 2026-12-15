# Design alternatives that lose

Each entry is a tested alternative to the design in [DESIGN.md](DESIGN.md): the technique, the measured result, and the reason it loses. Measurements are on Blackhole silicon unless marked as modelled. Files are under `results/`; the probe code is under `probes/`.

## Int8 mode

The FPU has an integer path (Int8 sign-magnitude operands, Int32 DST). On Blackhole it is exact for [-127, 127] only at **HiFi4**; HiFi2, HiFi3 and LoFi give wrong results almost everywhere, even for [-63, 63]. At HiFi4 it costs 66.25 cycles per tile-matmul on one core against 34.26 for the bf16/bfp8 HiFi2 path, and the full chip reaches 65.9-67.3 TH/s against 96.9-115.5 (same probe, same shapes). The noise operands are in [-63, 63], where the float path at HiFi2 is exact and twice as fast. (`results/exact-matmul/p4.log`)

## Split LoFi (hi/lo halves of B)

B is split into `32 * hi + lo`, and both halves run at LoFi into the same DST. This is exact for [-127, 127] but costs 36.1 cycles per logical tile on one core and gives 62-67 TH/s on the full chip, slower than HiFi2 for [-63, 63] data.

## Low-rank merging at LoFi

With A = B = 0 the per-chunk product has low rank: `A'_c B'_c = Y BR`, with `BR` the 128 x n uniform factor in [-32, 31] and `Y` an integer combination of A' columns. Merging the A' columns that pair with the same `BR` row reduces the MVMUL issues per output tile per chunk from 128 (HiFi2 phases) to about 83 (LoFi).

- **Merged columns with at most 2 hits ("cap 2") are not exact.** About half of all per-chunk values are wrong, in the FPU arithmetic model and on silicon alike. Every failing lane holds a product `(-32) x |Y| >= 64` next to an odd product: -32 is the only value of `BR` with exponent 5, so the lane's largest exponent sum reaches 11 and the lane rounds to units of 2. With -32 replaced by -31 in the data the same scheme is exact, which isolates the cause. HiFi2 does not help, because fidelity widens operands, not the lane range. Lane-aware ordering, per-column shifts, half-integer offsets, per-row offsets with a rank-1 correction, swapped operand sides and heavier merging at HiFi2 are all inexact in the model or no cheaper than the baseline.
- **The parity-class merge (PCM) is exact but not faster under the power cap.** Each `BR` row with h hits gets `ceil(log2(h + 1))` columns, column q holding values `2^q m` with |m| <= 63, and every lane holds one class only, so a lane at exponent sum 10 + q has all products multiples of 2^q. It is exact in the model (0 of 2,097,152 values wrong per seed) and on silicon (bit for bit equal to the model on every element of 16 runs). It needs about 112 LoFi issues instead of 128 HiFi2 phase issues and takes **125.1 cycles per device tile per chunk against 139.0** (-10 %) at a fixed clock. Under the 125 W cap a power test with the same issue shape (7 LoFi K-steps per 4-tile chunk, re-reading the same tiles, so optimistic for PCM) runs at 0.968x the chunk rate of the HiFi2 kernel: the chunk takes 4 % fewer cycles but the clock falls 7 % (848 vs 916 MHz at 125 W), because a LoFi issue plus the extra unpacking costs about 1.18x the chip energy of a HiFi2 phase issue. PCM also needs 1.73x the A' stream and a 1.73x larger B panel in L1.
- **Rank reduction by dropping dependent columns** removes fewer than 4 % of the columns and needs 6-bit operands on the 5-bit side, which LoFi cannot hold exactly.

(`results/lowrank-lofi/`, `results/multi-chip/summaries.txt` section "fidelity power test")

## Plain LoFi

LoFi at [-63, 63] is not exact (32,743 of 32,768 values wrong in one test). Even without correctness the kernel is limited per chunk by unpacking and the transcript, not by MVMUL issue: LoFi at 4 K-steps per chunk takes 137.4 cycles per tile-chunk against 144.9 for HiFi2, so the only gain would come from a higher clock at the cap.

## Fewer cores at a higher clock

| cores | aiclk MHz | mV | W (VCORE) | TH/s | TH/s per W |
|---:|---:|---:|---:|---:|---:|
| 110 | 886 | 685 | 124.7 | **87.49** | **0.702** |
| 88 | 1037 | 697 | 125.0 | 82.92 | 0.663 |
| 66 | 1191 | 730 | 124.6 | 71.89 | 0.577 |
| 44 | 1340 | 792 | 123.9 | 54.31 | 0.439 |
| 33 | 1350 | 800 | 104.6 | 41.12 | 0.393 |
| 22 | 1350 | 805 | 82.8 | 27.45 | 0.331 |

Raising the clock by using fewer cores yields less throughput and less throughput per watt at the power cap. Fewer cores reach 1350 MHz but need a higher voltage (power goes with V^2), and the fixed 37-51 W dominates at low core counts. A lower power target is better reached with a lower TDP limit on all cores (modelled: 80 TH/s at 114 W, 60 TH/s at 95 W). Wormhole behaves the same way at its 85 W limit (RESULTS.md section 7). (`results/multi-chip/summaries.txt`, "grid sweep")

## Power not spent on multiply-accumulates

Power breakdown at the 125 W cap (Blackhole, one chip, reduced grids at a fixed clock and full grids at the cap): the dynamic power is almost entirely MVMUL issue and unpacking. The SFPU transcript and BLAKE3 together cost 2.5 % of the clock, A'/B' data movement 2.2 %, and all of them are required by the algorithm. Mechanisms that would lower the remaining power and are not available:

- Idle RISC-V cores cannot be put to sleep: the Blackhole baby RISCs have no wait-for-interrupt, and polling from L1 or from a register costs the same power. A TRISC that blocks on a read of its own PC buffer does stop its clock (about 1.1-1.6 W per spinning TRISC over 120 cores at 1350 MHz), but in this kernel only the pack thread waits for long, so that is worth at most about 0.6 % at the cap.
- The Tensix block clock gaters are already enabled by the ARC firmware (hysteresis 2; tt-zephyr-platforms `lib/tenstorrent/bh_arc/tensix_init.c`). Lowering their hysteresis from 2 to 1 cycle gains nothing measurable, and for the ThCon group it gives wrong results.
- Two power changes outside the kernel are worth having and are optional tt-metal patches ([patches/README.md](../patches/README.md)): tt-metal's firmware turns off the Dst register-file clock gating that the hardware enables from reset (+1.8 to +1.9 % with it on), and tt-metal's UMD keeps the L2CPU clocks running (+0.4 % with them off).

On Wormhole, cycle savings at the 85 W cap are almost cancelled by a lower clock (RESULTS.md section 7).

## Power limits on the P300c

- The binding limit is the per-ASIC **TDP of 125 W** on the VCORE rail (`tdp_limit 125` in the P300c firmware tables; firmware release notes 19.6, tt-zephyr-platforms `doc/release/release-notes-19.6.md`: board power limit 550 W and TDP limit 125 W for p300c boards). The firmware throttler moves the AI clock to hold it; in every mining run each chip sits at 124-125 W.
- At 1350 MHz the kernel needs about 230 W per ASIC (power model in RESULTS.md section 6) for about 134 TH/s.
- On the P300c the runtime TDP message cannot raise the limit above `tdp_limit`: `set_tdp_limit_handler` in tt-zephyr-platforms `lib/tenstorrent/bh_arc/throttler.c` caps requests at `chip_limits.max_tdp_limit`, raised to at least `tdp_limit`, and the P300c tables (`boards/tenstorrent/tt_blackhole/spirom_data_tables/P300C_L/fw_table.txt`, `P300C_R`) do not set it. Not tested. A persistent firmware-table override of the TDP limit exists (`bh-mod`, README "Going beyond the limit"); it was not tested.
- The **550 W board limit** (one input power monitor per board, shared by both ASICs; the release notes cited in the README list no override for it) leaves little headroom above the TDP: the boards draw 523-536 W at 2 x 125 W VCORE, because each board idles at about 240 W. The efficiency at the cap point (about 0.70 TH/s per W on the core rail) is already at the optimum of the voltage/frequency curve.
- A loaded QuietBox draws well over 1.1 kW at the wall; the circuit has to be sized for it.

## Larger grid

The P300c chip reports 12 x 10 Tensix cores, of which 11 x 10 are workers with the default (Tensix) dispatch. Ethernet dispatch could free the 12th column. Under the power cap more cores mostly mean a lower clock, so the gain is small: with the miner's `PB_DISPATCH_ETH=1` and a patched tt-metal ([patches/README.md](../patches/README.md); stock tt-metal cannot open a Blackhole chip with Ethernet dispatch), 120 workers mined 1.2 % faster than 110 at the same 124 W (mean over 4 P300c chips), at a clock about 7 % lower and close to the 800 MHz floor of the P300c firmware table ([results/grids/blackhole.txt](../results/grids/blackhole.txt), [results/patches/blackhole.txt](../results/patches/blackhole.txt)). (On Wormhole, Ethernet dispatch is required for the R chip and is the default.)

## Official gateway pool mode

The official `pearl-gateway` sends ZK certificates in a positional Stratum dialect that no public pool documents. A ZK proof for this share shape takes 5.5-6.9 s on 16 threads (6 GB RSS), while public pools take plain proofs, which cost about 50 ms to build. The miner therefore has its own pool client. (`probes/zk-proof-cost/`)
