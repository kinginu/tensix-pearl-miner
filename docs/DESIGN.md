# How the miner works

This document explains the miner, with Blackhole numbers throughout; the Wormhole side (`wormhole/`) runs the same design on an 8 x 8 grid, with the differences listed in [wormhole/README.md](../wormhole/README.md). The protocol itself is in [PROTOCOL.md](PROTOCOL.md); measurements are in [RESULTS.md](RESULTS.md); what did not work is in [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md).

## 1. What has to be computed

A Pearl V3 share is a hash tile of `C' = A' B'` whose jackpot hash is below the target (PROTOCOL.md sections 6-10). With `A' = A + E_A` and `B' = B + E_B`, the per-nonce work is the product of two noise matrices plus, after every 128-wide chunk of the inner dimension, an XOR over each hash tile of the exact int32 accumulators.

**The miner commits A = B = 0.** The protocol has no content rule beyond the [-64, 64] range check (PROTOCOL.md section 15), so the operands are pure noise: `A' = E_A` and `B' = E_B`, every entry a difference of two values in [-32, 31], i.e. in **[-63, 63]**. The nonce is written into the `k % r` tail of row 0 of A (k = 4160, r = 128: columns 4096..4159). That tail is committed (it changes `hash_a` and therefore every seed) but is never accumulated, so `A'` stays exactly `E_A` and in [-63, 63].

Consequences:
- `B'` depends only on the job (header), so it is generated once per job and stays on the device.
- Each nonce needs a fresh `A'` (m x 4096 values), which the host generates.
- Every partial sum is bounded by `3969 * 4096 = 16,257,024 < 2^24`, and every operand fits a 7-bit signed integer. Both facts are what make an exact result on the Tensix FPU possible.

Parameters used in production: r = 128, k = 4160 (dpl = 4096 accumulated columns, 32 chunks), hash tile = one 16 x 16 face of a 32 x 32 device tile (h*w = 256, the largest legal tile, which minimises hashing), m = 16384, n = 337,920. Hits per MAC do not depend on the tile shape or on k (PROTOCOL.md section 16).

## 2. Exact integer products on the Tensix FPU

The FPU matrix unit multiplies bf16-like operands (SrcA x SrcB) and accumulates 8-product lanes into DST. It is not an integer unit, so exactness has to be argued from its arithmetic.

**Arithmetic model** (ported from the ISA document's functional model in `probes/lowrank-lofi/fpu_model.py`): per fidelity phase SrcA contributes 5 significant bits and SrcB 7. A lane of 8 products is summed in units of `2^(E - 10)`, where E is the largest exponent sum `floor(log2|a|) + floor(log2|b|)` in the lane; products are rounded to that unit. For integers a lane is exact if and only if every product is a multiple of `2^(E - 10)`. A sufficient condition is **`E_max - min lsb <= 10` over the lane** (the "lane rule").

What follows for this workload:
- **HiFi2** (two phases) gives SrcA 8 significant bits, so every value in [-127, 127] is represented exactly on both sides. With both operands in [-63, 63] the largest exponent sum is 5 + 5 = 10, so every lane is exact: **HiFi2 with operands in [-63, 63] is exact.** Measured: 0 mismatches over every element of every run (single core, K up to 4096, 5 data patterns; full chip 67.1 M elements per configuration).
- **[-127, 127] at HiFi2 is not exact** (exponent sums reach 12), and HiFi4 gives results bit-identical to HiFi2: the extra phases add operand bits, never lane range. Fidelity buys operand width, not lane range.
- **LoFi** (one phase, 5-bit SrcA) is not exact for [-63, 63].
- The model reproduces every one of these silicon results, and its predictions for the decisive lane cases were confirmed bit for bit on silicon (`probes/lowrank-lofi`).

Operand formats: A' streams as bfp8 (a shared exponent per 16 values with 7-bit mantissas holds [-63, 63] exactly, and halves the multicast volume), B' is bfp8 too. A' goes to SrcB and B' to SrcA.

## 3. fp32 accumulation with a bias

DST accumulates in fp32. The running sums must stay exact **and** the transcript needs their two's-complement int32 bit pattern after every chunk.

Every DST accumulator starts at **BIAS = 2^23 + 2^22** (fp32 `0x4B400000`, filled by the SFPU). While `|acc| < 2^22`, the value `BIAS + acc` lies in [2^23, 2^24), where the fp32 spacing is exactly 1, so every addition is exact and the 23-bit mantissa field is `acc + 2^22`. Then

    twos(acc) = sext23(raw) ^ 0xFFC00000        (sext23: sign-extend from bit 22)

`sext23` is GF(2)-linear and the constant cancels over any even number of elements, so the fix-up can be applied once to an XOR of raw patterns (per SFPU lane, per face or per tile) instead of per element.

The bound `|acc| < 2^22` (4.19 M) is not a worst case for [-63, 63] data (that would be 16.3 M at dpl 4096), but the PRNG noise stays far below it: the largest value seen on any check is 287,597. Every completeness check of the miner re-asserts the bound on the recomputed rows.

## 4. The hash transcript on the pack thread

Per chunk (4 K tiles = 128 of the inner dimension) and per 32 x 32 device tile, the transcript XORs each 16 x 16 face's accumulators and folds the result into the 16-word jackpot of that hash tile (`rotl13`, PROTOCOL.md section 9).

It runs on the SFPU, driven by **Tensix thread T2 (the pack thread)**, not by the math thread:
- DST is split into two halves. Each block row of the output (2 x CT tiles) owns one half. Math accumulates into one half while T2 runs the transcript of the other half's previous chunk. Each DST half admits one client at a time, so the two threads overlap completely only on different halves: 35.01 cycles per tile-matmul with the transcript against 35.00-35.04 without it (single core). On the same half they serialize (58.7 cycles).
- About 80-85 SFPU instructions per device tile per chunk: 8 `SFPLOAD`s per face XORed lanewise, an `SFPTRANSP` and a lane reduction with `SFPSHFT2` rotate-by-one, `sext23` once per face vector, and the jackpot update. The jackpot is never bit-rotated on device: x is pre-rotated by `-13 * (chunk / 16)` and the reader applies one rotation at the end.
- The jackpot state (2 lane vectors per device tile) lives in a spare tile of the same DST half.
- Requirements of running the SFPU from T2: it must program its own `SFPCONFIG` and address mode (address modes are per thread), its DST offset registers must be zero, and its semaphore wait must name `STALL_SFPU` (the stock packer wait does not block SFPU instructions). LRegs are shared, so the bias fill also runs on T2, with a mailbox handshake at start-up.

Measured overhead of the whole transcript on the full chip: **+1.2 %** at k = 4160.

## 5. BLAKE3 on the data-movement RISCs

After the last chunk the state tile is packed to L1 once per block row. The two data-movement RISC-V cores of each Tensix core (BRISC and NCRISC) read the 16 jackpot words of each hash tile, run one keyed BLAKE3 compression (key = `a_noise_seed`, flags CHUNK_START | CHUNK_END | ROOT | KEYED_HASH), compare the digest as a little-endian U256 with the share bound, and append hits (row, column, 8-word hash) to an L1 hit page.

One compression costs 909 cycles on NCRISC (unrolled, Zbb `ror`). At k = 4160 that is about 0.83 of one RISC per FPU cycle, so the work is split across both RISCs; both are otherwise mostly idle in this design. Measured cost on the grid: +0.37 % at k = 4160, hidden behind the FPU.

## 6. The grid: B' panels in L1, A' by multicast

110 Tensix cores (11 x 10 worker grid with Tensix dispatch). Each core owns CT = 3 tile columns of B' and keeps a 2 x CT block of accumulators in DST over all of K (the transcript needs the running sums in DST, which rules out L1-partial schemes).

- **B' panels in L1, cycling from DRAM.** A panel is one core's CT tile columns over all of K (8 DRAM pages of 52 KB = 418 KB in bfp8). Each core holds **two panel slots in L1**. Per launch the compute walks P = 32 panels; while panels p and p + 1 are resident, the NCRISC loads p + 2. Loads are paced (a few state pages between page reads) so that 110 cores do not burst 46 MB at once. Full B' for n = 337,920 is 1.47 GB, resident in device DRAM for the whole job.
- **A' by row multicast.** The leader core of each grid row reads A' chunks from DRAM on its NCRISC (NoC 1) and multicasts them to its row on NoC 0, through a ring of 6 slots. A' for one nonce is m x 4096 bfp8 values (89 MB at m = 16384), read once per panel.
- One pass (one nonce) = 22.7 T MAC = about 245 ms at the sustained clock.

## 7. Host pipeline

`blackhole/dev.cpp` (C library driven by Python through ctypes; `wormhole/dev.cpp` on Wormhole) and `common/gen.cpp` (host hot path):
- Two command queues, two slots. While pass i runs on CQ0, the host generates A'(i + 1) (keyed-BLAKE3 PRNG, index pairs, `E = U[first] - U[second]`, bfp8 encoding straight into the device's DRAM tile layout; 34 ms with 2 threads) and uploads it on CQ1 together with a 64-byte parameter page (jackpot key, 256-bit bound). CQ0 waits on CQ1's event and launches the next pass behind the running one. Device idle between passes: 10 us.
- Programs are never modified at run time; per-nonce values come from the parameter page.
- Job switch: the miner long-polls the pool client and starts the new job at notify: job key and `hash_b` (B = 0), then `E_B -> B'` (vectorised generator, about 0.1 s) and upload (0.21 s), while at most the running pass and one queued pass drain. On a pool, one chip generates B' into shared memory and the other chips map it: 0.74 s from notify to the new job's passes queued, per chip.
- Host load per chip: about 1.5 cores and 2-3 GB of RAM (B' staging; the share worker holds the B Merkle tree).

## 8. Correctness: nothing goes to the pool unchecked

1. **Reference model.** `golden/pearl_golden.py` is an independent Python implementation of the V3 proof of work. `golden/test_golden_vs_official.py` (57 tests) checks it against the official Rust binding: seeds, noise, commitments, jackpots, hashes, tile shapes, and that a golden hit passes the official verifier.
2. **Golden mode** (`miner/pearl-miner offline CHIP --mode golden`): every hash tile of several nonces through the full device path (both slots, panel cycling, paced and unpaced) against the reference model: jackpot words, hashes, coordinates and hit lists.
3. **Every share, before submission**, in a side process: build the official `PlainProof`, verify it with `verify_plain_proof_for_cert_version(3, header, proof, nbits_override)` at the pool target, and check that the device's hash equals the reference model's hash of that tile. Every 20th share also checks that a wrong-nonce control proof is rejected. The pool client verifies once more before sending.
4. **Completeness checks.** Every Nth nonce runs with a loose device bound; an independent reference (reference noise functions, float32 per-chunk GEMM, Python BLAKE3) recomputes 4 random hash rows (84,480 tiles) and the device hit set must equal the reference set exactly. This catches missed shares, which the share check cannot.
5. **Halts.** The pool client stops mining (no automatic restart) on a `cert_version` other than 3, any locally invalid share, 3 consecutive non-stale rejects, or more than 3 % rejects after 50 shares.

## 9. Pool client and supervisor

- `miner/py/pool_client.py`: the only network connection. Stratum "object" dialect (PROTOCOL.md section 19), TLS, reconnect with backoff, submits only for the latest job, local Unix socket for the chip miners.
- `miner/py/pool_miner.py`: one process per chip (Wormhole: per n300 board, both chips as a 1 x 2 mesh); jobs from the pool client, the offline driver's device path, B' prefetch during the job-switch drain. Nonce = 63-bit counter, chip id and 4 random bytes per process start, so neither several chips nor a restarted chip ever commit the same A on one header.
- `miner/py/supervisor.py`: restarts with backoff; a hang (rc 124 or a stalled heartbeat) stops the board partner cleanly and resets only that board pair with `tt-smi` (at most once per pair per hour); any ASIC above 85 C or a rising thermal-trip count stops every chip and writes `THERMAL_HALT`; it never sends SIGKILL.

## 10. Why the sustained rate is power-bound

Throughput is proportional to the AI clock: 0.898 T MAC/s per core-GHz in every Blackhole run. Under full load each ASIC sits at its firmware TDP (125 W per Blackhole ASIC on the core rail of a P300c, 85 W per Wormhole ASIC of an n300), and the firmware lowers the clock to hold it: on Blackhole from 1350 MHz to about 850-950 MHz depending on temperature, on Wormhole from 1000 MHz to about 600-670 MHz. Sustained hashrate is therefore set by the energy per MAC and by temperature. The Blackhole burst rate of 137 T MAC/s at 1350 MHz would need about 230 W per ASIC (power model in RESULTS.md section 6). Cycles per pass in sustained mining are only about 3 % worse than the burst steady state, so the kernel is not the limit; the power budget is. NEGATIVE-RESULTS.md shows why fewer cores or LoFi do not help.
