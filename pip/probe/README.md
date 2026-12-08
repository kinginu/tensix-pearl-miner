# pip/probe: LoFi MVMUL chains on E4M3 operands, ttsim and Blackhole silicon against the CPU replay

Single-core probe (derived from `x1/probe`) that runs `C = A . B^T` with A (M x K) and B (N x K) given as BF16 bit
patterns (exact images of E4M3 bytes), LoFi, FP32 Dst accumulating over all of K, and dumps the raw FP32 Dst bits.
Optionally Dst is preloaded with arbitrary FP32 bits (`C0.f32`, unpacked straight to Dst with `UnpackToDestFp32`),
which is how the json step vectors with a non-zero starting Dst are run.

## What the device computes per output cell

- A row i -> in0 -> SrcB, B row j -> in1 -> SrcA (`llk_math_matmul.h`: "in0 - loaded to SrcB, in1 - loaded to SrcA").
- Per 32 x 32 x 32 tile the LLK MOP issues 16 MVMULs (`D[8,16] += B[8,16] . A[16,16]`). Tracing the address mods
  (`matmul_configure_addrmod` / `matmul_configure_mop`, full 32 x 32 branch): MVMULs 1-8 use in0 faces 0/2 with in1
  faces 0/1 (inner 0-15) for all four Dst faces, MVMULs 9-16 use in0 faces 1/3 with in1 faces 2/3 (inner 16-31). So
  every Dst row sees inner 0-15 before 16-31; K tiles are issued in ascending order by `matmul_block`. The throttled
  MOP that Blackhole firmware can select uses the same address-mod sequence (only NOPs added), so the order is the same.
- Within an MVMUL the products of SrcA rows 0-7 and 8-15 form the two lanes (silicon-confirmed in x1, tests u5/u6).
- Hence each cell is exactly the canonical chain: acc = +0 (or C0), one MVMUL per ascending 16-group of K, lane 0 =
  products 16g..16g+7, lane 1 = 16g+8..16g+15. No input permutation is needed.
- Dst holds the running FP32 value: `fp32_dest_acc_en`, one `tile_regs_acquire` per output block, every K tile
  accumulated by `matmul_block` without a pack or reload in between; the only pack is after the last K tile.
- `sens.py` replays alternative orders on the same inputs: even/odd lanes, lanes shifted by 4, reversed 16-groups and
  swapped tile halves all disagree with the device on the uniform class (logs/sens_*.log); swapping the two lanes of a
  step does not (the pair sum is symmetric). Pearl-like data cannot tell group orders apart (its sums stay exact).

## Files

| file | role |
|---|---|
| `host.cpp` | reads DIR/meta.txt "M N K", A.bf16, B.bf16 (uint16 row-major), optional C0.f32; `--out` writes C (uint32 M x N) |
| `kernels/compute.cpp` | stock `matmul_block` per K tile into one Dst acquisition; optional FP32 preload of Dst |
| `kernels/reader.cpp`, `kernels/writer.cpp` | DRAM streaming per output block; the writer records wall-clock ticks |
| `gen.py` | pearl (A'/B' rows from `v4/stats_v4.build`, alternating triangular/zeros and B200/H100) and uniform classes |
| `gen_struct.py` | cells, single-product table, 16 x 16 tile and steps of `pip/vectors/model_vectors.json` |
| `run.sh` | `sim` (ttsim) or `si` (chip 0); `si` refuses to start if any non-power-monitor process holds a `/dev/tenstorrent` node or a miner/sweep/probe runs; SIGINT timeout |
| `all.sh` | runs every `work/*` directory in one mode |
| `compare.py` | replay (`pip/tensix_replay.py`) against outputs, json expectations and fnv digests |
| `sens.py` | order/lane sensitivity check |
| `all.sh` env | `TAG` names the output `C_<TAG>.bin` / `cfg_<TAG>.bin`, `EXTRA` adds probe args (`--pin`) |
| `collect.py` | copies inputs and outputs to `pip/vectors/device/`, writes `manifest.json` |

## Build and run

```
cd pip; PY=python   # run from the repository root
export TT_METAL_HOME=<tt-metal> SIM=<ttsim-v1.12.0>/libttsim.so GOLDEN_V4_DIR=<dir with golden_v4.py>
B=<tt-metal>/build/lib/cmake S=<tt-metal>/build/share/cmake
cmake -S probe -B probe/build -G Ninja -DCMAKE_CXX_COMPILER=clang++-20 -Dtt-metalium_DIR=$B/tt-metalium -Dfmt_DIR=$B/fmt \
  -Dnlohmann_json_DIR=$S/nlohmann_json -Dspdlog_DIR=$B/spdlog -Dtt-logger_DIR=$B/tt-logger -Dumd_DIR=$B/umd && cmake --build probe/build
s=10; for k in 32 1024 4096; do for c in pearl uniform; do s=$((s+1)); $PY probe/gen.py probe/work/${c}_k$k $c 512 512 $k $s; done; done
$PY probe/gen_struct.py probe/work
probe/all.sh sim                                    # ttsim v1.12.0 ($SIM); SIM=<ttsim-v1.12.1>/libttsim.so for v1.12.1
TMO=120 probe/all.sh si                             # chip 0, one core; guard runs before every launch
for d in probe/work/*/; do $PY probe/compare.py $d $d/C_ttsim.bin $d/C_si.bin --replay $d/R.bin; done
$PY probe/sens.py probe/work/uniform_k1024 probe/work/uniform_k1024/C_si.bin 128
$PY probe/collect.py extra.json                     # extra.json: chip / ttsim / command metadata for the manifest
```

`work/` is scratch (BF16 images, cached replay R.bin). `collect.py` copies the E4M3 inputs, C0 and both device outputs
to `pip/vectors/device/` and writes `manifest.json` (sha256 of every file, chip, firmware, tt-metal commit, ttsim md5
and release). The data files are not included in this repository; the manifest records their sha256.

## Results (2026-12-08)

Every cell bit-identical for ttsim v1.12.0 vs replay, silicon vs replay and silicon vs ttsim (and ttsim v1.12.1 vs
v1.12.0 on every vector, struct vectors added in the follow-up below):

| class | vectors | cells | mismatches (ttsim, silicon, si vs ttsim) |
|---|---|---:|---|
| pearl (golden_v4 A'/B' rows) | 512 x 512, k 32 / 1024 / 4096 | 786,432 | 0 / 0 / 0 |
| uniform bytes (no 0x7F/0xFF; with +-0, subnormals) | 512 x 512, k 32 / 1024 / 4096 | 786,432 | 0 / 0 / 0 |
| struct (json): single-product table, cells, tile, steps with preloaded Dst | 6 vectors | 595,968 | 0 / 0 / 0 |

The single-product table (all 64,516 non-NaN byte pairs) matches the json fnv1a64, the 16 x 16 x 4096 tile matches
its fnv1a64, and all 154 json-recorded outputs match on silicon, including `acc_minus_one_unit` (0xB4000000).

Silicon: P300c board <redacted>, chip 0 (asic <redacted>), firmware bundle 19.15.0.0, KMD 2.11.0,
tt-metal 159280f0416, a commit on a branch of the author's tt-metal fork based on upstream tt-metal b0eb80aa24e (2026-09-28);
the branch changes only seven ttnn full/pad/index_fill writer kernels and nothing under `tt_metal/tt-llk` or
`tt_metal/hw/ckernels`, so it does not change the matmul LLK or the FPU code. Per run ~1.2-1.5 s wall (device open included); device time for a k 4096
512 x 512 run 2.30 M wall-clock ticks (writer start to end). Ticks per MVMUL there are 4.4, which is DRAM-streaming
bound, not the MVMUL rate (x1 measured ~1.1 cycles per LoFi MVMUL compute-only).

## Follow-up: configuration fields tt-metal never writes (2026-12-08)

`--pin` builds the compute kernel with `PIN=1`. Before the first MVMUL, the math thread then writes
FIDELITY_BASE phase = 0 (`SETC16`, its own ThreadConfig) and ALU_ROUNDING_MODE GS_LF = 0, Bfp8_HF = 0 (`RMWCIB`). Both
variants read the config back on the math thread (after `tensix_sync`), once before the first MVMUL and once after
output block 0. They copy the words to an L1 buffer on core {0,0}, and the host prints them as `cfg,` lines and saves
`cfg_<TAG>.bin`. Words read: Config[bank][0..2] (format override, word 1 = rounding mode / SrcA / SrcB / Dstacc formats /
ALU_ACC_CTRL Fp32 and INT8, word 2 = zero flags), plus ThreadConfig[T0..T2][FIDELITY_BASE] and ThreadConfig[T1][CFG_STATE_ID].
ttsim only implements RISC reads of Config bank 0, so on ttsim only Config[0][0..2] is read and the other words are
0xFFFFFFFF.

```
V="work/uniform_k1024/ work/s_single/ work/s_cells32/ work/s_cells4096/ work/s_steps0/"
TAG=ttsim_rb ./all.sh sim $V                     # stock kernel with readback
TAG=ttsim_pin EXTRA=--pin ./all.sh sim $V        # pinned
TAG=ttsim121 SIM=<ttsim-v1.12.1>/libttsim.so TT_METAL_CACHE=$PWD/.jitcache_sim121 ./all.sh sim work/s_*/
TAG=si_rb ./all.sh si $V; TAG=si_pin EXTRA=--pin ./all.sh si $V   # silicon: not run yet, see below
```

Results (logs/pin_compare.log, logs/sim_runs.log):

| run | vectors | cells | vs replay | vs earlier ttsim | vs earlier silicon |
|---|---|---:|---:|---:|---:|
| ttsim v1.12.0, stock with readback | uniform_k1024, s_single, s_cells32, s_cells4096, s_steps0 | 594,944 | 0 | 0 | 0 |
| ttsim v1.12.0, pinned | same | 594,944 | 0 | 0 | 0 |
| ttsim v1.12.1 | all six struct vectors | 595,968 | 0 | 0 | 0 |

ttsim readback, stock and pinned, at both points: Config[0][0] = 0x00000000, Config[0][1] = 0x60000000 (Fp32_enabled and
SFPU_Fp32_enabled set; Fpu_srnd_en, GS_LF, Bfp8_HF, INT8_math_enabled 0; SrcA/SrcB/Dstacc format fields 0),
Config[0][2] = 0x00000000 (Zero_Flag_disabled_src 0). In this tree the LLK never writes the SrcA/SrcB format-spec fields
(the unpack hw_configure RMW masks only the unsigned and stochastic-rounding bits).

Silicon for this follow-up was not run. At 05:15 UTC other processes held chips 1 and 2 and was still running at 05:25,
so the guard refused and the attempt was abandoned. The silicon post-reset values of FIDELITY_BASE, GS_LF and Bfp8_HF
are therefore still unread.
