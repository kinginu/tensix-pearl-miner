# Tensix device proposal for Pearl V4: verification status

This file backs the summary in the tensix-pearl-miner README and in the PIP draft ([`pip-9999.md`](pip-9999.md), same directory).

## Done

- Arithmetic model and CPU replay, in Python and Rust.
- Output bit-exact against the replay on one Blackhole core and on the vendor simulator ttsim: 2,168,832 cells.
- Policy calibration on CPU: constants equal to Hopper's.
- STARK AIR skeleton: arithmetic constraints written and tested against the model vectors.

## Not done

- The rest of the STARK (lookup tables, cross-table integration, end-to-end proving).
- Integration into the Pearl reference implementation.
- A V4 miner kernel.
- Runs on a second firmware version or a second chip.
- Review by the Pearl maintainers.

## Expected speed

No V4 kernel exists yet. The native model uses one fidelity phase where the V3 kernel needs two, so we expect a rate per chip of the same order as V3 or better.

## Verified and assumed

| Claim | Status | Evidence |
| --- | --- | --- |
| Python and Rust replays implement the same model | Verified | 131,072 random steps agree; Rust tests 9 of 9 pass ([`tensix_replay.py`](tensix_replay.py), [`tensix_replay.rs`](tensix_replay.rs), [`vectors/model_vectors.json`](vectors/model_vectors.json)) |
| Replay matches the simulator's arithmetic code | Verified, not independent | ttsim's `mvmul` code compiled standalone: 231,072 random steps, 64,516 single products, 90 vector cases, 256 tile cells, 0 differences ([`ttsim_check/`](ttsim_check/)). The replay was written from the same documentation |
| Replay matches Blackhole silicon | Measured, one core of one chip | 2,168,832 cells, 0 mismatches: 786,432 cells of Pearl operands, 786,432 of uniform random bytes (`k` = 32, 1024, 4096), 595,968 structural cells including all 64,516 valid single-product byte pairs. Core `{0,0}`, chip 0 of a P300c board, firmware bundle 19.15.0.0, tt-metal `159280f0416` (author's fork branch, based on upstream `b0eb80aa24e`, 2026-09-28), stock `matmul_block` kernel ([`vectors/device/manifest.json`](vectors/device/manifest.json), [`probe/README.md`](probe/README.md)) |
| Replay matches the full simulator | Measured | ttsim v1.12.0 and v1.12.1, all 12 device vectors (2,168,832 cells): 0 mismatches against replay and silicon; v1.12.1 output bit-identical to v1.12.0 ([`vectors/device/manifest.json`](vectors/device/manifest.json)) |
| Accumulation order (ascending 16-product steps, lanes of products 0–7 and 8–15) | Measured | 16,384 uniform `k = 1024` cells on silicon: canonical order 0 mismatches; alternative orders 3,244 to 16,383 mismatches ([`probe/logs/sens_si.log`](probe/logs/sens_si.log)) |
| Aligned sum of −1 | Measured | Vector `acc_minus_one_unit` gives `0xB4000000` on silicon |
| Policy constants equal to Hopper's (δ = 1, g = 0.105) with a 10-bit lane census anchored on the lane's largest exponent sum | Candidates, measured on CPU | Python port of the policy reproduces the reference bit for bit under H100 and B200 parameters; 20 seeds per setting at `k = 4096`; largest check-3 ratio on accepted families 0.94 (Hopper 0.99) ([`calibration/README.md`](calibration/README.md), [`calibration/tables.md`](calibration/tables.md)) |
| Other firmware versions, other chips, other cores, other Blackhole board SKUs | Not measured | none |
| Reset values of `FIDELITY_BASE`, `GS_LF`, `Bfp8_HF` | Assumed on silicon; pinning checked on the simulator only | tt-metal never writes them; the silicon runs relied on their state after reset. A probe variant that writes all three before the first `MVMUL` gives identical output on ttsim v1.12.0 (594,944 cells, 0 mismatches against replay, earlier ttsim and earlier silicon outputs); ttsim reads `GS_LF` = `Bfp8_HF` = 0 and cannot read `FIDELITY_BASE` ([`probe/README.md`](probe/README.md), follow-up section) |
| Emulating Blackwell at about one tenth of a comparable GPU | Estimate | none |
| V4 native rate of the same order as V3 or better | Expectation | no kernel exists |
| STARK AIR skeleton reproduces the replay and satisfies its own constraints | Verified in unit tests; no proof produced | 14 of 14 tests pass: trace equals replay on all step and cell vectors and the tile digest, every constraint and lookup holds on honest traces, 26 tampered values rejected, degree at most 3, lane grids and skip counts equal the Python policy port's (1,392 grids, 36 counts) ([`stark/DESIGN.md`](stark/DESIGN.md), [`stark/matmul_tensix/{mod,columns,stark,ctl,tests}.rs`](stark/matmul_tensix/)). Lookup tables and cross-table integration not written |

The device input and output data files are not included in this repository; [`vectors/device/manifest.json`](vectors/device/manifest.json) records their sha256.

## Model provenance

- The bit-level FPU description is a page of Tenstorrent's public [tt-isa-documentation](https://github.com/tenstorrent/tt-isa-documentation) repository (commit `ab0559c`, `MatrixUnitArithmetic.md`).
- The README of [ttsim](https://github.com/tenstorrent/ttsim) states that the simulator is designed to be bit-exact relative to silicon.
- The replay is a port of that documentation, cross-checked against ttsim's arithmetic code, and then compared with Blackhole silicon (table above).
- Nothing here discloses hardware internals beyond what is already public. The replay, and any STARK circuit built from it, encode only the input-to-output arithmetic of one instruction, which the ISA documentation and the ttsim source already publish.

## Links

- PIP-3: <https://github.com/pearl-research-labs/pips/blob/main/PIPS/pip-0003.md>
- Pearl whitepaper: <https://pearlresearch.ai/research/whitepaper>
- Pending Ada device proposal: <https://github.com/pearl-research-labs/pips/pull/16>
- Pending RDNA4 device proposal: <https://github.com/pearl-research-labs/pips/pull/18>
- tt-isa-documentation: <https://github.com/tenstorrent/tt-isa-documentation>
- ttsim: <https://github.com/tenstorrent/ttsim>
