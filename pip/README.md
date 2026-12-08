# pip/: Tensix device proposal for Pearl V4

This directory holds the materials behind the Pearl Improvement Proposal draft in [`pip-9999.md`](pip-9999.md), which proposes a Tenstorrent Tensix arithmetic profile for the Pearl V4 (FP8) proof of work. It contains a bit-exact CPU model of the Tensix matrix unit on E4M3 operands, model test vectors, the manifest of the runs that checked the model against Blackhole silicon and the ttsim simulator, a CPU calibration of the jackpot policy constants, and a skeleton of the STARK module. [`STATUS.md`](STATUS.md) lists what is verified, what is measured and what is assumed.

## Contents

| Path | Purpose |
| --- | --- |
| [`pip-9999.md`](pip-9999.md) | The proposal draft |
| [`STATUS.md`](STATUS.md) | Verification status: done, not done, evidence per claim |
| [`tensix_replay.py`](tensix_replay.py) | CPU replay of the Tensix matrix unit for E4M3 operands (Python) |
| [`tensix_replay.rs`](tensix_replay.rs) | The same replay in Rust, with its tests |
| [`test_tensix_replay.py`](test_tensix_replay.py) | Tests of the Python replay against the model vectors |
| [`gen_vectors.py`](gen_vectors.py) | Generates the model vectors in `vectors/` |
| [`vectors/`](vectors/) | Model vectors, and the manifest of the device runs (`vectors/device/manifest.json`) |
| [`tensix_policy.py`](tensix_policy.py) | Pearl V4 jackpot policy generalised to device parameters, with a Tensix census |
| [`test_tensix_policy.py`](test_tensix_policy.py) | Tests of the policy port against the V4 golden implementation |
| [`calibrate_tensix.py`](calibrate_tensix.py) | Policy sweep over operand families for H100, B200 and Tensix candidates |
| [`summarise_tensix.py`](summarise_tensix.py) | Tables from the calibration sweep records |
| [`baseline_drops.py`](baseline_drops.py) | How often the H100 / B200 accumulation windows drop products |
| [`coverage_encodings.py`](coverage_encodings.py) | Port of the noise coverage row parameters per (lg2_delta, g) |
| [`calibration/`](calibration/) | Calibration results: summaries, tables and sweep logs |
| [`probe/`](probe/) | tt-metal probe that runs the matmul on a Blackhole core or ttsim, and its logs |
| [`ttsim_check/`](ttsim_check/) | Compares the replay with ttsim's own `mvmul` code compiled standalone |
| [`stark/`](stark/) | STARK AIR skeleton (`matmul_tensix/`), its design note and a helper for its tests |
| [`LICENSE-PEARL-ISC.txt`](LICENSE-PEARL-ISC.txt) | Licence of the Pearl code that `stark/matmul_tensix/` is adapted from |

## Self-contained checks

From this directory:

```sh
rustc --edition 2021 --test tensix_replay.rs -o /tmp/tensix_replay_test && /tmp/tensix_replay_test
python -m pytest -q test_tensix_replay.py
```

The Python tests need numpy and pytest. Some tests are skipped when optional modules (the V4 golden implementation, an integer FPU model) are not importable.

## What needs things not in this repository

- The policy and calibration scripts (`tensix_policy.py`, `test_tensix_policy.py`, `calibrate_tensix.py`, `baseline_drops.py`, `coverage_encodings.py`, `stark/policy_lane_anchor_grids.py`) and the Pearl-operand class of `probe/gen.py` need a V4 golden implementation (`golden_v4.py`, `stats_v4.py`), which is not included.
- The probe needs tt-metal and either a Blackhole card or ttsim. `ttsim_check/` needs a ttsim source tree.
- The STARK skeleton in `stark/matmul_tensix/` builds only inside a checkout of the Pearl reference implementation on branch fp8-scheme.
- The raw calibration sweep records are not included; `calibrate_tensix.py` regenerates them.
- The device input and output data files are not included; `vectors/device/manifest.json` records their sha256.
