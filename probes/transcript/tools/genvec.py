#!/usr/bin/env python3
"""Generates a golden test vector for the transcript probe: A = B = 0, r = 128, contiguous 16 x 16 hash tiles.

Writes DIR/golden.npz (pearl_golden.save_npz), DIR/vec.bin (device input, see probe/host.cpp) and DIR/bound.txt.
The bound is loose (about --frac of the hash space) so a few percent of hash tiles hit.
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "proto"))
import transcript as T  # noqa: E402
pg = T.pg

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, default=64)
ap.add_argument("--n", type=int, default=96)
ap.add_argument("--k", type=int, default=4160)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--frac", type=float, default=0.03)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
res = T.make_golden(a.m, a.n, a.k, a.seed)
cfg = res.cfg
nbits = T.loose_nbits(a.frac, pg.difficulty_factor(cfg))
bound = pg.hit_bound(nbits, cfg)
dpl = cfg.dot_product_length
assert res.acc_max_abs < (1 << 22), "bias scheme assumption |acc| < 2^22 violated"
pg.save_npz(res, os.path.join(a.out, "golden.npz"))
Ap = np.ascontiguousarray(res.A_noised[:, :dpl].astype(np.int8))
Bp = np.ascontiguousarray(res.B_noised[:dpl, :].astype(np.int8))
with open(os.path.join(a.out, "vec.bin"), "wb") as f:
    f.write(b"PBV1" + struct.pack("<III", a.m, a.n, dpl) + res.a_seed + bound.to_bytes(32, "little"))
    f.write(Ap.tobytes())
    f.write(Bp.tobytes())
with open(os.path.join(a.out, "bound.txt"), "w") as f:
    f.write(f"{nbits:#x} {bound:#x}\n")
hits = res.hits(nbits)
print(f"vec m {a.m} n {a.n} k {a.k} dpl {dpl} seed {a.seed}: max|acc| {res.acc_max_abs}, nbits {nbits:#x}, "
      f"golden hits {len(hits)} of {len(res.tile_rows) * len(res.tile_cols)}")
