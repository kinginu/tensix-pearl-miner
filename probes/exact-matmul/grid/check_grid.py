#!/usr/bin/env python3
# check_grid.py DIR: compares EVERY element of the device output DIR/C.bin with the exact product of the int8 operands.
# The reference is computed in float64 BLAS and cast to int64: every product and partial sum is an integer below 2^53, so
# it is exact (identical to an int64 matmul). Prints one "chk," line.
import sys
import numpy as np

d = sys.argv[1]
meta = dict(l.split() for l in open(f"{d}/meta.txt"))
M, K, N = int(meta["M"]), int(meta["K"]), int(meta["N"])
A = np.fromfile(f"{d}/A.bin", dtype=np.int8).reshape(M, K)
B = np.fromfile(f"{d}/B.bin", dtype=np.int8).reshape(K, N)
ref = (A.astype(np.float64) @ B.astype(np.float64)).astype(np.int64)
raw = np.fromfile(f"{d}/C.bin", dtype=np.uint32).reshape(M // 32, N // 32, 2, 2, 16, 16)
raw = raw.transpose(0, 2, 4, 1, 3, 5).reshape(M, N)
if meta["out"] == "fp32":
    f = raw.view(np.float32).astype(np.float64)
    nonint = int(np.count_nonzero(~np.isfinite(f)) + np.count_nonzero(np.isfinite(f) & (f != np.round(f))))
    dev = np.where(np.isfinite(f), f, 0).astype(np.int64)
else:
    r = raw.astype(np.int64)
    dev = np.where(r & 0x80000000, -(r & 0x7FFFFFFF), r)  # sign-magnitude int32
    nonint = 0
err = np.abs(dev - ref)
bad = int(np.count_nonzero(err))
print(f"chk,elements={ref.size},mismatch={bad},max_abs_err={int(err.max())},nonint_or_nan={nonint},max_abs_ref={int(np.abs(ref).max())}")
if bad:
    rows = np.unique(np.argwhere(err)[:, 0])
    print(f"mismatching rows: {len(rows)} (first {rows[:8].tolist()})")
