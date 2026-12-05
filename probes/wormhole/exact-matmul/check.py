#!/usr/bin/env python3
# check.py DIR: compares every element of every snapshot in DIR/C.bin with numpy int64 prefix sums of A . B.
# Prints one "chk," line: snapshots, elements, mismatches, max abs error, non-integer device values, decode used.
import sys
import numpy as np

d = sys.argv[1]
meta = dict(l.split() for l in open(f"{d}/meta.txt"))
M, N, K, S, NS = (int(meta[k]) for k in ("M", "N", "K", "S", "NS"))
A = np.fromfile(f"{d}/A.bin", dtype=np.int32).reshape(M, K).astype(np.int64)
B = np.fromfile(f"{d}/B.bin", dtype=np.int32).reshape(K, N).astype(np.int64)
raw = np.fromfile(f"{d}/C.bin", dtype=np.uint32)
Mt, Nt = M // 32, N // 32


def untile(t):  # [NS, Mt, Nt, 1024] in face order -> [NS, M, N]
    t = t.reshape(NS, Mt, Nt, 2, 2, 16, 16)  # face row, face col, row, col
    return t.transpose(0, 1, 3, 5, 2, 4, 6).reshape(NS, M, N)


raw = untile(raw.reshape(NS, Mt, Nt, 1024))
step = (S if S else K // 32) * 32
ends = [(s + 1) * step for s in range(NS)]
ref = np.stack([A[:, :e] @ B[:e, :] for e in ends])
if meta["out"] == "fp32":
    dev_f = raw.view(np.float32).astype(np.float64)
    nonint = int(np.count_nonzero(dev_f != np.round(dev_f)) + np.count_nonzero(~np.isfinite(dev_f)))
    dev = np.where(np.isfinite(dev_f), dev_f, 0).astype(np.int64)
    dec = "fp32"
else:
    r = raw.astype(np.int64)
    twos = np.where(r >= 2**31, r - 2**32, r)
    sm = np.where(r & 0x80000000, -(r & 0x7FFFFFFF), r)
    e_tw = int(np.count_nonzero(twos != ref))
    e_sm = int(np.count_nonzero(sm != ref))
    dev, dec = (sm, "int32-signmag") if e_sm <= e_tw else (twos, "int32-twos")
    nonint = 0
    print(f"int32 decode: sign-magnitude mismatches {e_sm}, two's complement mismatches {e_tw}")
err = np.abs(dev - ref)
bad = int(np.count_nonzero(err))
per_snap = [int(np.count_nonzero(err[s])) for s in range(NS)]
print(f"chk,snapshots={NS},elements={ref.size},mismatch={bad},max_abs_err={int(err.max())},nonint={nonint},decode={dec},"
      f"max_abs_ref={int(np.abs(ref).max())},per_snapshot_mismatch={'/'.join(map(str, per_snap)) if NS <= 32 else 'n/a'}")
if bad:
    s, i, j = np.argwhere(err)[0]
    print(f"first mismatch: snapshot {s} (K={ends[s]}) row {i} col {j}: device {dev[s, i, j]} ref {ref[s, i, j]}")
