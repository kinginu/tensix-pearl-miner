"""compare.py DUMPDIR VECDIR: device snapshots vs the int64 reference and vs the FPU-model prediction (pred.npy).
Prints one 'cmp,' line: mismatches vs reference, max abs error, elements where device != model."""

import sys

import numpy as np

d, v = sys.argv[1], sys.argv[2]
meta = dict(l.split() for l in open(f"{d}/meta.txt"))
M, N, K, S, NS = (int(meta[k]) for k in ("M", "N", "K", "S", "NS"))
A = np.fromfile(f"{v}/A.bin", dtype=np.int32).reshape(M, K).astype(np.int64)
B = np.fromfile(f"{v}/B.bin", dtype=np.int32).reshape(K, N).astype(np.int64)
raw = np.fromfile(f"{d}/C.bin", dtype=np.uint32).reshape(NS, M // 32, N // 32, 2, 2, 16, 16)
raw = raw.transpose(0, 1, 3, 5, 2, 4, 6).reshape(NS, M, N)
dev = raw.view(np.float32).astype(np.float64)
ends = [32 * S * (s + 1) for s in range(NS)]
ref = np.stack([A[:, :e] @ B[:e, :] for e in ends]).astype(np.float64)
pred = np.load(f"{v}/pred.npy")
bad = int(np.count_nonzero(dev != ref))
err = np.abs(dev - ref)
dm = int(np.count_nonzero(dev != pred))
pm = int(np.count_nonzero(pred != ref))
print(f"cmp,elements={ref.size},dev_vs_ref_mismatch={bad},max_abs_err={err.max():.0f},model_vs_ref_mismatch={pm},"
      f"dev_vs_model_differ={dm},per_snapshot_bad={'/'.join(str(int(np.count_nonzero(dev[s] != ref[s]))) for s in range(NS))}")
