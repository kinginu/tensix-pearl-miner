#!/usr/bin/env python3
"""prof.py FILE.npy: summary of the raw profile pages of one miner pass (one chip; see the reader/writer headers)."""
import sys

import numpy as np

p = np.load(sys.argv[1]).astype(np.int64).reshape(-1, 2, 16)   # core, (writer, reader), words
w, r = p[:, 0], p[:, 1]
st = np.minimum(w[:, 0], r[:, 0])
base = st.min()
rel = lambda a: (a - base) & 0xFFFFFFFF  # noqa: E731
tot = rel(w[:, 4]).max()
print("cores", len(p), "pass ticks", tot)
print("writer busy (NCRISC hashing) frac: mean %.3f max %.3f" % ((w[:, 7] / tot).mean(), (w[:, 7] / tot).max()))
print("writer panel in flight frac mean %.3f" % (w[:, 9] / tot).mean())
ld = r[:, 4:8].sum(1) > 0
print("leaders", ld.sum(), "flush / DRAM wait / credit wait / multicast issue frac:", np.round(r[ld, 4:8].mean(0) / tot, 3))
print("compressions writer %d reader %d" % (w[:, 6].sum(), r[:, 3].sum()))
