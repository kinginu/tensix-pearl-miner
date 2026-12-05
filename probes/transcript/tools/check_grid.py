#!/usr/bin/env python3
"""check_grid.py VECDIR OUTDIR: grid run vs the fast reference (genbig.py), bit for bit.

Hit list: union of all cores' lists vs every hash tile of the reference that meets the bound (exact set, and sorted
into scan order). Verification words (row blocks rb % VSTRIDE == 0): jackpot, hash, hit flag and coordinates of
every hash tile written. With PERTURB r c only hash-tile row r // 16 may differ, and every tile of it must.
"""
import os
import sys

import numpy as np

vd, od = sys.argv[1], sys.argv[2]
meta = dict(l.split(None, 1) for l in open(os.path.join(od, "meta.txt")))
M, N, VS, MAXHITS, CORES = (int(meta[k]) for k in ("M", "N", "VSTRIDE", "MAXHITS", "CORES"))
ref = np.load(os.path.join(vd, "ref.npz"))
jp_ref, hs_ref, hit_ref = ref["jackpot"], ref["hashes"], ref["hit"]
pr = int(meta.get("PERTURB", "-1 -1").split()[0])
hv = np.fromfile(os.path.join(od, "hits.bin"), dtype=np.uint32).reshape(2 * CORES, 2 * (MAXHITS + 1))
dev = []
over = 0
for p in range(2 * CORES):
    n = int(hv[p, 0])
    over += n > MAXHITS
    dev += [(int(hv[p, 1 + 2 * i]), int(hv[p, 2 + 2 * i])) for i in range(min(n, MAXHITS))]
gold = [tuple(x) for x in np.argwhere(hit_ref).tolist()]
line = f"chk,hits_dev={len(dev)},hits_ref={len(gold)},hit_list_equal={int(sorted(dev) == gold)},duplicates={len(dev) - len(set(dev))},overflow_pages={over}"
if pr >= 0:
    extra = sorted(set(dev) - set(gold)); missing = sorted(set(gold) - set(dev))
    line += f",hit_diff_rows={sorted(set(r for r, _ in extra + missing))}"
if VS:
    Mt, Nt = M // 32, N // 32
    jp = np.fromfile(os.path.join(od, "jp.bin"), dtype=np.uint32).reshape(Mt, Nt, 4, 32)
    rows = [rb for rb in range(Mt // 2) if rb % VS == 0]
    nt_bad = nj = nh = nf = nc = 0
    bad_rows = set()
    for rb in rows:
        for r in range(2):
            mt = 2 * rb + r
            w = jp[mt]                                      # Nt x 4 x 32
            for f in range(4):
                hr = 2 * mt + f // 2
                hc = 2 * np.arange(Nt) + f % 2
                wj, wh = w[:, f, :16], w[:, f, 16:24]
                bj = np.any(wj != jp_ref[hr, hc], axis=1)
                bh = np.any(wh != hs_ref[hr, hc], axis=1)
                nj += int(bj.sum()); nh += int(bh.sum())
                nf += int(np.count_nonzero((w[:, f, 24] == 1) != hit_ref[hr, hc]))
                nc += int(np.count_nonzero((w[:, f, 25] != hr) | (w[:, f, 26] != hc)))
                if bj.any():
                    bad_rows.add(hr)
                nt_bad += 1
    checked = len(rows) * 2 * Nt * 4
    line += f",verified_hash_tiles={checked},jackpot_bad={nj},hash_bad={nh},hitflag_bad={nf},coord_bad={nc}"
    if pr >= 0:
        line += f",perturb_row={pr},bad_hash_rows={sorted(bad_rows)}"
print(line)
