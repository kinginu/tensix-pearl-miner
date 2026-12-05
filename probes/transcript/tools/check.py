#!/usr/bin/env python3
"""check.py VECDIR OUTDIR: compares a device run with the golden vector, bit for bit.

Jackpot words and hashes of every hash tile, the hit list (as a set and in scan order), and C (bias + acc) if dumped.
With PERTURB r c in meta.txt (the device saw A'[r][c] moved by one) only hash-tile row r // 16 may differ, and every
tile of it must.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "proto"))
import transcript as T  # noqa: E402
pg = T.pg

vd, od = sys.argv[1], sys.argv[2]
meta = dict(l.split(None, 1) for l in open(os.path.join(od, "meta.txt")))
res = pg.load_npz(os.path.join(vd, "golden.npz"))
nbits, bound = (int(x, 16) for x in open(os.path.join(vd, "bound.txt")).read().split())
m, n = res.m, res.n
Mt, Nt, HR, HC = m // 32, n // 32, m // 16, n // 16
jp = np.fromfile(os.path.join(od, "jp.bin"), dtype=np.uint32).reshape(Mt, Nt, 4, 32)
dev_j = np.zeros((HR, HC, 16), np.uint32)
dev_h = np.zeros((HR, HC, 8), np.uint32)
dev_hit = np.zeros((HR, HC), bool)
coord_bad = 0
for mt in range(Mt):
    for nt in range(Nt):
        for f in range(4):
            hr, hc = 2 * mt + f // 2, 2 * nt + f % 2
            w = jp[mt, nt, f]
            dev_j[hr, hc] = w[:16]
            dev_h[hr, hc] = w[16:24]
            dev_hit[hr, hc] = w[24] == 1
            coord_bad += int(w[25] != hr or w[26] != hc)
gold_h = np.array([[np.frombuffer(h, dtype="<u4") for h in row] for row in res.hashes], dtype=np.uint32)
gold_hit = np.array([[int.from_bytes(h, "little") <= bound for h in row] for row in res.hashes])
bad_j = np.any(dev_j != res.jackpot, axis=2)
bad_h = np.any(dev_h != gold_h, axis=2)
hv = np.fromfile(os.path.join(od, "hits.bin"), dtype=np.uint32)
nh = int(hv[0])
dev_list = [(int(hv[1 + 2 * i]), int(hv[2 + 2 * i])) for i in range(min(nh, (len(hv) - 1) // 2))]
gold_list = res.hits(nbits)
hits_ok = sorted(dev_list) == gold_list and nh == len(gold_list)
pert = meta.get("PERTURB", "-1 -1").split()
pr = int(pert[0])
line = (f"chk,hash_tiles={HR * HC},jackpot_bad={int(bad_j.sum())},hash_bad={int(bad_h.sum())},hitflag_bad="
        f"{int((dev_hit != gold_hit).sum())},coord_bad={coord_bad},hits_dev={nh},hits_gold={len(gold_list)},hit_list_equal={int(hits_ok)}")
if pr >= 0:
    rows_bad = sorted(set(np.argwhere(bad_j)[:, 0].tolist()))
    line += f",perturb_row={pr},bad_hash_rows={rows_bad},row_all_bad={int(bad_j[pr // 16].all())}"
if meta.get("DUMPC", "0").strip() == "1":
    C = np.fromfile(os.path.join(od, "C.bin"), dtype=np.float32).reshape(Mt, Nt, 2, 2, 16, 16)
    C = C.transpose(0, 2, 4, 1, 3, 5).reshape(m, n).astype(np.float64)
    ref = res.A_noised[:, :res.cfg.dot_product_length].astype(np.float64) @ res.B_noised[:res.cfg.dot_product_length].astype(np.float64)
    line += f",C_bad={int(np.count_nonzero(C - T.BIAS != ref))}/{C.size}"
print(line)
