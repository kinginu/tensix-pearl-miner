"""Task 1: exact int64 proofs of the regrouped identities against the golden per-chunk C, and the column statistics.

usage: identities.py [--seeds 1,2,3] [--bseeds 400]
"""

from __future__ import annotations

import argparse
import os

import numpy as np

import common as cm

R = cm.R


def factored_dc(g, c):
    """dC = AL . G . BR with G = Sa Sb^T (128 x 128) built from the index pairs of chunk c."""
    pa = g["pa"][c * R:(c + 1) * R]
    pb = g["pb"][c * R:(c + 1) * R]
    Sa = np.zeros((R, R), np.int64)
    Sb = np.zeros((R, R), np.int64)
    t = np.arange(R)
    np.add.at(Sa, (pa[:, 0], t), 1)
    np.add.at(Sa, (pa[:, 1], t), -1)
    np.add.at(Sb, (pb[:, 0], t), 1)
    np.add.at(Sb, (pb[:, 1], t), -1)
    G = Sa @ Sb.T
    return g["AL"] @ G @ g["BR"], G


def prove(seeds):
    rows = []
    for s in seeds:
        g = cm.golden(s)
        C = g["C"]
        res = {}
        for name in ["baseline", "uncapped", "cap1", "cap2", "cap2_class", "cap2_shift", "pcm", "pcm_ee", "twin"]:
            ok = True
            for c in range(g["nch"]):
                ch = cm.SCHEMES[name](g, c)
                dc = C[c] - (C[c - 1] if c else 0)
                ok &= np.array_equal(ch.A @ ch.B, dc)
            res[name] = ok
        okf = True
        for c in range(g["nch"]):
            dc = C[c] - (C[c - 1] if c else 0)
            f, _ = factored_dc(g, c)
            okf &= np.array_equal(f, dc)
        res["factored AL.G.BR"] = okf
        rows.append((s, g["b_seed"].hex()[:12], res))
    return rows


def ymax_stats(seeds):
    """max |A-side value| per scheme over the golden seeds (m = 256)."""
    out = {}
    for s in seeds:
        g = cm.golden(s)
        for name in ["uncapped", "cap1", "cap2", "pcm"]:
            mx = 0
            for c in range(g["nch"]):
                mx = max(mx, int(np.abs(cm.SCHEMES[name](g, c).A).max()))
            out[name] = max(out.get(name, 0), mx)
        for cap in [3]:
            mx = 0
            for c in range(g["nch"]):
                mx = max(mx, int(np.abs(cm.scheme_cap(g, c, cap).A).max()))
            out["cap3"] = max(out.get("cap3", 0), mx)
    return out


def pcm_cols(h, variant="bin"):
    """Columns and padded inner length of the parity-class merge for one chunk's hit counts."""
    per = {}
    for hb in h:
        for q in cm.classes_for(int(hb), variant):
            per[q] = per.get(q, 0) + 1
    cols = sum(per.values())
    lanes = sum(-(-v // 8) for v in per.values())
    return cols, 16 * (-(-lanes // 2))


def col_stats(nb, k=4160, seed0=1000):
    """Over nb random b_seeds (32 chunks each): used rows, columns per cap, lengths rounded to 16, per-job max."""
    nch = k // R
    rec = {key: [] for key in ["used", "cap1", "cap2", "cap3", "pcm_cols", "pcm_len", "cap2_len", "cap2_lane_len"]}
    jobmax = {key: [] for key in ["cap2_len", "pcm_len", "cap2_lane_len"]}
    hist = np.zeros(16, np.int64)
    for t in range(nb):
        key = np.random.default_rng(seed0 + t).bytes(32)
        pb = cm.pairs_from_key(cm.pg.SEED_LABEL_B, key, k)
        H = cm.hit_counts(pb, nch)
        jm = {key2: 0 for key2 in jobmax}
        for c in range(nch):
            h = H[c]
            hist += np.bincount(np.minimum(h, 15), minlength=16)
            rec["used"].append(int((h > 0).sum()))
            for cap in (1, 2, 3):
                rec[f"cap{cap}"].append(int(np.sum(-(-h // cap))))
            c2 = rec["cap2"][-1]
            rec["cap2_len"].append(16 * -(-c2 // 16))
            # the kernel's lanes for cap 2 in row order: no padding inside, so length = ceil(cols / 16) * 16
            rec["cap2_lane_len"].append(16 * -(-c2 // 16))
            pc, pl = pcm_cols(h, "bin")
            pc2, pl2 = pcm_cols(h, "ee")
            if pl2 < pl:
                pc, pl = pc2, pl2
            rec["pcm_cols"].append(pc)
            rec["pcm_len"].append(pl)
            jm["cap2_len"] = max(jm["cap2_len"], rec["cap2_len"][-1])
            jm["pcm_len"] = max(jm["pcm_len"], pl)
            jm["cap2_lane_len"] = max(jm["cap2_lane_len"], rec["cap2_lane_len"][-1])
        for key2 in jobmax:
            jobmax[key2].append(jm[key2])
    return rec, jobmax, hist


def fmt_dist(v):
    v = np.asarray(v)
    return f"mean {v.mean():7.2f}  sd {v.std():5.2f}  min {v.min():4d}  p50 {int(np.median(v)):4d}  p99 {int(np.percentile(v, 99)):4d}  max {v.max():4d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--bseeds", type=int, default=400)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    print("== identities (int64, every chunk, every element, m = n = 256, k = 4160) ==")
    for s, bs, res in prove(seeds):
        print(f"seed {s} b_seed {bs}: " + ", ".join(f"{k}={'EXACT' if v else 'FAIL'}" for k, v in res.items()))
    print("\n== max |A-side value| over the golden seeds (bound in brackets) ==")
    ym = ymax_stats(seeds)
    bounds = dict(uncapped="63 h_max", cap1="63", cap2="126", cap3="189", pcm="63 per class unit (252 in class 2)")
    for k2, v in ym.items():
        print(f"  {k2:9s} {v:5d}   [{bounds[k2]}]")
    print(f"\n== column statistics over {a.bseeds} random b_seeds x 32 chunks (k = 4160) ==")
    rec, jobmax, hist = col_stats(a.bseeds)
    tot = hist.sum()
    print("  hits per row h_b: " + " ".join(f"{i}:{hist[i] / tot:.4f}" for i in range(9)))
    for k2, v in rec.items():
        print(f"  {k2:14s} {fmt_dist(v)}")
    for k2, v in jobmax.items():
        print(f"  per-job max {k2:14s} {fmt_dist(v)}")
    for name, key in [("cap2", "cap2_len"), ("PCM", "pcm_len")]:
        ln = np.asarray(rec[key])
        jm = np.asarray(jobmax[key])
        print(f"  MVMUL issues per tile per chunk, {name}: variable {ln.mean() / 2:.2f}, per-job max {jm.mean() / 2:.2f} "
              f"(worst {jm.max() / 2:.0f}); baseline 128")


if __name__ == "__main__":
    main()
