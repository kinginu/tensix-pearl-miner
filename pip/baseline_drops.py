"""How often the H100 / B200 accumulation windows drop or truncate products, and whether the census counts them.

Usage: nice -n 10 python baseline_drops.py  -> calibration/baseline_drops.txt
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"

import multiprocessing as mp
import time
import zlib

import numpy as np

import calibrate_tensix as ct
import tensix_policy as tp
from tensix_policy import g

WIDTH = {"H100": 14, "B200": 26}


def window_drops(model, ap, bp, k):
    """(lost, vanished) masks (h, w, k) of products in the device's group sums (carry slot excluded)."""
    h, w = ap.shape[0], bp.shape[0]
    lost = np.zeros((h, w, k), bool)
    van = np.zeros((h, w, k), bool)
    if model == "H100":
        local = None
        for at in range(0, k, 32):
            if at % 128 == 0:
                local = np.zeros((h, w), np.int64)
            ps, pe, psig = g.products(ap[:, None, at:at + 32], bp[None, :, at:at + 32])
            cs, ce, csig = g.gfloat_from_f32(local)
            local, inf = g.group_sum(np.concatenate([cs[..., None], ps], -1), np.concatenate([ce[..., None], pe], -1),
                                     np.concatenate([csig[..., None], psig], -1), WIDTH[model], info=True)
            sh, nz, al, sf = inf["shift"][..., 1:], inf["nz"][..., 1:], inf["aligned"][..., 1:], inf["shifted"][..., 1:]
            van[..., at:at + 32] = nz & (al == 0)
            lost[..., at:at + 32] = nz & ((sh >= 32) | ((al << np.clip(sh, 0, 63)) != sf))
    else:
        carry = np.zeros((h, w), np.int64)
        for at in range(0, k, 32):
            ps, pe, psig = g.products(ap[:, None, at:at + 32], bp[None, :, at:at + 32])
            cs, ce, csig = g.gfloat_from_f32(carry)
            carry, inf = g.group_sum(np.concatenate([cs[..., None], ps], -1), np.concatenate([ce[..., None], pe], -1),
                                     np.concatenate([csig[..., None], psig], -1), WIDTH[model], info=True)
            sh, nz, al, sf = inf["shift"][..., 1:], inf["nz"][..., 1:], inf["aligned"][..., 1:], inf["shifted"][..., 1:]
            van[..., at:at + 32] = nz & (al == 0)
            lost[..., at:at + 32] = nz & ((sh >= 32) | ((al << np.clip(sh, 0, 63)) != sf))
    return lost, van


def one(args):
    fam, k, seed = args
    rng = np.random.default_rng([zlib.crc32(fam.encode()), k, 16, 16, seed])
    A, SA = ct.family(fam, rng, 16, k)
    B, SB = ct.family(fam, rng, 16, k)
    noise = g.sample_noise(dict(noise_key_a=rng.bytes(32), noise_key_b=rng.bytes(32)), k, range(16), range(16))
    out = {}
    for p in (tp.H100, tp.B200):
        a = tp.prepare_side(p, A, SA, noise["e_a"], noise["f_a"], k)
        b = tp.prepare_side(p, B, SB, noise["e_b"], noise["f_b"], k)
        name = p.register()
        la = g.lam(name, np.array(a["alpha"])[:, None], a["clean"], np.array(a["l2"])[:, None])
        lb = g.lam(name, np.array(b["alpha"])[:, None], b["clean"], np.array(b["l2"])[:, None])
        if p.model == "H100":
            _, z, m = g.matmul_h100(a["a_prime"], b["a_prime"], policy=True)
            grids, win = tp.grid(z, m[..., None], p.W), 128
        else:
            pol = g.census("B200", dict(a, a_prime=a["a_prime"]), dict(b, a_prime=b["a_prime"]), k)
            grids, win = pol[2]["grids"], k
        _, sk = tp.count_skips(la, lb, grids, win, k, want_mask=True)
        lost, van = window_drops(p.model, a["a_prime"], b["a_prime"], k)
        inv = a["inside"][:, None, :] | b["inside"][None, :, :]
        out[p.name] = dict(lost=lost.mean(), van=van.mean(), van_unskipped=(van & ~sk).mean(), skip=sk.mean(),
                           strip_terms=inv.mean(), strip_van=(van & inv).sum() / max(inv.sum(), 1),
                           strip_lost=(lost & inv).sum() / max(inv.sum(), 1))
    return fam, k, out


def main():
    jobs = [(f, k, s) for k in (1024, 4096) for f in ("tri", "zero", "uniform", "t3", "anchor16", "lanespike")
            for s in range(5)]
    t0 = time.time()
    with mp.get_context("fork").Pool(6) as pool:
        res = pool.map(one, jobs)
    lines = ["H100 / B200 product drops in the device windows (16x16 tiles, 5 seeds each; fractions of all k*h*w products)",
             "lost = product loses bits on alignment; van = product aligned to zero; van&!skip = vanished but not counted by"
             " the census; skip = census-skippable; strip_van / strip_lost = of the products with a strip operand", ""]
    for k in (1024, 4096):
        for fam in ("tri", "zero", "uniform", "t3", "anchor16", "lanespike"):
            for dev in ("H100", "B200"):
                rs = [o[dev] for f, kk, o in res if f == fam and kk == k]
                m = {key: float(np.mean([r[key] for r in rs])) for key in rs[0]}
                lines.append(f"k={k:<5} {fam:<10} {dev}  lost {m['lost']:.4f}  van {m['van']:.5f}  van&!skip {m['van_unskipped']:.5f}"
                             f"  skip {m['skip']:.4f}  strip_terms {m['strip_terms']:.3f}  strip_van {m['strip_van']:.4f}"
                             f"  strip_lost {m['strip_lost']:.3f}")
    lines.append(f"wall {time.time() - t0:.0f}s")
    path = os.path.join(ct.OUT, "baseline_drops.txt")
    open(path, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
