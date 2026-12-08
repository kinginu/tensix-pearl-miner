"""Sweep the generalised jackpot policy over operand families for H100, B200 and Tensix candidates.

Usage: nice -n 10 python calibrate_tensix.py [--quick] [--procs 6] [--only k1024,k4096,k65536,offset]
Writes calibration/raw_<part>.json (one record per instance and parameter set); summarise_tensix.py
turns them into tables.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import multiprocessing as mp
import sys
import time
import zlib

import numpy as np

import tensix_policy as tp
from tensix_policy import g

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "calibration")


# ---------------------------------------------------------------- operand families

def bf16_codes(x):
    """RNE bf16 codes of positive finite float32 values."""
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.int64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def triangular(rng, shape):
    x = rng.integers(0, 1 << 32, size=shape, dtype=np.uint64)
    return ((x & 127).astype(np.int16) + ((x >> 16) & 127).astype(np.int16) - 127).astype(np.int8)


def unit_scales(rows, k):
    return np.full((rows, k // 8), 0x3F80, np.uint16)


def anchor(rng, rows, k, R):
    """shape_v4.py family c: triangular body, one 127 spike per row in column 0 with linf / l2 ~ R."""
    codes = triangular(rng, (rows, k)).astype(np.int16)
    scales = unit_scales(rows, k)
    m2 = float(np.mean(codes.astype(np.float64) ** 2))
    v = R * np.sqrt((k - 1) * m2 / (k - R * R))
    s0 = g.rational_to(g.to_bf16, g.Fraction(v / 127))
    s0v = float(g.bf16_value(s0))
    for i in range(rows):
        codes[i, 0:8] = np.clip(np.round(codes[i, 0:8] / s0v), -127, 127)
        codes[i, 0] = 127
        scales[i, 0] = s0
    return np.clip(codes, -127, 127).astype(np.int8), scales


def heavy_t3(rng, rows, k):
    """Student-t (3 dof) values, prequantised with per-8-block absmax scales (FP10-style)."""
    x = rng.standard_t(3, size=(rows, k)).astype(np.float32)
    amax = np.abs(x).reshape(rows, k // 8, 8).max(-1)
    scales = bf16_codes(amax / 127.0)
    sv = (scales.astype(np.uint32) << 16).view(np.float32)
    codes = np.clip(np.round(x / np.repeat(sv, 8, 1)), -127, 127).astype(np.int8)
    return codes, scales


def lane_spike(rng, rows, k):
    """One same-sign 127 spike per 8-column lane (u % 8 == 0), small triangular body elsewhere."""
    codes = (triangular(rng, (rows, k)).astype(np.int16) // 8)
    codes[:, 0::8] = 127
    return codes.astype(np.int8), unit_scales(rows, k)


def family(name, rng, rows, k):
    if name == "tri":
        return triangular(rng, (rows, k)), unit_scales(rows, k)
    if name == "zero":
        return np.zeros((rows, k), np.int8), unit_scales(rows, k)
    if name == "uniform":
        return rng.integers(-127, 128, size=(rows, k)).astype(np.int8), unit_scales(rows, k)
    if name == "t3":
        return heavy_t3(rng, rows, k)
    if name.startswith("anchor"):
        return anchor(rng, rows, k, int(name[6:]))
    if name == "lanespike":
        return lane_spike(rng, rows, k)
    if name == "t2":
        return block_scaled(rng.standard_t(2, size=(rows, k)))
    if name == "lognormal":
        return block_scaled(rng.choice([-1.0, 1.0], size=(rows, k)) * rng.lognormal(0.0, 1.0, size=(rows, k)))
    if name == "sparse75":  # triangular with 75% exact zeros
        codes = triangular(rng, (rows, k))
        return np.where(rng.random((rows, k)) < 0.75, 0, codes).astype(np.int8), unit_scales(rows, k)
    if name == "scalespread":  # triangular codes, per-8-group scales 2^U{-4..4}
        return triangular(rng, (rows, k)), bf16_codes(2.0 ** rng.integers(-4, 5, size=(rows, k // 8)))
    raise ValueError(name)


def block_scaled(x):
    """Prequantise real values with per-8-block absmax scales (FP10-style)."""
    rows, k = x.shape
    x = x.astype(np.float32)
    amax = np.maximum(np.abs(x).reshape(rows, k // 8, 8).max(-1), 1e-30)
    scales = bf16_codes(amax / 127.0)
    sv = (scales.astype(np.uint32) << 16).view(np.float32)
    return np.clip(np.round(x / np.repeat(sv, 8, 1)), -127, 127).astype(np.int8), scales


FAMILIES = ("tri", "zero", "uniform", "t3", "anchor8", "anchor16", "anchor24", "lanespike")
STRESS = ("t2", "lognormal", "sparse75", "scalespread")
C2_GS = ("0.08", "0.105", "0.12", "0.15")


# ---------------------------------------------------------------- parameter sets

LG2_DELTAS = (-1, 0, 1, 2)
GS = ("0.08", "0.105", "0.15", None)
GS_WIDE = {0: ("0.2",), 1: ("0.2", "0.3"), 2: ("0.2", "0.3", "0.4")}  # coverage scales like g / delta


def param_sets(offsets=(9,)):
    ps = [tp.H100, tp.B200]
    for o in offsets:
        for d in LG2_DELTAS:
            for gs in GS + GS_WIDE.get(d, ()):
                if o != 9 and gs is None:
                    continue
                ps.append(tp.tensix(d, gs, strip_offset=o))
    return ps


# ---------------------------------------------------------------- one instance

def metrics(p, a, b, pol, k):
    chk = {n: bool(ok) for n, ok, _ in pol["checks"]}
    rec = dict(passed=bool(pol["passed"]), first_fail=pol["first_fail"], checks=chk,
               skippable=pol["skippable"], budget=pol["budget"], ratio=pol["skippable"] / pol["budget"],
               cov_min=pol["cov_min"],
               strip_a=float(a["inside"].mean()), strip_b=float(b["inside"].mean()))
    share = []
    srms = []
    for side in (a, b):
        for al, lf, sr in zip(side["alpha"], side["linf"], side["scaled_rms"]):
            share.append(float(g.bf16_value(al)) * float(g.bf16_value(lf)) / 448.0)
            srms.append(float(g.f32_value(sr)))
    rec.update(signal_share=float(np.mean(share)), s_min=float(min(srms)), s_mean=float(np.mean(srms)))
    c = pol["census"]
    if p.model == "TENSIX":
        rep = c["replay"]
        cnt = rep["cnt"]
        live = rep["lost"].size
        inv = a["inside"][:, None, :] | b["inside"][None, :, :]
        van, lost, sk = rep["vanished"], rep["lost"], c["skip_mask"]
        rec.update(frac_lost=float(lost.mean()), frac_vanished=float(van.mean()),
                   step_rounded=cnt["step_rounded"] / cnt["steps"], lane_rounded=cnt["lane_rounded"] / cnt["lane_terms"],
                   dst_rounded=cnt["dst_rounded"] / cnt["steps"], result_rounded=cnt["result_rounded"] / cnt["steps"],
                   cell_mismatch=cnt["cell_mismatch"] / cnt["cells"],
                   vanished_skipped=float((van & sk).sum() / max(van.sum(), 1)),
                   vanished_unskipped_frac=float((van & ~sk).sum() / live),
                   strip_terms=float(inv.mean()),
                   strip_vanish=float((van & inv).sum() / max(inv.sum(), 1)),
                   strip_lost=float((lost & inv).sum() / max(inv.sum(), 1)),
                   variants={kk: v / pol["budget"] for kk, v in c["variants"].items()})
    else:
        rec["cell_mismatch"] = exact_mismatch(a["a_prime"], b["a_prime"], pol["acc"])
    return rec


def exact_mismatch(ap, bp, acc):
    _, ma, qa = g.e4m3_fields(ap)
    _, mb, qb = g.e4m3_fields(bp)
    sa = (ap.astype(np.int64) >> 7) & 1
    sb = (bp.astype(np.int64) >> 7) & 1
    h, w = ap.shape[0], bp.shape[0]
    ex = np.zeros((h, w), np.int64)
    for c0 in range(0, ap.shape[1], 1024):
        sl = slice(c0, c0 + 1024)
        pm_ = (ma[:, None, sl] * mb[None, :, sl]) << (qa[:, None, sl] + qb[None, :, sl] - 2)
        ex += np.where((sa[:, None, sl] ^ sb[None, :, sl]) != 0, -pm_, pm_).sum(-1)
    bits = np.array([[g.to_f32(int(v < 0), abs(int(v)), -18) if v else 0 for v in r] for r in ex], np.int64)
    return float((np.asarray(acc, np.int64) != bits).mean())


def run_instance(args):
    fam, k, shape, seed, pnames = args
    t0 = time.time()
    h, w = shape
    rng = np.random.default_rng([zlib.crc32(fam.encode()), k, h, w, seed])
    A, SA = family(fam, rng, h, k)
    B, SB = family(fam, rng, w, k)
    tr = dict(noise_key_a=rng.bytes(32), noise_key_b=rng.bytes(32))
    noise = g.sample_noise(tr, k, range(h), range(w))
    params = [p for p in ALL_PARAMS if p.name in pnames]
    out = []
    nprod, mixc = {}, {}
    for p in params:
        key_n = p.model
        if key_n not in nprod:
            nprod[key_n] = (tp.noise_product(p, noise["e_a"], noise["f_a"]), tp.noise_product(p, noise["e_b"], noise["f_b"]))
        key_m = (p.model, p.lg2_delta)
        rec = dict(family=fam, k=k, shape=f"{h}x{w}", seed=seed, param=p.name, model=p.model,
                   lg2_delta=p.lg2_delta, g=None if p.g is None else p.g[0], W=p.W, window=p.window,
                   offset=p.strip_offset)
        try:
            if key_m not in mixc:
                sides = []
                for ints, sc, nz in ((A, SA, nprod[key_n][0]), (B, SB, nprod[key_n][1])):
                    norms = g.exact_norms(ints, sc, k)
                    sides.append(tp.mixed_values(p, ints, sc, norms, nz))
                mixc[key_m] = sides
            a = tp.prepare_side(p, A, SA, None, None, k, mx=mixc[key_m][0])
            b = tp.prepare_side(p, B, SB, None, None, k, mx=mixc[key_m][1])
            pol = tp.policy(p, a, b, k, diag=True)
            rec.update(metrics(p, a, b, pol, k))
        except g.Reject as e:
            rec.update(passed=False, first_fail="error", error=str(e))
        out.append(rec)
    return out, time.time() - t0


def cand2(gs, o=9):
    return tp.tensix(0, gs, window="lane_anchor", strip_offset=o)


CAND1 = tp.tensix(1, "0.2")
ALL_PARAMS = param_sets(offsets=(9, 6, 4)) + [cand2(gs, o) for gs in C2_GS for o in (9, 6, 4)]


def plan(part, quick):
    n = 3 if quick else 20
    base = [p.name for p in param_sets()]
    jobs = []
    if part in ("k1024", "k4096"):
        k = int(part[1:])
        shapes = ((16, 16), (4, 64)) if k == 1024 else ((16, 16),)
        if k == 4096:  # drops settings that fail at k=1024 on every honest family
            base = [tp.H100.name, tp.B200.name] + [tp.tensix(d, gs).name for d, gs in (
                (-1, "0.105"), (0, "0.105"), (0, "0.15"), (0, "0.2"), (0, None), (1, "0.105"), (1, "0.15"),
                (1, "0.2"), (1, "0.3"), (1, None), (2, "0.3"), (2, "0.4"), (2, None))]
        for fam in FAMILIES:
            for shape in shapes:
                for s in range(n):
                    jobs.append((fam, k, shape, s, base))
    elif part == "k65536":
        sel = [tp.H100.name, tp.B200.name] + [tp.tensix(d, gs).name for d, gs in
                                              ((0, "0.105"), (0, None), (1, "0.15"), (1, "0.2"), (1, None), (2, "0.3"))]
        for fam in ("tri", "zero", "t3", "anchor16"):
            for s in range(1 if quick else 3):
                jobs.append((fam, 65536, (16, 16), s, sel))
    elif part in ("c2_k1024", "c2_k4096"):
        k = int(part[4:])
        sel = [cand2(gs).name for gs in C2_GS]
        for fam in FAMILIES:
            for shape in (((16, 16), (4, 64)) if k == 1024 else ((16, 16),)):
                for s in range(n):
                    jobs.append((fam, k, shape, s, sel))
    elif part == "c2_k65536":
        for fam in ("tri", "zero", "t3", "anchor16"):
            for s in range(1 if quick else 3):
                jobs.append((fam, 65536, (16, 16), s, [cand2("0.105").name, cand2("0.12").name]))
    elif part == "c2_offset":
        sel = [cand2(gs, o).name for gs in ("0.105", "0.12") for o in (9, 6, 4)]
        for fam in ("tri", "zero", "t3", "anchor16"):
            for s in range(2 if quick else 10):
                jobs.append((fam, 4096, (16, 16), s, sel))
    elif part == "stress":
        sel = [tp.H100.name, CAND1.name] + [cand2(gs).name for gs in ("0.105", "0.12")]
        for fam in STRESS:
            for s in range(n):
                jobs.append((fam, 4096, (16, 16), s, sel))
    elif part == "offset":
        sel = [tp.tensix(d, gs, strip_offset=o).name for o in (9, 6, 4) for d, gs in
               ((0, "0.105"), (1, "0.15"), (1, "0.2"), (2, "0.3"))]
        for fam in ("tri", "zero", "t3", "anchor16"):
            for s in range(2 if quick else 10):
                jobs.append((fam, 4096, (16, 16), s, sel))
    return jobs


def main():
    quick = "--quick" in sys.argv
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 6
    parts = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else \
        ["k1024", "k4096", "offset", "k65536"]
    os.makedirs(OUT, exist_ok=True)
    for part in parts:
        jobs = plan(part, quick)
        t0 = time.time()
        recs, secs = [], []
        with mp.get_context("fork").Pool(procs) as pool:
            for i, (r, dt) in enumerate(pool.imap_unordered(run_instance, jobs, chunksize=1)):
                recs.extend(r)
                secs.append(dt)
                if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                    print(f"{part}: {i + 1}/{len(jobs)} instances, {time.time() - t0:.0f}s", flush=True)
        path = os.path.join(OUT, f"raw_{part}{'_quick' if quick else ''}.json")
        with open(path, "w") as fh:
            json.dump(dict(part=part, instances=len(jobs), wall_s=time.time() - t0, cpu_s=sum(secs), records=recs), fh)
        print(f"{part}: wrote {path} ({len(recs)} records, wall {time.time() - t0:.0f}s, cpu {sum(secs):.0f}s)")


if __name__ == "__main__":
    main()
