"""Tasks 2-4: every scheme through the FPU model end to end (FP32 Dst with the 2^23 + 2^22 bias over all chunks).

usage: model_eval.py SCHEME [--seed 1] [--m 256] [--n 256] [--chunks 32]
Prints one 'eval,' line plus lane diagnostics. Exactness = every (chunk, i, j) value equal to the int64 reference.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import common as cm
import fpu_model as fm

R = cm.R
BIAS = 2.0**23 + 2.0**22


def subset(g, m, n):
    g = dict(g)
    g.update(Ap=g["Ap"][:m], Bp=g["Bp"][:, :n], AL=g["AL"][:m], BR=g["BR"][:, :n], C=g["C"][:, :m, :n], m=m, n=n)
    return g


def components(pb_chunk):
    par = list(range(R))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in pb_chunk:
        par[f(a)] = f(b)
    return [f(x) for x in range(R)]


def dropcols(g, c, base="pcm"):
    """Drops the columns of one root row per connected component (sum of Y over a component is 0) and shifts
    the B side of the component's other rows by -BR[root]; values become 6-bit differences."""
    ch = cm.SCHEMES[base](g, c)
    comp = components(g["pb"][c * R:(c + 1) * R])
    ncols = np.bincount(ch.rows[ch.rows >= 0], minlength=R)
    root = {}
    for b in range(R):
        if ncols[b] and (comp[b] not in root or ncols[b] > ncols[root[comp[b]]]):
            root[comp[b]] = b
    A, B = ch.A.copy(), ch.B.copy()
    removed = 0
    for col, b in enumerate(ch.rows):
        if b < 0:
            continue
        r = root[comp[b]]
        if b == r:
            A[:, col] = 0
            B[col] = 0
            removed += 1
        else:
            B[col] = g["BR"][b] - g["BR"][r]
    out = cm.Chunk(A, B, f"dropcols_{base}")
    out.removed = removed
    return out


def no32(g, c):
    """Synthetic control: cap 2 with every -32 in BR replaced by -31 (reference = product of the operands)."""
    return cm.scheme_cap(g, c, 2, BR=np.where(g["BR"] == -32, -31, g["BR"]))


# name -> (builder, phases, swap). swap: the A-side values go to SrcA (output transposed).
EVALS = {
    "baseline_hifi2": ("baseline", [0, 1], False),
    "baseline_lofi": ("baseline", [0], False),
    "cap1": ("cap1", [0], False),
    "cap2": ("cap2", [0], False),
    "cap2_class": ("cap2_class", [0], False),
    "cap2_shift": ("cap2_shift", [0], False),
    "cap2_hifi2": ("cap2", [0, 1], False),
    "cap2_no32": (no32, [0], False),
    "uncapped": ("uncapped", [0], False),
    "pcm": ("pcm", [0], False),
    "pcm_ee": ("pcm_ee", [0], False),
    "twin": ("twin", [0], False),
    "swap_cap2_lofi": ("cap2", [0], True),
    "swap_cap4_hifi2": (lambda g, c: cm.scheme_cap(g, c, 4), [0, 1], True),
    "dropcols_pcm_lofi": (dropcols, [0], False),
    "dropcols_pcm_hifi2": (dropcols, [0, 1], False),
}


def bfp8_ok(A):
    """A-side rows in 16-blocks: each value a multiple of 2^(emax - 6) of its block (bfp8 7-bit magnitude)."""
    m, L = A.shape
    x = np.abs(A).reshape(m, L // 16, 16)
    mx = x.max(axis=2)
    emax = np.where(mx > 0, np.frexp(np.maximum(mx, 1).astype(float))[1] - 1, 0)
    unit = np.left_shift(1, np.maximum(emax - 6, 0))
    return int(np.count_nonzero(x % unit[..., None]))


def run(name, seed, m, n, nch):
    builder, phases, swap = EVALS[name]
    g = subset(cm.golden(seed), m, n)
    st = fm.Stats()
    dst = None
    ref = None
    bad_elems = 0
    bad_final = 0
    Ls, trunc_a, trunc_b, bfp8_bad = [], 0, 0, 0
    first_bad = None
    lim_a, lim_b = (5, 7) if phases == [0] else (8, 7)
    t0 = time.time()
    for c in range(nch):
        ch = builder(g, c) if callable(builder) else cm.SCHEMES[builder](g, c)
        Aside, Bside = (ch.B.T, ch.A.T) if swap else (ch.A, ch.B)
        Ls.append(Aside.shape[1])
        trunc_b += int(np.count_nonzero((fm.sigbits(Aside) > lim_b) & (Aside != 0)))
        trunc_a += int(np.count_nonzero((fm.sigbits(Bside) > lim_a) & (Bside != 0)))
        bfp8_bad += bfp8_ok(Aside)
        if dst is None:
            dst = np.full((Aside.shape[0], Bside.shape[1]), fm.f32_bits(BIAS), np.int64)
            ref = np.zeros(dst.shape, np.int64)
        ref = ref + Aside @ Bside
        if not callable(builder) or builder is dropcols:
            exp_c = g["C"][c].T if swap else g["C"][c]
            assert np.array_equal(ref, exp_c), "identity broken"
        dst, _ = fm.matmul_model(Aside, Bside, phases, dst, [], st if phases == [0] else None)
        val = fm.bits_to_f64(dst) - BIAS
        wrong = val != ref
        bad_elems += int(wrong.sum())
        if wrong.any() and first_bad is None:
            i, j = np.argwhere(wrong)[0]
            first_bad = (c, int(i), int(j), float(val[i, j]), int(ref[i, j]))
        if c == nch - 1:
            bad_final = int(wrong.sum())
    L = np.asarray(Ls)
    groups = L / 16
    issues = groups * 8 * len(phases)
    res = dict(scheme=name, seed=seed, m=m, n=n, chunks=nch, phases=len(phases), elements=int(m * n * nch),
               mismatches=bad_elems, final_mismatches=bad_final, exact=bad_elems == 0,
               L_mean=float(L.mean()), L_max=int(L.max()), issues_mean=float(issues.mean()), issues_max=int(issues.max()),
               lanes=st.lanes, bad_lanes=st.bad_lanes, bad_lanes_with_m32_x_ge64=st.bad_explained,
               bad_lanes_by_E={str(k): v for k, v in sorted(st.bad_by_E.items())},
               srca_operands_too_wide=trunc_a, srcb_operands_too_wide=trunc_b, bfp8_unrepresentable=bfp8_bad,
               first_bad=first_bad, secs=round(time.time() - t0, 1))
    print("eval," + json.dumps(res))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scheme")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--chunks", type=int, default=32)
    a = ap.parse_args()
    run(a.scheme, a.seed, a.m, a.n, a.chunks)
