"""Matrix-unit arithmetic model (MVMUL into an FP32 Dst), ported from the ISA functional model
(tt-isa-documentation, WormholeB0/TensixTile/TensixCoprocessor/MatrixUnitArithmetic.md, LaneSumOfProducts and
LanePairResult). Operands are integers that must be exactly representable in BF16 (checked).

Two implementations: a scalar line-by-line port (reference) and a numpy-vectorised one used for whole matrices.
`selftest()` checks they agree bit for bit and reproduces the silicon facts measured by the exact-matmul probe.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# operand encoding
# ---------------------------------------------------------------------------


def encode(x: np.ndarray):
    """Integer array -> (sign, biased exp, 10-bit mantissa field, zero). Asserts BF16 representability."""
    x = np.asarray(x, dtype=np.int64)
    mag = np.abs(x)
    zero = mag == 0
    e = np.where(zero, 0, np.frexp(np.where(zero, 1, mag).astype(np.float64))[1] - 1).astype(np.int64)
    frac = mag - np.where(zero, 0, np.left_shift(1, e))
    # 7 stored mantissa bits: frac * 2^(7 - e), exact only if the dropped bits are zero
    sh = 7 - e
    man7 = np.where(sh >= 0, np.left_shift(frac, np.maximum(sh, 0)), np.right_shift(frac, np.maximum(-sh, 0)))
    lost = np.where(sh >= 0, 0, frac & (np.left_shift(1, np.maximum(-sh, 0)) - 1))
    if np.any(lost != 0):
        raise ValueError("operand not representable in BF16")
    sign = (x < 0).astype(np.int64)
    exp = np.where(zero, 0, e + 127)
    return sign, exp, man7 << 3, zero


def srca_bits(man, ph):
    return ((man >> 1) & 0x1F) if ph & 1 else (0x10 | (man >> 6))


def srcb_bits(man, ph):
    return ((man & 0xF) << 3) if ph & 2 else (0x40 | (man >> 4))


# ---------------------------------------------------------------------------
# scalar reference port
# ---------------------------------------------------------------------------


def _lane_scalar(a, b, ph):
    """a, b: lists of 8 (sign, exp, man, zero) for SrcA and SrcB. Returns (Exp, Sum)."""
    es = [0 if (x[3] or y[3]) else x[1] + y[1] for x, y in zip(a, b)]
    mx = max(es)
    s = 0
    for x, y, e in zip(a, b, es):
        p = 0 if (x[3] or y[3]) else srca_bits(x[2], ph) * srcb_bits(y[2], ph)
        sh = mx - e
        al = 0 if sh >= 16 else (((p << 1) >> sh) + 1) >> 1
        s += -al if x[0] != y[0] else al
    adj = (5 if ph & 1 else 0) + (7 if ph & 2 else 0)
    ex = (mx - 127 - adj) & 0x3FF
    if ex == 0 or ex >= 512:
        return 0, 0
    return ex, s


def _shift_round(x, n):
    if n == 0:
        return x
    if n >= 63:
        return 0
    return (x + (1 << (n - 1))) >> n


def _pair_scalar(r0, r1, dbits):
    ds, de, dm = dbits >> 31, (dbits >> 23) & 0xFF, dbits & 0x7FFFFF
    dz = de == 0
    dman = 0 if dz else 0x800000 | dm
    dsign = 0 if dz else ds
    ex = max(r0[0], r1[0], de)
    acc = _shift_round(r0[1] << 13, min(ex - r0[0], 31)) + _shift_round(r1[1] << 13, min(ex - r1[0], 31))
    dt = _shift_round(dman, min(ex - de, 31))
    acc += -dt if dsign else dt
    sign = acc < 0
    mag = -acc if sign else acc
    if ex == 0 or mag == 0:
        return 0
    top = mag.bit_length() - 1
    rexp = ex + top - 23
    norm = mag << (28 - top)
    rnd = (norm >> 5) + ((norm >> 4) & 1)
    if rnd >> 24:
        rnd >>= 1
        rexp += 1
    man = rnd & 0x7FFFFF
    if rexp <= 0:
        return 0
    if rexp >= 255:
        return (int(sign) << 31) | (255 << 23)
    return (int(sign) << 31) | (rexp << 23) | man


def mvmul_scalar(dbits, acol, brow, ph):
    """One output datum: acol = 16 SrcA ints (B side), brow = 16 SrcB ints (A side)."""
    ea = [tuple(int(v) for v in t) for t in zip(*encode(np.array(acol)))]
    eb = [tuple(int(v) for v in t) for t in zip(*encode(np.array(brow)))]
    r0 = _lane_scalar(ea[:8], eb[:8], ph)
    r1 = _lane_scalar(ea[8:], eb[8:], ph)
    return _pair_scalar(r0, r1, dbits)


# ---------------------------------------------------------------------------
# vectorised model
# ---------------------------------------------------------------------------


def f32_bits(v: float) -> int:
    return int(np.array([v], np.float32).view(np.uint32)[0])


def bits_to_f64(bits: np.ndarray) -> np.ndarray:
    return bits.astype(np.uint32).view(np.float32).astype(np.float64)


def _shift_round_v(x, n):
    n = np.minimum(n, 62)
    half = np.where(n > 0, np.left_shift(np.int64(1), np.maximum(n - 1, 0)), 0)
    return np.where(n == 0, x, np.right_shift(x + half, n))


def _lane_v(Aenc, Benc, ph):
    """Aenc: SrcA fields, each (1, n, 8); Benc: SrcB fields, each (m, 1, 8). Returns Exp (m, n), Sum (m, n)."""
    sa, ea, ma, za = Aenc
    sb, eb, mb, zb = Benc
    z = za | zb
    es = np.where(z, 0, ea + eb)
    mx = es.max(axis=2)
    p = np.where(z, 0, srca_bits(ma, ph) * srcb_bits(mb, ph))
    sh = mx[..., None] - es
    al = np.where(sh >= 16, 0, (np.right_shift(p << 1, np.minimum(sh, 62)) + 1) >> 1)
    s = np.where(sa != sb, -al, al).sum(axis=2)
    adj = (5 if ph & 1 else 0) + (7 if ph & 2 else 0)
    ex = (mx - 127 - adj) & 0x3FF
    under = (ex == 0) | (ex >= 512)
    return np.where(under, 0, ex), np.where(under, 0, s), mx


def _pair_v(r0, r1, dbits):
    dbits = dbits.astype(np.int64)
    ds, de, dm = (dbits >> 31) & 1, (dbits >> 23) & 0xFF, dbits & 0x7FFFFF
    dz = de == 0
    dman = np.where(dz, 0, 0x800000 | dm)
    dsign = np.where(dz, 0, ds)
    ex = np.maximum(np.maximum(r0[0], r1[0]), de)
    acc = _shift_round_v(r0[1] << 13, np.minimum(ex - r0[0], 31)) + _shift_round_v(r1[1] << 13, np.minimum(ex - r1[0], 31))
    dt = _shift_round_v(dman, np.minimum(ex - de, 31))
    acc = acc + np.where(dsign == 1, -dt, dt)
    sign = acc < 0
    mag = np.abs(acc)
    nz = (ex != 0) & (mag != 0)
    top = np.frexp(np.where(nz, mag, 1).astype(np.float64))[1] - 1
    rexp = ex + top - 23
    norm = np.left_shift(mag, np.maximum(28 - top, 0))
    rnd = (norm >> 5) + ((norm >> 4) & 1)
    up = (rnd >> 24) != 0
    rnd = np.where(up, rnd >> 1, rnd)
    rexp = rexp + up
    man = rnd & 0x7FFFFF
    out = (sign.astype(np.int64) << 31) | (rexp << 23) | man
    out = np.where(rexp >= 255, (sign.astype(np.int64) << 31) | (255 << 23), out)
    out = np.where(~nz | (rexp <= 0), 0, out)
    return out.astype(np.int64)


class Stats:
    """Lane-level diagnostics collected while running the model."""

    def __init__(self):
        self.lanes = 0
        self.bad_lanes = 0
        self.bad_by_E = {}  # E (max exponent sum, unbiased) of the inexact lanes
        self.bad_explained = 0  # inexact lanes with a (-32 on SrcA, |SrcB| >= 64) product


def matmul_model(Aside, Bside, phases, dst0_bits, snaps, stats: Stats | None = None, rows=None):
    """Dst (m x n fp32 bits) after accumulating Aside (m x L, SrcB) . Bside (L x n, SrcA) in groups of 16,
    issuing every phase of a group before the next group. snaps: inner positions after which Dst is recorded."""
    m, L = Aside.shape
    n = Bside.shape[1]
    assert L % 16 == 0 and Bside.shape[0] == L
    ae = encode(Aside)
    be = encode(Bside)
    dst = np.full((m, n), dst0_bits, np.int64) if np.isscalar(dst0_bits) else dst0_bits.copy()
    out = []
    snaps = set(snaps)
    for k0 in range(0, L, 16):
        lanes = []
        for h in (0, 8):
            sl = slice(k0 + h, k0 + h + 8)
            Benc = tuple(f[:, sl][:, None, :] for f in ae)  # SrcB = A side, (m, 1, 8)
            Aenc = tuple(f[sl, :].T[None, :, :] for f in be)  # SrcA = B side, (1, n, 8)
            lanes.append((Aenc, Benc, Aside[:, sl], Bside[sl, :]))
        for ph in phases:
            r = []
            for Aenc, Benc, av, bv in lanes:
                ex, s, mx = _lane_v(Aenc, Benc, ph)
                r.append((ex, s))
                if stats is not None and ph == phases[0]:
                    _diag(stats, Aenc, Benc, av, bv, ex, s, mx, phases)
            dst = _pair_v(r[0], r[1], dst)
        if k0 + 16 in snaps:
            out.append(dst.copy())
    return dst, out


def _diag(stats, Aenc, Benc, av, bv, ex, s, mx, phases):
    """Checks one lane position over all (i, j) for exactness of the first phase (LoFi diagnostics)."""
    if phases != [0]:
        return
    prod = av[:, None, :] * bv.T[None, :, :]  # exact integer products (m, n, 8)
    exact = prod.sum(axis=2)
    nz = mx > 0
    E = np.where(nz, mx - 254, 0)
    # lane value = s * 2^(E - 10)
    lhs = np.where(E >= 10, s * np.left_shift(np.int64(1), np.maximum(E - 10, 0)), s)
    rhs = np.where(E >= 10, exact, exact * np.left_shift(np.int64(1), np.maximum(10 - E, 0)))
    bad = nz & (lhs != rhs)
    stats.lanes += int(nz.sum())
    nb = int(bad.sum())
    stats.bad_lanes += nb
    if nb:
        for e_val, cnt in zip(*np.unique(E[bad], return_counts=True)):
            stats.bad_by_E[int(e_val)] = stats.bad_by_E.get(int(e_val), 0) + int(cnt)
        cond = ((bv.T[None, :, :] == -32) & (np.abs(av[:, None, :]) >= 64)).any(axis=2)
        stats.bad_explained += int((bad & cond).sum())


def sigbits(x):
    x = np.abs(np.asarray(x, np.int64))
    x = np.where(x == 0, 1, x)
    tz = np.frexp((x & -x).astype(np.float64))[1] - 1
    top = np.frexp(x.astype(np.float64))[1] - 1
    return top - tz + 1


# ---------------------------------------------------------------------------
# self-test: scalar vs vectorised, and the silicon facts measured by the exact-matmul probe
# ---------------------------------------------------------------------------


def dot_model(a_side, b_side, phases, dst0=0.0):
    """Single output: sum_k a_side[k] * b_side[k], A side on SrcB. K multiple of 16. Returns the fp32 value."""
    A = np.asarray(a_side, np.int64)[None, :]
    B = np.asarray(b_side, np.int64)[:, None]
    d, _ = matmul_model(A, B, phases, f32_bits(dst0), [])
    return float(bits_to_f64(d)[0, 0])


def selftest(seed=1, verbose=True):
    rng = np.random.default_rng(seed)
    # scalar vs vectorised, random 16-groups over a spread of ranges and phases
    nchk = 0
    for trial in range(300):
        ra, rb = rng.choice([31, 32, 63, 127]), rng.choice([31, 63, 126, 127])
        a = rng.integers(-ra, ra + 1, 16)
        b = rng.integers(-rb, rb + 1, 16)
        ph = int(rng.choice([0, 1, 2, 3]))
        d0 = float(rng.choice([0.0, 12582912.0, -1000.0, 5.0]))
        ref = mvmul_scalar(f32_bits(d0), b.tolist(), a.tolist(), ph)
        vec, _ = matmul_model(a[None, :], b[:, None], [ph], f32_bits(d0), [])
        assert int(vec[0, 0]) == ref, (trial, a, b, ph, d0, int(vec[0, 0]), ref)
        nchk += 1
    facts = []

    def frac_bad(ra, rb, phases, K=1024, n=40, pattern="rand"):
        bad = 0
        for _ in range(n):
            if pattern == "rand":
                a = rng.integers(-ra, ra + 1, K)
                b = rng.integers(-rb, rb + 1, K)
            elif pattern == "alt":  # 63 next to 1 along K
                a = np.where(np.arange(K) % 2, 1, ra) * rng.choice([-1, 1], K)
                b = np.where(np.arange(K) % 2, 1, rb) * rng.choice([-1, 1], K)
            elif pattern == "mixed":
                a = rng.choice([-ra, ra], K)
                b = rng.choice([-rb, rb], K)
            ex = int((a * b).sum())
            r = dot_model(a, b, phases)
            bad += r != ex
        return bad, n

    for name, args, expect_exact in [
        ("HiFi2 [-63,63]", (63, 63, [0, 1]), True),
        ("HiFi2 [-127,127]", (127, 127, [0, 1]), False),
        ("HiFi4 [-127,127]", (127, 127, [0, 1, 2, 3]), False),
        ("LoFi [-63,63]", (63, 63, [0]), False),
        ("LoFi SrcB<=127, SrcA<=31", (127, 31, [0]), True),
        ("HiFi2 63 next to 1", (63, 63, [0, 1], 1024, 20, "alt"), True),
        ("HiFi2 all +-127", (127, 127, [0, 1], 1024, 20, "mixed"), True),
    ]:
        bad, n = frac_bad(*args)
        ok = (bad == 0) == expect_exact
        facts.append((name, bad, n, expect_exact, ok))
    # HiFi4 [-127,127] identical to HiFi2 (same data)
    a = rng.integers(-127, 128, 2048)
    b = rng.integers(-127, 128, 2048)
    same = dot_model(a, b, [0, 1]) == dot_model(a, b, [0, 1, 2, 3])
    facts.append(("HiFi4 == HiFi2 on [-127,127]", int(not same), 1, True, same))
    if verbose:
        print(f"scalar vs vectorised: {nchk} random 16-groups bit-identical")
        for name, bad, n, ee, ok in facts:
            print(f"  {name:32s} inexact {bad}/{n}  silicon says {'exact' if ee else 'inexact'}  -> {'agree' if ok else 'DISAGREE'}")
    return all(f[4] for f in facts)


if __name__ == "__main__":
    ok = selftest()
    print("model selftest", "PASS" if ok else "FAIL")
