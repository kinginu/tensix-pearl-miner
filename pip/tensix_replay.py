"""Bit-exact CPU replay of the Tensix matrix unit for Pearl V4 FP8 (E4M3) operands.

Device model: each E4M3 byte is loaded as a BF16 datum into SrcA/SrcB, and MVMUL with fidelity phase 0 (LoFi),
FP32 Dst and stochastic rounding off accumulates 16 products per step. The step is a literal port of
LaneSumOfProducts / LanePairResult in tt-isa-documentation MatrixUnitArithmetic.md (Blackhole, Fp32, Exp8,
SumOfProducts), cross-checked against ttsim's mvmul (see ttsim_check/).

Operand roles: output cell (i, j) of C = A . B^T (A: h x k, B: w x k, as upstream) is MVMUL output (i, j), so row i
of A is SrcB and row j of B is SrcA. For E4M3 operands the roles are interchangeable (tested exhaustively).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REJECTED_BYTES = (0x7F, 0xFF)  # E4M3 NaN encodings; Pearl's quantiser saturates at 0x7E / 0xFE


class RejectedOperand(ValueError):
    pass


# ---------------------------------------------------------------------------
# E4M3 -> BF16 -> Src operand
# ---------------------------------------------------------------------------


def e4m3_to_bf16(byte: int) -> int:
    """Exact BF16 bit pattern of an E4M3 byte; subnormals are normalised, +-0 keep their sign bit."""
    byte = int(byte)
    if byte & 0x7F == 0x7F:
        raise RejectedOperand(f"E4M3 byte {byte:#04x} is NaN")
    s, e, m = byte >> 7, (byte >> 3) & 0xF, byte & 7
    if e:
        return (s << 15) | ((e + 120) << 7) | (m << 4)
    if m == 0:
        return s << 15
    p = m.bit_length() - 1
    return (s << 15) | ((118 + p) << 7) | ((m - (1 << p)) << (7 - p))


@dataclass(frozen=True)
class Operand:
    """A Src datum: Sign(1), Exp(8), Man(10); zero exactly when Exp == 0."""

    sign: int
    exp: int
    man: int

    @property
    def zero(self) -> bool:
        return self.exp == 0


def bf16_operand(bf16: int) -> Operand:
    return Operand(bf16 >> 15, (bf16 >> 7) & 0xFF, (bf16 & 0x7F) << 3)


def e4m3_operand(byte: int) -> Operand:
    return bf16_operand(e4m3_to_bf16(byte))


def srca_multiplier_bits(a: Operand) -> int:
    return 0x10 | (a.man >> 6)  # phase 0: implicit 1, mantissa bits 9..6


def srcb_multiplier_bits(b: Operand) -> int:
    return 0x40 | (b.man >> 4)  # phase 0: implicit 1, mantissa bits 9..4


# ---------------------------------------------------------------------------
# scalar reference (literal port)
# ---------------------------------------------------------------------------


def lane_sum_of_products(a: list[Operand], b: list[Operand]) -> tuple[int, int]:
    """One lane of 8 products, SrcA operands a, SrcB operands b. Returns (Exp, Sum): Sum has 10 fractional bits
    and is scaled by 2**(Exp - 127)."""
    exp_sum = [0 if (x.zero or y.zero) else x.exp + y.exp for x, y in zip(a, b)]
    max_exp_sum = max(exp_sum)
    total = 0
    for x, y, e in zip(a, b, exp_sum):
        product = 0 if (x.zero or y.zero) else srca_multiplier_bits(x) * srcb_multiplier_bits(y)
        shift = max_exp_sum - e
        aligned = 0 if shift >= 16 else (((product << 1) >> shift) + 1) >> 1
        total += -aligned if x.sign != y.sign else aligned
    exp = (max_exp_sum - 127) & 0x3FF
    if exp == 0 or exp >= 512:
        return 0, 0
    return exp, total


def shift_round(x: int, n: int) -> int:
    """x / 2**n rounded to nearest, ties towards positive infinity."""
    if n == 0:
        return x
    if n >= 63:
        return 0
    return (x + (1 << (n - 1))) >> n


def lane_pair_result(r0: tuple[int, int], r1: tuple[int, int], dst_bits: int) -> int:
    """Combine two lane sums with the FP32 Dst datum; returns the new FP32 bit pattern."""
    d_sign, d_exp, d_man = dst_bits >> 31, (dst_bits >> 23) & 0xFF, dst_bits & 0x7FFFFF
    dst_zero = d_exp == 0
    dst_sign = 0 if dst_zero else d_sign
    dst_man = 0 if dst_zero else 0x800000 | d_man

    exp = max(r0[0], r1[0], d_exp)
    acc = shift_round(r0[1] << 13, min(exp - r0[0], 31))
    acc += shift_round(r1[1] << 13, min(exp - r1[0], 31))
    dst_term = shift_round(dst_man, min(exp - d_exp, 31))
    acc += -dst_term if dst_sign else dst_term

    sign = 1 if acc < 0 else 0
    mag = -acc if sign else acc
    if exp == 0 or mag == 0:
        return 0
    top = mag.bit_length() - 1
    result_exp = exp + top - 23
    normalized = mag << (28 - top)
    rounded = (normalized >> 5) + ((normalized >> 4) & 1)
    if rounded >> 24:
        rounded >>= 1
        result_exp += 1
    man = rounded & 0x7FFFFF
    if result_exp <= 0:
        return 0
    if result_exp >= 255:
        return (sign << 31) | (255 << 23)
    return (sign << 31) | (result_exp << 23) | man


def mvmul_step_src(acc_bits: int, srca: list[Operand], srcb: list[Operand]) -> int:
    """One MVMUL output datum from 16 SrcA and 16 SrcB operands (products 0-7 in lane r0, 8-15 in r1)."""
    r0 = lane_sum_of_products(srca[:8], srcb[:8])
    r1 = lane_sum_of_products(srca[8:], srcb[8:])
    return lane_pair_result(r0, r1, int(acc_bits))


def mvmul_step(acc_bits: int, a16, b16) -> int:
    """One step on E4M3 bytes: a16 (row of A) on SrcB, b16 (row of B) on SrcA."""
    assert len(a16) == 16 and len(b16) == 16
    return mvmul_step_src(acc_bits, [e4m3_operand(x) for x in b16], [e4m3_operand(x) for x in a16])


def matmul_tensix(a_bytes, b_bytes) -> int:
    """FP32 bits of one output cell: acc = +0, then one step per 16 products in order."""
    k = len(a_bytes)
    assert len(b_bytes) == k and k % 32 == 0, "k must be a multiple of 32"
    acc = 0
    for g in range(0, k, 16):
        acc = mvmul_step(acc, a_bytes[g:g + 16], b_bytes[g:g + 16])
    return acc


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------


def step_diagnostics(acc_bits: int, a16, b16) -> dict:
    """Everything the step does, per lane and per product. Exponent sums are unbiased (Ea + Eb, value =
    significand * 2**E); s is the alignment shift of a product within its lane (None for a zero product)."""
    srca = [e4m3_operand(x) for x in b16]
    srcb = [e4m3_operand(x) for x in a16]
    lanes, products = [], []
    for lane in range(2):
        a, b = srca[8 * lane:8 * lane + 8], srcb[8 * lane:8 * lane + 8]
        es = [None if (x.zero or y.zero) else x.exp + y.exp for x, y in zip(a, b)]
        live = [e for e in es if e is not None]
        mx = max(live) if live else None
        for x, y, e in zip(a, b, es):
            if e is None:
                products.append(dict(s=None, product=0, aligned=0, lost=False, vanished=False))
                continue
            p = srca_multiplier_bits(x) * srcb_multiplier_bits(y)
            s = mx - e
            al = 0 if s >= 16 else (((p << 1) >> s) + 1) >> 1
            exact = s < 16 and (al << s) == p
            products.append(dict(s=s, product=p, aligned=al, lost=not exact, vanished=al == 0))
        exp, total = lane_sum_of_products(a, b)
        lanes.append(dict(max_exp_sum=None if mx is None else mx - 254, exp=exp, sum=total))
    d_exp = (acc_bits >> 23) & 0xFF
    common = max(lanes[0]["exp"], lanes[1]["exp"], d_exp)
    lane_term_lost = [((l["sum"] << 13) & ((1 << min(common - l["exp"], 31)) - 1)) != 0 for l in lanes]
    dst_man = 0 if d_exp == 0 else 0x800000 | (acc_bits & 0x7FFFFF)
    dst_term_lost = (dst_man & ((1 << min(common - d_exp, 31)) - 1)) != 0
    return dict(lanes=lanes, products=products, common_exp=common, lane_term_lost=lane_term_lost,
                dst_term_lost=dst_term_lost, result=mvmul_step(acc_bits, a16, b16))


# ---------------------------------------------------------------------------
# vectorised model
# ---------------------------------------------------------------------------

_BF16_TABLE = np.array([e4m3_to_bf16(b) if b & 0x7F != 0x7F else 0 for b in range(256)], np.int64)


def _fields(x: np.ndarray):
    x = np.asarray(x, np.uint8)
    if np.any((x & 0x7F) == 0x7F):
        raise RejectedOperand("E4M3 NaN byte in input")
    bf = _BF16_TABLE[x]
    man = (bf & 0x7F) << 3
    return bf >> 15, (bf >> 7) & 0xFF, man


def _lanes_v(fa, fb):
    """fa: SrcA fields, fb: SrcB fields, broadcastable, last axis a multiple of 8.
    Returns lane Exp and Sum with the last axis split into lanes of 8."""
    sa, ea, ma = fa
    sb, eb, mb = fb
    zero = (ea == 0) | (eb == 0)
    es = np.where(zero, 0, ea + eb)
    prod = np.where(zero, 0, (0x10 | (ma >> 6)) * (0x40 | (mb >> 4)))
    neg = sa != sb
    shp = es.shape[:-1] + (es.shape[-1] // 8, 8)
    es, prod, neg = es.reshape(shp), prod.reshape(shp), neg.reshape(shp)
    mx = es.max(axis=-1)
    sh = mx[..., None] - es
    al = np.where(sh >= 16, 0, (np.right_shift(prod << 1, np.minimum(sh, 16)) + 1) >> 1)
    s = np.where(neg, -al, al).sum(axis=-1)
    ex = (mx - 127) & 0x3FF
    under = (ex == 0) | (ex >= 512)
    return np.where(under, 0, ex), np.where(under, 0, s)


def _shift_round_v(x, n):
    half = np.left_shift(np.int64(1), np.maximum(n - 1, 0))
    return np.where(n == 0, x, np.right_shift(x + np.where(n > 0, half, 0), n))


def _pair_v(x0, s0, x1, s1, dst_bits):
    d = dst_bits.astype(np.int64)
    de = (d >> 23) & 0xFF
    dz = de == 0
    dman = np.where(dz, 0, 0x800000 | (d & 0x7FFFFF))
    dsign = np.where(dz, 0, (d >> 31) & 1)
    ex = np.maximum(np.maximum(x0, x1), de)
    acc = _shift_round_v(s0 << 13, np.minimum(ex - x0, 31)) + _shift_round_v(s1 << 13, np.minimum(ex - x1, 31))
    dt = _shift_round_v(dman, np.minimum(ex - de, 31))
    acc = acc + np.where(dsign == 1, -dt, dt)
    sign = (acc < 0).astype(np.int64)
    mag = np.abs(acc)
    nz = (ex != 0) & (mag != 0)
    top = np.frexp(np.where(nz, mag, 1).astype(np.float64))[1].astype(np.int64) - 1
    rexp = ex + top - 23
    norm = np.left_shift(mag, np.maximum(28 - top, 0))
    rnd = (norm >> 5) + ((norm >> 4) & 1)
    up = (rnd >> 24) != 0
    rnd = np.where(up, rnd >> 1, rnd)
    rexp = rexp + up
    out = (sign << 31) | (np.clip(rexp, 0, 255) << 23) | (rnd & 0x7FFFFF)
    out = np.where(rexp >= 255, (sign << 31) | (255 << 23), out)
    out = np.where(~nz | (rexp <= 0), 0, out)
    return out.astype(np.uint32)


def mvmul_step_v(acc_bits, a, b):
    """Vectorised step: acc_bits (N,), a and b (N, 16) E4M3 bytes; same roles as mvmul_step."""
    x, s = _lanes_v(_fields(b), _fields(a))
    return _pair_v(x[:, 0], s[:, 0], x[:, 1], s[:, 1], np.asarray(acc_bits, np.uint32))


def matmul_tensix_tile(A, B, k_chunk: int = 1024) -> np.ndarray:
    """A: h x k, B: w x k E4M3 bytes -> h x w FP32 bit patterns (uint32), cell (i, j) = matmul_tensix(A[i], B[j])."""
    A = np.asarray(A, np.uint8)
    B = np.asarray(B, np.uint8)
    h, k = A.shape
    w, kb = B.shape
    assert kb == k and k % 32 == 0, "k must be a multiple of 32"
    fa_all, fb_all = _fields(B), _fields(A)  # SrcA = B rows, SrcB = A rows
    acc = np.zeros((h, w), np.uint32)
    for k0 in range(0, k, k_chunk):
        sl = slice(k0, min(k0 + k_chunk, k))
        fa = tuple(f[None, :, sl] for f in fa_all)
        fb = tuple(f[:, None, sl] for f in fb_all)
        x, s = _lanes_v(fa, fb)
        for g in range(x.shape[-1] // 2):
            acc = _pair_v(x[..., 2 * g], s[..., 2 * g], x[..., 2 * g + 1], s[..., 2 * g + 1], acc)
    return acc


def tile_diagnostics(A, B) -> dict:
    """Per product and per lane diagnostics for a whole tile (int arrays, h x w x ...):
    max_exp_sum (h, w, k/8; unbiased, -999 for an all-zero lane), shift (h, w, k; -1 for a zero product),
    lost and vanished (h, w, k; bool)."""
    A = np.asarray(A, np.uint8)
    B = np.asarray(B, np.uint8)
    sa, ea, ma = (f[None, :, :] for f in _fields(B))
    sb, eb, mb = (f[:, None, :] for f in _fields(A))
    zero = (ea == 0) | (eb == 0)
    es = np.where(zero, -1, ea + eb)
    prod = np.where(zero, 0, (0x10 | (ma >> 6)) * (0x40 | (mb >> 4)))
    shp = es.shape[:-1] + (es.shape[-1] // 8, 8)
    es8, prod8 = es.reshape(shp), prod.reshape(shp)
    mx = es8.max(axis=-1)
    sh = np.where(es8 < 0, -1, mx[..., None] - es8)
    shc = np.clip(sh, 0, 16)
    al = np.where(sh >= 16, 0, (np.right_shift(prod8 << 1, shc) + 1) >> 1)
    live = es8 >= 0
    lost = live & ((sh >= 16) | (np.left_shift(al, shc) != prod8))
    vanished = live & (al == 0)
    return dict(max_exp_sum=np.where(mx < 0, -999, mx - 254), shift=sh.reshape(es.shape),
                lost=lost.reshape(es.shape), vanished=vanished.reshape(es.shape))


def bits_to_float(bits) -> np.ndarray:
    return np.asarray(bits, np.uint32).view(np.float32)
