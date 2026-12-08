"""Deterministic test vectors for the Tensix E4M3 replay (tensix_replay.py / tensix_replay.rs).

Writes vectors/model_vectors.json and vectors/model_vectors.txt (same content, line format for the Rust tests).
Also holds the shared pseudo-random streams (SplitMix64) that the Rust tests regenerate, and `step_spec`: the step
written directly in E4M3 terms (the specification form), with optional rule variants. A structural vector records
which variants change its result, and generation fails unless each one pins the rule it was built for.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tensix_replay as tr  # noqa: E402

MASK64 = (1 << 64) - 1
SEED = 0x5EA1_7E25_1C5E_ED00
N_RANDOM_STEPS = 131072


# ---------------------------------------------------------------------------
# shared pseudo-random streams (mirrored in tensix_replay.rs)
# ---------------------------------------------------------------------------


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)


def byte_uniform(x: int) -> int:
    b = x & 0xFF
    return b ^ 1 if b & 0x7F == 0x7F else b


def byte_realistic(x: int) -> int:
    """Exponent field 4 with probability 8 %, else uniform in 9..14; uniform sign and mantissa."""
    e = 4 if x % 100 < 8 else 9 + (x >> 8) % 6
    return (((x >> 19) & 1) << 7) | (e << 3) | ((x >> 16) & 7)


def byte_sparse(x: int) -> int:
    if x % 4 == 0:
        return 0x80 if (x >> 2) & 1 else 0x00
    return byte_uniform(x >> 8)


BYTE_GEN = (byte_realistic, byte_uniform, byte_sparse)


def random_step(rng: SplitMix64):
    """(acc_bits, a16, b16): non-zero Dst, operands from one of the three byte generators."""
    r = rng.next()
    r2 = rng.next()
    mode = r % 4
    if mode < 2:
        acc = (r2 & 0x807FFFFF) | ((110 + ((r2 >> 23) & 0xFF) % 41) << 23)
    elif mode == 2:
        acc = (r2 & 0xFFFFFFFF) or 1
    else:
        acc = (r2 & 0x807FFFFF) | ((1 + ((r2 >> 23) & 0xFF) % 254) << 23)
    gen = BYTE_GEN[(r >> 8) % 3]
    ops = [gen(rng.next()) for _ in range(32)]
    return acc, ops[:16], ops[16:]


def random_steps(seed: int, n: int):
    rng = SplitMix64(seed)
    return [random_step(rng) for _ in range(n)]


def random_bytes(seed: int, n: int, gen) -> list[int]:
    rng = SplitMix64(seed)
    return [gen(rng.next()) for _ in range(n)]


def fnv1a64(words) -> int:
    h = 0xCBF29CE484222325
    for w in words:
        for i in range(4):
            h ^= (int(w) >> (8 * i)) & 0xFF
            h = (h * 0x100000001B3) & MASK64
    return h


SENTINEL_REJECTED = 0xFFFFFFFF


def single_product_outputs() -> list[int]:
    """matmul_tensix on k = 32 with one product (a at position 0, b at position 0) for all 65,536 byte pairs,
    a-major; pairs with a NaN byte give the sentinel."""
    outs = []
    zeros = [0] * 31
    for a in range(256):
        for b in range(256):
            if a & 0x7F == 0x7F or b & 0x7F == 0x7F:
                outs.append(SENTINEL_REJECTED)
            else:
                outs.append(tr.matmul_tensix([a] + zeros, [b] + zeros))
    return outs


# ---------------------------------------------------------------------------
# the step in E4M3 terms (specification form), with rule variants
# ---------------------------------------------------------------------------

VARIANTS = (
    "prod_trunc",      # product alignment truncates instead of rounding half away from zero
    "prod_exact",      # products keep every bit when aligned within the lane
    "lane_tie_away",   # lane-term alignment ties away from zero instead of towards +inf
    "dst_tie_up",      # Dst-term alignment ties towards +inf instead of away from zero
    "final_tie_even",  # final rounding to FP32 ties to even instead of away from zero
    "no_cancel_exp",   # a lane whose sum is 0 does not take part in the common exponent
    "single_round",    # all three terms added exactly, one rounding to FP32
    "subnormal_flush",  # E4M3 subnormals load as zero
)


def e4m3_decode(byte: int, flush=False):
    """(sign, q, E) with value (-1)**sign * q/8 * 2**E, q in 8..15; None for zero."""
    if byte & 0x7F == 0x7F:
        raise tr.RejectedOperand(hex(byte))
    s, e, m = byte >> 7, (byte >> 3) & 0xF, byte & 7
    if e:
        return s, 8 + m, e - 7
    if m == 0 or flush:
        return None
    p = m.bit_length() - 1
    return s, m << (3 - p), p - 9


def _round_shift(x: int, n: int, ties: str) -> int:
    """x / 2**n rounded to nearest; ties 'up' (towards +inf), 'away' (from zero) or 'trunc' (towards -inf)."""
    if n <= 0:
        return x << -n
    if ties == "trunc":
        return x >> n
    if ties == "up":
        return (x + (1 << (n - 1))) >> n
    mag = (abs(x) + (1 << (n - 1))) >> n
    return -mag if x < 0 else mag


def step_spec(acc_bits: int, a16, b16, variants=frozenset()) -> int:
    v = set(variants)
    assert v <= set(VARIANTS)
    F = 48 if "prod_exact" in v else 0
    lanes = []
    for lane in range(2):
        terms = []
        for j in range(8 * lane, 8 * lane + 8):
            x = e4m3_decode(a16[j], "subnormal_flush" in v)
            y = e4m3_decode(b16[j], "subnormal_flush" in v)
            if x and y:
                terms.append((x[0] ^ y[0], 16 * x[1] * y[1] << F, x[2] + y[2]))
        if not terms:
            lanes.append((0, 0))
            continue
        M = max(t[2] for t in terms)
        S = 0
        for sgn, P, T in terms:
            A = _round_shift(P, M - T, "trunc" if "prod_trunc" in v else "away")
            S += -A if sgn else A
        X = M + 127
        if "no_cancel_exp" in v and S == 0:
            X = 0
        lanes.append((X, S))  # value S * 2**(X - 127 - 10 - F)

    de = (acc_bits >> 23) & 0xFF
    D = 0 if de == 0 else 0x800000 | (acc_bits & 0x7FFFFF)
    ds = (acc_bits >> 31) & 1 if de else 0
    X = max(lanes[0][0], lanes[1][0], de)
    if X == 0:
        return 0
    if "single_round" in v:
        G = 400
        V = sum(S << (13 + G - F - (X - XL)) for XL, S in lanes)
        V += (-D if ds else D) << (G - (X - de))
    else:
        G = 0
        lt = "away" if "lane_tie_away" in v else "up"
        V = sum(_round_shift(S << 13, min(X - XL, 31) + F, lt) for XL, S in lanes)
        Td = _round_shift(-D if ds else D, min(X - de, 31), "up") if "dst_tie_up" in v else \
            _round_shift(D, min(X - de, 31), "away") * (-1 if ds else 1)
        V += Td
    if V == 0:
        return 0
    sign = 1 if V < 0 else 0
    m = abs(V)
    t = m.bit_length() - 1
    R = X + t - 23 - G
    if t > 23:
        d = t - 23
        f = m >> d
        rem = m & ((1 << d) - 1)
        half = 1 << (d - 1)
        if rem > half or (rem == half and ("final_tie_even" not in v or f & 1)):
            f += 1
        if f >> 24:
            f >>= 1
            R += 1
    else:
        f = m << (23 - t)
    if R <= 0:
        return 0
    if R >= 255:
        return (sign << 31) | (255 << 23)
    return (sign << 31) | (R << 23) | (f & 0x7FFFFF)


def matmul_spec(a, b, variants=frozenset()) -> int:
    acc = 0
    for g in range(0, len(a), 16):
        acc = step_spec(acc, a[g:g + 16], b[g:g + 16], variants)
    return acc


def pinned_by(acc, a, b, kind):
    """Variants whose result differs from the model on this vector."""
    f = (lambda vs: step_spec(acc, a, b, vs)) if kind == "step" else (lambda vs: matmul_spec(a, b, vs))
    base = f(frozenset())
    return [v for v in VARIANTS if f(frozenset([v])) != base]


# ---------------------------------------------------------------------------
# structural vectors
# ---------------------------------------------------------------------------


def e4m3(value_str: str) -> int:
    """E4M3 byte of an exactly representable value given as 'q/8*2^E' style float."""
    from fractions import Fraction

    x = Fraction(value_str)
    for b in range(256):
        if b & 0x7F == 0x7F:
            continue
        d = e4m3_decode(b)
        val = Fraction(0) if d is None else (-1) ** d[0] * Fraction(d[1], 8) * Fraction(2) ** d[2]
        if val == x and (x != 0 or b == 0):
            return b
    raise ValueError(value_str)


def pad16(pairs):
    a = [p[0] for p in pairs] + [0] * (16 - len(pairs))
    b = [p[1] for p in pairs] + [0] * (16 - len(pairs))
    return a, b


def lanes16(lane0, lane1):
    a0, b0 = pad16(lane0)
    a1, b1 = pad16(lane1)
    return a0[:8] + a1[:8], b0[:8] + b1[:8]


def f32(x: float) -> int:
    return int(np.array([x], np.float32).view(np.uint32)[0])


def structural():
    """(label, kind, acc, a, b, expected_pins). kind 'step' (16 products, given acc) or 'cell' (k = 32, acc = +0)."""
    one, onep125 = e4m3("1"), e4m3("1.125")
    v = []
    # Product alignment within a lane: shift 4 exact, 5 tie (odd qa*qb), 6 inexact, 12/13 rounding to 1 / vanish.
    for s, pins in [(4, []), (5, ["prod_trunc", "prod_exact"]), (6, ["prod_exact"])]:
        a, b = lanes16([(e4m3(str(2 ** s)), one), (onep125, onep125)], [])
        v.append((f"lane_align_s{s}", "step", f32(0.0), a, b, pins))
    a, b = lanes16([(e4m3(str(2 ** 5)), one), (onep125, e4m3("-1.125"))], [])
    v.append(("lane_align_s5_negative_tie_away", "step", f32(0.0), a, b, ["prod_trunc", "prod_exact"]))
    a, b = lanes16([(e4m3("2"), one), (e4m3("-1"), e4m3("1.875")), (e4m3("-1"), e4m3("1.875"))], [])
    v.append(("lane_align_s1_two_negative_ties", "step", f32(0.0), a, b, []))
    a, b = lanes16([(e4m3("448"), e4m3("448")), (e4m3("15"), e4m3("3.75"))], [])
    v.append(("lane_s12_rounds_to_one", "step", f32(0.0), a, b, ["prod_exact"]))
    a, b = lanes16([(e4m3("448"), e4m3("448")), (e4m3("2"), e4m3("8"))], [])
    v.append(("lane_s12_vanish", "step", f32(0.0), a, b, ["prod_exact"]))
    a, b = lanes16([(e4m3("448"), e4m3("448")), (e4m3("15"), e4m3("1.875"))], [])
    v.append(("lane_s13_vanish", "step", f32(0.0), a, b, ["prod_exact"]))
    # Lane cancels to zero but still raises the common exponent.
    a, b = lanes16([(e4m3("448"), e4m3("448")), (e4m3("-448"), e4m3("448"))],
                   [(one, one), (e4m3("0.5625"), e4m3("0.5625"))])
    v.append(("lane_cancel_raises_common_exp", "step", f32(0.0), a, b, ["no_cancel_exp"]))
    # Dst re-rounding: Dst aligned to a larger lane exponent, tie away from zero (both signs).
    for sign in (1, -1):
        a, b = lanes16([(e4m3("256"), e4m3("256"))], [])
        v.append((f"dst_term_tie_{'pos' if sign > 0 else 'neg'}", "step", f32(sign * (1 + 2 ** -8)), a, b,
                  ["dst_tie_up"] if sign < 0 else []))
    # Lane term tie towards +inf: odd lane sum aligned by 14 to a larger Dst exponent.
    a, b = lanes16([(e4m3("-32"), one), (e4m3("-1.125"), e4m3("1.125"))], [])
    v.append(("lane_term_tie_up_negative", "step", f32(2.0 ** 19), a, b, ["lane_tie_away"]))
    a, b = lanes16([(e4m3("32"), one), (onep125, onep125)], [])
    v.append(("lane_term_tie_up_positive", "step", f32(-(2.0 ** 19)), a, b, []))
    # Final rounding ties (FP32 result), both signs, and a carry into the next binade.
    a, b = lanes16([(one, one)], [])
    v.append(("final_tie_away_pos", "step", 0x3F800001, a, b, ["final_tie_even"]))
    a, b = lanes16([(e4m3("-1"), one)], [])
    v.append(("final_tie_away_neg", "step", 0xBF800001, a, b, ["final_tie_even"]))
    a, b = lanes16([(one, one), (one, one)], [])
    v.append(("final_round_carry_binade", "step", 0x3FFFFFFF, a, b, []))
    # Exact cancellation and -0 inputs give +0.
    a, b = lanes16([(e4m3("-0"), e4m3("3")), (e4m3("2"), e4m3("-0"))], [(0x80, 0x80)])
    v.append(("negative_zero_inputs", "step", f32(0.0), a, b, []))
    a, b = lanes16([(e4m3("3"), e4m3("5"))], [(e4m3("-3"), e4m3("5"))])
    v.append(("exact_cancel_plus_zero", "step", f32(0.0), a, b, []))
    a, b = lanes16([(e4m3("-1.5"), one)], [])
    v.append(("dst_cancel_plus_zero", "step", f32(1.5), a, b, []))
    # Accumulator of exactly -1 unit: Blackhole normalises it correctly (Wormhole has an erratum here).
    a, b = lanes16([(one, one)], [])
    v.append(("acc_minus_one_unit", "step", 0xBF800001, a, b, []))
    # Subnormal operands (normalised on load).
    a, b = lanes16([(0x01, 0x01), (0x07, 0x05)], [(0x03, e4m3("448"))])
    v.append(("subnormal_products", "step", f32(0.0), a, b, ["subnormal_flush"]))
    a, b = lanes16([(e4m3("448"), e4m3("448")), (0x06, 0x07)], [(e4m3("-448"), e4m3("448"))])
    v.append(("subnormal_vanish_beside_448", "step", f32(0.0), a, b, []))
    # Saturation values and a full lane of them.
    a, b = lanes16([(0x7E, 0x7E)] * 8, [(0xFE, 0x7E)] * 6 + [(0x7E, 0x7E)] * 2)
    v.append(("saturation_448_full", "step", f32(0.0), a, b, []))
    # Dst with exponent field 0 (denormal pattern or -0) is zero.
    a, b = lanes16([(e4m3("3"), e4m3("-5"))], [])
    v.append(("dst_denormal_is_zero", "step", 0x007FFFFF, a, b, []))
    v.append(("dst_negative_zero", "step", 0x80000000, a, b, []))
    # Cells (k = 32, chained steps).
    a = [e4m3("448")] * 16 + [onep125] * 16
    b = [e4m3("448")] * 16 + [onep125] * 16
    v.append(("cell_large_then_small", "cell", 0, a, b, []))
    v.append(("cell_saturation_k4096", "cell", 0, [0x7E] * 4096, [0x7E] * 4096, []))
    return v


def find_pinning(rng: SplitMix64, variant: str, tries=20000):
    """Random step that the named variant changes, preferring one that no other variant changes."""
    best = None
    for _ in range(tries):
        acc, a, b = random_step(rng)
        if "subnormal" in variant:
            a = [x & 0x87 if (x >> 3) & 0xF < 6 else x for x in a]
        p = pinned_by(acc, a, b, "step")
        if variant in p and (best is None or len(p) < len(best[3])):
            best = (acc, a, b, p)
            if len(p) == 1:
                break
    return best


# ---------------------------------------------------------------------------
# random cells
# ---------------------------------------------------------------------------


def random_cells():
    cells = []
    seed = SEED ^ 0xC0FFEE
    for gen_name, gen in [("realistic", byte_realistic), ("uniform", byte_uniform)]:
        for k, count in [(32, 16), (1024, 8), (4096, 4)]:
            for i in range(count):
                seed += 1
                a = random_bytes(seed * 2, k, gen)
                b = random_bytes(seed * 2 + 1, k, gen)
                cells.append((f"random_{gen_name}_k{k}_{i}", a, b))
    return cells


TILE = dict(h=16, w=16, k=4096, seed_a=SEED ^ 0xA, seed_b=SEED ^ 0xB, gen="realistic")


def tile_operands():
    A = np.array(random_bytes(TILE["seed_a"], TILE["h"] * TILE["k"], byte_realistic), np.uint8).reshape(TILE["h"], -1)
    B = np.array(random_bytes(TILE["seed_b"], TILE["w"] * TILE["k"], byte_realistic), np.uint8).reshape(TILE["w"], -1)
    return A, B


def main():
    out = dict(
        description="Tensix MVMUL LoFi E4M3 replay vectors. Bits are FP32 patterns as hex. Steps: one MVMUL "
                    "from acc with a16 (row of A, SrcB) and b16 (row of B, SrcA). Cells: acc = +0, k/16 steps.",
        seed=hex(SEED),
    )
    outs = single_product_outputs()
    out["single_product"] = dict(
        count=len(outs), sentinel_rejected=f"{SENTINEL_REJECTED:08x}", fnv1a64=f"{fnv1a64(outs):016x}",
        explicit=[])
    rng = SplitMix64(SEED ^ 0x51)
    picks = [(0x00, 0x38), (0x80, 0x38), (0x38, 0x38), (0x7E, 0x7E), (0xFE, 0x7E), (0x01, 0x01), (0x81, 0x01),
             (0x07, 0x7E), (0x08, 0x08), (0x39, 0x39), (0x3F, 0xBF), (0x60, 0x01)]
    while len(picks) < 32:
        a, b = rng.next() & 0xFF, rng.next() & 0xFF
        if a & 0x7F != 0x7F and b & 0x7F != 0x7F:
            picks.append((a, b))
    for a, b in picks:
        out["single_product"]["explicit"].append(dict(a=f"{a:02x}", b=f"{b:02x}", out=f"{outs[a * 256 + b]:08x}"))

    struct = []
    for label, kind, acc, a, b, pins in structural():
        if kind == "step":
            res = tr.mvmul_step(acc, a, b)
            assert res == step_spec(acc, a, b), label
        else:
            res = tr.matmul_tensix(a, b)
            assert res == matmul_spec(a, b), label
        got = pinned_by(acc, a, b, kind)
        assert set(pins) <= set(got), (label, got, pins)
        struct.append(dict(label=label, kind=kind, acc=f"{acc:08x}", a=bytes(a).hex(), b=bytes(b).hex(),
                           out=f"{res:08x}", pins=got))
    prng = SplitMix64(SEED ^ 0x9)
    for var in VARIANTS:
        found = find_pinning(prng, var)
        if found is None:
            print(f"no random step pins {var}; covered by the structural vectors only")
            continue
        acc, a, b, got = found
        res = tr.mvmul_step(acc, a, b)
        assert res == step_spec(acc, a, b)
        struct.append(dict(label=f"random_pin_{var}", kind="step", acc=f"{acc:08x}", a=bytes(a).hex(),
                           b=bytes(b).hex(), out=f"{res:08x}", pins=got))
    out["structural"] = struct

    cells = []
    for label, a, b in random_cells():
        res = tr.matmul_tensix(a, b)
        cells.append(dict(label=label, k=len(a), a=bytes(a).hex(), b=bytes(b).hex(), out=f"{res:08x}"))
    out["random_cells"] = cells

    steps = random_steps(SEED, N_RANDOM_STEPS)
    souts = [tr.mvmul_step(*s) for s in steps]
    out["random_steps"] = dict(seed=hex(SEED), count=N_RANDOM_STEPS, fnv1a64=f"{fnv1a64(souts):016x}",
                               first=[dict(acc=f"{s[0]:08x}", a=bytes(s[1]).hex(), b=bytes(s[2]).hex(),
                                           out=f"{o:08x}") for s, o in zip(steps[:16], souts[:16])])
    A, B = tile_operands()
    T = tr.matmul_tensix_tile(A, B)
    out["tile"] = dict(TILE, seed_a=hex(TILE["seed_a"]), seed_b=hex(TILE["seed_b"]),
                       fnv1a64=f"{fnv1a64(T.reshape(-1)):016x}", row0=[f"{x:08x}" for x in T[0]])

    os.makedirs(os.path.join(HERE, "vectors"), exist_ok=True)
    with open(os.path.join(HERE, "vectors", "model_vectors.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    write_txt(out, os.path.join(HERE, "vectors", "model_vectors.txt"))
    print(f"single products: {len(outs)}, structural: {len(struct)}, random cells: {len(cells)}, "
          f"random steps: {N_RANDOM_STEPS}, tile {TILE['h']}x{TILE['w']}x{TILE['k']}")


def write_txt(out, path):
    """One record per line, space separated; '-' for an empty byte string."""
    L = []
    sp = out["single_product"]
    L.append(f"single_digest {sp['count']} {sp['fnv1a64']}")
    for e in sp["explicit"]:
        L.append(f"single {e['a']} {e['b']} {e['out']}")
    for s in out["structural"]:
        L.append(f"{s['kind']} {s['label']} {s['acc']} {s['a']} {s['b']} {s['out']}")
    for c in out["random_cells"]:
        L.append(f"cell {c['label']} 00000000 {c['a']} {c['b']} {c['out']}")
    rs = out["random_steps"]
    L.append(f"steps_digest {rs['seed'][2:]} {rs['count']} {rs['fnv1a64']}")
    for e in rs["first"]:
        L.append(f"step random_first {e['acc']} {e['a']} {e['b']} {e['out']}")
    t = out["tile"]
    L.append(f"tile_digest {t['h']} {t['w']} {t['k']} {t['seed_a'][2:]} {t['seed_b'][2:]} {t['fnv1a64']}")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
