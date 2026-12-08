"""Tests for tensix_replay.py against vectors/model_vectors.json, the spec-form step, and x1/fpu_model.py."""

from __future__ import annotations

import json
import os
import sys
import time
from fractions import Fraction

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "x1"))
import gen_vectors as gv  # noqa: E402
import tensix_replay as tr  # noqa: E402

with open(os.path.join(HERE, "vectors", "model_vectors.json")) as _f:
    V = json.load(_f)


def h2b(s):
    return list(bytes.fromhex(s))


def e4m3_value(byte):
    d = gv.e4m3_decode(byte)
    return Fraction(0) if d is None else (-1) ** d[0] * Fraction(d[1], 8) * Fraction(2) ** d[2]


def bf16_value(bits):
    s, e, m = bits >> 15, (bits >> 7) & 0xFF, bits & 0x7F
    return Fraction(0) if e == 0 else (-1) ** s * Fraction(128 + m, 128) * Fraction(2) ** (e - 127)


def test_e4m3_to_bf16_exact():
    for b in range(256):
        if b & 0x7F == 0x7F:
            with pytest.raises(tr.RejectedOperand):
                tr.e4m3_to_bf16(b)
            continue
        bf = tr.e4m3_to_bf16(b)
        assert bf16_value(bf) == e4m3_value(b)
        assert (bf >> 15) == (b >> 7)
    assert tr.e4m3_to_bf16(0x7E) == 0x43E0 and tr.e4m3_to_bf16(0x01) == 0x3B00


def test_e4m3_decode_matches_golden_v4():
    sys.path.insert(0, os.path.join(HERE, "..", "v4"))
    try:
        import golden_v4
    except Exception as e:  # golden_v4 needs its hashing dependencies
        pytest.skip(f"golden_v4 not importable: {e}")
    for b in range(256):
        if b & 0x7F != 0x7F:
            assert golden_v4.value(golden_v4.e4m3_parts(b)) == e4m3_value(b)


def test_single_products_digest_and_explicit():
    outs = gv.single_product_outputs()
    sp = V["single_product"]
    assert len(outs) == sp["count"] == 65536
    assert f"{gv.fnv1a64(outs):016x}" == sp["fnv1a64"]
    for e in sp["explicit"]:
        assert f"{outs[int(e['a'], 16) * 256 + int(e['b'], 16)]:08x}" == e["out"]


def test_single_products_exact():
    """A single E4M3 product is exact in the model (and lands in FP32 unrounded)."""
    outs = gv.single_product_outputs()
    for a in range(256):
        for b in range(256):
            o = outs[a * 256 + b]
            if a & 0x7F == 0x7F or b & 0x7F == 0x7F:
                assert o == gv.SENTINEL_REJECTED
                continue
            exact = e4m3_value(a) * e4m3_value(b)
            got = float(np.array([o], np.uint32).view(np.float32)[0])
            assert Fraction(got) == exact
            if exact == 0:
                assert o == 0


def _literal_operand(byte):
    """Src operand of any byte, 0x7F / 0xFF as their literal E4M3 value 480 (only for the symmetry test)."""
    if byte & 0x7F == 0x7F:
        return tr.Operand(byte >> 7, 135, 0x70 << 3)
    return tr.e4m3_operand(byte)


def test_srca_srcb_symmetry_exhaustive():
    z = [tr.Operand(0, 0, 0)] * 15
    n = 0
    for x in range(256):
        ox = _literal_operand(x)
        for y in range(256):
            oy = _literal_operand(y)
            if not (ox.zero or oy.zero):
                assert tr.srca_multiplier_bits(ox) * tr.srcb_multiplier_bits(oy) == \
                    tr.srca_multiplier_bits(oy) * tr.srcb_multiplier_bits(ox)
            assert tr.mvmul_step_src(0, [ox] + z, [oy] + z) == tr.mvmul_step_src(0, [oy] + z, [ox] + z)
            n += 1
    assert n == 65536


def test_srca_srcb_symmetry_random_steps():
    for acc, a, b in gv.random_steps(gv.SEED ^ 0x5, 20000):
        assert tr.mvmul_step(acc, a, b) == tr.mvmul_step(acc, b, a)


def test_structural():
    for s in V["structural"]:
        acc, a, b = int(s["acc"], 16), h2b(s["a"]), h2b(s["b"])
        if s["kind"] == "step":
            got = tr.mvmul_step(acc, a, b)
            assert got == gv.step_spec(acc, a, b)
            vec = tr.mvmul_step_v(np.array([acc], np.uint32), np.array([a], np.uint8), np.array([b], np.uint8))[0]
        else:
            got = tr.matmul_tensix(a, b)
            assert got == gv.matmul_spec(a, b)
            vec = tr.matmul_tensix_tile(np.array([a], np.uint8), np.array([b], np.uint8))[0, 0]
        assert f"{got:08x}" == s["out"], s["label"]
        assert int(vec) == got, s["label"]
        assert gv.pinned_by(acc, a, b, s["kind"]) == s["pins"], s["label"]


def test_structural_pins_every_variant():
    pinned = set()
    for s in V["structural"]:
        pinned.update(s["pins"])
    assert pinned == set(gv.VARIANTS)


def test_random_cells():
    cells = V["random_cells"]
    assert {c["k"] for c in cells} == {32, 1024, 4096}
    for c in cells:
        a, b = h2b(c["a"]), h2b(c["b"])
        assert f"{tr.matmul_tensix(a, b):08x}" == c["out"], c["label"]
        assert f"{int(tr.matmul_tensix_tile(np.array([a], np.uint8), np.array([b], np.uint8))[0, 0]):08x}" == c["out"]
        if c["k"] <= 1024:
            assert f"{gv.matmul_spec(a, b):08x}" == c["out"]


def _steps():
    rs = V["random_steps"]
    return rs, gv.random_steps(int(rs["seed"], 16), rs["count"])


def test_random_steps_scalar_vector_spec():
    rs, steps = _steps()
    assert rs["count"] >= 100000
    ref = np.array([tr.mvmul_step(*s) for s in steps], np.uint32)
    assert f"{gv.fnv1a64(ref):016x}" == rs["fnv1a64"]
    for e, o in zip(rs["first"], ref):
        assert f"{int(o):08x}" == e["out"]
    acc = np.array([s[0] for s in steps], np.uint32)
    a = np.array([s[1] for s in steps], np.uint8)
    b = np.array([s[2] for s in steps], np.uint8)
    vec = tr.mvmul_step_v(acc, a, b)
    assert int((vec != ref).sum()) == 0
    spec = np.array([gv.step_spec(*s) for s in steps], np.uint32)
    assert int((spec != ref).sum()) == 0


def test_tile_digest_and_speed():
    t = V["tile"]
    A, B = gv.tile_operands()
    t0 = time.perf_counter()
    T = tr.matmul_tensix_tile(A, B)
    dt = time.perf_counter() - t0
    assert f"{gv.fnv1a64(T.reshape(-1)):016x}" == t["fnv1a64"]
    assert [f"{x:08x}" for x in T[0]] == t["row0"]
    for i, j in [(0, 0), (3, 11), (15, 15)]:
        assert int(T[i, j]) == tr.matmul_tensix(list(A[i]), list(B[j]))
    print(f"16x16 tile, k=4096: {dt:.3f} s")
    assert dt < 1.0


def test_diagnostics_consistent():
    rng = gv.SplitMix64(77)
    A = np.array([[gv.byte_sparse(rng.next()) for _ in range(64)] for _ in range(3)], np.uint8)
    B = np.array([[gv.byte_realistic(rng.next()) for _ in range(64)] for _ in range(4)], np.uint8)
    D = tr.tile_diagnostics(A, B)
    for i in range(3):
        for j in range(4):
            for g in range(4):
                d = tr.step_diagnostics(0, list(A[i, 16 * g:16 * g + 16]), list(B[j, 16 * g:16 * g + 16]))
                for lane in range(2):
                    m = d["lanes"][lane]["max_exp_sum"]
                    assert D["max_exp_sum"][i, j, 2 * g + lane] == (-999 if m is None else m)
                for p in range(16):
                    pd = d["products"][p]
                    q = 16 * g + p
                    assert D["shift"][i, j, q] == (-1 if pd["s"] is None else pd["s"])
                    assert bool(D["lost"][i, j, q]) == pd["lost"]
                    assert bool(D["vanished"][i, j, q]) == pd["vanished"]


def test_rejected_bytes():
    with pytest.raises(tr.RejectedOperand):
        tr.mvmul_step(0, [0x7F] + [0] * 15, [0x38] * 16)
    with pytest.raises(tr.RejectedOperand):
        tr.matmul_tensix_tile(np.full((1, 32), 0xFF, np.uint8), np.zeros((1, 32), np.uint8))


# ---------------------------------------------------------------------------
# x1/fpu_model.py (the silicon-matched model for integer operands)
# ---------------------------------------------------------------------------


def _fpu_model():
    try:
        import fpu_model
    except Exception as e:
        pytest.skip(f"x1/fpu_model.py not importable: {e}")
    return fpu_model


INTEGER_BYTES = [b for b in range(256) if b & 0x7F != 0x7F and e4m3_value(b).denominator == 1]


def _x1_tile(fm, A, B, scale_exp):
    """fpu_model on A (h x k, SrcB) and B (w x k, SrcA) with every operand scaled by 2**scale_exp."""
    to_int = np.vectorize(lambda x: int(e4m3_value(int(x)) * 2 ** scale_exp))
    d, _ = fm.matmul_model(to_int(A).astype(np.int64), to_int(B).T.astype(np.int64), [0], 0, [])
    return d.astype(np.uint32)


@pytest.mark.parametrize("k", [32, 1024])
def test_x1_integer_operands(k):
    fm = _fpu_model()
    rng = gv.SplitMix64(1000 + k)
    pick = lambda: INTEGER_BYTES[rng.next() % len(INTEGER_BYTES)]  # noqa: E731
    A = np.array([[pick() for _ in range(k)] for _ in range(8)], np.uint8)
    B = np.array([[pick() for _ in range(k)] for _ in range(8)], np.uint8)
    assert np.array_equal(_x1_tile(fm, A, B, 0), tr.matmul_tensix_tile(A, B))


@pytest.mark.parametrize("gen", ["realistic", "uniform", "sparse"])
def test_x1_all_operands_scaled(gen):
    """Every E4M3 value times 2**9 is an integer BF16 value; scaling all operands by 2**9 shifts every exponent
    in the model by 18 and nothing else, so fpu_model's result must be ours with exponent field + 18."""
    fm = _fpu_model()
    g = dict(realistic=gv.byte_realistic, uniform=gv.byte_uniform, sparse=gv.byte_sparse)[gen]
    rng = gv.SplitMix64(dict(realistic=11, uniform=12, sparse=13)[gen])
    A = np.array([[g(rng.next()) for _ in range(512)] for _ in range(8)], np.uint8)
    B = np.array([[g(rng.next()) for _ in range(512)] for _ in range(8)], np.uint8)
    ours = tr.matmul_tensix_tile(A, B).astype(np.int64)
    theirs = _x1_tile(fm, A, B, 9).astype(np.int64)
    expect = np.where(ours == 0, 0, ours + (18 << 23))
    assert np.array_equal(theirs, expect)
