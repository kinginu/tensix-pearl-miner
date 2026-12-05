#!/usr/bin/env python3
"""Large test vector + fast exact reference for the transcript grid (A = B = 0, r = 128, contiguous 16 x 16 hash tiles).

The noise comes from pearl_golden's own functions; the jackpot reference is a chunked float64 GEMM (exact: every
partial sum is an integer below 2^53) with reshape-based tile XORs. --selftest checks this reference against
pearl_golden.run bit for bit on a small case. Writes DIR/vec.bin (device input), DIR/ref.npz (jackpot, hash, nbits,
bound), DIR/bound.txt.
"""
import argparse
import os
import struct
import sys
import time

import numpy as np
from blake3 import blake3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "proto"))
import transcript as T  # noqa: E402
pg = T.pg


def operands(m, n, k, seed, nbits=0x1D2FFFFF):
    hdr = pg.header_bytes(0, bytes(32), seed.to_bytes(4, "little") * 8, 0x66666666, nbits)
    cfg = pg.MiningConfig(k=k, r=128, rows=tuple(range(16)), cols=tuple(range(16)))
    pg.check_consensus_params(cfg, m, n)
    jk = pg.job_key(hdr, cfg)
    hash_a = pg.matrix_hash(np.zeros((m, k), np.int8), jk)
    hash_b = pg.matrix_hash(np.zeros((n, k), np.int8), jk)
    _, _, b_seed, a_seed = pg.noise_seeds(jk, hash_a, hash_b, m, n, True)
    E_A = pg.apply_perm(pg.uniform_rows(pg.SEED_LABEL_A, a_seed, range(m), 128), pg.permutation_pairs(pg.SEED_LABEL_A, a_seed, k, 128))
    E_B = np.ascontiguousarray(pg.apply_perm(pg.uniform_rows(pg.SEED_LABEL_B, b_seed, range(n), 128),
                                             pg.permutation_pairs(pg.SEED_LABEL_B, b_seed, k, 128)).T)
    return cfg, a_seed, E_A, E_B


def reference(Ap, Bp, nch, a_seed):
    m, n = Ap.shape[0], Bp.shape[1]
    C = np.zeros((m, n), np.float64)
    jp = np.zeros((m // 16, n // 16, 16), np.uint32)
    amax = 0
    for c in range(nch):
        C += Ap[:, 128 * c:128 * (c + 1)].astype(np.float64) @ Bp[128 * c:128 * (c + 1)].astype(np.float64)
        Ci = C.astype(np.int64)
        amax = max(amax, int(np.abs(Ci).max()))
        u = Ci.astype(np.int32).view(np.uint32).reshape(m // 16, 16, n // 16, 16)
        x = np.bitwise_xor.reduce(np.bitwise_xor.reduce(u, axis=3), axis=1)
        t = c % 16
        jp[:, :, t] = T.rotl(jp[:, :, t], 13) ^ x
    hs = np.zeros((m // 16, n // 16, 8), np.uint32)
    for i in range(m // 16):
        for j in range(n // 16):
            hs[i, j] = np.frombuffer(blake3(jp[i, j].astype("<u4").tobytes(), key=a_seed).digest(), "<u4")
    return jp, hs, amax


def selftest():
    for (m, n, k, s) in [(64, 96, 4160, 11), (96, 64, 4224, 12)]:
        res = T.make_golden(m, n, k, s)
        cfg, a_seed, E_A, E_B = operands(m, n, k, s)
        assert a_seed == res.a_seed and np.array_equal(E_A, res.E_A) and np.array_equal(E_B, res.E_B)
        dpl = cfg.dot_product_length
        jp, hs, _ = reference(E_A[:, :dpl], E_B[:dpl], dpl // 128, a_seed)
        gh = np.array([[np.frombuffer(h, "<u4") for h in row] for row in res.hashes], np.uint32)
        assert np.array_equal(jp, res.jackpot) and np.array_equal(hs, gh)
        print(f"selftest m {m} n {n} k {k}: reference == pearl_golden.run (jackpot {jp.size} words, {hs.shape[0] * hs.shape[1]} hashes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=8192)
    ap.add_argument("--n", type=int, default=10560)
    ap.add_argument("--k", type=int, default=4160)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--frac", type=float, default=0.03)
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    cfg, a_seed, E_A, E_B = operands(a.m, a.n, a.k, a.seed)
    dpl = cfg.dot_product_length
    nbits = T.loose_nbits(a.frac, pg.difficulty_factor(cfg))
    bound = pg.hit_bound(nbits, cfg)
    Ap, Bp = np.ascontiguousarray(E_A[:, :dpl]), np.ascontiguousarray(E_B[:dpl])
    with open(os.path.join(a.out, "vec.bin"), "wb") as f:
        f.write(b"PBV1" + struct.pack("<III", a.m, a.n, dpl) + a_seed + bound.to_bytes(32, "little"))
        f.write(Ap.tobytes())
        f.write(Bp.tobytes())
    t1 = time.time()
    jp, hs, amax = reference(Ap, Bp, dpl // 128, a_seed)
    assert amax < (1 << 22), "bias scheme assumption |acc| < 2^22 violated"
    hint = np.array([[int.from_bytes(hs[i, j].astype("<u4").tobytes(), "little") <= bound for j in range(hs.shape[1])] for i in range(hs.shape[0])])
    np.savez(os.path.join(a.out, "ref.npz"), jackpot=jp, hashes=hs, hit=hint, dims=np.array([a.m, a.n, a.k, dpl, amax]))
    with open(os.path.join(a.out, "bound.txt"), "w") as f:
        f.write(f"{nbits:#x} {bound:#x}\n")
    print(f"vec m {a.m} n {a.n} k {a.k} dpl {dpl}: operands {t1 - t0:.0f} s, reference {time.time() - t1:.0f} s, "
          f"max|acc| {amax}, hits {int(hint.sum())} of {hint.size}")


if __name__ == "__main__":
    main()
