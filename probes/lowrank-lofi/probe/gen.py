"""Generates the low-rank single-core probe inputs and the FPU-model prediction for each.

usage: gen.py OUTDIR   -> OUTDIR/<test>/{A.bin,B.bin,meta.txt,pred.npy,args.txt}
Each test is one 32 x 32 output tile (M = N = 32); snapshot every S K tiles. pred.npy holds the model's device values
(Dst starts at 0, as in the exact-matmul probe) at every snapshot; args.txt the probe flags (fidelity, format, kb).
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as cm  # noqa: E402
import fpu_model as fm  # noqa: E402

M = N = 32


def write(out, name, A, B, S, fid, fmt="bf16", note=""):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    K = A.shape[1]
    assert K % (32 * S) == 0 and A.shape == (M, K) and B.shape == (K, N)
    A.astype(np.int32).tofile(f"{d}/A.bin")
    B.astype(np.int32).tofile(f"{d}/B.bin")
    open(f"{d}/meta.txt", "w").write(f"{M} {N} {K} {S}\n")
    phases = [0] if fid == 1 else [0, 1] if fid == 2 else [0, 1, 2, 3]
    snaps = [32 * S * (s + 1) for s in range(K // (32 * S))]
    _, outs = fm.matmul_model(A, B, phases, 0, snaps)
    pred = np.stack([fm.bits_to_f64(o) for o in outs])
    np.save(f"{d}/pred.npy", pred)
    ref = np.stack([A[:, :e] @ B[:e, :] for e in snaps])
    nbad = int(np.count_nonzero(pred != ref))
    kb = S if S <= 8 else 4
    open(f"{d}/args.txt", "w").write(f"--fid {fid} --fmt {fmt} --kb {kb}\n")
    print(f"{name:22s} K={K:5d} S={S} fid={fid} model mismatches {nbad}/{pred.size} {note}")


def micro(out, rng):
    K = 4096
    # U1: 7-bit side up to +-126, 5-bit side in [-31, 31]
    A = rng.integers(-126, 127, (M, K))
    write(out, "u1_b31", A, rng.integers(-31, 32, (K, N)), 4, 1, note="(expect exact)")
    # U2: same with the 5-bit side in [-32, 31]
    write(out, "u2_b32", A, rng.integers(-32, 32, (K, N)), 4, 1, note="(model: inexact)")
    # U3: per lane of 8, one product -32 x |Y| in [64, 126] and seven odd products
    A3 = rng.integers(-31, 32, (M, K)) * 2 + 1
    B3 = rng.integers(-15, 16, (K, N)) * 2 + 1
    big = np.arange(K) % 8 == 0
    A3[:, big] = rng.choice([-1, 1], (M, big.sum())) * rng.integers(64, 127, (M, big.sum()))
    B3[big, :] = -32
    write(out, "u3_m32_odd", A3, B3, 4, 1, note="(model: inexact)")
    # U4: same with the seven other products even
    A4 = A3.copy()
    A4[:, ~big] = rng.integers(-31, 32, (M, (~big).sum())) * 2
    write(out, "u4_m32_even", A4, B3, 4, 1, note="(expect exact)")
    # U5: -32 x big in lane r0 (inner 0..7 of each 16) and odd products only in lane r1 (8..15)
    A5 = A3.copy()
    B5 = B3.copy()
    k16 = np.arange(K) % 16
    A5[:, (k16 > 0) & (k16 < 8)] = rng.integers(-31, 32, (M, int(((k16 > 0) & (k16 < 8)).sum()))) * 2
    B5[(k16 % 8 == 0) & (k16 >= 8), :] = 1
    write(out, "u5_lane_split", A5, B5, 4, 1, note="(expect exact: odd products only in the other lane)")
    # U6: the single -32 case in lane r1 position 15 with odd products in positions 8..14
    A6 = rng.integers(-31, 32, (M, K)) * 2
    B6 = rng.integers(-15, 16, (K, N)) * 2 + 1
    A6[:, k16 >= 8] += 1
    A6[:, k16 == 15] = rng.choice([-1, 1], (M, int((k16 == 15).sum()))) * rng.integers(64, 127, (M, int((k16 == 15).sum())))
    B6[k16 == 15, :] = -32
    write(out, "u6_m32_lane1", A6, B6, 4, 1, note="(model: inexact)")
    # baselines on [-63, 63]: HiFi2 exact, LoFi must fail
    A0, B0 = rng.integers(-63, 64, (M, K)), rng.integers(-63, 64, (K, N))
    write(out, "c_hifi2_63", A0, B0, 4, 2, note="(expect exact)")
    write(out, "c_lofi_63", A0, B0, 4, 1, note="(must fail)")


def golden_tiles(out, seed):
    g = cm.golden(seed)
    g = dict(g)
    g.update(Ap=g["Ap"][:M], Bp=g["Bp"][:, :N], AL=g["AL"][:M], BR=g["BR"][:, :N], C=g["C"][:, :M, :N], m=M, n=N)
    for name, fid in [("baseline", 2), ("cap1", 1), ("cap2", 1), ("pcm", 1), ("pcm_ee", 1), ("twin", 1)]:
        chunks = [cm.SCHEMES[name](g, c) for c in range(g["nch"])]
        Lmax = max(ch.L for ch in chunks)
        S = -(-Lmax // 32)
        A = np.zeros((M, 32 * S * len(chunks)), np.int64)
        B = np.zeros((32 * S * len(chunks), N), np.int64)
        for c, ch in enumerate(chunks):
            A[:, 32 * S * c:32 * S * c + ch.L] = ch.A
            B[32 * S * c:32 * S * c + ch.L] = ch.B
        # every snapshot must equal the golden C of that chunk
        for c in range(len(chunks)):
            e = 32 * S * (c + 1)
            assert np.array_equal(A[:, :e] @ B[:e, :], g["C"][c])
        mean_l = np.mean([ch.L for ch in chunks])
        write(out, f"g{seed}_{name}", A, B, S, fid, fmt="bf16",
              note=f"(chunk slot {32 * S}, mean L {mean_l:.1f}, golden C checked)")
        if name == "pcm":
            write(out, f"g{seed}_{name}_bfp8", A, B, S, fid, fmt="bfp8", note="(bfp8 operands)")


if __name__ == "__main__":
    out = sys.argv[1]
    rng = np.random.default_rng(7)
    micro(out, rng)
    golden_tiles(out, 1)
