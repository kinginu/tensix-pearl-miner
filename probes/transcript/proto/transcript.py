"""Transcript probe: bit-exact numpy model of the on-device hash transcript, checked against golden/pearl_golden.py.

Device algorithm (per 32x32 device tile = 4 hash tiles, one per 16x16 face):
  * DST accumulators start at BIAS = 2^23 + 2^22 instead of 0, so while |acc| < 2^22 the fp32 value is BIAS + acc
    with a constant exponent, and the low 23 bits are acc + 2^22.
  * Every chunk (128 of K): for each face, 8 SFPLOADs (4 row groups x even/odd columns) XORed lanewise -> V_f (32 lanes).
    SFPTRANSP over V_0..V_3 and XOR of the 4 registers -> W (row group r = face r, 8 lanes each).
    W = sext23(W) (shift left 9, arithmetic shift right 9): the GF(2)-linear fix-up, see fixup_identity().
    Lane reduction within each row group (rotate lanes by 1, 2, 4 and XOR) -> X (all 8 lanes of group r = x_r).
  * Jackpot: two 32-lane vectors per device tile, J[t // 8] lane (8 r + t % 8) = jackpot word t of face r.
    J = J ^ (MASK[t % 8] & (rotl(J, 13) ^ J ^ X)), i.e. only column t % 8 of each row group is updated.
  * After the last chunk: hash = one keyed BLAKE3 compression of the 16 words, hit if LE U256 <= bound.
"""

from __future__ import annotations

import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "golden"))
import pearl_golden as pg  # noqa: E402

BIAS = (1 << 23) + (1 << 22)
U32 = np.uint32


# ---------------------------------------------------------------------------
# golden vectors with the transcript-probe parameters (A = B = 0, r = 128, contiguous 16 x 16 hash tiles)
# ---------------------------------------------------------------------------

def make_golden(m: int, n: int, k: int, seed: int, nbits: int = 0x1D2FFFFF, a_perturb=None):
    hdr = pg.header_bytes(0, bytes(32), seed.to_bytes(4, "little") * 8, 0x66666666, nbits)
    cfg = pg.MiningConfig(k=k, r=128, rows=tuple(range(16)), cols=tuple(range(16)))
    pg.check_consensus_params(cfg, m, n)
    A = np.zeros((m, k), dtype=np.int8)
    B = np.zeros((k, n), dtype=np.int8)
    return pg.run(hdr, cfg, A, B, salted=True, keep_c=False)


def loose_nbits(frac: float, cfg_factor: int) -> int:
    """Compact nbits whose bound is about frac * 2^256 (both bounds equal at r = 128)."""
    h = int(frac * (1 << 256))
    hi, _ = pg.nbits_bracketing(h, cfg_factor)
    return hi


# ---------------------------------------------------------------------------
# bit helpers
# ---------------------------------------------------------------------------

def rotl(x, n):
    x = np.asarray(x, dtype=U32)
    return ((x << U32(n)) | (x >> U32(32 - n))).astype(U32)


def sext23(x):
    """Sign-extend from bit 22: bits 0..21 kept, bits 22..31 = bit 22 (shl 9 then arithmetic shr 9)."""
    return ((np.asarray(x, dtype=U32) << U32(9)).view(np.int32) >> 9).view(U32)


def fixup_identity(acc: np.ndarray) -> None:
    """Checks XOR(twos(acc)) == sext23(XOR(bits(fp32(BIAS + acc)))) for an even element count."""
    assert acc.size % 2 == 0 and np.abs(acc).max() < (1 << 22)
    raw = (acc.astype(np.float64) + BIAS).astype(np.float32)
    assert np.all(raw.astype(np.float64) == acc + BIAS)
    xr = np.bitwise_xor.reduce(raw.view(U32).ravel())
    xt = np.bitwise_xor.reduce(acc.astype(np.int32).view(U32).ravel())
    assert sext23(xr) == xt, (hex(int(sext23(xr))), hex(int(xt)))


# ---------------------------------------------------------------------------
# SFPU model
# ---------------------------------------------------------------------------

def sfpload(tile64x16: np.ndarray, addr: int) -> np.ndarray:
    """BH SFPLOAD lanes: row (addr & ~3) + lane / 8, column 2 (lane & 7) + (addr >> 1 & 1)."""
    lanes = np.arange(32)
    rows = (addr & ~3) + lanes // 8
    cols = 2 * (lanes & 7) + ((addr >> 1) & 1)
    return tile64x16[rows, cols]


def sfptransp(regs):
    """Within each column (lane & 7), transpose the 4 x 4 (register, lane row) matrix of LReg[0:4]."""
    out = [np.empty(32, dtype=U32) for _ in range(4)]
    for i in range(4):
        for r in range(4):
            for c in range(8):
                out[i][r * 8 + c] = regs[r][i * 8 + c]
    return out


def ror1(v):
    """SFPSHFT2 SUBVEC_SHFLROR1: within each group of 8 lanes, rotate lanes right by one."""
    v = v.reshape(4, 8)
    return np.roll(v, 1, axis=1).reshape(32)


def tile_chunk_x(tile_raw64x16: np.ndarray) -> np.ndarray:
    """Per-chunk X vector of one device tile (raw fp32 bits in DST row layout: 4 faces x 16 rows)."""
    V = []
    for f in range(4):
        v = np.zeros(32, dtype=U32)
        for g in range(4):
            for p in range(2):
                v ^= sfpload(tile_raw64x16, 16 * f + 4 * g + 2 * p)
        V.append(v)
    T = sfptransp(V)
    W = T[0] ^ T[1] ^ T[2] ^ T[3]
    W = sext23(W)
    W ^= ror1(W)
    W ^= ror1(ror1(W))
    W ^= ror1(ror1(ror1(ror1(W))))
    return W


MASKS = [np.where((np.arange(32) & 7) == c, 0xFFFFFFFF, 0).astype(U32) for c in range(8)]


def jackpot_update(J, c: int, X):
    t = c % 16
    v = J[t // 8]
    J[t // 8] = v ^ (MASKS[t % 8] & (rotl(v, 13) ^ v ^ X))


def jackpot_words(J) -> np.ndarray:
    """4 x 16 words (face, t) from the two lane vectors."""
    out = np.zeros((4, 16), dtype=U32)
    for t in range(16):
        for r in range(4):
            out[r, t] = J[t // 8][r * 8 + t % 8]
    return out


def to_dst_tile(C32x32: np.ndarray) -> np.ndarray:
    """32 x 32 tile -> DST layout 64 x 16 (faces top-left, top-right, bottom-left, bottom-right)."""
    return C32x32.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(64, 16)


# ---------------------------------------------------------------------------
# BLAKE3 single-block keyed compression (the device code is a C port of this)
# ---------------------------------------------------------------------------

IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
CHUNK_START, CHUNK_END, ROOT, KEYED_HASH = 1, 2, 8, 16
M32 = 0xFFFFFFFF


def _g(s, a, b, c, d, x, y):
    s[a] = (s[a] + s[b] + x) & M32
    s[d] = ((s[d] ^ s[a]) >> 16 | (s[d] ^ s[a]) << 16) & M32
    s[c] = (s[c] + s[d]) & M32
    s[b] = ((s[b] ^ s[c]) >> 12 | (s[b] ^ s[c]) << 20) & M32
    s[a] = (s[a] + s[b] + y) & M32
    s[d] = ((s[d] ^ s[a]) >> 8 | (s[d] ^ s[a]) << 24) & M32
    s[c] = (s[c] + s[d]) & M32
    s[b] = ((s[b] ^ s[c]) >> 7 | (s[b] ^ s[c]) << 25) & M32


def blake3_keyed_64(words16, key32: bytes) -> bytes:
    k = struct.unpack("<8I", key32)
    m = [int(w) for w in words16]
    s = list(k) + IV[:4] + [0, 0, 64, CHUNK_START | CHUNK_END | ROOT | KEYED_HASH]
    for rnd in range(7):
        _g(s, 0, 4, 8, 12, m[0], m[1]); _g(s, 1, 5, 9, 13, m[2], m[3])
        _g(s, 2, 6, 10, 14, m[4], m[5]); _g(s, 3, 7, 11, 15, m[6], m[7])
        _g(s, 0, 5, 10, 15, m[8], m[9]); _g(s, 1, 6, 11, 12, m[10], m[11])
        _g(s, 2, 7, 8, 13, m[12], m[13]); _g(s, 3, 4, 9, 14, m[14], m[15])
        if rnd < 6:
            m = [m[PERM[i]] for i in range(16)]
    return struct.pack("<8I", *[(s[i] ^ s[i + 8]) & M32 for i in range(8)])


# ---------------------------------------------------------------------------
# whole-problem model
# ---------------------------------------------------------------------------

def device_model(res, check_every_chunk=True):
    """Runs the device algorithm on the golden operands; returns (xors, jackpot, hashes) in golden layout."""
    m, n, k = res.m, res.n, res.cfg.k
    dpl = res.cfg.dot_product_length
    nch = dpl // 128
    A = res.A_noised.astype(np.float64)
    B = res.B_noised.astype(np.float64)
    Mt, Nt = m // 32, n // 32
    acc = np.zeros((m, n), dtype=np.int64)
    Jv = [[[np.zeros(32, U32), np.zeros(32, U32)] for _ in range(Nt)] for _ in range(Mt)]
    xors = np.zeros((m // 16, n // 16, nch), dtype=U32)
    amax = 0
    for c in range(nch):
        acc += np.rint(A[:, 128 * c:128 * (c + 1)] @ B[128 * c:128 * (c + 1), :]).astype(np.int64)
        amax = max(amax, int(np.abs(acc).max()))
        assert amax < (1 << 22), "bias scheme needs |acc| < 2^22"
        raw = (acc.astype(np.float64) + BIAS).astype(np.float32)
        assert np.array_equal(raw.astype(np.float64), acc + BIAS)
        rawu = raw.view(U32)
        for i in range(Mt):
            for j in range(Nt):
                X = tile_chunk_x(to_dst_tile(rawu[32 * i:32 * i + 32, 32 * j:32 * j + 32]))
                for r in range(4):
                    xors[2 * i + r // 2, 2 * j + r % 2, c] = X[8 * r]
                jackpot_update(Jv[i][j], c, X)
    jp = np.zeros((m // 16, n // 16, 16), dtype=U32)
    for i in range(Mt):
        for j in range(Nt):
            w = jackpot_words(Jv[i][j])
            for r in range(4):
                jp[2 * i + r // 2, 2 * j + r % 2] = w[r]
    hashes = [[blake3_keyed_64(jp[a, b], res.a_seed) for b in range(n // 16)] for a in range(m // 16)]
    return xors, jp, hashes, amax


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--k", type=int, default=4160)
    ap.add_argument("--seeds", type=str, default="1,2,3")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    for _ in range(200):  # identity on random data of the right magnitude, both signs, odd mixes
        fixup_identity(rng.integers(-(1 << 22) + 1, 1 << 22, size=256))
        fixup_identity(rng.integers(-50000, 50000, size=256))
    print("fixup identity: 400 random 256-element sets ok")
    for s in [int(x) for x in args.seeds.split(",")]:
        res = make_golden(args.m, args.n, args.k, s)
        xors, jp, hashes, amax = device_model(res)
        nt = xors.shape[0] * xors.shape[1]
        ex = int(np.count_nonzero(xors != res.tile_xor))
        ej = int(np.count_nonzero(jp != res.jackpot))
        eh = sum(hashes[a][b] != res.hashes[a][b] for a in range(len(hashes)) for b in range(len(hashes[0])))
        print(f"seed {s}: m {args.m} n {args.n} k {args.k} chunks {res.tile_xor.shape[2]} hash tiles {nt}: "
              f"xor mismatches {ex}/{xors.size}, jackpot mismatches {ej}/{jp.size}, hash mismatches {eh}/{nt}, "
              f"max|acc| {amax} (golden {res.acc_max_abs})")
        assert ex == 0 and ej == 0 and eh == 0


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# kernel scheme as built (lane isolation + lane rotation, no masks), and the RISC readout
# ---------------------------------------------------------------------------

def shr1(v):
    """SFPSHFT2 SUBVEC_SHFLSHR1: within each group of 8 lanes, shift lanes right by one, zero into lane 0."""
    v = v.reshape(4, 8)
    out = np.zeros_like(v)
    out[:, 1:] = v[:, :-1]
    return out.reshape(32)


def kernel_update(state, c, X):
    """state: dict v -> 32-lane vector (the DST slot); X: lane-reduced vector (all lanes of group f = x_f)."""
    X0 = X ^ shr1(X)
    rot = (32 - (13 * (c // 16)) % 32) % 32
    if rot:
        X0 = rotl(X0, rot)
    t = c % 16
    v = t // 8
    first = c == 8 * v
    J = X0 if first else state[v] ^ X0
    state[v] = ror1(J)


def kernel_readout(state, nch):
    """Mirror of pb3::jackpot_from_state: returns 4 x 16 words."""
    n = [(nch + 15 - t) // 16 for t in range(16)]
    s = [sum(n[0:8]), sum(n[8:16])]
    out = np.zeros((4, 16), dtype=U32)
    for f in range(4):
        for t in range(16):
            v, w = t // 8, t % 8
            p = (s[v] + 8 - w) % 8
            raw = state[v][8 * f + p]
            out[f, t] = rotl(raw, (13 * (n[t] - 1)) % 32) if (13 * (n[t] - 1)) % 32 else raw
    return out


def check_kernel_scheme(nch, rng):
    xs = rng.integers(0, 1 << 32, size=(nch, 4), dtype=np.uint64).astype(U32)
    ref = np.zeros((4, 16), dtype=U32)
    for c in range(nch):
        ref[:, c % 16] = rotl(ref[:, c % 16], 13) ^ xs[c]
    state = {0: rng.integers(0, 1 << 32, size=32, dtype=np.uint64).astype(U32),
             1: rng.integers(0, 1 << 32, size=32, dtype=np.uint64).astype(U32)}  # stale data from a previous block
    for c in range(nch):
        X = np.repeat(xs[c], 8).astype(U32)
        kernel_update(state, c, X)
    got = kernel_readout(state, nch)
    assert np.array_equal(got, ref), (nch, got, ref)


if __name__ == "__main__" and os.environ.get("CHECK_KERNEL_SCHEME"):
    r = np.random.default_rng(7)
    for nch in list(range(16, 80)) + [128, 129, 511, 512]:
        check_kernel_scheme(nch, r)
    print("kernel jackpot scheme (isolate, rotate, lane-rotate, readout) == reference for nch 16..79, 128, 129, 511, 512")
