"""Independent golden model of the Pearl V3 (salted noise-seed) NoisyGEMM proof of work.

Depends only on numpy and the `blake3` package. docs/PROTOCOL.md maps every step
to the upstream Rust source it reproduces.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np
from blake3 import blake3

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHUNK_LEN = 1024  # BLAKE3 chunk; matrices are zero-padded to a multiple of it
DIGEST = 32
JACKPOT_SIZE = 16
LROT = 13
TILE_H_ALIGN = 2  # hash tile h and w must be even
U256_MAX = (1 << 256) - 1
PENALTY_BASE_RANK = 128
SIGNAL_MIN, SIGNAL_MAX = -64, 64

SEED_SALT_A = bytes.fromhex("8249406ca0ed15169616f692fcf076f892dbdb2a7023b852f0d47719c390017b")
SEED_SALT_B = bytes.fromhex("11300632ec6301ca2be2af718b3f4d4f1ae9c63988e8cc044844301d71b89aa9")
assert SEED_SALT_A == blake3(b"pearl/cert-v3/noise-seed/A").digest()
assert SEED_SALT_B == blake3(b"pearl/cert-v3/noise-seed/B").digest()

SEED_LABEL_A = b"A_tensor" + bytes(24)
SEED_LABEL_B = b"B_tensor" + bytes(24)


def b3(data: bytes, key: bytes | None = None) -> bytes:
    return (blake3(data, key=key) if key is not None else blake3(data)).digest()


def pad_to_chunk(data: bytes) -> bytes:
    return data + bytes((-len(data)) % CHUNK_LEN)


# ---------------------------------------------------------------------------
# Periodic pattern (generalized arithmetic progression of up to 3 dims)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeriodicPattern:
    shape: tuple[tuple[int, int], ...]  # ((stride, length) x 3), innermost first

    @staticmethod
    def from_list(pattern: list[int]) -> "PeriodicPattern":
        assert pattern and pattern[0] == 0, "pattern must start at 0"
        assert all(a < b for a, b in zip(pattern, pattern[1:])), "pattern must be strictly increasing"
        p = list(pattern)
        shape = []
        while len(p) > 1:
            for period in range(1, len(p)):
                if len(p) % period == 0:
                    s = p[period]
                    if all(p[i] + s == p[i + period] for i in range(len(p) - period)):
                        shape.append((s, len(p) // period))
                        p = p[:period]
                        break
            else:
                raise ValueError("pattern is not periodic")
        shape.reverse()
        period = shape[-1][0] * shape[-1][1] if shape else 1
        while len(shape) < 3:
            shape.append((period, 1))
        pat = PeriodicPattern(tuple(shape))
        assert pat.to_list() == list(pattern)
        pat.to_bytes()  # validates the encoding
        return pat

    def to_bytes(self) -> bytes:
        out = bytearray()
        min_stride = 1
        for stride, length in self.shape:
            factor = stride // min_stride
            assert stride % min_stride == 0 and 1 <= factor <= 256 and 1 <= length <= 256, "pattern not encodable"
            out += bytes([factor - 1, length - 1])
            min_stride = stride * length
        assert min_stride <= 1 << 24, "pattern period must be <= 2^24"
        return bytes(out)

    def to_list(self) -> list[int]:
        res = [0]
        for stride, length in self.shape:
            res = [r + i * stride for i in range(length) for r in res]
        return res

    def period(self) -> int:
        s, l = self.shape[-1]
        return s * l

    def size(self) -> int:
        return int(np.prod([l for _, l in self.shape]))

    def offset_is_valid(self, offset: int) -> bool:
        for stride, length in reversed(self.shape):
            offset %= stride * length
            if offset >= stride:
                return False
        return True

    def partition(self, dim: int) -> np.ndarray:
        """All hash-tile index sets over [0, dim), in the reference miner's order (T x size)."""
        assert dim % self.period() == 0, "dimension must be a multiple of the pattern period"
        base = np.array(self.to_list(), dtype=np.int64)
        offsets = [o for o in range(dim) if self.offset_is_valid(o)]
        return np.array([o + base for o in offsets], dtype=np.int64).reshape(len(offsets), len(base))


# ---------------------------------------------------------------------------
# Header, mining configuration, job key
# ---------------------------------------------------------------------------


def header_bytes(version: int, prev_block: bytes, merkle_root: bytes, timestamp: int, nbits: int) -> bytes:
    """76-byte IncompleteBlockHeader serialization (hash fields are byte-reversed)."""
    assert len(prev_block) == 32 and len(merkle_root) == 32
    return struct.pack("<I", version) + prev_block[::-1] + merkle_root[::-1] + struct.pack("<II", timestamp, nbits)


def header_nbits(header: bytes) -> int:
    return struct.unpack_from("<I", header, 72)[0]


@dataclass(frozen=True)
class MiningConfig:
    k: int
    r: int
    rows: tuple[int, ...]
    cols: tuple[int, ...]

    @property
    def rows_pattern(self) -> PeriodicPattern:
        return PeriodicPattern.from_list(list(self.rows))

    @property
    def cols_pattern(self) -> PeriodicPattern:
        return PeriodicPattern.from_list(list(self.cols))

    @property
    def h(self) -> int:
        return len(self.rows)

    @property
    def w(self) -> int:
        return len(self.cols)

    @property
    def dot_product_length(self) -> int:
        return self.k - self.k % self.r

    def to_bytes(self) -> bytes:
        """52 bytes: k u32 | r u16 | mma_type u16 (0) | rows 6B | cols 6B | 32-byte zero trailer (dense)."""
        return (
            struct.pack("<IHH", self.k, self.r, 0)
            + self.rows_pattern.to_bytes()
            + self.cols_pattern.to_bytes()
            + bytes(32)
        )


def job_key(header: bytes, cfg: MiningConfig) -> bytes:
    assert len(header) == 76
    return b3(header + cfg.to_bytes())


def check_consensus_params(cfg: MiningConfig, m: int, n: int) -> None:
    """Subset of public_params_sanity_check plus the rank-penalty floor; raises on violation."""
    k, r, h, w = cfg.k, cfg.r, cfg.h, cfg.w
    dpl = cfg.dot_product_length
    assert r & (r - 1) == 0 and 32 <= r <= 1024, "r must be a power of two in [32, 1024]"
    assert r >= PENALTY_BASE_RANK, "r < 128 is rejected after the rank-penalty fork"
    assert k <= 1 << 16 and k % 64 == 0 and 16 * r <= k <= 4 * r * r and k >= 1024, "k out of range"
    assert h % TILE_H_ALIGN == 0 and w % TILE_H_ALIGN == 0, "h and w must be even"
    assert 32 <= h * w <= 256, "h*w must be in [32, 256]"
    assert dpl % 8 == 0
    assert m <= 1 << 24 and n <= 1 << 24
    assert (h + w) * dpl <= 1 << 22, "worker input > 4 MiB"
    assert m % cfg.rows_pattern.period() == 0 and n % cfg.cols_pattern.period() == 0, (
        "the reference miner needs m, n multiples of the pattern periods"
    )
    assert max(cfg.rows) < m and max(cfg.cols) < n


# ---------------------------------------------------------------------------
# Commitment and seeds
# ---------------------------------------------------------------------------


def matrix_hash(mat_rowmajor_i8: np.ndarray, key: bytes) -> bytes:
    """Keyed BLAKE3 of the row-major int8 bytes, zero-padded to 1024 B (equals the Merkle root)."""
    return b3(pad_to_chunk(np.ascontiguousarray(mat_rowmajor_i8, dtype=np.int8).tobytes()), key)


def bind_root(root: bytes, dim: int, salt: bytes) -> bytes:
    return b3(root + struct.pack("<I", dim) + bytes(28), salt)


def noise_seeds(jk: bytes, hash_a: bytes, hash_b: bytes, m: int, n: int, salted: bool = True):
    """Returns (bound_a, bound_b, b_noise_seed, a_noise_seed)."""
    if salted:
        ba, bb = bind_root(hash_a, m, SEED_SALT_A), bind_root(hash_b, n, SEED_SALT_B)
    else:
        ba, bb = hash_a, hash_b
    b_seed = b3(jk + bb)
    a_seed = b3(b_seed + ba)
    return ba, bb, b_seed, a_seed


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------


def _prng_block(index: int, label: bytes, key: bytes, slot: int) -> bytes:
    msg = bytearray(64)
    struct.pack_into("<i", msg, slot * 4, index + 1)
    msg[32:] = label
    return b3(bytes(msg), key)


def uniform_rows(label: bytes, key: bytes, row_indices, r: int) -> np.ndarray:
    """Rows of the uniform factor (A_L or B_R^T), int8 in [-32, 31]; row i is flat bytes [i*r, (i+1)*r)."""
    assert r % DIGEST == 0
    per_row = r // DIGEST
    out = np.empty((len(row_indices), r), dtype=np.int8)
    for j, i in enumerate(row_indices):
        raw = b"".join(_prng_block(int(i) * per_row + b, label, key, 0) for b in range(per_row))
        out[j] = (np.frombuffer(raw, dtype=np.uint8) & 63).astype(np.int16) - 32
    return out


def permutation_pairs(label: bytes, key: bytes, k: int, r: int) -> np.ndarray:
    """k x 2 (first, second) indices: row l of the sparse factor has +1 at first, -1 at second."""
    nblocks = -(-k // 8)
    raw = b"".join(_prng_block(i, label, key, 1) for i in range(nblocks))
    u = np.frombuffer(raw, dtype="<u4")[:k].astype(np.uint64)
    first = u & (r - 1)
    second = first ^ (1 + (((r - 1) * u) >> 32))
    return np.stack([first, second], axis=1).astype(np.int64)


def apply_perm(uniform: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """E[i, l] = U[i, first_l] - U[i, second_l]; result in [-63, 63]."""
    u = uniform.astype(np.int16)
    return (u[:, pairs[:, 0]] - u[:, pairs[:, 1]]).astype(np.int8)


# ---------------------------------------------------------------------------
# Jackpot
# ---------------------------------------------------------------------------


def rotl32(x: np.ndarray, n: int) -> np.ndarray:
    x = x.astype(np.uint32)
    return ((x << np.uint32(n)) | (x >> np.uint32(32 - n))).astype(np.uint32)


def jackpot_hash(words: np.ndarray, a_seed: bytes) -> bytes:
    return b3(np.asarray(words, dtype="<u4").tobytes(), a_seed)


def nbits_to_target(nbits: int) -> int:
    exp, mant = nbits >> 24, nbits & 0xFFFFFF
    if mant == 0 or exp == 0 or mant & 0x800000:
        return 0
    return mant >> (8 * (3 - exp)) if exp <= 3 else mant << (8 * (exp - 3))


def _scale(target: int, factor: int) -> int:
    return U256_MAX if target > U256_MAX // factor else target * factor


def difficulty_factor(cfg: MiningConfig) -> int:
    return cfg.h * cfg.w * cfg.dot_product_length


def penalized_factor(cfg: MiningConfig) -> int:
    return cfg.h * cfg.w * (cfg.dot_product_length // cfg.r) * PENALTY_BASE_RANK


def hit_bound(nbits: int, cfg: MiningConfig) -> int:
    """Effective inclusive bound: both the plain and the rank-penalized check must pass."""
    t = nbits_to_target(nbits)
    return min(_scale(t, difficulty_factor(cfg)), _scale(t, penalized_factor(cfg)))


def nbits_bracketing(h: int, factor: int) -> tuple[int, int]:
    """(nbits_hi, nbits_lo): target(hi)*factor >= h > target(lo)*factor, as tight as compact allows."""
    t = -(-h // factor)
    for exp in range(3, 34):
        s = 1 << (8 * (exp - 3))
        mant = -(-t // s)
        if mant <= 0x7FFFFF:
            break
    assert mant >= 2
    return (exp << 24) | mant, (exp << 24) | (mant - 1)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


@dataclass
class GoldenResult:
    m: int
    n: int
    cfg: MiningConfig
    salted: bool
    header: bytes
    job_key: bytes
    hash_a: bytes  # raw keyed roots (what goes on the wire)
    hash_b: bytes
    bound_a: bytes  # salted roots (equal to raw when salted=False)
    bound_b: bytes
    b_seed: bytes
    a_seed: bytes
    A: np.ndarray  # m x k int8
    B: np.ndarray  # k x n int8
    A_L: np.ndarray  # m x r int8
    perm_a: np.ndarray  # k x 2 (A_R^T rows)
    perm_b: np.ndarray  # k x 2 (B_L rows)
    B_RT: np.ndarray  # n x r int8
    E_A: np.ndarray  # m x k int8
    E_B: np.ndarray  # k x n int8
    A_noised: np.ndarray  # m x k int16 (values in [-127, 127])
    B_noised: np.ndarray  # k x n int16
    tile_rows: np.ndarray  # Tr x h global row indices
    tile_cols: np.ndarray  # Tc x w global col indices
    tile_xor: np.ndarray  # Tr x Tc x nchunks uint32, XOR of the tile after each chunk
    jackpot: np.ndarray  # Tr x Tc x 16 uint32
    hashes: list = field(default_factory=list)  # Tr x Tc list of 32-byte digests
    C_final: np.ndarray | None = None  # m x n int32 accumulator after the last full chunk
    acc_max_abs: int = 0

    def hash_ints(self) -> np.ndarray:
        return np.array([[int.from_bytes(h, "little") for h in row] for row in self.hashes], dtype=object)

    def hits(self, nbits: int | None = None) -> list[tuple[int, int]]:
        """Tile coordinates (ti, tj) that meet the bound, in the reference miner's scan order."""
        bound = hit_bound(header_nbits(self.header) if nbits is None else nbits, self.cfg)
        return [
            (i, j)
            for i in range(len(self.tile_rows))
            for j in range(len(self.tile_cols))
            if int.from_bytes(self.hashes[i][j], "little") <= bound
        ]


def random_signal(rng: np.random.Generator, shape, lo: int = SIGNAL_MIN, hi: int = SIGNAL_MAX) -> np.ndarray:
    return rng.integers(lo, hi + 1, size=shape, dtype=np.int64).astype(np.int8)


def run(
    header: bytes,
    cfg: MiningConfig,
    A: np.ndarray,
    B: np.ndarray,
    salted: bool = True,
    keep_c: bool = True,
) -> GoldenResult:
    m, k = A.shape
    k2, n = B.shape
    assert k == k2 == cfg.k
    assert A.dtype == np.int8 and B.dtype == np.int8
    r = cfg.r

    jk = job_key(header, cfg)
    hash_a = matrix_hash(A, jk)
    hash_b = matrix_hash(np.ascontiguousarray(B.T), jk)
    ba, bb, b_seed, a_seed = noise_seeds(jk, hash_a, hash_b, m, n, salted)

    A_L = uniform_rows(SEED_LABEL_A, a_seed, range(m), r)
    perm_a = permutation_pairs(SEED_LABEL_A, a_seed, k, r)
    perm_b = permutation_pairs(SEED_LABEL_B, b_seed, k, r)
    B_RT = uniform_rows(SEED_LABEL_B, b_seed, range(n), r)
    E_A = apply_perm(A_L, perm_a)
    E_B = np.ascontiguousarray(apply_perm(B_RT, perm_b).T)
    A_n = A.astype(np.int16) + E_A
    B_n = B.astype(np.int16) + E_B

    tile_rows = cfg.rows_pattern.partition(m)
    tile_cols = cfg.cols_pattern.partition(n)
    nchunks = k // r
    # float64 GEMM is exact here: every partial sum is an integer below 2^31 < 2^53
    Af = A_n.astype(np.float64)
    Bf = B_n.astype(np.float64)
    C = np.zeros((m, n), dtype=np.int64)
    tile_xor = np.zeros((len(tile_rows), len(tile_cols), nchunks), dtype=np.uint32)
    acc_max = 0
    for c in range(nchunks):
        C += np.rint(Af[:, c * r : (c + 1) * r] @ Bf[c * r : (c + 1) * r, :]).astype(np.int64)
        acc_max = max(acc_max, int(np.abs(C).max()))
        Cu = C.astype(np.int32).view(np.uint32)
        sub = Cu[tile_rows[:, :, None, None], tile_cols[None, None, :, :]]  # Tr,h,Tc,w
        x = np.bitwise_xor.reduce(np.bitwise_xor.reduce(sub, axis=3), axis=1)
        tile_xor[:, :, c] = x
    assert acc_max < 1 << 31, "int32 accumulator overflow (impossible for legal inputs)"

    jackpot = np.zeros((len(tile_rows), len(tile_cols), JACKPOT_SIZE), dtype=np.uint32)
    for c in range(nchunks):
        tid = c % JACKPOT_SIZE
        jackpot[:, :, tid] = rotl32(jackpot[:, :, tid], LROT) ^ tile_xor[:, :, c]
    hashes = [[jackpot_hash(jackpot[i, j], a_seed) for j in range(len(tile_cols))] for i in range(len(tile_rows))]

    return GoldenResult(
        m=m, n=n, cfg=cfg, salted=salted, header=header, job_key=jk,
        hash_a=hash_a, hash_b=hash_b, bound_a=ba, bound_b=bb, b_seed=b_seed, a_seed=a_seed,
        A=A, B=B, A_L=A_L, perm_a=perm_a, perm_b=perm_b, B_RT=B_RT, E_A=E_A, E_B=E_B,
        A_noised=A_n, B_noised=B_n, tile_rows=tile_rows, tile_cols=tile_cols,
        tile_xor=tile_xor, jackpot=jackpot, hashes=hashes,
        C_final=C.astype(np.int32) if keep_c else None, acc_max_abs=acc_max,
    )


def tile_from_strips(
    header: bytes,
    cfg: MiningConfig,
    m: int,
    n: int,
    hash_a: bytes,
    hash_b: bytes,
    row_idx,
    col_idx,
    a_rows: np.ndarray,
    bt_rows: np.ndarray,
    salted: bool = True,
) -> dict:
    """One tile from its opened strips (what a PlainProof reveals): rows of A and of B^T, k bytes each."""
    r, k = cfg.r, cfg.k
    jk = job_key(header, cfg)
    ba, bb, b_seed, a_seed = noise_seeds(jk, hash_a, hash_b, m, n, salted)
    ea = apply_perm(uniform_rows(SEED_LABEL_A, a_seed, row_idx, r), permutation_pairs(SEED_LABEL_A, a_seed, k, r))
    eb = apply_perm(uniform_rows(SEED_LABEL_B, b_seed, col_idx, r), permutation_pairs(SEED_LABEL_B, b_seed, k, r))
    an = (a_rows.astype(np.int64) + ea).astype(np.float64)
    bn = (bt_rows.astype(np.int64) + eb).astype(np.float64)
    acc = np.zeros((len(row_idx), len(col_idx)), dtype=np.int64)
    jp = np.zeros(JACKPOT_SIZE, dtype=np.uint32)
    xors = []
    for c in range(k // r):
        acc += np.rint(an[:, c * r : (c + 1) * r] @ bn[:, c * r : (c + 1) * r].T).astype(np.int64)
        x = np.bitwise_xor.reduce(acc.astype(np.int32).view(np.uint32).ravel())
        xors.append(int(x))
        jp[c % JACKPOT_SIZE] = rotl32(jp[c % JACKPOT_SIZE], LROT) ^ np.uint32(x)
    return dict(job_key=jk, a_seed=a_seed, b_seed=b_seed, xors=xors, jackpot=jp, hash=jackpot_hash(jp, a_seed))


# ---------------------------------------------------------------------------
# Test-vector I/O
# ---------------------------------------------------------------------------

_BYTES_FIELDS = ["header", "job_key", "hash_a", "hash_b", "bound_a", "bound_b", "b_seed", "a_seed"]
_ARRAY_FIELDS = [
    "A", "B", "A_L", "perm_a", "perm_b", "B_RT", "E_A", "E_B", "A_noised", "B_noised",
    "tile_rows", "tile_cols", "tile_xor", "jackpot",
]


def save_npz(res: GoldenResult, path: str) -> None:
    d = {f: np.frombuffer(getattr(res, f), dtype=np.uint8) for f in _BYTES_FIELDS}
    d.update({f: getattr(res, f) for f in _ARRAY_FIELDS})
    d["hashes"] = np.frombuffer(b"".join(h for row in res.hashes for h in row), dtype=np.uint8).reshape(
        len(res.tile_rows), len(res.tile_cols), 32
    )
    if res.C_final is not None:
        d["C_final"] = res.C_final
    d["dims"] = np.array([res.m, res.n, res.cfg.k, res.cfg.r, int(res.salted), res.acc_max_abs], dtype=np.int64)
    d["rows_pattern"] = np.array(res.cfg.rows, dtype=np.int64)
    d["cols_pattern"] = np.array(res.cfg.cols, dtype=np.int64)
    np.savez_compressed(path, **d)


def load_npz(path: str) -> GoldenResult:
    z = np.load(path)
    m, n, k, r, salted, acc_max = (int(x) for x in z["dims"])
    cfg = MiningConfig(k=k, r=r, rows=tuple(int(x) for x in z["rows_pattern"]), cols=tuple(int(x) for x in z["cols_pattern"]))
    hs = z["hashes"]
    return GoldenResult(
        m=m, n=n, cfg=cfg, salted=bool(salted),
        **{f: z[f].tobytes() for f in _BYTES_FIELDS},
        **{f: z[f] for f in _ARRAY_FIELDS},
        hashes=[[hs[i, j].tobytes() for j in range(hs.shape[1])] for i in range(hs.shape[0])],
        C_final=z["C_final"] if "C_final" in z.files else None,
        acc_max_abs=acc_max,
    )


def dump(res: GoldenResult, max_tiles: int = 2) -> str:
    """Human-readable dump of the scalar intermediates and the first tiles."""
    lines = [
        f"m={res.m} n={res.n} k={res.cfg.k} r={res.cfg.r} h={res.cfg.h} w={res.cfg.w} salted={res.salted}",
        *(f"{f:8s} {getattr(res, f).hex()}" for f in _BYTES_FIELDS),
        f"perm_a[:4]={res.perm_a[:4].tolist()} perm_b[:4]={res.perm_b[:4].tolist()}",
        f"A_L[0,:8]={res.A_L[0, :8].tolist()} B_RT[0,:8]={res.B_RT[0, :8].tolist()}",
        f"tiles {len(res.tile_rows)}x{len(res.tile_cols)} max|acc|={res.acc_max_abs}",
    ]
    for t in range(min(max_tiles, len(res.tile_cols))):
        lines.append(f"tile(0,{t}) rows={res.tile_rows[0].tolist()} cols[:8]={res.tile_cols[t][:8].tolist()}")
        lines.append(f"  xor={[hex(int(x)) for x in res.tile_xor[0, t]]}")
        lines.append(f"  jackpot={[hex(int(x)) for x in res.jackpot[0, t]]}")
        lines.append(f"  hash={res.hashes[0][t].hex()}")
    return "\n".join(lines)


MAINNET_ROWS = (0, 8)
MAINNET_COLS = tuple(b + o for b in range(0, 256, 8) for o in (0, 1))  # settings.py cols_pattern

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate (and optionally save) a golden test vector")
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--r", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nbits", type=lambda s: int(s, 0), default=0x1D2FFFFF)
    ap.add_argument("--legacy", action="store_true", help="pre-V3 unsalted seed chain")
    ap.add_argument("--out", help="write the vector to this .npz path")
    args = ap.parse_args()

    hdr = header_bytes(0, bytes(32), b"0123456789abcdef" * 2, 0x66666666, args.nbits)
    cfg = MiningConfig(k=args.k, r=args.r, rows=MAINNET_ROWS, cols=MAINNET_COLS)
    check_consensus_params(cfg, args.m, args.n)
    rng = np.random.default_rng(args.seed)
    res = run(hdr, cfg, random_signal(rng, (args.m, args.k)), random_signal(rng, (args.k, args.n)), salted=not args.legacy)
    print(dump(res))
    print(f"hits at nbits={args.nbits:#x}: {res.hits()[:8]}")
    if args.out:
        save_npz(res, args.out)
        print(f"saved {args.out}")
