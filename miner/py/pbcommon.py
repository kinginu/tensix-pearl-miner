"""Shared miner pieces: protocol parameters, synthetic jobs, nonce placement, seeds, and the ctypes view of the C++ library."""

from __future__ import annotations

import ctypes
import os
import re
import struct
import sys

import numpy as np
from blake3 import blake3

HERE = os.path.dirname(os.path.abspath(__file__))
MINER = os.path.dirname(HERE)                  # miner/
ROOT = os.path.dirname(MINER)                  # repository root
# Device architecture: blackhole/ or wormhole/ holds the device library and kernels (set by miner/pearl-miner)
ARCH = os.environ.get("PEARL_ARCH", "blackhole")
assert ARCH in ("blackhole", "wormhole"), f"PEARL_ARCH must be blackhole or wormhole, not {ARCH!r}"
ARCH_DIR = os.path.join(ROOT, ARCH)
KERNEL_DIR = os.path.join(ARCH_DIR, "kernels")
DEFAULT_LIB = os.path.join(ARCH_DIR, "build", "libpbminer.so")
with open(os.path.join(ROOT, "VERSION")) as _f:
    VERSION = _f.read().strip()
sys.path.insert(0, os.path.join(ROOT, "golden"))
import pearl_golden as pg  # noqa: E402

R = 128
K = 4160                    # committed k; the nonce lives in the k % r tail (columns 4096 .. 4159 of row 0)
DPL = K - K % R             # 4096 accumulated columns
NONCE_COL = DPL
NONCE_LEN = 9               # 63-bit counter as 9 base-128 digits, each stored as digit - 64 in [-64, 63]
CHIP_TAG = os.environ.get("PEARL_CHIP_TAG")   # multi-chip runs: one extra nonce byte (chip id) after the counter
if CHIP_TAG is not None:
    assert 0 <= int(CHIP_TAG) < 64
    NONCE_LEN += 1
# pool runs: per-process random bytes after the chip id, so a restarted miner never repeats a committed A
NONCE_SALT = [(b & 127) - 64 for b in bytes.fromhex(os.environ.get("PEARL_NONCE_SALT", ""))]
assert len(NONCE_SALT) <= 16
NONCE_LEN += len(NONCE_SALT)
# What the supervisor applied to this chip before the start (miner/undervolt); only recorded in the run logs
UNDERVOLT = os.environ.get("PEARL_UNDERVOLT_APPLIED", "")
# Worker cores come from the opened device. PEARL_NCORES set by the user (not "0", not exported by env.sh, which marks
# its own value with PEARL_NCORES_SRC=env) is an expectation that must match it (check_ncores).
_NC = os.environ.get("PEARL_NCORES", "")
NCORES_EXPECTED = int(_NC) if _NC not in ("", "0") and os.environ.get("PEARL_NCORES_SRC") != "env" else None
# Chunks per A' transfer: Blackhole 4; Wormhole 8 (its configuration sweep), 4 when PB_W6 is in effect (L1)
DEV_DEFAULTS = {"blackhole": dict(G=4), "wormhole": dict(G=8)}[ARCH]


def wh_w6_expected(panels: int, env=os.environ) -> bool:
    """Whether wormhole/dev.cpp will run PB_W6, decided from the same inputs and with the same value rules."""
    v, k = env.get("PB_W6"), env.get("PB_KERNEL")
    if v is not None and v not in ("0", "1"):
        raise ValueError(f"PB_W6='{v}' must be 0 or 1")
    if v is not None:
        return v == "1"
    if k:
        return False
    shares = [int(x) for x in env["PB_PSPLIT"].split(",")] if env.get("PEARL_MESH") and env.get("PB_PSPLIT") else [panels]
    return all(x % 2 == 0 for x in shares)


def default_g(panels: int, env=os.environ) -> int:
    """A' transfer size for this run when --g is not given."""
    if ARCH == "wormhole" and wh_w6_expected(panels, env):
        return 4
    return DEV_DEFAULTS["G"]
# Default rate that sets the offline share bound: per core on Blackhole (the burst rate of the 11 x 10 grid at 1350 MHz
# divided by its cores), a fixed total on Wormhole
NOMINAL_TMACS_CORE = {"blackhole": 137.4 / 110, "wormhole": None}[ARCH]
NOMINAL_TMACS_FIXED = 137.4
CT = 3
KGT = 16                    # K tiles per B' DRAM page (16 x 3 x 1088 = 52224 B)
APT, RPS = 32, 5            # A' pages of 32 K tiles, odd row stride (as in the transcript grid)
TILE_B = 1088
CFG = pg.MiningConfig(k=K, r=R, rows=tuple(range(16)), cols=tuple(range(16)))
HW = 256


def n_for_panels(p: int, ncores: int) -> int:
    """Matrix width n of a pass: every worker core walks p panels of CT tile columns."""
    return ncores * CT * 32 * p


def check_ncores(ncores: int, grid: str = "") -> str | None:
    """None if PEARL_NCORES is unset or equals the device's core count, else the error text."""
    if NCORES_EXPECTED is None or NCORES_EXPECTED == ncores:
        return None
    return (f"PEARL_NCORES={NCORES_EXPECTED} but the device has {ncores} worker cores{' (' + grid + ')' if grid else ''}; "
            "unset PEARL_NCORES to use the device's grid, or set it to the device's count")


def nominal_tmacs(ncores: int) -> float:
    """Default rate for the offline share bound (only the expected number of shares depends on it)."""
    return NOMINAL_TMACS_CORE * ncores if NOMINAL_TMACS_CORE else NOMINAL_TMACS_FIXED


# Exit code of the miners for a configuration error (core-count mismatch, invalid switch, buffers too large, dispatch
# refused, ...): the supervisor disables the chip at once instead of restarting it
EXIT_CONFIG = 6
# Blackhole, dispatch auto (miner/py/dispatch.py): tt-metal refused Ethernet dispatch; the caller opens again with Tensix
EXIT_DISPATCH_REFUSED = 7
_RAMP_RE = re.compile(r"[0-9]+(\.[0-9]+)?")


def parse_ramp_ms(v) -> float:
    """PB_RAMP_MS / --ramp-ms: a non-negative decimal number of milliseconds (digits, optional fraction); unset = 0.
    The same grammar as mine.sh and blackhole/dev.cpp. Raises ValueError otherwise."""
    if v is None or str(v) == "":
        return 0.0
    if not _RAMP_RE.fullmatch(str(v)):
        raise ValueError(f"PB_RAMP_MS / --ramp-ms must be a non-negative number of milliseconds (digits, optional fraction), not {v!r}")
    return float(v)


# pb_open return codes (blackhole/dev.cpp, wormhole/dev.cpp); all of them are configuration errors
PB_OPEN_ERRORS = {
    -2: "shape not supported (m, ring, chunk or page parameters)",
    -3: "worker rows are not contiguous in NoC coordinates",
    -4: "worker columns cannot be covered by the A' multicast rectangles",
    -5: "invalid kernel switch",
    -7: "PB_W6=1 needs an even panel count",
    -8: "the buffers do not fit in device DRAM (use fewer --panels)",
    -9: "tt-metal refused to open the device (see the message above)",
    -10: "PB_GRID_NX / PB_GRID_NY must be positive integers",
    -11: "PB_PSPLIT panels do not add up to chips x panels",
    -12: "the circular buffers do not fit L1 (PB_W6 needs --g 4 on Wormhole)",
    -13: "the buffers do not fit the DRAM banks chosen by PB_DRAM_BANKS (use more banks or fewer --panels)",
    -14: "tt-metal refused Ethernet dispatch (stock tt-metal cannot open Blackhole with it; the patch is in patches/README.md)",
}


def nonce_bytes(counter: int) -> np.ndarray:
    assert 0 <= counter < 1 << 63
    d = [((counter >> (7 * i)) & 127) - 64 for i in range(9)]
    return np.array(d + ([int(CHIP_TAG)] if CHIP_TAG is not None else []) + NONCE_SALT, dtype=np.int8)


def synthetic_header(run_seed: int, job: int, timestamp: int, nbits: int = 0x1D2FFFFF) -> bytes:
    prev = blake3(b"tensix-pearl-miner synthetic prev" + struct.pack("<QQ", run_seed, job)).digest()
    mroot = blake3(b"tensix-pearl-miner synthetic merkle" + struct.pack("<QQ", run_seed, job)).digest()
    return pg.header_bytes(0x20000000, prev, mroot, timestamp, nbits)


def share_nbits(hits_per_s: float, macs_per_s: float) -> int:
    """Compact nbits whose share bound gives about hits_per_s at macs_per_s (hits per MAC = target / 2^256)."""
    t = int((1 << 256) * hits_per_s / macs_per_s)
    hi, _ = pg.nbits_bracketing(t * pg.difficulty_factor(CFG), pg.difficulty_factor(CFG))
    return hi


class Job:
    """Everything fixed per header: job key, B commitment (B = 0), b_seed, and a reusable A buffer for hash_a."""

    def __init__(self, header: bytes, m: int, n: int):
        pg.check_consensus_params(CFG, m, n)
        assert NONCE_COL + NONCE_LEN <= K
        self.header, self.m, self.n = header, m, n
        self.job_key = pg.job_key(header, CFG)
        self.hash_b = blake3(bytes(n * K), key=self.job_key, max_threads=blake3.AUTO).digest()   # n*K is a multiple of 1024
        self.bound_b = pg.bind_root(self.hash_b, n, pg.SEED_SALT_B)
        self.b_seed = pg.b3(self.job_key + self.bound_b)
        self.abuf = bytearray(m * K)   # committed A: zeros + nonce; m*K is a multiple of 1024

    def nonce_seeds(self, counter: int):
        """(hash_a, a_seed) for this nonce."""
        nb = nonce_bytes(counter)
        self.abuf[NONCE_COL:NONCE_COL + NONCE_LEN] = nb.tobytes()
        hash_a = blake3(self.abuf, key=self.job_key, max_threads=blake3.AUTO).digest()
        bound_a = pg.bind_root(hash_a, self.m, pg.SEED_SALT_A)
        return hash_a, pg.b3(self.b_seed + bound_a)

    def committed_a(self, counter: int) -> np.ndarray:
        A = np.zeros((self.m, K), np.int8)
        A[0, NONCE_COL:NONCE_COL + NONCE_LEN] = nonce_bytes(counter)
        return A


def load_lib(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    P, U, I = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int
    lib.pb_gen_a.argtypes = [P, U, U, U, U, U, P, P, I]
    lib.pb_gen_b.argtypes = [P, U, U, U, U, U, P, P, I]
    lib.pb_uniform_rows.argtypes = [P, ctypes.c_char, U, U, U, P]
    lib.pb_pairs.argtypes = [P, ctypes.c_char, U, U, P]
    lib.pb_enc_tiles.argtypes = [P, U, U, P]
    for f in ("pb_gen_a", "pb_gen_b", "pb_uniform_rows", "pb_pairs", "pb_enc_tiles"):
        getattr(lib, f).restype = I
    return lib


def ptr(a) -> ctypes.c_void_p:
    if isinstance(a, (bytes, bytearray)):
        return ctypes.cast(ctypes.c_char_p(bytes(a)), ctypes.c_void_p)
    return ctypes.c_void_p(a.ctypes.data) if a is not None else None


def a_tiles_bytes(m: int) -> int:
    return (m // 32) * RPS * APT * TILE_B


def b_tiles_bytes(n: int) -> int:
    return (DPL // 32) * (n // 32) * TILE_B


def decode_tiles(buf: np.ndarray, R_: int, C_: int) -> np.ndarray:
    """bfp8_b tiles (row-major tile order) -> int values (exact for integers), for tests."""
    t = buf.reshape(-1, TILE_B)
    exp = t[:, :64].astype(np.int32)                       # tile, face*16 + row
    dat = t[:, 64:].reshape(-1, 4, 16, 16)                 # tile, face, row, col
    mag = (dat & 0x7F).astype(np.int64)
    sgn = np.where(dat & 0x80, -1, 1)
    e = exp.reshape(-1, 4, 16, 1) - 127
    val = np.where(exp.reshape(-1, 4, 16, 1) == 0, 0, sgn * (mag * (2.0 ** (e - 6)))).astype(np.int64)
    out = np.zeros((R_, C_), np.int64)
    nt = C_ // 32
    for ti in range(t.shape[0]):
        rt, ct = divmod(ti, nt)
        for f in range(4):
            out[rt * 32 + (f // 2) * 16: rt * 32 + (f // 2) * 16 + 16, ct * 32 + (f % 2) * 16: ct * 32 + (f % 2) * 16 + 16] = val[ti, f]
    return out
