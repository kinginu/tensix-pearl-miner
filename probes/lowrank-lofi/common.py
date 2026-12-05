"""Shared helpers for the low-rank probe: golden noise for A = B = 0, per-chunk structure, and the column schemes.

Orientation (as in the exact-matmul and transcript probes): the A-side operand (rows i) goes to SrcB (7-bit multiplier side), the B-side
operand (columns j) to SrcA (5-bit side). A scheme turns one chunk into an A-side matrix (m x L) and a
B-side matrix (L x n) whose product is dC_c exactly; L is a multiple of 16 (one MVMUL inner group).
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "golden"))
import pearl_golden as pg  # noqa: E402

R = 128


def golden(seed: int, m: int = 256, n: int = 256, k: int = 4160):
    """Golden run with committed A = B = 0; returns a dict with AL, BR (r x n), pairs, A', B', per-chunk C."""
    # The label is kept byte-identical so the logged model results reproduce.
    hdr = pg.header_bytes(0, bytes(32), (b"x1-seed-%08d" % seed).ljust(32, b"\0"), 0x66666666, 0x1D2FFFFF)
    cfg = pg.MiningConfig(k=k, r=R, rows=pg.MAINNET_ROWS, cols=pg.MAINNET_COLS)
    res = pg.run(hdr, cfg, np.zeros((m, k), np.int8), np.zeros((k, n), np.int8))
    nch = k // R
    Ap = res.A_noised.astype(np.int64)
    Bp = res.B_noised.astype(np.int64)
    C = np.zeros((nch, m, n), np.int64)
    acc = np.zeros((m, n), np.int64)
    for c in range(nch):
        acc = acc + Ap[:, c * R:(c + 1) * R] @ Bp[c * R:(c + 1) * R, :]
        C[c] = acc
    # tie the per-chunk C to the golden transcript: same XOR over every hash tile after every chunk
    Cu = C.astype(np.int32).view(np.uint32)
    tr, tc = res.tile_rows, res.tile_cols
    for c in range(nch):
        sub = Cu[c][tr[:, :, None, None], tc[None, None, :, :]]
        x = np.bitwise_xor.reduce(np.bitwise_xor.reduce(sub, axis=3), axis=1)
        assert np.array_equal(x, res.tile_xor[:, :, c]), "per-chunk C does not reproduce the golden tile XOR"
    return dict(
        AL=res.A_L.astype(np.int64), BR=res.B_RT.T.astype(np.int64), pa=res.perm_a, pb=res.perm_b,
        Ap=Ap, Bp=Bp, C=C, nch=nch, m=m, n=n, k=k, b_seed=res.b_seed, a_seed=res.a_seed,
    )


def pairs_from_key(label: bytes, key: bytes, k: int = 4160) -> np.ndarray:
    return pg.permutation_pairs(label, key, k, R)


def chunk_hits(pb: np.ndarray, c: int):
    """Hits of chunk c on the BR rows: list per row b of (l_local, sign), sign +1 for first, -1 for second."""
    hits = [[] for _ in range(R)]
    for t in range(R):
        f, s = pb[c * R + t]
        hits[f].append((t, 1))
        hits[s].append((t, -1))
    return hits


def hit_counts(pb: np.ndarray, nch: int) -> np.ndarray:
    """nch x 128 hit counts h_b per chunk."""
    h = np.zeros((nch, R), np.int64)
    for c in range(nch):
        blk = pb[c * R:(c + 1) * R]
        np.add.at(h[c], blk[:, 0], 1)
        np.add.at(h[c], blk[:, 1], 1)
    return h


def classes_for(h: int, variant: str = "bin") -> list[int]:
    """Parity-class list for a row with h hits: class q holds 2^q * m with |m| <= 63 (gap 5)."""
    if h == 0:
        return []
    if variant == "bin":  # classes 0..q-1 cover 63 (2^q - 1) >= 63 h
        q = int(np.ceil(np.log2(h + 1)))
        return list(range(q))
    if variant == "ee":  # prefer repeated class 1 over class 2 where it costs no extra column
        if h == 1:
            return [0]
        if h <= 3:
            return [0, 1]
        if h <= 5:
            return [0, 1, 1]
        return classes_for(h, "bin")
    raise ValueError(variant)


def split_classes(T: np.ndarray, cls: list[int]) -> list[np.ndarray]:
    """Per element of T, parts p_q = 2^q m_q (|m_q| <= 63) with sum = T; greedy from the highest class."""
    rem = T.copy()
    order = sorted(range(len(cls)), key=lambda t: -cls[t])
    parts = [None] * len(cls)
    # capacity of the classes still to be filled below each position
    for pos, t in enumerate(order):
        q = cls[t]
        below = sum(63 * (1 << cls[u]) for u in order[pos + 1:])
        if q == 0 and pos == len(order) - 1:
            assert np.all(np.abs(rem) <= 63), "class split overflow"
            parts[t] = rem.copy()
            rem = rem - parts[t]
            continue
        step = 1 << q
        need = np.maximum(np.abs(rem) - below, 0)
        mm = np.minimum((need + step - 1) // step, 63)
        p = np.sign(rem) * mm * step
        parts[t] = p
        rem = rem - p
    assert np.all(rem == 0), "class split did not terminate"
    return parts


class Chunk:
    """One chunk in a scheme: A-side (m x L), B-side (L x n), lane classes; L multiple of 16."""

    def __init__(self, A, B, tag=None):
        assert A.shape[1] == B.shape[0] and A.shape[1] % 16 == 0
        self.A, self.B, self.tag = A, B, tag

    @property
    def L(self):
        return self.A.shape[1]


def pad_lanes(cols_a, cols_b, m, n):
    """Pads a lane (list of columns) to 8 with zero columns."""
    while len(cols_a) % 8:
        cols_a.append(np.zeros(m, np.int64))
        cols_b.append(np.zeros(n, np.int64))


def assemble(lanes_a, lanes_b, m, n):
    """lanes_*: list of lanes, each a list of 8 columns. Pads to an even lane count (16 per group)."""
    if len(lanes_a) % 2:
        lanes_a.append([np.zeros(m, np.int64)] * 8)
        lanes_b.append([np.zeros(n, np.int64)] * 8)
    A = np.stack([c for ln in lanes_a for c in ln], axis=1) if lanes_a else np.zeros((m, 16), np.int64)
    B = np.stack([c for ln in lanes_b for c in ln], axis=0) if lanes_b else np.zeros((16, n), np.int64)
    if not lanes_a:
        pass
    return A, B


def to_lanes(cols_a, cols_b, m, n):
    cols_a, cols_b = list(cols_a), list(cols_b)
    pad_lanes(cols_a, cols_b, m, n)
    return ([cols_a[i:i + 8] for i in range(0, len(cols_a), 8)], [cols_b[i:i + 8] for i in range(0, len(cols_b), 8)])


# ---------------------------------------------------------------------------
# Schemes. Each returns a list of Chunk (one per chunk) for golden data g.
# ---------------------------------------------------------------------------


def y_total(g, c):
    """m x 128: Y[i, b] = sum over hits on row b of sign * A'[i, l] (merged, uncapped)."""
    m = g["m"]
    Ac = g["Ap"][:, c * R:(c + 1) * R]
    pb = g["pb"][c * R:(c + 1) * R]
    Y = np.zeros((m, R), np.int64)
    np.add.at(Y.T, pb[:, 0], Ac.T)
    np.add.at(Y.T, pb[:, 1], -Ac.T)
    return Y


def scheme_baseline(g, c):
    A = g["Ap"][:, c * R:(c + 1) * R]
    B = g["Bp"][c * R:(c + 1) * R, :]
    return Chunk(A, B, "baseline")


def _rowcols_cap(g, c, cap):
    """Columns (a, row b) with at most cap hits per column, in row order."""
    hits = chunk_hits(g["pb"], c)
    Ac = g["Ap"][:, c * R:(c + 1) * R]
    out = []
    for b in range(R):
        hb = hits[b]
        step = cap if cap else max(len(hb), 1)
        for s in range(0, len(hb), step):
            grp = hb[s:s + step]
            a = sum(sg * Ac[:, t] for t, sg in grp)
            out.append((a, b, len(grp)))
    return out


def scheme_cap(g, c, cap, BR=None, order="row"):
    """Merged columns, at most cap hits each (cap 0: uncapped). order 'row' or 'class' (2-hit lanes apart)."""
    BR = g["BR"] if BR is None else BR
    m, n = g["m"], g["n"]
    cols = _rowcols_cap(g, c, cap)
    if order == "class":
        cols = sorted(cols, key=lambda x: x[2])
        la, lb = [], []
        for hcount in sorted(set(x[2] for x in cols)):
            sel = [x for x in cols if x[2] == hcount]
            a2, b2 = to_lanes([x[0] for x in sel], [BR[x[1]] for x in sel], m, n)
            la += a2
            lb += b2
    else:
        la, lb = to_lanes([x[0] for x in cols], [BR[x[1]] for x in cols], m, n)
    A, B = assemble(la, lb, m, n)
    return Chunk(A, B, f"cap{cap}")


def scheme_cap_shift(g, c, cap=2):
    """cap-2 merged with the free per-(chunk, j) shift t_j in {0, 1} that minimises bad (merged row, j) entries."""
    BR = g["BR"]
    cols = _rowcols_cap(g, c, cap)
    merged_rows = sorted(set(b for _, b, hc in cols if hc >= 2))
    sub = BR[merged_rows]
    bad0 = (sub == -32).sum(0)
    bad1 = (sub == 31).sum(0)
    t = (bad1 < bad0).astype(np.int64)
    ch = scheme_cap(g, c, cap, BR=BR + t[None, :])
    ch.tag = "cap2_shift"
    ch.extra = dict(bad=np.minimum(bad0, bad1))
    return ch


def scheme_pcm(g, c, variant="bin"):
    """Parity-class merge: per used row b, classes from classes_for(h_b); the host splits Y_tot per row i.
    Lanes hold a single class (pure-class lanes); bfp8-compatible lane pairing (class 0 never next to class >= 2)."""
    BR = g["BR"]
    m, n = g["m"], g["n"]
    Y = y_total(g, c)
    h = hit_counts(g["pb"][c * R:(c + 1) * R], 1)[0]
    bycls = {}
    for b in range(R):
        cl = classes_for(int(h[b]), variant)
        if not cl:
            continue
        parts = split_classes(Y[:, b], cl)
        for q, p in zip(cl, parts):
            bycls.setdefault(q, ([], [], []))
            bycls[q][0].append(p)
            bycls[q][1].append(BR[b])
            bycls[q][2].append(b)
    lanes = []  # (class, lane_a, lane_b)
    for q in sorted(bycls):
        la, lb = to_lanes(bycls[q][0], bycls[q][1], m, n)
        rws = list(bycls[q][2]) + [-1] * (-len(bycls[q][2]) % 8)
        lanes += [(q, x, y, rws[8 * t:8 * t + 8]) for t, (x, y) in enumerate(zip(la, lb))]
    # pair lanes into groups of 16: same or adjacent classes first so bfp8 blocks stay exact
    lanes.sort(key=lambda x: x[0])
    A, B = assemble([x[1] for x in lanes], [x[2] for x in lanes], m, n)
    ch = Chunk(A, B, f"pcm_{variant}")
    ch.rows = np.array([r for x in lanes for r in x[3]] + [-1] * (A.shape[1] - 8 * len(lanes)))
    ch.lane_class = [x[0] for x in lanes]
    return ch


def scheme_cap1(g, c):
    ch = scheme_cap(g, c, 1)
    ch.tag = "cap1"
    return ch


def scheme_twin(g, c):
    """cap-2 merged with BRc (-32 -> 0) on merged rows, plus D-lanes: per merged row a copy of Y_tot with
    B-side -32 * [BR == -32] (every product a multiple of 32). Rows with h = 1 keep -32 in place."""
    BR = g["BR"]
    m, n = g["m"], g["n"]
    Y = y_total(g, c)
    h = hit_counts(g["pb"][c * R:(c + 1) * R], 1)[0]
    cols = _rowcols_cap(g, c, 2)
    main_a, main_b, d_a, d_b = [], [], [], []
    BRc = np.where(BR == -32, 0, BR)
    for a, b, hc in cols:
        main_a.append(a)
        main_b.append(BRc[b] if h[b] >= 2 else BR[b])
    for b in range(R):
        if h[b] >= 2:
            # Y_tot may exceed 7 significant bits: split into class parts of 7-bit width (m 2^q, |m| <= 127)
            T = Y[:, b]
            hi = np.sign(T) * (np.abs(T) // 128) * 128  # multiple of 128 below 1024: few significant bits
            lo = T - hi
            assert np.all(np.abs(lo) <= 127) and np.all(np.abs(T) < 1024)
            d_a.append(lo)
            d_b.append(-32 * (BR[b] == -32).astype(np.int64))
            if np.any(hi):
                d_a.append(hi)
                d_b.append(-32 * (BR[b] == -32).astype(np.int64))
    la, lb = to_lanes(main_a, main_b, m, n)
    da, db = to_lanes(d_a, d_b, m, n)
    A, B = assemble(la + da, lb + db, m, n)
    return Chunk(A, B, "twin")


SCHEMES = {
    "baseline": scheme_baseline,
    "cap1": scheme_cap1,
    "cap2": lambda g, c: scheme_cap(g, c, 2),
    "cap2_class": lambda g, c: scheme_cap(g, c, 2, order="class"),
    "uncapped": lambda g, c: scheme_cap(g, c, 0),
    "cap2_shift": scheme_cap_shift,
    "pcm": lambda g, c: scheme_pcm(g, c, "bin"),
    "pcm_ee": lambda g, c: scheme_pcm(g, c, "ee"),
    "twin": scheme_twin,
}
