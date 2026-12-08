"""gen.py OUTDIR CLASS M N K SEED: writes one probe input directory.

CLASS: pearl (A'/B' rows from v4/golden_v4.py via stats_v4.build), uniform (random E4M3 bytes except 0x7F/0xFF),
struct (cells from pip/vectors/model_vectors.json, padded). Files: A.e4m3 (M x K), B.e4m3 (N x K) uint8 row-major,
A.bf16 / B.bf16 (same shape, uint16 BF16 bits for the probe), meta.txt "M N K".
"""
import json
import os
import sys

import numpy as np

V4 = os.environ.get("GOLDEN_V4_DIR", "")  # directory holding golden_v4.py and stats_v4.py (pearl class only)
sys.path.insert(0, V4)


def e4m3_to_bf16_table():
    t = np.zeros(256, np.uint16)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            t[b] = 0x7FC0  # NaN, never used
            continue
        if e == 0 and m == 0:
            t[b] = s << 15
            continue
        if e == 0:  # subnormal m * 2^-9, normalised
            p = m.bit_length() - 1
            exp, man = p - 9, (m << (7 - p)) & 0x7F
        else:
            exp, man = e - 7, m << 4
        t[b] = (s << 15) | ((exp + 127) << 7) | man
    return t


TABLE = e4m3_to_bf16_table()


def check_table():
    import golden_v4 as g
    for b in range(256):
        if b & 0x7F == 0x7F:
            continue
        assert g.e4m3_value(b) == g.bf16_value(int(TABLE[b])), b


def pearl_rows(rows, k, seed):
    import stats_v4 as s
    a_out, b_out = [], []
    for i in range((rows + 15) // 16):
        kind = "triangular" if i % 2 == 0 else "zeros"
        device = "B200" if (i // 2) % 2 == 0 else "H100"
        a, b = s.build(device, kind, k, seed * 100003 + i)
        a_out.append(a["a_prime"]), b_out.append(b["a_prime"])
    return np.concatenate(a_out)[:rows], np.concatenate(b_out)[:rows]


def uniform(shape, rng):
    x = rng.integers(0, 254, size=shape, dtype=np.int64)
    x = np.where(x >= 0x7F, x + 1, x)  # skip 0x7F, and 0xFF is out of range
    return x.astype(np.uint8)


def struct_cells(path, M, N, K, rng):
    """Each structural cell (a row, b row) goes on the diagonal; off-diagonal cells pair rows of different cells."""
    cells = json.load(open(path))
    cells = cells["cells"] if isinstance(cells, dict) else cells
    A = np.zeros((M, K), np.uint8)
    B = np.zeros((N, K), np.uint8)
    used = 0
    for c in cells:
        a, b = np.array(c["a"], np.uint8), np.array(c["b"], np.uint8)
        if len(a) != K or used >= min(M, N):
            continue
        A[used], B[used] = a, b
        used += 1
    return A, B, used


def main():
    out, cls, M, N, K, seed = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7])
    os.makedirs(out, exist_ok=True)
    check_table()
    rng = np.random.default_rng(seed)
    info = {}
    if cls == "pearl":
        A, _ = pearl_rows(M, K, seed)
        _, B = pearl_rows(N, K, seed + 7919)
    elif cls == "uniform":
        A, B = uniform((M, K), rng), uniform((N, K), rng)
    elif cls == "struct":
        A, B, info["struct_cells"] = struct_cells(sys.argv[7], M, N, K, rng)
    else:
        raise SystemExit("bad class")
    assert A.shape == (M, K) and B.shape == (N, K)
    assert not ((A & 0x7F) == 0x7F).any() and not ((B & 0x7F) == 0x7F).any()
    A.tofile(f"{out}/A.e4m3"), B.tofile(f"{out}/B.e4m3")
    TABLE[A].tofile(f"{out}/A.bf16"), TABLE[B].tofile(f"{out}/B.bf16")
    open(f"{out}/meta.txt", "w").write(f"{M} {N} {K}\n")
    json.dump(dict(cls=cls, M=M, N=N, K=K, seed=seed, **info), open(f"{out}/gen.json", "w"))
    print(f"gen {out} {cls} M={M} N={N} K={K} seed={seed} {info}")


if __name__ == "__main__":
    main()
