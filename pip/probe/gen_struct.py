"""gen_struct.py OUTROOT: probe inputs for the cells and steps of pip/vectors/model_vectors.json (padded to full tiles).

s_single: 256 x 256, k 32, cell (a, b) = the single product a . b at position 0 (the single_product table).
s_cells32 / s_cells1024 / s_cells4096: one json cell per diagonal position; s_cells4096 rows 0-15 hold the 16 x 16 tile.
s_steps0 / s_steps1: 512 x 512, k 32, Dst preloaded (C0.f32); diagonal cell d = json step d (16-group 0) followed by
an all-zero 16-group; off-diagonal cells pair other rows with random preloaded Dst values (checked against the replay).
expect.json per dir: diagonal (i, j, out) from the json (for steps: the value after the first group).
"""
import json
import os
import sys

import numpy as np

PIP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PIP)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_vectors as gv  # noqa: E402
from gen import TABLE, check_table  # noqa: E402

h2b = bytes.fromhex


def write(d, A, B, C0=None, expect=(), info=None):
    os.makedirs(d, exist_ok=True)
    M, K = A.shape
    N = B.shape[0]
    assert M % 32 == 0 and N % 32 == 0 and K % 32 == 0
    A = np.where((A & 0x7F) == 0x7F, 0, A).astype(np.uint8)  # NaN codes never reach the device
    B = np.where((B & 0x7F) == 0x7F, 0, B).astype(np.uint8)
    A.tofile(f"{d}/A.e4m3"), B.tofile(f"{d}/B.e4m3")
    TABLE[A].tofile(f"{d}/A.bf16"), TABLE[B].tofile(f"{d}/B.bf16")
    if C0 is not None:
        C0.astype(np.uint32).tofile(f"{d}/C0.f32")
    open(f"{d}/meta.txt", "w").write(f"{M} {N} {K}\n")
    json.dump(dict(cls="struct", M=M, N=N, K=K, **(info or {})), open(f"{d}/gen.json", "w"))
    json.dump([dict(i=int(i), j=int(j), out=o, label=lab) for i, j, o, lab in expect], open(f"{d}/expect.json", "w"))
    print(f"gen {d} M={M} N={N} K={K} expect={len(expect)} reload={C0 is not None}")


def diag(cells, K, rows=None):
    n = max(32, -(-len(cells) // 32) * 32) if rows is None else rows
    A, B = np.zeros((n, K), np.uint8), np.zeros((n, K), np.uint8)
    ex = []
    for i, (lab, a, b, out) in enumerate(cells):
        A[i, :len(a)], B[i, :len(b)] = a, b
        ex.append((i, i, out, lab))
    return A, B, ex


def main():
    root = sys.argv[1]
    check_table()
    js = json.load(open(f"{PIP}/vectors/model_vectors.json"))
    # single products
    A = np.zeros((256, 32), np.uint8)
    A[:, 0] = np.arange(256)
    ex = [(e_a, e_b, e["out"], "single_explicit") for e in js["single_product"]["explicit"]
          for e_a, e_b in [(int(e["a"], 16), int(e["b"], 16))]]
    write(f"{root}/s_single", A, A.copy(), expect=ex, info=dict(fnv1a64=js["single_product"]["fnv1a64"]))
    # cells
    cells = {32: [], 1024: [], 4096: []}
    for s in js["structural"]:
        if s["kind"] == "cell":
            a = np.frombuffer(h2b(s["a"]), np.uint8)
            cells[len(a)].append((s["label"], a, np.frombuffer(h2b(s["b"]), np.uint8), s["out"]))
    for c in js["random_cells"]:
        cells[c["k"]].append((c["label"], np.frombuffer(h2b(c["a"]), np.uint8), np.frombuffer(h2b(c["b"]), np.uint8), c["out"]))
    for K in (32, 1024):
        A, B, ex = diag(cells[K], K)
        write(f"{root}/s_cells{K}", A, B, expect=ex)
    TA, TB = gv.tile_operands()
    A, B, ex = diag([("pad", np.zeros(0, np.uint8), np.zeros(0, np.uint8), None)] * 16 + cells[4096], 4096)
    A[:16], B[:16] = TA, TB
    ex = [e for e in ex if e[3] != "pad"] + [(0, j, o, "tile_row0") for j, o in enumerate(js["tile"]["row0"])]
    write(f"{root}/s_cells4096", A, B, expect=ex, info=dict(tile_fnv1a64=js["tile"]["fnv1a64"]))
    # steps
    steps = [(s["label"], int(s["acc"], 16), np.frombuffer(h2b(s["a"]), np.uint8), np.frombuffer(h2b(s["b"]), np.uint8), s["out"])
             for s in js["structural"] if s["kind"] == "step"]
    first = js["random_steps"]["first"]
    rs = gv.random_steps(int(js["random_steps"]["seed"], 16), 1024 - len(steps))
    for t, (acc, a, b) in enumerate(rs):
        out = first[t]["out"] if t < len(first) else None
        if t < len(first):
            assert int(first[t]["acc"], 16) == acc and first[t]["a"] == bytes(a).hex()
        steps.append((f"random_step_{t}", acc, np.array(a, np.uint8), np.array(b, np.uint8), out))
    rng = np.random.default_rng(77)
    for part in range(2):
        chunk = steps[512 * part:512 * part + 512]
        A, B = np.zeros((512, 32), np.uint8), np.zeros((512, 32), np.uint8)
        accs = np.array([s[1] for s in chunk], np.uint32)
        C0 = accs[rng.integers(0, len(accs), (512, 512))]
        ex = []
        for i, (lab, acc, a, b, out) in enumerate(chunk):
            A[i, :16], B[i, :16], C0[i, i] = a, b, acc
            ex.append((i, i, out, lab))
        write(f"{root}/s_steps{part}", A, B, C0=C0, expect=ex)


if __name__ == "__main__":
    main()
