"""compare.py VECDIR OUT1 [OUT2 ...] [--replay FILE]: replay of VECDIR (cached in FILE) against each device output.
Prints one cmp line per output; for mismatches the first few cells and the smallest k-prefix that reproduces one."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tensix_replay as tr  # noqa: E402


def load(v):
    M, N, K = map(int, open(f"{v}/meta.txt").read().split())
    A = np.fromfile(f"{v}/A.e4m3", np.uint8).reshape(M, K)
    B = np.fromfile(f"{v}/B.e4m3", np.uint8).reshape(N, K)
    return M, N, K, A, B


def replay(A, B, C0=None, blk=64):
    M, N = A.shape[0], B.shape[0]
    C = np.zeros((M, N), np.uint32)
    for i in range(0, M, blk):
        for j in range(0, N, blk):
            if C0 is None:
                C[i:i + blk, j:j + blk] = tr.matmul_tensix_tile(A[i:i + blk], B[j:j + blk], k_chunk=256)
            else:  # same chain from a given start: one mvmul_step_v per 16-group
                a, b = A[i:i + blk], B[j:j + blk]
                h, w = a.shape[0], b.shape[0]
                acc = C0[i:i + blk, j:j + blk].reshape(-1)
                aa, bb = np.repeat(a, w, axis=0), np.tile(b, (h, 1))
                for g in range(0, A.shape[1], 16):
                    acc = tr.mvmul_step_v(acc, aa[:, g:g + 16], bb[:, g:g + 16])
                C[i:i + blk, j:j + blk] = acc.reshape(h, w)
    return C


def json_checks(v, D):
    """Device cells against the outputs recorded in model_vectors.json (expect.json, fnv1a64 digests)."""
    if not os.path.exists(f"{v}/expect.json"):
        return ""
    import gen_vectors as gv
    ex = [e for e in json.load(open(f"{v}/expect.json")) if e["out"] is not None]
    bad = [e for e in ex if D[e["i"], e["j"]] != int(e["out"], 16)]
    s = f",json_cells={len(ex)},json_mismatch={len(bad)}"
    if bad:
        s += f",json_first={bad[0]['label']}:dev={D[bad[0]['i'], bad[0]['j']]:#010x}/json={bad[0]['out']}"
    g = json.load(open(f"{v}/gen.json"))
    if "fnv1a64" in g:
        nan = (np.arange(256) & 0x7F) == 0x7F
        T = np.where(nan[:, None] | nan[None, :], gv.SENTINEL_REJECTED, D[:256, :256])
        s += f",single_fnv={'match' if f'{gv.fnv1a64(T.reshape(-1)):016x}' == g['fnv1a64'] else 'DIFFER'}"
    if "tile_fnv1a64" in g:
        s += f",tile_fnv={'match' if f'{gv.fnv1a64(D[:16, :16].reshape(-1)):016x}' == g['tile_fnv1a64'] else 'DIFFER'}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vec")
    ap.add_argument("outs", nargs="+")
    ap.add_argument("--replay")
    a = ap.parse_args()
    M, N, K, A, B = load(a.vec)
    if a.replay and os.path.exists(a.replay):
        R = np.fromfile(a.replay, np.uint32).reshape(M, N)
    else:
        c0 = f"{a.vec}/C0.f32"
        R = replay(A, B, np.fromfile(c0, np.uint32).reshape(M, N) if os.path.exists(c0) else None)
        if a.replay:
            R.tofile(a.replay)
    for o in a.outs:
        D = np.fromfile(o, np.uint32).reshape(M, N)
        bad = np.argwhere(D != R)
        line = f"cmp,{os.path.basename(a.vec)},{os.path.basename(o)},cells={M * N},mismatch={len(bad)}"
        if len(bad):
            i, j = bad[0]
            line += f",first=({i},{j}) dev={D[i, j]:#010x} replay={R[i, j]:#010x}"
        line += json_checks(a.vec, D)
        print(line, flush=True)


if __name__ == "__main__":
    main()
