"""Lane grids and skip counts of tensix_policy.py's `lane_anchor` census (W = 10) for the Rust tests.

Regenerates the four fixtures of `matmul_tensix/tests.rs` (`fixtures()`, `test_lambdas`) and writes
`grids <fixture> <cell> <E_GRID per lane...>` and `skips <fixture> <cell> <count>` lines.
Usage: python policy_lane_anchor_grids.py OUT  (then TENSIX_POLICY_GRIDS=OUT cargo test ...)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tensix_policy as tp  # noqa: E402

MASK = (1 << 64) - 1


def splitmix(seed):
    state = seed
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield z ^ (z >> 31)


def byte_uniform(x):
    b = x & 0xFF
    return b ^ 1 if b & 0x7F == 0x7F else b


def byte_realistic(x):
    e = 4 if x % 100 < 8 else 9 + (x >> 8) % 6
    return (((x >> 19) & 1) << 7) | (e << 3) | ((x >> 16) & 7)


def byte_sparse(x):
    if x % 4 == 0:
        return 0x80 if (x >> 2) & 1 else 0x00
    return byte_uniform(x >> 8)


def codes(n, seed, gen):
    rng = splitmix(seed)
    return np.array([gen(next(rng)) for _ in range(n)], np.uint8)


def lambdas(n, seed):
    return np.array([12928 + ((i * seed) & MASK) % 41280 for i in range(n)], np.int64)


FIXTURES = [(3, 5, 128, 1, byte_realistic), (2, 2, 1024, 2, byte_uniform), (4, 4, 64, 3, byte_sparse),
            (1, 1, 4096, 4, byte_realistic)]


def main(out_path):
    lines = []
    for f, (h, w, k, seed, gen) in enumerate(FIXTURES):
        a = codes(h * k, seed, gen).reshape(h, k)
        b = codes(w * k, seed ^ 0xABCD, gen).reshape(w, k)
        rep = tp.tensix_replay_full(a, b)
        grids, win = tp.tensix_grids(rep, "lane_anchor", 10)
        la = lambdas(h * k, 0xA24BAED4963EE407).reshape(h, k)
        lb = lambdas(w * k, 0x9FB21C651E98DF25).reshape(w, k)
        _, mask = tp.count_skips(la, lb, grids, win, k, want_mask=True)
        for i in range(h):
            for j in range(w):
                cell = i * w + j
                lines.append(f"grids {f} {cell} " + " ".join(str(int(x)) for x in grids[i, j]))
                lines.append(f"skips {f} {cell} {int(mask[i, j].sum())}")
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} records to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1])
