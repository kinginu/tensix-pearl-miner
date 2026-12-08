"""sens.py VECDIR OUT [ROWS]: replay under alternative MVMUL orders / lane partitions against a device output, to show
the comparison distinguishes them. Each alternative is a permutation of the K axis applied to both operands."""
import sys

import numpy as np

from compare import load, replay


def perms(K):
    k = np.arange(K)
    g = k // 16
    yield "canonical", k
    yield "lane_halves_swapped", (g * 16 + (k % 16 + 8) % 16)  # same partition: the pair sum is symmetric
    yield "lanes_even_odd", np.concatenate([np.r_[16 * i:16 * i + 16:2, 16 * i + 1:16 * i + 16:2] for i in range(K // 16)])
    yield "groups_reversed", (K // 16 - 1 - g) * 16 + k % 16
    yield "tile_halves_swapped", (g ^ 1) * 16 + k % 16
    yield "lane_shift4", g * 16 + (k % 16 + 4) % 16


def main():
    v, out = sys.argv[1], sys.argv[2]
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    M, N, K, A, B = load(v)
    D = np.fromfile(out, np.uint32).reshape(M, N)[:rows, :rows]
    for name, p in perms(K):
        R = replay(A[:rows, p], B[:rows, p])
        print(f"sens,{v.rstrip('/').split('/')[-1]},{name},cells={rows * rows},mismatch={int((R != D).sum())}", flush=True)


if __name__ == "__main__":
    main()
