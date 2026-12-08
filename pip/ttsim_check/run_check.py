"""Compare tensix_replay against ttsim's mvmul (built by extract.sh) on random steps, the single-product set and
every vector. Usage: run_check.py [harness binary]"""

from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import gen_vectors as gv  # noqa: E402
import tensix_replay as tr  # noqa: E402


def src19(byte: int) -> int:
    """E4M3 byte as a ttsim Src datum: the BF16 value as FP32 bits, shifted right by 13."""
    return (tr.e4m3_to_bf16(byte) << 16) >> 13


def run(binary, cells):
    """cells: (acc, a bytes, b bytes); a (row of A) goes to SrcB, b to SrcA."""
    lines = []
    for acc, a, b in cells:
        words = [f"{len(a):x}", f"{acc:x}"] + [f"{src19(x):x}" for x in b] + [f"{src19(x):x}" for x in a]
        lines.append(" ".join(words))
    out = subprocess.run([binary], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    return [int(x, 16) for x in out.split()]


def compare(name, binary, cells, model):
    got = run(binary, cells)
    assert len(got) == len(cells)
    bad = [i for i, (g, m) in enumerate(zip(got, model)) if g != m]
    print(f"{name}: {len(cells) - len(bad)}/{len(cells)} identical")
    for i in bad[:5]:
        acc, a, b = cells[i]
        print(f"  mismatch acc={acc:08x} a={bytes(a).hex()} b={bytes(b).hex()} ttsim={got[i]:08x} model={model[i]:08x}")
    return not bad


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pip_ttsim/ttsim_mvmul"
    ok = True
    for seed, n in [(gv.SEED, gv.N_RANDOM_STEPS), (gv.SEED ^ 0x7751, 100000)]:
        steps = gv.random_steps(seed, n)
        ok &= compare(f"random steps seed {seed:#x}", binary, steps, [tr.mvmul_step(*s) for s in steps])
    pairs = [(0, [a] + [0] * 15, [b] + [0] * 15) for a in range(256) for b in range(256)
             if a & 0x7F != 0x7F and b & 0x7F != 0x7F]
    ok &= compare("single products", binary, pairs, [tr.mvmul_step(*p) for p in pairs])
    with open(os.path.join(os.path.dirname(HERE), "vectors", "model_vectors.json")) as f:
        V = json.load(f)
    cells, want = [], []
    for s in V["structural"]:
        cells.append((int(s["acc"], 16), list(bytes.fromhex(s["a"])), list(bytes.fromhex(s["b"]))))
        want.append(int(s["out"], 16))
    for c in V["random_cells"]:
        cells.append((0, list(bytes.fromhex(c["a"])), list(bytes.fromhex(c["b"]))))
        want.append(int(c["out"], 16))
    ok &= compare("vector steps and cells", binary, cells, want)
    A, B = gv.tile_operands()
    T = tr.matmul_tensix_tile(A, B)
    ok &= compare("tile 16x16 k=4096", binary, [(0, list(A[i]), list(B[j])) for i in range(16) for j in range(16)],
                  [int(T[i, j]) for i in range(16) for j in range(16)])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
