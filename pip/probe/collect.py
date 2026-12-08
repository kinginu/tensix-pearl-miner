"""collect.py: copies inputs and device outputs from work/ to pip/vectors/device/, compares them, writes
pip/vectors/device/manifest.json and prints the per-vector table. The replay (R.bin) is recomputed if missing."""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from compare import json_checks, load, replay

HERE = os.path.dirname(os.path.abspath(__file__))
PIP = os.path.dirname(HERE)
DST = f"{PIP}/vectors/device"
KEEP = ["A.e4m3", "B.e4m3", "C0.f32", "meta.txt", "gen.json", "expect.json", "C_ttsim.bin", "C_si.bin"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def first_bad(X, Y):
    bad = np.argwhere(X != Y)
    return len(bad), ([int(bad[0][0]), int(bad[0][1]), f"{X[tuple(bad[0])]:08x}", f"{Y[tuple(bad[0])]:08x}"] if len(bad) else None)


def main():
    extra = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
    os.makedirs(DST, exist_ok=True)
    vecs, total = {}, {}
    for d in sorted(glob.glob(f"{HERE}/work/*/")):
        d = d.rstrip("/")
        n = os.path.basename(d)
        M, N, K, A, B = load(d)
        rp = f"{d}/R.bin"
        if not os.path.exists(rp):
            c0 = f"{d}/C0.f32"
            replay(A, B, np.fromfile(c0, np.uint32).reshape(M, N) if os.path.exists(c0) else None).tofile(rp)
        R = np.fromfile(rp, np.uint32).reshape(M, N)
        g = json.load(open(f"{d}/gen.json"))
        cls = "struct" if n.startswith("s_") else g["cls"]
        e = dict(cls=cls, M=M, N=N, K=K, cells=M * N, replay_sha256=sha(rp), files={})
        outs = {}
        for f in ("C_ttsim.bin", "C_ttsim121.bin", "C_si.bin"):
            if os.path.exists(f"{d}/{f}"):
                outs[f] = np.fromfile(f"{d}/{f}", np.uint32).reshape(M, N)
        for key, a, b in [("ttsim_vs_replay", "C_ttsim.bin", None), ("si_vs_replay", "C_si.bin", None),
                          ("si_vs_ttsim", "C_si.bin", "C_ttsim.bin"), ("ttsim121_vs_ttsim", "C_ttsim121.bin", "C_ttsim.bin")]:
            if a in outs and (b is None or b in outs):
                cnt, fb = first_bad(outs[a], R if b is None else outs[b])
                e[key] = dict(mismatch=cnt, first=fb)
                t = total.setdefault(cls, {}).setdefault(key, [0, 0])
                t[0] += M * N
                t[1] += cnt
        for f in ("C_ttsim.bin", "C_si.bin"):
            if f in outs:
                e[f"json_{f}"] = json_checks(d, outs[f]).lstrip(",")
        if "C_ttsim121.bin" in outs:
            e["ttsim121_sha256"] = sha(f"{d}/C_ttsim121.bin")
        os.makedirs(f"{DST}/{n}", exist_ok=True)
        for f in KEEP:
            if os.path.exists(f"{d}/{f}"):
                shutil.copy(f"{d}/{f}", f"{DST}/{n}/{f}")
                e["files"][f] = dict(sha256=sha(f"{d}/{f}"), bytes=os.path.getsize(f"{d}/{f}"))
        vecs[n] = e
        print(n, cls, f"{M}x{N}x{K}", {k: v["mismatch"] for k, v in e.items() if isinstance(v, dict) and "mismatch" in v},
              e.get("json_C_si.bin", e.get("json_C_ttsim.bin", "")), flush=True)
    tm = os.environ["TT_METAL_HOME"]
    man = dict(
        description="Pearl V4 FP8 Tensix device-model evidence: LoFi MVMUL chains, BF16 Src from E4M3 bytes, FP32 Dst. "
                    "Per vector: A.e4m3 (M x K), B.e4m3 (N x K) uint8 row-major; optional C0.f32 (M x N uint32, initial "
                    "Dst); C_ttsim.bin / C_si.bin (M x N uint32 FP32 bits, row-major), C[i][j] = chain over A[i], B[j].",
        tt_metal=dict(tree=tm, commit=subprocess.run(["git", "-C", tm, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                      ttsim_version_pin=open(f"{tm}/tt_metal/ttsim-version").read().strip()),
        replay=dict(path=f"{PIP}/tensix_replay.py", md5=md5(f"{PIP}/tensix_replay.py")),
        probe_sources={f: md5(f"{HERE}/{f}") for f in ("host.cpp", "kernels/compute.cpp", "kernels/reader.cpp", "kernels/writer.cpp")},
        totals={c: {k: dict(cells=v[0], mismatch=v[1]) for k, v in t.items()} for c, t in total.items()},
        vectors=vecs, **extra)
    json.dump(man, open(f"{DST}/manifest.json", "w"), indent=1)
    print(json.dumps(man["totals"], indent=1))


if __name__ == "__main__":
    main()
