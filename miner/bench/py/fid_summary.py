#!/usr/bin/env python3
"""fid_summary.py RUNDIR...: power-test runs (timing mode, one chip) at different math fidelity / K-steps per chunk.
Throughput and power only; with PB_FIDELITY=LoFi or PB_KREP != 4 the hashes are wrong by construction."""
import json
import os
import statistics as st
import sys

PH = {"HiFi2": 2, "LoFi": 1, "HiFi3": 3, "HiFi4": 4}
print("run        fid   KREP  passes  aiclk   mV   W(vcore)   A   Tmax  pass_ms  chunks/s(chip)  Ksteps/s(chip)  MVMUL/s(chip)  cyc/Kstep  cyc/tile-chunk  pJ/MVMUL  chunk-rate vs first")
base = None
for D in sys.argv[1:]:
    c = 2
    L = [json.loads(l) for l in open(os.path.join(D, f"chip{c}", "timing.jsonl"))]
    start = next(r for r in L if r["kind"] == "start")
    argv = start["argv"]
    R = [r for r in L if r["kind"] == "timing"][5:]
    env = open(os.path.join(D, "env.txt")).read().split()
    fid, krep = env[0], int(env[1])
    m, n = R[0]["m"], R[0]["n"]
    nc = start.get("ncores") or 110   # logs written before the start record had ncores: the 11 x 10 grid
    P, nRB, NCH, RT, CT = n // (nc * 96), m // 64, 32, 2, 3
    pass_s = st.mean(r["host_interval_us"] for r in R) / 1e6
    cyc = st.median(r["dev_us"] for r in R) * 1350
    ksteps_core = P * nRB * NCH * RT * CT * krep
    tilechunks_core = P * nRB * NCH * RT * CT
    tel = [list(map(float, l.split())) for l in open(os.path.join(D, "telemetry.txt")) if len(l.split()) == 25]
    T = [r[1 + 6 * c: 7 + 6 * c] for r in tel if r[2 + 6 * c] > 60e6]
    T = T[50:-25]   # drop the ramp (first 10 s) and the tail
    k = len(T)
    f, W, A, V, tmax = (sum(r[0] for r in T) / k, sum(r[1] for r in T) / k / 1e6, sum(r[2] for r in T) / k / 1e3,
                        sum(r[3] for r in T) / k, max(r[4] for r in T) / 1e3)
    ks = nc * ksteps_core / pass_s
    mv = ks * 16 * PH[fid]
    ch = nc * tilechunks_core / pass_s
    base = base or ch
    print(f"{os.path.basename(D):10s} {fid:5s} {krep:>4} {len(R):>6} {f:6.0f} {V:5.0f} {W:8.1f} {A:6.0f} {tmax:5.1f} {pass_s * 1e3:8.1f}  {ch / 1e9:10.3f} G  "
          f"{ks / 1e9:10.3f} G  {mv / 1e12:10.3f} T  {cyc / ksteps_core:8.2f}  {cyc / tilechunks_core:10.1f}  {W / mv * 1e12:7.1f} pJ  {ch / base:6.3f}")
