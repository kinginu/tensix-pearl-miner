#!/usr/bin/env python3
"""summarize.py LOGDIR: effective hashrate, breakdown, share acceptance, controls, completeness checks, statistics."""
import json
import math
import os
import sys

d = sys.argv[1]
mine = [json.loads(l) for l in open(os.path.join(d, "mine.jsonl"))]
cfg = next(r for r in mine if r["kind"] == "config")
summ = next((r for r in mine if r["kind"] == "summary"), None)
passes = [r for r in mine if r["kind"] == "pass"]
jobs = [r for r in mine if r["kind"] == "job"]
shares = [json.loads(l) for l in open(os.path.join(d, "shares.jsonl"))]
checks = [json.loads(l) for l in open(os.path.join(d, "checks.jsonl"))] if os.path.exists(os.path.join(d, "checks.jsonl")) else []
S = [s for s in shares if s["kind"] == "share"]
wall = summ["wall_s"]
HW, DPL = 256, 4096
tp = cfg["tiles_pass"]
print(f"config: m {cfg['m']} n {cfg['n']} k {cfg['k']} (dpl {cfg['dpl']}) panels {cfg['panels']} cores {cfg['ncores']}, "
      f"pass {cfg['macs_pass'] / 1e12:.2f} T MAC, {tp} hash tiles; share nbits {cfg['share_nbits']}, P(share)/tile {cfg['p_share_tile']:.3e}")
print(f"wall {wall:.1f} s, jobs {summ['jobs']}, passes {summ['passes']} (check {summ['check_passes']}), "
      f"finished after their job's end: {summ['passes'] - summ['tiles_valid'] // tp}")
print(f"EFFECTIVE all tiles: {summ['eff_hs_all'] / 1e12:.2f} T H/s (hash-tile MACs/s); excluding passes finishing after the job switch: "
      f"{summ['eff_hs_valid'] / 1e12:.2f}")
# breakdown of the wall time
dev = sum(p["dev_us"] for p in passes) / 1e6 * 1350 / 1  # device cycles / 1e6 at nominal clock units (cycles in M)
host_int = [p["interval_us"] for p in passes if p["interval_us"]]
setup = sum(j["setup_s"] for j in jobs)
gaps = []  # host time between the last collect of job j and the first collect of j+1 minus one pass
by_job = {}
for p in passes:
    by_job.setdefault(p["job"], []).append(p)
med = sorted(host_int)[len(host_int) // 2]
print(f"per pass: median host interval {med / 1e3:.1f} ms -> {cfg['macs_pass'] / med / 1e6:.2f} T MAC/s while mining; "
      f"device cycles/pass (median) {sorted(p['dev_us'] for p in passes)[len(passes) // 2] * 1350 / 1e6:.1f} M")
in_job = sum(p["interval_us"] for p in passes if p["interval_us"] and p["interval_us"] < 3 * med) / 1e6
first_pass = sum(min(p["t"] for p in v) for v in by_job.values())
print(f"time: job setup (hashes, gen B', upload B', first two A') {setup:.1f} s total over {len(jobs)} jobs "
      f"({setup / len(jobs):.2f} s each, {100 * setup / wall:.2f} % of wall); "
      f"steady pass intervals {in_job:.1f} s ({100 * in_job / wall:.1f} %)")
for k in ("gen_b_s", "upload_b_s", "job_hashes_s"):
    print(f"   job {k}: mean {sum(j[k] for j in jobs) / len(jobs):.3f} s")
for k in ("seeds_ms", "gen_ms", "up_us", "wait_us"):
    v = [p[k] for p in passes]
    print(f"   pass {k}: mean {sum(v) / len(v):.1f}")
print(f"miner process CPU {summ['miner_cpu_s']:.0f} s = {summ['miner_cores']:.2f} cores")
for s in shares:
    if s["kind"].endswith("cpu_s"):
        print(f"{s['kind']}: {s['cpu']:.0f} s = {s['cpu'] / wall:.2f} cores")
for c in checks:
    if c["kind"].endswith("cpu_s"):
        print(f"{c['kind']}: {c['cpu']:.0f} s = {c['cpu'] / wall:.2f} cores (validation only, not part of a miner)")
# shares
ok = sum(s["ok"] for s in S)
gh = sum(s["golden_hash_equal"] for s in S)
exp = summ["expected_shares"]
print(f"SHARES: reported {len(S)}, verifier accepted {ok} ({100 * ok / max(1, len(S)):.2f} %), device hash == golden {gh}; "
      f"expected {exp:.1f} +- {math.sqrt(exp):.1f} (Poisson), observed - expected = {(len(S) - exp) / math.sqrt(exp):+.2f} sigma")
bad = [s for s in S if not s["ok"]]
for s in bad[:5]:
    print("   REJECTED", s)
cw = [s for s in S if "ctrl_wrong_nonce_ok" in s]
print(f"controls: {len(cw)} shares, wrong nonce accepted {sum(s['ctrl_wrong_nonce_ok'] for s in cw)}, "
      f"perturbed header accepted {sum(s['ctrl_header_ok'] for s in cw)} (both must be 0)")
vm = sorted(s["verify_ms"] for s in S)
bm = sorted(s["build_ms"] for s in S)
if S:
    print(f"verifier: proof build median {bm[len(bm) // 2]:.0f} ms, verify median {vm[len(vm) // 2]:.1f} ms, "
          f"latency median {sorted(s['latency_s'] for s in S)[len(S) // 2]:.2f} s")
share_rate = len(S) / wall
share_mac = 2 ** 256 / (int(cfg["share_bound"], 16) + 1) * HW * DPL   # MACs per share in expectation
print(f"share-implied rate: {len(S)} shares x {share_mac / 1e12:.1f} T MAC/share / {wall:.0f} s = {len(S) * share_mac / wall / 1e12:.2f} T MAC/s "
      f"(+- {math.sqrt(max(1, len(S))) * share_mac / wall / 1e12:.2f})")
C = [c for c in checks if c["kind"] == "check"]
if C:
    lp = int(cfg["loose_bound"], 16) / 2 ** 256
    tiles = sum(c["tiles"] for c in C)
    ref = sum(c["ref_hits"] for c in C)
    print(f"COMPLETENESS: {len(C)} check nonces, {tiles} hash tiles recomputed independently, reference hits {ref}, "
          f"device hits {sum(c['dev_hits'] for c in C)}, sets equal {sum(c['sets_equal'] for c in C)}/{len(C)}, hashes equal "
          f"{sum(c['hashes_equal'] for c in C)}/{len(C)}, missing {sum(c['missing'] for c in C)}, extra {sum(c['extra'] for c in C)}; "
          f"expected loose hits {tiles * lp:.1f} +- {math.sqrt(tiles * lp):.1f}; max|acc| {max(c['max_abs_acc'] for c in C)} (bias limit 4194304)")
    cp = [p for p in passes if p["check"]]
    tot = sum(p["dev_hits"] for p in cp)
    e = len(cp) * tp * lp
    print(f"loose-bound hits over whole check passes: {tot} vs expected {e:.0f} +- {math.sqrt(e):.0f} ({(tot - e) / math.sqrt(e):+.2f} sigma); "
          f"overflowing hit pages {sum(p['overflow'] for p in passes)}")
tf = os.path.join(d, "telemetry.txt")
if os.path.exists(tf):
    rows = [list(map(float, l.split())) for l in open(tf) if len(l.split()) == 6]
    load = [r for r in rows if r[2] > 80e6]
    if load:
        n_ = len(load)
        print(f"telemetry (chip 2, samples with power > 80 W: {n_} of {len(rows)}): aiclk mean {sum(r[1] for r in load) / n_:.0f} MHz "
              f"(min {min(r[1] for r in load):.0f}, max {max(r[1] for r in load):.0f}), power mean {sum(r[2] for r in load) / n_ / 1e6:.1f} W, "
              f"current {sum(r[3] for r in load) / n_ / 1e3:.0f} A, vcore {sum(r[4] for r in load) / n_:.0f} mV, "
              f"asic temp max {max(r[5] for r in load) / 1e3:.1f} C")
        print(f"  -> T MAC/J at the measured rate: {summ['eff_hs_all'] / (sum(r[2] for r in load) / n_ / 1e6) / 1e12:.3f}")
