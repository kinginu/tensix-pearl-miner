#!/usr/bin/env python3
"""Stage report: pool share outcomes per chip in a UTC window, miner summaries, and the share-implied rate.

usage: stage_summary.py LOGDIR START_ISO END_ISO CHIPDIR...   (CHIPDIR: dirs holding mine-*.jsonl / shares-*.jsonl)
"""

import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

L, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3]
chipdirs = sys.argv[4:]
DIFF_MACS = 2 ** 53   # MACs per share at difficulty 2,097,152 (target 0x7fff8 << 184; hits per MAC = target / 2^256)

ev = defaultdict(Counter)
lat = []
for f in sorted(glob.glob(os.path.join(L, "pool-events-*.jsonl"))):
    for line in open(f):
        o = json.loads(line)
        if not t0 <= o["ts"] <= t1:
            continue
        k = o["kind"]
        if k.startswith("share_"):
            ev[o.get("chip")][k] += 1
            if k == "share_accepted":
                lat.append(o["latency_s"])
        elif k in ("HALT", "disconnect", "connect", "job"):
            ev["pool"][k] += 1
print(f"window {t0} .. {t1}")
print("pool events:", dict(ev.pop("pool", {})))
tot = Counter()
for chip in sorted(ev, key=str):
    print(f"  chip {chip}: {dict(ev[chip])}")
    tot.update(ev[chip])
print(f"  total: {dict(tot)}; accept latency median {sorted(lat)[len(lat) // 2] if lat else None} s")
sum_rate = 0.0
for d in chipdirs:
    summ, jobs, setups, shares_local = None, 0, [], Counter()
    for f in sorted(glob.glob(os.path.join(d, "mine-*.jsonl"))):
        for line in open(f):
            o = json.loads(line)
            if not t0 <= o["ts"] <= t1:
                continue
            if o["kind"] == "summary":
                summ = o
            elif o["kind"] == "job":
                jobs += 1
                setups.append(o["notify_to_start_s"])
    for f in sorted(glob.glob(os.path.join(d, "shares-*.jsonl"))):
        for line in open(f):
            o = json.loads(line)
            if t0 <= o["ts"] <= t1 and o["kind"] == "share":
                shares_local[(o["ok"], o["golden_hash_equal"], o["action"])] += 1
    if summ:
        exp = summ["tiles_all"] * 256 * 4096 / DIFF_MACS
        sum_rate += summ["eff_tmacs_valid"]
        print(f"{d}: wall {summ['wall_s']:.0f} s, jobs {jobs}, eff {summ['eff_tmacs_valid']:.2f} T MAC/s valid ({summ['eff_tmacs_all']:.2f} all), "
              f"device shares {summ['shares']} (expected {exp:.1f} +- {math.sqrt(exp):.1f}), stale passes {summ['stale_passes']}, "
              f"miner cores {summ['miner_cores']:.2f}, notify->start median {sorted(setups)[len(setups) // 2] if setups else None} s")
    else:
        print(f"{d}: no summary record in the window")
    print(f"   local share checks (ok, golden_equal, action): {dict(shares_local)}")
print(f"sum of per-chip effective rates: {sum_rate:.1f} T MAC/s")
