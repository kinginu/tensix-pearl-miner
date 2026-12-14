#!/usr/bin/env python3
"""kernel_ab_summary.py TOP OLD NEW [--skip S] [--json OUT]: kernel A/B over chips from miner/bench/kernel_ab.sh runs.

TOP/chipN/ARM/ holds one run (mine.jsonl, telemetry.txt). Per run, after the first S seconds (default 120):
effective T MAC/s = hash tiles of the passes that finished in the window x 256 x 4096 / window length; median device
cycles per pass; mean aiclk, core power and ASIC temperature (firmware telemetry records in mine.jsonl where the
library provides them, else the KMD sysfs samples of telemetry.txt). Across chips, per arm and for the paired gain
NEW / OLD - 1: mean, then the trimmed mean (without the minimum and maximum) with 5 or more chips, else the median.
"""
import argparse
import json
import os
import statistics as st
import sys

HW, DPL = 256, 4096


def jl(path):
    out = []
    for line in open(path, errors="replace"):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def run_stats(d, chip, skip):
    recs = jl(os.path.join(d, "mine.jsonl"))
    cfg = next((r for r in recs if r.get("kind") == "config"), None)
    summ = next((r for r in recs if r.get("kind") == "summary"), None)
    if cfg is None or summ is None:   # a run still going or cut short
        return None
    start = next((r for r in recs if r.get("kind") == "start"), {})
    passes = [r for r in recs if r.get("kind") == "pass"]
    win = [r for r in passes if r["t"] > skip]
    if not win:
        sys.exit(f"{d}: no pass finished after the first {skip:.0f} s; the run is too short for this window")
    t_end = win[-1]["t"]
    rate = len(win) * cfg["tiles_pass"] * HW * DPL / (t_end - skip) / 1e12
    mcyc = st.median(r["dev_us"] for r in win) * cfg["aiclk_mhz"] / 1e6
    out = dict(chip=chip, version=start.get("version"), switches=start.get("switches"), tmacs=rate, mcycles=mcyc,
               passes=len(win), window_s=t_end - skip, shares=summ["shares"])
    tel = [r for r in recs if r.get("kind") == "tel"]
    wall0 = summ["wall0"]
    if tel and wall0:
        sel = [r["chips"][0] for r in tel if wall0 + skip < r["t"] <= wall0 + t_end]
        out.update(aiclk=st.mean(c["aiclk"] for c in sel), watts=st.mean(c["tdp_w"] for c in sel), asic_c=st.mean(c["asic_c"] for c in sel))
    elif wall0 and os.path.exists(os.path.join(d, "telemetry.txt")):
        sysfs = os.environ.get("PEARL_SYSFS", "/sys/class/tenstorrent")   # as miner/env.sh
        devs = sorted(int(x.split("!")[1]) for x in os.listdir(sysfs)) if os.path.isdir(sysfs) else []
        k = 1 + 6 * (devs.index(chip) if chip in devs else chip)
        rows = []
        for line in open(os.path.join(d, "telemetry.txt")):
            f = line.split()
            if len(f) > k + 4 and wall0 + skip < float(f[0]) <= wall0 + t_end and "-" not in f[k:k + 5]:
                rows.append([float(x) for x in f[k:k + 5]])
        if rows:
            out.update(aiclk=st.mean(r[0] for r in rows), watts=st.mean(r[1] for r in rows) / 1e6, asic_c=st.mean(r[4] for r in rows) / 1e3)
    return out


def agg(xs):
    xs = list(xs)
    mean = st.mean(xs)
    if len(xs) >= 5:
        s = sorted(xs)[1:-1]
        return dict(n=len(xs), mean=mean, trimmed_mean=st.mean(s), min=min(xs), max=max(xs))
    return dict(n=len(xs), mean=mean, median=st.median(xs), min=min(xs), max=max(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("top")
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--skip", type=float, default=120)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    chips = sorted(int(x[4:]) for x in os.listdir(a.top) if x.startswith("chip") and x[4:].isdigit())
    rows = []
    for c in chips:
        for arm in (a.old, a.new):
            d = os.path.join(a.top, f"chip{c}", arm)
            if os.path.exists(os.path.join(d, "mine.jsonl")):
                r = run_stats(d, c, a.skip)
                if r:
                    rows.append(dict(r, arm=arm))
    keys = ("tmacs", "mcycles", "aiclk", "watts", "asic_c")
    print(f"{'chip':>4} {'arm':>8} {'T MAC/s':>8} {'M cyc/pass':>10} {'aiclk':>6} {'W':>6} {'ASIC C':>6} {'passes':>6}")
    for r in rows:
        print(f"{r['chip']:>4} {r['arm']:>8} {r['tmacs']:8.2f} {r['mcycles']:10.1f} {r.get('aiclk', 0):6.0f} {r.get('watts', 0):6.1f} {r.get('asic_c', 0):6.1f} {r['passes']:>6}")
    res = dict(skip_s=a.skip, rows=rows, arms={}, gain={})
    for arm in (a.old, a.new):
        rr = [r for r in rows if r["arm"] == arm]
        res["arms"][arm] = {k: agg(r[k] for r in rr) for k in keys if rr and all(k in r for r in rr)}
    pairs = [(o, n) for o in rows if o["arm"] == a.old for n in rows if n["arm"] == a.new and n["chip"] == o["chip"]]
    for k in ("tmacs", "mcycles", "watts"):
        if pairs and all(k in o and k in n for o, n in pairs):
            res["gain"][k] = agg(n[k] / o[k] - 1 for o, n in pairs)
    for arm, d in res["arms"].items():
        print(arm + ": " + "; ".join(f"{k} mean {v['mean']:.3f} " + (f"trimmed {v['trimmed_mean']:.3f}" if "trimmed_mean" in v else f"median {v['median']:.3f}")
                                       + f" (range {v['min']:.3f}..{v['max']:.3f}, n {v['n']})" for k, v in d.items()))
    for k, v in res["gain"].items():
        print(f"gain {k} {a.new}/{a.old} - 1: mean {100 * v['mean']:+.2f} % " + (f"trimmed {100 * v['trimmed_mean']:+.2f} %" if "trimmed_mean" in v else f"median {100 * v['median']:+.2f} %")
              + f" (range {100 * v['min']:+.2f}..{100 * v['max']:+.2f} %, n {v['n']})")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
