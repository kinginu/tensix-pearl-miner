#!/usr/bin/env python3
"""box_summary.py RUNDIR [CUT_UNIX]: per-chip and whole-box effective rate, shares, completeness and power of a multi-chip bench run.

A run without a summary record (cut short) is evaluated up to each chip's last flushed pass record; its start time
comes from the first job header's timestamp (1 s resolution) minus that job record's offset.
"""
import json
import math
import os
import sys

D = sys.argv[1]
HW, DPL = 256, 4096


def jl(path):
    out = []
    if not os.path.exists(path):
        return out
    for l in open(path, errors="replace"):
        l = l.replace("\0", "").strip()
        try:
            out.append(json.loads(l))
        except ValueError:
            pass   # a line torn by the power loss
    return out


def rows_of(path, ncol):
    return [list(map(float, l.split())) for l in open(path, errors="replace") if "\0" not in l and len(l.split()) == ncol]


tel = rows_of(os.path.join(D, "telemetry.txt"), 25)
host = [r for r in (l.split() for l in open(os.path.join(D, "host.txt")) if "\0" not in l) if len(r) == 13]
host = [list(map(float, r)) for r in host]
rows, chips = [], sorted(int(x[4:]) for x in os.listdir(D) if x.startswith("chip"))
t_lo, t_hi, tiles_tot, partial = 1e30, 0, 0, False
for c in chips:
    d = os.path.join(D, f"chip{c}")
    mine = jl(os.path.join(d, "mine.jsonl"))
    cfg = next(r for r in mine if r["kind"] == "config")
    s = next((r for r in mine if r["kind"] == "summary"), None)
    P = [r for r in mine if r["kind"] == "pass"]
    J = [r for r in mine if r["kind"] == "job"]
    if s is None:
        partial = True
        hdr = bytes.fromhex(J[0]["header"])
        w0 = int.from_bytes(hdr[68:72], "little") - J[0]["t"] + 0.5   # header time is truncated to the second
        wall = P[-1]["t"]
        tiles = len(P) * cfg["tiles_pass"]
        s = dict(wall0=w0, wall_s=wall, tiles_all=tiles, eff_hs_all=tiles * HW * DPL / wall,
                 eff_hs_valid=sum(cfg["tiles_pass"] for p in P if p["valid"]) * HW * DPL / wall, jobs=len(J), passes=len(P),
                 expected_shares=tiles * cfg["p_share_tile"], miner_cores=float("nan"))
    w0, w1 = s["wall0"], s["wall0"] + s["wall_s"]
    t_lo, t_hi, tiles_tot = min(t_lo, w0), max(t_hi, w1), tiles_tot + s["tiles_all"]
    S = [x for x in jl(os.path.join(d, "shares.jsonl")) if x["kind"] == "share"]
    ctl = [x for x in S if "ctrl_wrong_nonce_ok" in x]
    C = [x for x in jl(os.path.join(d, "checks.jsonl")) if x["kind"] == "check"]
    share_mac = 2 ** 256 / (int(cfg["share_bound"], 16) + 1) * HW * DPL
    T = [r[1 + 6 * c: 7 + 6 * c] for r in tel if w0 + 10 <= r[0] <= w1]   # skip the first 10 s (first job setup)
    n = max(1, len(T))
    m = lambda i: sum(r[i] for r in T) / n   # noqa: E731
    eff = s["eff_hs_all"] / 1e12
    W = m(1) / 1e6
    # shares counted only for passes in the evaluated window (the verifier log may run ahead of or behind mine.jsonl)
    nonces = {(p["job"], p["nonce"]) for p in P}
    Sw = [x for x in S if (x["job"], x["nonce"]) in nonces] if partial else S
    rep = sum(p["shares"] for p in P) if partial else len(S)
    rows.append(dict(chip=c, cores=cfg["ncores"], wall=s["wall_s"], jobs=s["jobs"], passes=s["passes"], eff=eff,
                     eff_valid=s["eff_hs_valid"] / 1e12, rep=rep, ver=len(Sw), acc=sum(x["ok"] for x in Sw),
                     gold=sum(x["golden_hash_equal"] for x in Sw), exp=s["expected_shares"],
                     share_rate=rep * share_mac / s["wall_s"] / 1e12, share_err=math.sqrt(max(1, rep)) * share_mac / s["wall_s"] / 1e12,
                     ctrl=len(ctl), ctrl_bad=sum(x["ctrl_wrong_nonce_ok"] + x["ctrl_header_ok"] for x in ctl),
                     checks=len(C), checks_ok=sum(x["sets_equal"] and x["hashes_equal"] for x in C),
                     aiclk=m(0), W=W, A=m(2) / 1e3, mV=m(3), Tmax=max((r[4] for r in T), default=0) / 1e3,
                     tmacj=eff / W if W else 0, cpu=s["miner_cores"]))
print(f"run {D}" + ("  (CUT SHORT: evaluated up to each chip's last flushed pass record)" if partial else ""))
print("chip cores  wall_s jobs passes  effTMAC/s (valid)  shares rep ver acc gold   exp  share-implied   ctrl_bad checks   aiclk  W(vcore)    A    mV   Tmax  TMAC/J  miner_cores")
for r in rows:
    print(f"{r['chip']:>4} {r['cores']:>5} {r['wall']:7.1f} {r['jobs']:>4} {r['passes']:>6}  {r['eff']:7.2f} ({r['eff_valid']:6.2f})  "
          f"{r['rep']:>4} {r['ver']:>4} {r['acc']:>4} {r['gold']:>4} {r['exp']:6.1f}  {r['share_rate']:6.1f} +- {r['share_err']:4.1f}  "
          f"{r['ctrl_bad']}/{r['ctrl']:<3} {r['checks_ok']:>3}/{r['checks']:<3} {r['aiclk']:6.0f} {r['W']:7.1f} {r['A']:6.0f} {r['mV']:4.0f} {r['Tmax']:5.1f} {r['tmacj']:7.3f}  {r['cpu']:.2f}")
if rows:
    tot = sum(r["eff"] for r in rows)
    W = sum(r["W"] for r in rows)
    print(f"BOX: sum of per-chip effective {tot:.2f} T MAC/s; strict (all tiles / first start to last record, {t_hi - t_lo:.0f} s) "
          f"{tiles_tot * HW * DPL / (t_hi - t_lo) / 1e12:.2f}; shares accepted {sum(r['acc'] for r in rows)} of {sum(r['ver'] for r in rows)} verified "
          f"({sum(r['rep'] for r in rows)} reported); sum of chip VCORE power {W:.1f} W -> {tot / W:.3f} T MAC/J (VCORE rail only)")
    H = [h for h in host if t_lo <= h[0] <= t_hi]
    if len(H) > 1:
        j = lambda h: sum(h[1:9])   # noqa: E731  guest time is already inside user
        busy = lambda h: j(h) - h[4] - h[5]   # noqa: E731  idle + iowait
        cores = (busy(H[-1]) - busy(H[0])) / (j(H[-1]) - j(H[0])) * os.cpu_count()
        print(f"HOST: mean CPU busy {cores:.2f} of {os.cpu_count()} logical CPUs; MemAvailable min {min(h[11] for h in H) / 2**20:.1f} GiB "
              f"(before the run {host[0][11] / 2**20:.1f} GiB); load avg max {max(h[12] for h in H):.1f}")

# window in which every chip of the run was mining, and the board input power over it (if the 10 Hz logger ran)
if len(rows) > 1:
    import datetime as _dt
    starts, ends, tiles_w = [], [], 0
    per = {}
    for c in chips:
        mine = jl(os.path.join(D, f"chip{c}", "mine.jsonl"))
        s = next((r for r in mine if r["kind"] == "summary"), None)
        J = [r for r in mine if r["kind"] == "job"]
        P = [r for r in mine if r["kind"] == "pass"]
        cfg = next(r for r in mine if r["kind"] == "config")
        w0 = s["wall0"] if s else int.from_bytes(bytes.fromhex(J[0]["header"])[68:72], "little") - J[0]["t"] + 0.5
        per[c] = (w0, P, cfg["tiles_pass"])
        starts.append(w0)
        ends.append(w0 + P[-1]["t"])
    a, b = max(starts) + 10, min(ends)
    for c, (w0, P, tp) in per.items():
        tiles_w += sum(tp for p in P if a <= w0 + p["t"] <= b)
    print(f"ALL-CHIPS WINDOW {b - a:.0f} s (from the last chip's start + 10 s to the first chip's last record): "
          f"{tiles_w * HW * DPL / (b - a) / 1e12:.2f} T MAC/s (passes completed in the window / window)")
    day = _dt.datetime.fromtimestamp(a, _dt.timezone.utc).strftime("%Y%m%d")
    f = os.path.join(os.environ.get("PEARL_BOARD_POWER_DIR", "."), f"ttpower-{day}.csv")
    if os.path.exists(f):
        hdr, B = None, []
        for l in open(f):
            x = l.strip().split(",")
            if x[0] == "timestamp_utc":
                hdr = x
                continue
            t = _dt.datetime.strptime(x[0], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=_dt.timezone.utc).timestamp()
            if a <= t <= b and x[3]:
                B.append([float(v) if v else float("nan") for v in x[1:3]] + [float(x[3])])
        if B:
            n_ = len(B)
            mean = [sum(r[i] for r in B) / n_ for i in range(3)]
            mx = [max(r[i] for r in B) for i in range(3)]
            print(f"BOARD INPUT POWER (firmware INPUT_POWER, 10 Hz, {n_} samples): {hdr[1]} mean {mean[0]:.0f} W max {mx[0]:.0f}; "
                  f"{hdr[2]} mean {mean[1]:.0f} W max {mx[1]:.0f}; total mean {mean[2]:.0f} W max {mx[2]:.0f} "
                  f"-> {tiles_w * HW * DPL / (b - a) / 1e12 / mean[2]:.3f} T MAC/J at the boards' 12 V input")
