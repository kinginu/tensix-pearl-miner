#!/usr/bin/env python3
"""One-screen status of the pool miner: supervisor, pool client, per-chip rates, temperatures, pool-side stats."""

import glob
import json
import os
import sys
import time
import urllib.request

L = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PEARL_LOGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs", "pool"))
CFG = sys.argv[2] if len(sys.argv) > 2 else ""


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def age(t):
    return f"{time.time() - t:.0f}s ago" if t else "-"


now = time.time()
print(f"pearl-miner status  {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}   logs {L}")
for f in ("HALT", "THERMAL_HALT", "SUPERVISOR_STOP"):
    if os.path.exists(os.path.join(L, f)):
        print(f"  !! {f}: {open(os.path.join(L, f)).read().strip()[-300:]}")
sv = load(os.path.join(L, "supervisor-status.json"))
if sv:
    print(f"supervisor: updated {age(sv['t'])}, stop_all {sv['stop_all']}, thermal {sv['thermal']}, "
          f"resets {sv.get('resets')}" + "".join(f"\n  !! board {','.join(str(x) for x in v['chips'])}: {v['why']}" for v in (sv.get("blocked") or {}).values()) + (f", under-volt {sv['undervolt']} (experimental)" if sv.get("undervolt", "off") != "off" else ""))
ps = load(os.path.join(L, "pool-status.json"))
if ps:
    c = ps["counts"]
    j = ps.get("job") or {}
    print(f"pool: {ps['state']} {ps['pool']} worker {ps['worker']}, updated {age(ps['t'])}, job {j.get('job_id')} height {j.get('height')} "
          f"nbits {j.get('nbits', 0):08x} notify {ps.get('notify_age_s') or 0:.0f}s ago")
    print(f"  shares: submitted {c['submitted']} accepted {c['accepted']} rejected {c['rejected']} pool-stale {c['rejected_stale']} "
          f"local-stale {c['local_stale']} local-invalid {c['local_invalid']} ack-timeout {c['ack_timeout']} connects {c['connects']}")
    if ps.get("halt_reason"):
        print(f"  HALT: {ps['halt_reason']}")
ps2 = load(os.path.join(L, "pool2", "pool-status.json"))
if ps2 and (sv or {}).get("pool", {}).get("pool2"):
    c2 = ps2["counts"]
    print(f"pool2: {ps2['state']} worker {ps2['worker']}, updated {age(ps2['t'])}, submitted {c2['submitted']} accepted {c2['accepted']} "
          f"rejected {c2['rejected']} pool-stale {c2['rejected_stale']} local-stale {c2['local_stale']}; previous-job shares sent "
          f"{c2.get('prev_submitted', 0)} accepted {c2.get('prev_accepted', 0)} stale {c2.get('prev_stale', 0)}")
    if ps2.get("halt_reason"):
        print(f"  HALT: {ps2['halt_reason']}")
CHIPS = sorted(int(c) for c in ((sv or {}).get("chips") or {})) or list(range(4))
ARCH = os.environ.get("PEARL_ARCH", "blackhole")
for c in CHIPS:
    if os.path.exists(os.path.join(L, f"chip{c}", "HOLD")):
        print(f"  chip {c} is held (chip{c}/HOLD)")
print(f"{'chip' if ARCH == 'blackhole' else 'board':>5} {'state':>9} {'pid':>8} {'run':>4} {'T MAC/s 10m':>11} {'eff':>6} {'shares':>6} {'acc':>5} {'rej':>4} {'stale':>5} {'ASIC C':>6} {'MHz':>5} {'W':>5} {'cores':>5} {'set mV':>6} {'V mV':>5} {'uv':>5}  heartbeat")
tot10 = 0.0
for chip in CHIPS:
    vrb = None
    hb = load(os.path.join(L, f"chip{chip}", "heartbeat.json")) or {}
    sc = (sv or {}).get("chips", {}).get(str(chip), {})
    pc = ((ps2 if sc.get("pool") == "pool2" else ps) or {}).get("per_chip", {}).get(str(chip), {})
    tels = hb.get("tels") or []   # Wormhole n300: both chips of the board; hottest ASIC, summed power, slower clock
    tel = {"asic_c": max(t["asic_c"] for t in tels), "tdp_w": sum(t["tdp_w"] for t in tels),
           "aiclk": min(t["aiclk"] for t in tels)} if tels else (hb.get("tel") or {})
    if tel or ARCH != "blackhole":   # firmware telemetry from the miner's heartbeat (Wormhole: also the R chip)
        T = tel.get("asic_c", 0) * 1000 if tel.get("asic_c") else None
        P = tel.get("tdp_w", 0) * 1e6 if tel.get("tdp_w") else None
        mhz = int(tel["aiclk"]) if tel.get("aiclk") else None
    else:   # Blackhole: chip N is /dev/tenstorrent/N, read the driver's hwmon
        d = f"/sys/class/tenstorrent/tenstorrent!{chip}/device/hwmon"
        hw = (glob.glob(d + "/hwmon*") or [None])[0]
        rd = lambda n: (int(open(f"{hw}/{n}").read()) if hw and os.path.exists(f"{hw}/{n}") else None)  # noqa: E731
        T, P = rd("temp1_input"), rd("power1_input")
        vrb = rd("in0_input")   # regulator output as the driver reports it: under load when the chip mines
        try:
            mhz = int(open(f"/sys/class/tenstorrent/tenstorrent!{chip}/tt_aiclk").read().split()[0])
        except (OSError, ValueError, IndexError):
            mhz = None
    uv = sc.get("uv") or {}   # under-volt setting the supervisor applied (set value; "V mV" is the loaded readback)
    r10 = hb.get("tmacs_10min")
    fresh = hb and now - hb.get("t", 0) < 30
    if r10 and fresh:
        tot10 += r10
    r10s = "%.1f" % r10 if r10 else "-"
    effs = "%.1f" % hb.get("eff_tmacs", 0) if hb else "-"
    print(f"{chip:>5} {sc.get('state', '-'):>9} {str(sc.get('pid') or '-'):>8} {sc.get('restarts', 0):>4} "
          f"{r10s:>11} {effs:>6} {hb.get('shares', '-'):>6} "
          f"{pc.get('accepted', 0):>5} {pc.get('rejected', 0):>4} {pc.get('stale', 0):>5} {(T / 1000 if T else 0):>6.1f} {str(mhz or '-'):>5} "
          f"{(P / 1e6 if P else 0):>5.0f} {str(hb.get('ncores') or '-'):>5} {str(uv.get('set_mv') or '-'):>6} {str(vrb or '-'):>5} {uv.get('mode') or '-':>5}  "
          f"{hb.get('state', '-') if hb else '-'} {age(hb.get('t')) if hb else ''} {sc.get('note', '')}"
          + (f" {sc['uv_retest']}" if sc.get("uv_retest") else (f" under-volt off: {sc['uv_off']}" if sc.get("uv_off") else ""))
          + (f" under-volt not applied at this start: {sc['uv_skipped']}" if sc.get("uv_skipped") else "")
          + (f" !! FOREIGN HOLDER on this under-volted chip: {sc['uv_foreign']}" if sc.get("uv_foreign") else ""))
print(f"box: {tot10:.1f} T MAC/s (sum of fresh 10-minute chip rates)")
for chip in CHIPS:   # GDDR bank subset and parking (miner/py/gddr.py), from the miner's heartbeat
    hb = load(os.path.join(L, f"chip{chip}", "heartbeat.json")) or {}
    g = hb.get("gddr")
    if g:
        stale = now - hb.get("t", 0) > 60   # the miner's last word, not the chip's state now
        print(f"  chip {chip} GDDR" + (f" (last heartbeat {age(hb.get('t'))}, not current)" if stale else "")
              + f": banks {g['banks']} of {g['of']}, parked {g['parked']}, {g['state']}"
              + (f" ({g['why']})" if g.get("why") else "") + (f", re-parked {g['reparks']}x" if g.get("reparks") else ""))
chosen = [(sv or {}).get("chips", {}).get(str(c), {}).get("chosen") for c in CHIPS]
if any(chosen):   # Blackhole: what each chip runs with and why (startup.py, completed by the supervisor at each open)
    print("chosen at start:")
    for b in chosen:
        for line in b or []:
            print("  " + line)
    if sv.get("dispatch_fallback"):
        print(f"  dispatch: {sv['dispatch_fallback']}")
    for n in sv.get("notices") or []:
        print(f"  notice: {n}")
    print(f"  further tuning: {sv.get('tuning') or 'docs/TUNING.md'}")
addr = None
if CFG and os.path.exists(CFG):
    addr = load(CFG).get("wallet")
if addr and "herominers" in (ps or {}).get("pool", ""):
    try:
        with urllib.request.urlopen(f"https://pearl.herominers.com/api/stats_address?address={addr}&longpoll=false", timeout=10) as r:
            d = json.load(r)
        s = d["stats"]
        w = {x["name"]: x for x in d.get("workers", [])}
        print("  per worker: " + ", ".join(f"{n} good {x.get('shares_good')} stale {x.get('shares_stale')} invalid {x.get('shares_invalid')}"
                                          for n, x in w.items()))
        print(f"pool site: hashrate {float(s.get('hashrate', 0)) / 1e12:.1f} T/s, shares good {s.get('shares_good')} invalid {s.get('shares_invalid')} "
              f"stale {s.get('shares_stale')}, balance {int(s.get('balance', 0)) / 1e8:.4f} PRL, paid {int(s.get('paid', 0) or 0) / 1e8:.4f} PRL, "
              f"min payout {int(s.get('minPayoutEffective', 0)) / 1e8:g} PRL, workers {list(w)}")
    except Exception as e:  # noqa: BLE001
        print(f"pool site: unavailable ({e!r})")
errs = []
for f in sorted(glob.glob(os.path.join(L, "supervisor-*.log")))[-2:]:
    errs += [x.strip() for x in open(f) if any(k in x for k in ("HANG", "HALT", "DISABLED", "foreign", "stalled", "rc 1", "exited rc 124", "tt-smi", "UNDER-VOLT", "FOREIGN HOLDER"))]
for e in (ps or {}).get("last_errors", [])[-3:]:
    errs.append("pool: " + e)
if errs:
    print("recent problems:")
    for e in errs[-6:]:
        print("  " + e[:200])
