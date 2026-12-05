#!/usr/bin/env python3
"""board_power.py CHIP RUNDIR...: mean firmware board input power (10 Hz logger) while CHIP was loaded (> 60 W VCORE),
and over the 60 s before the run (idle reference)."""
import datetime as dt
import os
import sys

c = int(sys.argv[1])
for D in sys.argv[2:]:
    tel = [list(map(float, l.split())) for l in open(os.path.join(D, "telemetry.txt")) if "\0" not in l and len(l.split()) == 25]
    ld = [r[0] for r in tel if r[2 + 6 * c] > 60e6]
    if not ld:
        continue
    a, b = ld[0] + 10, ld[-1] - 5
    f = os.path.join(os.environ.get("PEARL_BOARD_POWER_DIR", "."), f"ttpower-{dt.datetime.fromtimestamp(a, dt.timezone.utc):%Y%m%d}.csv")
    if not os.path.exists(f):
        print(f"{D}: no board power log")
        continue
    hdr, run, idle = None, [], []
    for l in open(f):
        x = l.strip().split(",")
        if x[0] == "timestamp_utc":
            hdr = x
            continue
        t = dt.datetime.strptime(x[0], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=dt.timezone.utc).timestamp()
        if not (x[1] and x[2]):
            continue
        v = (float(x[1]), float(x[2]), float(x[3]))
        if a <= t <= b:
            run.append(v)
        elif a - 80 <= t <= a - 20:
            idle.append(v)
    m = lambda L, i: sum(v[i] for v in L) / len(L) if L else float("nan")   # noqa: E731
    vc = [r[2 + 6 * c] / 1e6 for r in tel if a <= r[0] <= b]
    print(f"{os.path.basename(D):12s} {hdr[1]} {m(run, 0):6.1f} W  {hdr[2]} {m(run, 1):6.1f} W  total {m(run, 2):7.1f} W  "
          f"(before: {m(idle, 0):.0f} / {m(idle, 1):.0f} / {m(idle, 2):.0f})  chip{c} VCORE {sum(vc) / len(vc):.1f} W")
