#!/usr/bin/env python3
"""power_fit.py RUNDIR...: per-run operating points (cores, aiclk, vcore, VCORE power, rate) and a fit
P = a * cores * f * V^2 + b * V^2 (switching per active core + everything else that scales with V^2), then the
implied power and rate of the full grid at other clocks, using the firmware V/F curve fitted to the measured points."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from box_summary_lib import chip_points  # noqa: E402

pts = []
for D in sys.argv[1:]:
    pts += chip_points(D)
print("run              chip cores  aiclk    mV  W(vcore)  Tmax  T MAC/s  per core-GHz  T MAC/J")
for p in pts:
    print(f"{p['run']:16s} {p['chip']:>4} {p['cores']:>5} {p['f']:6.0f} {p['V']:5.0f} {p['W']:8.1f} {p['T']:5.1f} {p['eff']:8.2f}  {p['eff'] / p['f'] * 1e3 / p['cores']:8.4f}  {p['eff'] / p['W']:6.3f}")
N = np.array([p["cores"] for p in pts], float)
f = np.array([p["f"] for p in pts])
V = np.array([p["V"] for p in pts]) / 1e3
P = np.array([p["W"] for p in pts])
A = np.vstack([N * f * V * V, V * V]).T
(a, b), *_ = np.linalg.lstsq(A, P, rcond=None)
print(f"fit P = {a * 1e3:.4f} mW/(core MHz V^2) * cores f V^2 + {b:.1f} W/V^2 * V^2; rms {np.sqrt(np.mean((A @ [a, b] - P) ** 2)):.1f} W "
      f"(per active core at 1350 MHz / 0.80 V: {a * 1350 * 0.64:.2f} W; rest at 0.80 V: {b * 0.64:.0f} W)")
o = np.argsort(f)
vf = lambda x: np.interp(x, f[o], V[o] * 1e3)   # noqa: E731  measured V/F points; flat (the observed floor) below the lowest clock
rate = np.mean([p["eff"] / p["f"] / p["cores"] for p in pts])   # T MAC/s per core-MHz
print("vcore vs aiclk: linear interpolation of the measured points, flat below the lowest measured clock")
NF = int(N.max())   # the full grid: the largest core count measured
print(f"full {NF}-core grid, model: aiclk  vcore  W(vcore)  T MAC/s  T MAC/J")
for fm in (500, 600, 700, 800, 886, 950, 1037, 1191, 1350):
    vm = vf(fm) / 1e3
    pm = a * NF * fm * vm * vm + b * vm * vm
    print(f"   {fm:5d} {vm * 1e3:5.0f} {pm:8.0f} {rate * NF * fm:8.1f} {rate * NF * fm / pm:7.3f}")
