#!/usr/bin/env python3
"""Regenerates the README comparison figures (docs/img/*-{light,dark}.png) from the CSV files in results/.

    .venv/bin/python tools/make_figures.py

Inputs: results/tenstorrent_measured.csv (our measurements), results/gpu_reference.csv (third-party reported GPU
figures, one row per source), results/network.csv (difficulty, block reward, price).
Every figure shows the same devices in the same order. Power basis everywhere: the device's input power (Tenstorrent:
board 12 V input from the firmware; GPUs: the board power the source reports). Core-rail efficiency of the
Tenstorrent chips appears only as a secondary marker. Rows with basis "input power estimated" (rate measured, input
power derived) are drawn as estimates in the figures that use input power. Rows with basis "extrapolated" are drawn as estimates (light
fill, dashed outline) and say so in their label.
Revenue: PRL/day = H * 86400 * R / (D * 2^48), H in MAC/s, D the node difficulty ratio, R the block reward.
"""

from __future__ import annotations

import csv
import os
import textwrap
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["hatch.linewidth"] = 1.2
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "docs", "img")

# Categorical slots 1 and 2 of the reference palette, stepped per mode; text, grid and surface tokens per mode.
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e7e7e7", ours="#257de0", theirs="#f47230", est="#d3e5f9"),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#303030", ours="#338ced", theirs="#e76624", est="#1f3550"),
}
HATCH = "////"
TT_ROWS = ("bh_chip_v010", "bh_chip_v020", "p300", "quietbox", "wh_chip_rel", "wh_chip_new", "n300", "wh_box")   # figure order of our devices


def read(name):
    with open(os.path.join(RES, name), newline="") as f:
        return list(csv.DictReader(f))


def fnum(s):
    return float(s) if s not in (None, "") else None


def load():
    tt = {r["device"]: r for r in read("tenstorrent_measured.csv")}
    gpus = OrderedDict()
    for r in read("gpu_reference.csv"):
        gpus.setdefault(r["device"], []).append(r)
    gpus = OrderedDict(sorted(gpus.items(), key=lambda kv: -max(float(r["hashrate_ths"]) for r in kv[1])))   # fastest first
    net = {r["quantity"]: r for r in read("network.csv")}
    return tt, gpus, net


def usd_per_day(ths, net):
    d, rew, price = (float(net[k]["value"]) for k in ("difficulty", "block_reward", "price"))
    return ths * 1e12 * 86400 * rew / (d * 2 ** 48) * price


def rows_for(metric, tt, gpus, net):
    """[(label, lo, hi, ours, value_text, marker, estimate)] top to bottom; lo None = no bar (value not measured)."""
    rows = []
    for key in TT_ROWS:
        r = tt[key]
        h, hlo, hhi = fnum(r["hashrate_ths"]), fnum(r["hashrate_lo_ths"]), fnum(r["hashrate_hi_ths"])
        pin, pcore = fnum(r["input_power_w"]), fnum(r["core_power_w"])
        lo, hi, mark = None, None, None
        if metric == "hashrate":
            lo, hi = (hlo, hhi) if hlo else (h, None)
        elif metric == "efficiency":
            lo, hi = ((hlo / pin, hhi / pin) if hlo else (h / pin, None)) if pin else (None, None)
            mark = h / pcore if pcore else None
        elif metric == "revenue":
            lo, hi = (usd_per_day(hlo, net), usd_per_day(hhi, net)) if hlo else (usd_per_day(h, net), None)
        elif metric == "per_kwh":
            lo = usd_per_day(h, net) / (pin * 24 / 1000) if pin else None
        est = r.get("basis") == "extrapolated" or (r.get("basis") == "input power estimated" and metric in ("efficiency", "per_kwh"))
        rows.append((r["figure_label"], lo, hi, True, mark, est))
    for g, rs in gpus.items():
        v = []
        for r in rs:
            h, p = float(r["hashrate_ths"]), fnum(r["power_w"])
            if metric == "hashrate":
                v.append(h)
            elif metric == "efficiency" and p:
                v.append(h / p)
            elif metric == "revenue":
                v.append(usd_per_day(h, net))
            elif metric == "per_kwh" and p:
                v.append(usd_per_day(h, net) / (p * 24 / 1000))
        rows.append((g, min(v), max(v), False, None, False))
    fmt = {"hashrate": "{:.0f}", "efficiency": "{:.2f}", "revenue": "${:.2f}", "per_kwh": "${:.2f}"}[metric]
    out = []
    for label, lo, hi, ours, mark, est in rows:
        if hi is not None and abs(hi - lo) < 1e-9 * max(1, abs(hi)):
            hi = None
        if lo is None:
            txt = "input power not measured"
        else:
            txt = fmt.format(lo) if hi is None else f"{fmt.format(lo)}–{fmt.format(hi).lstrip('$')}"
            txt = ("≈" + txt) if est else txt
        out.append((label, lo, hi, ours, txt, mark, est))
    return out


def draw(ax, rows, t, xlabel):
    n = len(rows)
    xmax = max(max(lo or 0, hi or 0, mark or 0) for _, lo, hi, _, _, mark, _ in rows)
    for i, (label, lo, hi, ours, txt, mark, est) in enumerate(rows):
        y = n - 1 - i
        col = t["ours"] if ours else t["theirs"]
        end = 0
        if lo is not None:
            if est:   # extrapolated, not measured: light fill and a dashed outline
                ax.barh(y, lo, height=0.36, color=t["est"], edgecolor=col, linewidth=1.2, linestyle=(0, (3, 2)))
            else:
                ax.barh(y, lo, height=0.36, color=col, edgecolor=t["surface"], linewidth=0, hatch=None if ours else HATCH)
            end = lo
            if hi is not None:
                ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="butt")
                ax.plot([hi], [y], marker="|", color=col, markersize=11, mew=2)
                end = hi
        pad = 4.5   # label gap in points, so it does not scale with the axis range
        if mark is not None:
            ax.plot([mark], [y], marker="D", markersize=7, mfc=t["surface"], mec=t["ours"], mew=2, zorder=3)
            if lo is None:   # no bar: the note starts after the marker's half-width (7 pt marker, 2 pt edge)
                end, pad = mark, 10
        ax.annotate(txt, (end, y), xytext=(pad, 0), textcoords="offset points", va="center", ha="left",
                    color=t["text2"] if lo is None else t["text"], fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], color=t["text"], fontsize=9.5)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, xmax * 1.3)
    ax.set_xlabel(xlabel, color=t["text2"], fontsize=9.5)
    ax.tick_params(axis="x", colors=t["text2"], labelsize=8.5, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor(t["surface"])


def figure(name, title, panels, foot, mode, width=9.0, core_marker=False, estimate=False):
    t = THEMES[mode]
    nrows = max(len(r) for r, _ in panels)
    foot = "\n".join(textwrap.fill(par, int(width * 16.5)) for par in foot.split("\n"))
    nfoot = foot.count("\n") + 1
    h = 0.36 * nrows + 1.25 + 0.17 * nfoot
    fig, axes = plt.subplots(1, len(panels), figsize=(width, h), facecolor=t["surface"], squeeze=False)
    for ax, (rows, xl) in zip(axes[0], panels):
        draw(ax, rows, t, xl)
    fig.suptitle(title, x=0.012, y=1 - 0.12 / h, ha="left", va="top", color=t["text"], fontsize=12, fontweight="bold")
    leg = [Patch(facecolor=t["ours"], label="Tenstorrent, measured here"),
           Patch(facecolor=t["theirs"], hatch=HATCH, edgecolor=t["surface"], linewidth=0, label="NVIDIA GPU, third-party reported")]
    if estimate:
        leg.append(Patch(facecolor=t["est"], edgecolor=t["ours"], linewidth=1.2, linestyle=(0, (3, 2)), label="Tenstorrent, estimate"))
    if core_marker:
        leg.append(Line2D([], [], marker="D", ls="none", markersize=7, mfc=t["surface"], mec=t["ours"], mew=2,
                          label="Tenstorrent core rail only"))
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.42 / h), ncol=len(leg), frameon=False, fontsize=9,
               labelcolor=t["text"], handlelength=1.6)
    fig.text(0.012, 0.08 / h, foot, ha="left", va="bottom", color=t["text2"], fontsize=7.5, linespacing=1.4)
    fig.tight_layout(rect=(0, (0.2 + 0.17 * nfoot) / h, 1, 1 - 0.62 / h))
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{name}-{mode}.png")
    fig.savefig(p, dpi=150, facecolor=t["surface"])
    plt.close(fig)
    return p


def main():
    tt, gpus, net = load()
    gdate = sorted({r["fetch_date"] for rs in gpus.values() for r in rs})[-1]
    ndate = net["price"]["fetch_date"]
    src = (f"GPU figures: WhatToMine GPU table, krig-miner and open-pearl-miner READMEs, fetched {gdate} "
           "(results/gpu_reference.csv); ranges show where sources disagree.")
    ours = ("Tenstorrent: Blackhole chip = mean over the 4 chips of one QuietBox, one chip loaded at a time, offline, "
            "8-minute runs, per kernel version (the reference metric for kernel versions, docs/RESULTS.md section 8). "
            "P300 board and QuietBox = effective pool rate with kernel 0.1.0 (whole machine; board = range over the boards "
            "of one box). Wormhole chip = mean over the 8 chips of four n300 boards, measured the same way, for the release "
            "kernel and the unreleased port of the 0.2.0 changes. n300 = effective pool rate of one board (both chips as one mesh process), range over the boards. "
            "Wormhole box (8 ASICs) = extrapolated from the measured two-board pool rate (2 x 109.0 TH/s, range 208-224); "
            "four boards mining at once were not measured.")
    power = ("Power: device input power. Blackhole: firmware board 12 V input of the whole QuietBox, 1,054 W for 4 loaded "
             "chips (chip = 1/4, board = 1/2, for both kernel versions: each chip runs at its 125 W core-rail limit either "
             "way); GPUs: board power reported by the source. Per-chip input efficiency (estimate) combines the "
             "one-chip-loaded rate with a quarter of the four-chip box input, so it sits on the high side next to the "
             "measured box bar.\nHost power is not included anywhere. Wormhole board "
             "input power was not measured (no firmware reading). Wormhole box (8 ASICs): extrapolated from the two-board "
             "pool measurement, not measured.")
    d, r, p = (float(net[k]["value"]) for k in ("difficulty", "block_reward", "price"))

    def core_eff(key):
        return f"{float(tt[key]['hashrate_ths']) / float(tt[key]['core_power_w']):.2f}"
    for mode in THEMES:
        figure("hashrate", "Pearl V3 hashrate per device (TH/s = 10^12 int7 MAC/s)",
               [(rows_for("hashrate", tt, gpus, net), "TH/s, sustained")],
               ours + "\n" + src, mode, estimate=True)
        figure("efficiency", "Pearl V3 efficiency at device input power (TH/s per W)",
               [(rows_for("efficiency", tt, gpus, net), "TH/s per W")],
               power + f" Core rail only (VCORE or TDP reading, marker): Blackhole chip {core_eff('bh_chip_v010')} (kernel 0.1.0) and "
               f"{core_eff('bh_chip_v020')} (0.2.0), Wormhole chip {core_eff('wh_chip_rel')} (release) and {core_eff('wh_chip_new')} (unreleased port), n300 board 0.32 (2 x 84-85 W).\n" + src, mode,
               width=10.0, core_marker=True, estimate=True)
        figure("revenue", f"Pearl V3 gross revenue at the difficulty and price of {ndate}",
               [(rows_for("revenue", tt, gpus, net), "USD per day per device"),
                (rows_for("per_kwh", tt, gpus, net), "USD per kWh of device input power")],
               f"PRL/day = H x 86400 x R / (D x 2^48); D = {d:,.0f}, R = {r:,.1f} PRL (WhatToMine), price ${p:.2f} "
               f"(HeroMiners API), all {ndate}. Gross: before pool fee and electricity.\n" + power + "\n" + src, mode,
               width=12.5, estimate=True)
    print("written:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
