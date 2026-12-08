"""Tables from calibration/raw_*.json (calibrate_tensix.py).

Usage: python summarise_tensix.py  -> calibration/summary.txt, calibration/summary.json
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "calibration")
CHECKS = (("live", ("liveness (A)", "liveness (B)")), ("floor", ("noise floor (A)", "noise floor (B)")),
          ("census", ("unpredictable summands",)), ("cov", ("noise coverage (A)", "noise coverage (B)")))
FAM_ORDER = ("tri", "zero", "uniform", "t3", "anchor8", "anchor16", "anchor24", "lanespike")
BASE_FAMS = FAM_ORDER


def short(name):
    if name in ("H100", "B200"):
        return name
    parts = name.split("_")
    return f"T d={2.0 ** int(parts[1][1:]):g} g={parts[2][1:]} o{parts[-1][1:]}"


def load():
    recs = []
    for path in sorted(glob.glob(os.path.join(OUT, "raw_*.json"))):
        if "quick" in path:
            continue
        part = json.load(open(path))
        for r in part["records"]:
            r["part"] = part["part"]
            recs.append(r)
    return recs


def agg(rs):
    n = len(rs)
    ok = [r for r in rs if r["first_fail"] != "error"]
    a = dict(n=n, errors=n - len(ok), passed=sum(r["passed"] for r in rs) / n)
    for key, labels in CHECKS:
        vals = [all(r["checks"].get(lb, True) for lb in labels) for r in ok]
        a[key] = float(np.mean(vals)) if vals else None
    for key in ("ratio", "cov_min", "strip_a", "strip_b", "signal_share", "s_min", "cell_mismatch", "frac_lost",
                "frac_vanished", "step_rounded", "lane_rounded", "dst_rounded", "result_rounded", "vanished_skipped",
                "vanished_unskipped_frac", "strip_terms", "strip_vanish", "strip_lost"):
        v = [r[key] for r in ok if r.get(key) is not None]
        if v:
            a[key] = float(np.mean(v))
            a[key + "_max"] = float(np.max(v))
            a[key + "_min"] = float(np.min(v))
    var = defaultdict(list)
    for r in ok:
        others = all(r["checks"].get(lb, True) for key, lbs in CHECKS if key != "census" for lb in lbs)
        for kk, v in r.get("variants", {}).items():
            var[kk].append((v, others and v <= 1.0))
    a["variants"] = {kk: dict(ratio=float(np.mean([x for x, _ in v])), ratio_max=float(np.max([x for x, _ in v])),
                              passed=float(np.mean([y for _, y in v]))) for kk, v in var.items()}
    return a


def main():
    recs = load()
    groups = defaultdict(list)
    for r in recs:
        groups[(r["part"], r["k"], r["shape"], r["family"], r["param"])].append(r)
    summary = {"|".join(map(str, key)): agg(rs) for key, rs in groups.items()}
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    lines = []
    parts = sorted({(key[0], key[1], key[2]) for key in groups}, key=lambda t: (t[1], t[0], t[2]))
    for part, k, shape in parts:
        params = []
        for key in groups:
            if key[:3] == (part, k, shape) and key[4] not in params:
                params.append(key[4])
        fams = [f for f in FAM_ORDER if any(key[:4] == (part, k, shape, f) for key in groups)]
        lines.append(f"=== {part}  k={k}  tile {shape}  ({len(groups[(part, k, shape, fams[0], params[0])])} seeds)")
        lines.append("pass rate overall / per check (live floor census cov); census = skippable/budget mean (max); "
                     "cov = min-row noise coverage mean (min), threshold 0.04")
        for fam in fams:
            lines.append(f"-- {fam}")
            for p in params:
                a = summary.get("|".join(map(str, (part, k, shape, fam, p))))
                if a is None:
                    continue
                cks = " ".join("  - " if a[c] is None else f"{a[c]:4.2f}" for c, _ in CHECKS)
                cov = "   n/a          " if "cov_min" not in a else f"{a['cov_min']:.4f} ({a['cov_min_min']:.4f})"
                s = (f"  {short(p):<22} pass {a['passed']:4.2f} [{cks}] err {a['errors']}"
                     f" census {a.get('ratio', float('nan')):6.3f} ({a.get('ratio_max', float('nan')):6.3f})"
                     f" cov {cov} strip {a.get('strip_a', 0):.3f}/{a.get('strip_b', 0):.3f}"
                     f" share {a.get('signal_share', float('nan')):.3f} s_min {a.get('s_min_min', float('nan')):.1f}"
                     f" cellΔ {a.get('cell_mismatch', float('nan')):.2f}")
                if "frac_vanished" in a:
                    s += (f" | lost {a['frac_lost']:.4f} van {a['frac_vanished']:.4f} van∧¬skip {a['vanished_unskipped_frac']:.4f}"
                          f" stripvan {a['strip_vanish']:.3f} steprnd {a['step_rounded']:.4f} resrnd {a['result_rounded']:.3f}"
                          " | " + " ".join(f"{kk} {v['ratio']:.3f}({v['ratio_max']:.3f}) p{v['passed']:.2f}"
                                          for kk, v in a["variants"].items()))
                lines.append(s)
        lines.append("")
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))



# ---------------------------------------------------------------- compact markdown tables

def tables(summary):
    def get(part, k, shape, fam, p):
        return summary.get("|".join(map(str, (part, k, shape, fam, p))))

    def T(d, gs, o=9):
        return f"T_d{d:+d}_g{gs}_W10_lane_o{o}"

    md = []
    honest, adv = ("tri", "zero", "uniform", "t3"), ("anchor8", "anchor16", "anchor24", "lanespike")
    main_rows = ["H100", "B200", T(-1, "0.105"), T(0, "0.105"), T(0, "0.2"), T(1, "0.15"), T(1, "0.2"), T(1, "0.3"),
                 T(1, "none"), T(2, "0.3"), T(2, "0.4"), T(2, "none")]
    for part, k, shape in (("k1024", 1024, "16x16"), ("k1024", 1024, "4x64"), ("k4096", 4096, "16x16"),
                           ("k65536", 65536, "16x16")):
        fams = [f for f in BASE_FAMS if any(get(part, k, shape, f, p) for p in main_rows)]
        n = next(get(part, k, shape, fams[0], p)["n"] for p in main_rows if get(part, k, shape, fams[0], p))
        md.append(f"\n**k={k}, tile {shape}, {n} seeds** - overall pass rate; census skippable/budget mean (max); "
                  "a failing check is named when the pass rate is below 1\n")
        md.append("| params | " + " | ".join(fams) + " |")
        md.append("|---" * (len(fams) + 1) + "|")
        for p in main_rows:
            cells = []
            for f in fams:
                a = get(part, k, shape, f, p)
                if a is None:
                    cells.append("")
                    continue
                why = ""
                if a["passed"] < 1:
                    bad = [c for c, _ in CHECKS if a[c] is not None and a[c] < 1]
                    why = " " + "/".join(bad) if bad else " err"
                cells.append(f"{a['passed']:.2f}{why} ({a['ratio']:.2f}/{a['ratio_max']:.2f})")
            if any(cells):
                md.append(f"| {short(p)} | " + " | ".join(cells) + " |")

    md.append("\n**Census window variants (k=4096 16x16):** skippable/budget mean (max) and pass rate of all checks "
              "with that census, strip g as listed\n")
    vrows = [(T(0, "0.105"), "lane W10 (upstream-style magnitude)"), (T(1, "0.2"), None)]
    md.append("| delta, variant | " + " | ".join(BASE_FAMS) + " |")
    md.append("|---" * (len(BASE_FAMS) + 1) + "|")
    for p in (T(-1, "0.105"), T(0, "0.105"), T(1, "0.2"), T(2, "0.3")):
        for var in ("lane_W10", "lane_anchor_W10", "step_W10", "lane_W11"):
            cells = []
            for f in BASE_FAMS:
                a = get("k4096", 4096, "16x16", f, p)
                if a is None:
                    cells.append("")
                elif var == "lane_W10":
                    cells.append(f"{a['ratio']:.2f}/{a['ratio_max']:.2f} p{a['passed']:.2f}")
                else:
                    v = a["variants"][var]
                    cells.append(f"{v['ratio']:.2f}/{v['ratio_max']:.2f} p{v['passed']:.2f}")
            md.append(f"| {short(p)} {var} | " + " | ".join(cells) + " |")

    md.append("\n**Noise coverage (check 4), min-row value mean (min over seeds), threshold 0.04; k=4096 16x16**\n")
    crows = ["H100", "B200", T(-1, "0.105"), T(0, "0.105"), T(0, "0.15"), T(0, "0.2"), T(1, "0.105"), T(1, "0.15"),
             T(1, "0.2"), T(1, "0.3"), T(2, "0.3"), T(2, "0.4")]
    md.append("| params | " + " | ".join(BASE_FAMS) + " |")
    md.append("|---" * (len(BASE_FAMS) + 1) + "|")
    for p in crows:
        cells = []
        for f in BASE_FAMS:
            a = get("k4096", 4096, "16x16", f, p)
            cells.append("" if a is None or "cov_min" not in a else f"{a['cov_min']:.4f} ({a['cov_min_min']:.4f})")
        md.append(f"| {short(p)} | " + " | ".join(cells) + " |")

    md.append("\n**Signal share** mean alpha*linf/448 per row (fraction of the E4M3 range left for the committed matrix), "
              "and strip-cell fraction (A side), k=4096 16x16\n")
    md.append("| params | " + " | ".join(BASE_FAMS) + " | strip (tri) |")
    md.append("|---" * (len(BASE_FAMS) + 2) + "|")
    for p in ("H100", "B200", T(-1, "0.105"), T(0, "0.105"), T(1, "0.2"), T(2, "0.3")):
        cells = [f"{get('k4096', 4096, '16x16', f, p)['signal_share']:.3f}" for f in BASE_FAMS]
        md.append(f"| {short(p)} | " + " | ".join(cells) + f" | {get('k4096', 4096, '16x16', 'tri', p)['strip_a']:.3f} |")

    md.append("\n**Tensix model behaviour (k=4096 16x16, tri / t3 / anchor16)**: fractions of all products that lose bits "
              "in the lane (lost) or vanish (van); vanished but not census-skippable (van!skip); of products with a strip "
              "operand, fraction vanishing (strip van); steps where a lane term or the accumulator is rounded in the "
              "3-term add (step rnd); steps whose normalised 3-term sum is rounded (res rnd); cells != RN32(exact sum)\n")
    md.append("| params | family | lost | van | van!skip | strip van | step rnd | res rnd | cells != exact |")
    md.append("|---" * 9 + "|")
    for p in (T(-1, "0.105"), T(0, "0.105"), T(0, "none"), T(1, "0.15"), T(1, "0.2"), T(1, "0.3"), T(1, "none"),
              T(2, "0.3"), T(2, "none")):
        for f in ("tri", "t3", "anchor16"):
            a = get("k4096", 4096, "16x16", f, p)
            if a is None:
                continue
            md.append(f"| {short(p)} | {f} | {a['frac_lost']:.4f} | {a['frac_vanished']:.4f} | "
                      f"{a['vanished_unskipped_frac']:.4f} | {a['strip_vanish']:.3f} | {a['step_rounded']:.2e} | "
                      f"{a['result_rounded']:.2e} | {a['cell_mismatch']:.2f} |")

    md.append("\n**Strip safe-exponent offset (DOWNSCALING_OFFSET; upstream 9), k=4096 16x16, 10 seeds**: products with a "
              "strip operand that vanish / lose bits, and vanished-not-skippable fraction of all products\n")
    md.append("| params | family | o9 strip van / lost / van!skip | o6 | o4 |")
    md.append("|---" * 5 + "|")
    for d, gs in ((0, "0.105"), (1, "0.15"), (1, "0.2"), (2, "0.3")):
        for f in ("tri", "zero", "t3", "anchor16"):
            cells = []
            for o in (9, 6, 4):
                a = get("offset", 4096, "16x16", f, T(d, gs, o))
                cells.append("" if a is None else
                             f"{a['strip_vanish']:.3f} / {a['strip_lost']:.3f} / {a['vanished_unskipped_frac']:.4f}")
            md.append(f"| {short(T(d, gs))[:-3]} | {f} | " + " | ".join(cells) + " |")
    return "\n".join(md) + "\n"



# ---------------------------------------------------------------- second candidate (delta = 1, exact lane anchor)

def tables_c2(summary):
    def get(part, k, shape, fam, p):
        return summary.get("|".join(map(str, (part, k, shape, fam, p))))

    def C2(gs, o=9):
        return f"T_d+0_g{gs}_W10_lane_anchor_o{o}"

    C1 = "T_d+1_g0.2_W10_lane_o9"

    def cell(a):
        if a is None:
            return ""
        why = ""
        if a["passed"] < 1:
            bad = [c for c, _ in CHECKS if a[c] is not None and a[c] < 1]
            why = " " + "/".join(bad) if bad else " err"
        return f"{a['passed']:.2f}{why} ({a['ratio']:.2f}/{a['ratio_max']:.2f})"

    md = ["\n## Second candidate: delta = 1 (lg2_delta = 0), census lane_anchor (q = max(M_L - 10, e(M) - 18))\n"]
    for part, ref, k, shape in (("c2_k1024", "k1024", 1024, "16x16"), ("c2_k1024", "k1024", 1024, "4x64"),
                                ("c2_k4096", "k4096", 4096, "16x16"), ("c2_k65536", "k65536", 65536, "16x16")):
        fams = [f for f in FAM_ORDER if get(part, k, shape, f, C2("0.105"))]
        n = get(part, k, shape, fams[0], C2("0.105"))["n"]
        md.append(f"\n**k={k}, tile {shape}, {n} seeds** - pass rate (census mean/max); H100 and candidate 1 from the "
                  "first sweep (same seeds)\n")
        md.append("| params | " + " | ".join(fams) + " |")
        md.append("|---" * (len(fams) + 1) + "|")
        for label, pp, p in [("H100", ref, "H100"), ("cand1 d=2 lane g=0.2", ref, C1)] + \
                [(f"cand2 d=1 anchor g={gs}", part, C2(gs)) for gs in C2_GS]:
            cells = [cell(get(pp, k, shape, f, p)) for f in fams]
            if any(cells):
                md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("\nmin-row noise coverage mean (min), threshold 0.04\n")
        md.append("| params | " + " | ".join(fams) + " |")
        md.append("|---" * (len(fams) + 1) + "|")
        for label, pp, p in [("H100", ref, "H100"), ("cand1 d=2 lane g=0.2", ref, C1)] + \
                [(f"cand2 d=1 anchor g={gs}", part, C2(gs)) for gs in C2_GS]:
            cells = []
            for f in fams:
                a = get(pp, k, shape, f, p)
                cells.append("" if a is None or "cov_min" not in a else f"{a['cov_min']:.4f} ({a['cov_min_min']:.4f})")
            if any(cells):
                md.append(f"| {label} | " + " | ".join(cells) + " |")

    md.append("\n**Behaviour at k=4096 16x16** (fractions of all products; strip van = of strip-operand products)\n")
    md.append("| params | family | lost | van | van!skip | strip van | step rnd | res rnd | signal share | strip frac |")
    md.append("|---" * 10 + "|")
    for label, pp, p in [("H100*", "k4096", "H100"), ("cand1", "k4096", C1), ("cand2 g=0.105", "c2_k4096", C2("0.105")),
                         ("cand2 g=0.12", "c2_k4096", C2("0.12"))]:
        for f in ("tri", "uniform", "t3", "anchor16"):
            a = get(pp, 4096, "16x16", f, p)
            if a is None:
                continue
            if "frac_lost" in a:
                beh = (f"{a['frac_lost']:.4f} | {a['frac_vanished']:.4f} | {a['vanished_unskipped_frac']:.4f} | "
                       f"{a['strip_vanish']:.3f} | {a['step_rounded']:.1e} | {a['result_rounded']:.1e}")
            else:
                beh = "see baseline_drops.txt | | | | |"
            md.append(f"| {label} | {f} | {beh} | {a['signal_share']:.3f} | {a['strip_a']:.3f} |")

    md.append("\n**Strip offset for cand2** (k=4096 16x16, 10 seeds): strip van / strip lost / van!skip of all products\n")
    md.append("| g | family | o9 | o6 | o4 |")
    md.append("|---" * 5 + "|")
    for gs in ("0.105", "0.12"):
        for f in ("tri", "zero", "t3", "anchor16"):
            cells = []
            for o in (9, 6, 4):
                a = get("c2_offset", 4096, "16x16", f, C2(gs, o))
                cells.append("" if a is None else
                             f"{a['strip_vanish']:.3f} / {a['strip_lost']:.3f} / {a['vanished_unskipped_frac']:.4f}")
            md.append(f"| {gs} | {f} | " + " | ".join(cells) + " |")

    md.append("\n**Stress families, k=4096 16x16, 20 seeds**: pass rate (census mean/max); coverage min\n")
    md.append("| params | " + " | ".join(STRESS_FAMS) + " |")
    md.append("|---" * (len(STRESS_FAMS) + 1) + "|")
    for label, p in (("H100", "H100"), ("cand1 d=2 lane g=0.2", C1), ("cand2 d=1 anchor g=0.105", C2("0.105")),
                     ("cand2 d=1 anchor g=0.12", C2("0.12"))):
        cells = []
        for f in STRESS_FAMS:
            a = get("stress", 4096, "16x16", f, p)
            cells.append(cell(a) + ("" if a is None or "cov_min" not in a else f" cov {a['cov_min_min']:.4f}"))
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(md) + "\n"


C2_GS = ("0.08", "0.105", "0.12", "0.15")
STRESS_FAMS = ("t2", "lognormal", "sparse75", "scalespread")
FAM_ORDER = FAM_ORDER + STRESS_FAMS

if __name__ == "__main__":
    main()
    s = json.load(open(os.path.join(OUT, "summary.json")))
    open(os.path.join(OUT, "tables.md"), "w").write(tables(s) + tables_c2(s))
