"""Operating point per chip of a multi-chip bench run (from its mine.jsonl summary and the telemetry), for power_fit.py."""
import json
import os


def chip_points(D):
    tel = [list(map(float, l.split())) for l in open(os.path.join(D, "telemetry.txt"), errors="replace") if "\0" not in l and len(l.split()) == 25]
    out = []
    for c in sorted(int(x[4:]) for x in os.listdir(D) if x.startswith("chip")):
        L = [json.loads(l) for l in open(os.path.join(D, f"chip{c}", "mine.jsonl"))]
        s = next((r for r in L if r["kind"] == "summary"), None)
        cfg = next(r for r in L if r["kind"] == "config")
        if s is None:
            continue
        T = [r[1 + 6 * c: 7 + 6 * c] for r in tel if s["wall0"] + 10 <= r[0] <= s["wall0"] + s["wall_s"]]
        n = len(T)
        out.append(dict(run=os.path.basename(D.rstrip("/")), chip=c, cores=cfg["ncores"], f=sum(r[0] for r in T) / n,
                        W=sum(r[1] for r in T) / n / 1e6, V=sum(r[3] for r in T) / n, T=max(r[4] for r in T) / 1e3,
                        eff=s["eff_hs_all"] / 1e12))
    return out
