#!/usr/bin/env python3
"""Dispatch type on Blackhole: PB_DISPATCH_ETH unset or auto tries Ethernet dispatch and falls back to Tensix dispatch
when tt-metal refuses it (stock tt-metal does; patches/README.md); 1 forces Ethernet, 0 forces Tensix. Stdlib only.

The outcome of an automatic try is kept per tt-metal build (its path and the size and time of libtt_metal.so), so a
build that refused Ethernet dispatch is not asked again, and a rebuilt tree (for example with the patch) is.

  dispatch.py resolve   shell assignments for the next open: PB_DISPATCH_ETH (1 or 0), PEARL_DISPATCH_AUTO (1: a
                        refusal falls back), PEARL_DISPATCH_WHY
  dispatch.py expect    eth, tensix or unknown: what an open with these settings will use
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PATCH_DOC = "patches/README.md"
ETH_GAIN = "120 instead of 110 workers on a P300c chip, +1.2 % mean over 4 chips"


def setting(env=None) -> str:
    """auto, eth or tensix from PB_DISPATCH_ETH. Raises ValueError for any other value."""
    env = os.environ if env is None else env
    v = env.get("PB_DISPATCH_ETH", "").strip().lower()
    if v in ("", "auto"):
        return "auto"
    if v == "1":
        return "eth"
    if v == "0":
        return "tensix"
    raise ValueError(f"PB_DISPATCH_ETH must be auto, 1 or 0, not {env.get('PB_DISPATCH_ETH')!r}")


def cache_path(env=None) -> str:
    env = os.environ if env is None else env
    return env.get("PEARL_DISPATCH_CACHE") or os.path.join(ROOT, "logs", "dispatch-auto.json")


def build_id(env=None):
    """The tt-metal build an open uses, or None if it cannot be told (then nothing is cached)."""
    env = os.environ if env is None else env
    home = env.get("TT_METAL_HOME", "")
    try:
        st = os.stat(os.path.join(home, "build", "lib", "libtt_metal.so"))
    except OSError:
        return None
    return f"{os.path.realpath(home)}|{st.st_size}|{int(st.st_mtime)}"


def cached(env=None):
    """The recorded outcome for this tt-metal build: dict(result=eth|tensix, t=...), or None."""
    bid = build_id(env)
    try:
        with open(cache_path(env)) as f:
            c = json.load(f)
    except (OSError, ValueError):
        return None
    if bid is None or not isinstance(c, dict) or c.get("build") != bid or c.get("result") not in ("eth", "tensix"):
        return None
    return c


def record(result: str, why: str = "", env=None):
    """Keep the outcome of an automatic try for this build; best effort (a cache that cannot be written only costs a try)."""
    bid = build_id(env)
    if bid is None:
        return
    p = cache_path(env)
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w") as f:
            json.dump(dict(build=bid, result=result, why=why, t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), f)
        os.replace(p + ".tmp", p)
    except OSError:
        pass


def resolve(env=None) -> dict:
    """What the next open asks tt-metal for: eth (bool), auto (a refusal falls back), why, and text for the summary."""
    s = setting(env)
    if s == "eth":
        return dict(eth=True, auto=False, why="PB_DISPATCH_ETH=1; a refusal is a configuration error", text="Ethernet (PB_DISPATCH_ETH=1)")
    if s == "tensix":
        return dict(eth=False, auto=False, why="PB_DISPATCH_ETH=0", text="Tensix (PB_DISPATCH_ETH=0)")
    c = cached(env)
    if c and c["result"] == "tensix":
        why = f"auto: this tt-metal build refused Ethernet dispatch ({c['t']}); the patch: {PATCH_DOC}"
        return dict(eth=False, auto=False, why=why, text=f"Tensix ({why})")
    if c:
        why = f"auto: this tt-metal build opened with Ethernet dispatch ({c['t']}); Tensix if it refuses"
        return dict(eth=True, auto=True, why=why, text=f"Ethernet ({why})")
    why = "auto: Ethernet first, Tensix dispatch if tt-metal refuses it"
    return dict(eth=True, auto=True, why=why, text="Ethernet first, Tensix if tt-metal refuses it (auto)")


def explain(used: str, env=None, fallback: str = "") -> str:
    """Why an open that used `used` (Ethernet or Tensix) did so, for the summary after the open."""
    s = setting(env)
    if used == "Ethernet":
        return "PB_DISPATCH_ETH=1" if s == "eth" else ("auto: tt-metal accepted Ethernet dispatch" if s == "auto" else "as configured")
    if fallback:
        return fallback
    return resolve(env)["why"] if s != "eth" else "as configured"


def expect(env=None) -> str:
    s = setting(env)
    if s != "auto":
        return s
    c = cached(env)
    return c["result"] if c else "unknown"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else ""
    try:
        if cmd == "resolve":
            r = resolve()
            print(f"PB_DISPATCH_ETH={1 if r['eth'] else 0} PEARL_DISPATCH_AUTO={1 if r['auto'] else 0} PEARL_DISPATCH_WHY={shlex.quote(r['why'])}")
            return 0
        if cmd == "expect":
            print(expect())
            return 0
    except ValueError as e:
        print(f"dispatch: {e}", file=sys.stderr)
        return 2
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
