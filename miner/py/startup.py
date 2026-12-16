#!/usr/bin/env python3
"""Start-up choices on Blackhole, run by the entry scripts (./mine.sh, miner/pearl-miner start), never by the supervisor
or a miner: the one-time under-volting question, the per-chip preparation of under-volting in mode auto, the summary
of what was chosen per chip, and notices for tt-metal patches that are missing from the tree. Stdlib only.

  startup.py consent [--dry-run]
      prints shell assignments (PEARL_UNDERVOLT, PEARL_UNDERVOLT_WHY, PEARL_ACCEPT_UNDERVOLT_RISK, PEARL_UNDERVOLT_ASK)
      for the entry script to evaluate; the question goes to stderr and the answer comes from stdin, both a terminal
  startup.py prepare --logdir L --chips C... [--dry-run]
      per chip: the under-volting decision, a quick verification where mode auto needs one, the summary block; writes
      the start record L/startup.json that the supervisor reads (--start-record) and completes after each open
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dispatch  # noqa: E402
import gddr  # noqa: E402
import undervolt as uvlib  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TUNING_DOC = "docs/TUNING.md"
NOTICE_VERSION = 3
UV_MODES = ("off", "auto", "profile")
QUICK_MINUTES = 5          # mining time of the quick verification (the tool's step length in every search)
QUICK_MODE = "force"       # the mode of the four-chip measurement the notice quotes
QUICK_EST_MIN = 7          # wall time of one quick verification: 6.7 and 6.8 min measured on two P300c chips, rounded up

NOTICE = f"""\
UNDER-VOLTING: ONE QUESTION, ASKED ONCE

What it does. At its 125 W limit a P300c chip can sit on the firmware's 700 mV core voltage floor, where the clock
gives way instead. The miner can lower such a chip's core voltage to {uvlib.V_QUICK} mV and limit its clock, so the clock
rises at the same power. A chip whose firmware voltage curve lies above that floor is left at the defaults. Nothing
is stored on the board: a board reset returns a chip to the firmware's defaults.

Measured on the four chips of one machine (two P300c boards, firmware 19.15.0.0, 120 workers with Ethernet dispatch,
tt-metal with the three patches of patches/README.md):
  Under-volting alone, {uvlib.V_QUICK} mV against the defaults, one chip loaded at a time, paired runs: +5.6 to +5.8 % on
  three chips; the fourth chip's curve lies above the floor, so it was not under-volted; +4.3 % mean over the four.
  All four mining at once: +1.8 % for the machine (not paired).
  This release's code, the four chips on a pool for an hour with two of them under-volted ({uvlib.V_QUICK} mV, profiles
  from full searches) and GDDR parking on all four, against the same tree with both features off for 10 minutes
  after it (not paired): +3.2 % rate (+8.3 % and +4.8 % on the two under-volted chips) and 162.5 W less board input
  (885.7 against 1048.2 W).
Other configurations gain differently: results/undervolt/blackhole.txt, results/gddr/blackhole.txt.

The hazard. The firmware passes the voltage message to the regulator with no range check (set_voltage_handler in
lib/tenstorrent/bh_arc/regulator.c of tenstorrent/tt-zephyr-platforms), and the regulator reported a maximum output
setting of 2300 mV (measured; writing a lower maximum did not take). A corrupted message could command an over-voltage
and damage the chip. Corrupted host writes into the firmware's memory were seen at 665 mV set and below under load.
What the tool does: it writes only to a closed, idle chip, after a message-path check, only values from 670 to
700 mV, at most 5 mV per message, and reads the result back after every write. Above 760 mV it resets the board at
once and verifies the reset. While a chip mines under-volted, its reading is compared with 760 mV once a second and
its temperature with the supervisor's limit: by the tool during the start-up verification, by the supervisor during
mining. The supervisor's reaction ran once on hardware, with a false 900 mV reading fed to it on purpose (no voltage
was raised): it requested the stop of the board's miners and started the board reset in the same second, and the
miners, still closing, ended when the board was reset; while the reading stayed false the reset could not be
verified, so the board stayed blocked and the reset was repeated about a minute later, and the documented recovery
by hand worked; with a verifiable reset it removed the records, took the chips' default readings again and disabled
the chip's profile. The tool's own reaction to a real over-voltage reading has never occurred. The risk is not
zero, and it falls on your hardware.

What failure looks like. On one chip, below the tool's floor: the firmware stopped answering messages (at 665 mV
set and below under load), and the board left the bus (at 645 mV set). A board reset (tt-smi -r A,B --no_reinit)
restored the defaults each time. The supervisor resets a board itself after a hang, or after a thermal trip of an
under-volted chip.

Tested on P300c boards with firmware 19.15.0.0 only (driver 2.11.0, tt-smi 3.1.1). On any other board or firmware
nothing is under-volted unless PEARL_UNDERVOLT_UNTESTED=1 is set.

If you agree, the first start verifies each chip at 685 mV before it mines (golden mode and {QUICK_MINUTES} minutes of
checked mining, once per chip, so the first start takes a few minutes longer per chip) and keeps the result as the
chip's profile; a chip that fails mines at the defaults. If the terminal closes during the verification, the tool
stops its offline miner, returns the chip to the defaults and nothing is started. A full profile search is a
separate command (blackhole/README.md, "Under-volting").
"""
NOTICE_SHA256 = hashlib.sha256(NOTICE.encode()).hexdigest()
QUESTION = "Type yes to enable under-volting; anything else keeps the firmware defaults: "


def version() -> str:
    try:
        return open(os.path.join(ROOT, "VERSION")).read().strip()
    except OSError:
        return "unknown"


def now_s() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def consent_path() -> str:
    return os.path.join(uvlib.config_dir(), "consent.json")


def load_consent():
    """The recorded decision if it was made on this notice (version and text), else None."""
    c = uvlib.read_json(consent_path())
    if isinstance(c, dict) and c.get("notice_version") == NOTICE_VERSION and c.get("notice_sha256") == NOTICE_SHA256 \
            and c.get("decision") in ("accepted", "declined"):
        return c
    return None


def save_consent(decision: str) -> dict:
    c = dict(decision=decision, date=now_s(), notice_version=NOTICE_VERSION, notice_sha256=NOTICE_SHA256, tool_version=version())
    uvlib.write_json(consent_path(), c)
    return c


def uv_value(v) -> str:
    """PEARL_UNDERVOLT: off, auto, profile, or a set value in mV in the tool's range. Raises ValueError."""
    s = (v or "").strip().lower()
    if s in UV_MODES or (s.isdigit() and uvlib.V_FLOOR <= int(s) <= uvlib.V_FW):
        return s
    raise ValueError(f"PEARL_UNDERVOLT must be off, auto, profile or a set value from {uvlib.V_FLOOR} to {uvlib.V_FW} (mV), not {v!r}")


def sysfs_root(env) -> str:
    return env.get("PEARL_SYSFS", "/sys/class/tenstorrent")


def chips_on_host(env) -> list:
    out = []
    for d in glob.glob(sysfs_root(env) + "/tenstorrent!*"):
        try:
            out.append(int(d.rsplit("!", 1)[1]))
        except ValueError:
            pass
    return sorted(out)


def identity(chip: int, env) -> tuple:
    """(board type, firmware) from the driver's sysfs, ('unknown', 'unknown') if unreadable."""
    return gddr.board_identity(chip, sysfs_root(env)) or ("unknown", "unknown")


def tested(ident) -> bool:
    return tuple(ident) in uvlib.TESTED


def ask_terminal(prompt: str) -> str:
    """The question on stderr, the answer from stdin: stdout is the entry script's command substitution."""
    sys.stderr.write(prompt)
    sys.stderr.flush()
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line


def consent(env, tty: bool, ask=ask_terminal, err=None, dry: bool = False) -> dict:
    """The under-volting setting for this start: dict(mode, why, ack). Asks (once) only with a terminal and nothing set."""
    err = err or (lambda m: print(m, file=sys.stderr, flush=True))
    req = env.get("PEARL_UNDERVOLT")
    req = uv_value(req) if req is not None and req.strip() else None
    ack = env.get("PEARL_ACCEPT_UNDERVOLT_RISK") == "1"
    given = env.get("PEARL_UNDERVOLT_WHY", "")
    if req == "off":
        return dict(mode="off", why=given or "switched off (--no-undervolt / PEARL_UNDERVOLT=off)", ack=False)
    mode = req or "auto"
    if ack:
        return dict(mode=mode, why=given or "risk acknowledged (--accept-undervolt-risk / PEARL_ACCEPT_UNDERVOLT_RISK=1)", ack=True)
    host = [identity(c, env) for c in chips_on_host(env)]
    if not req and not any(tested(i) for i in host) and env.get("PEARL_UNDERVOLT_UNTESTED") != "1":
        return dict(mode="off", why="no chip of this host is a tested board and firmware (PEARL_UNDERVOLT_UNTESTED=1 overrides)", ack=False)
    rec = load_consent()
    if rec and env.get("PEARL_UNDERVOLT_ASK") != "1":
        if rec["decision"] == "accepted":
            return dict(mode=mode, why=f"accepted on {rec['date']}", ack=True)
        if not req:
            return dict(mode="off", why=f"declined on {rec['date']} (./mine.sh --undervolt-ask asks again)", ack=False)
    if dry:
        return dict(mode="off", why="dry run: the first start at a terminal asks once", ack=False)
    if not tty:
        how = "--accept-undervolt-risk (PEARL_ACCEPT_UNDERVOLT_RISK=1), or start ./mine.sh once at a terminal"
        why = (f"PEARL_UNDERVOLT={req} needs the acknowledgement without a terminal: {how}" if req else
               f"not asked: no terminal; to enable it read blackhole/README.md, \"Under-volting\", then use {how}")
        err(f"under-volting off for this start: {why}")
        return dict(mode="off", why=why, ack=False)
    err("")
    err(NOTICE)
    err(f"The answer is kept in {consent_path()}; ./mine.sh --undervolt-ask asks again, --no-undervolt switches it off for one start.")
    try:
        answer = ask(QUESTION)
    except EOFError:
        answer = ""
    yes = answer.strip().lower() == "yes"
    try:
        rec = save_consent("accepted" if yes else "declined")
        err(f"under-volting {'enabled' if yes else 'declined'}; recorded on {rec['date']}")
    except uvlib.ConfigError as e:   # the answer holds for this start; the question comes again next time
        rec = dict(date=now_s())
        err(f"under-volting {'enabled' if yes else 'declined'} for this start; the answer could not be recorded ({e})")
    if yes:
        return dict(mode=mode, why=f"accepted on {rec['date']}", ack=True)
    return dict(mode="off", why=f"declined on {rec['date']} (./mine.sh --undervolt-ask asks again)", ack=False)


def shell_assignments(r: dict) -> str:
    out = dict(PEARL_UNDERVOLT=r["mode"], PEARL_UNDERVOLT_WHY=r["why"], PEARL_UNDERVOLT_ASK="")
    if r["ack"]:
        out["PEARL_ACCEPT_UNDERVOLT_RISK"] = "1"
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in out.items())


# ------------------------------------------------------------------------------------------------- tt-metal patches
def missing_patches(env) -> list:
    """Notices for the patches of patches/README.md that are not in the tt-metal tree. Only an absence is claimed: a
    patched source does not show whether it was rebuilt (or, for Dest clock gating, the precompiled firmware)."""
    home = env.get("TT_METAL_HOME", "")
    out = []
    c = dispatch.cached(env)
    if dispatch.setting(env) == "auto" and c and c["result"] == "tensix":
        out.append(f"this tt-metal build refused Ethernet dispatch ({dispatch.ETH_GAIN}): the patch and how to apply it are in {dispatch.PATCH_DOC}")
    try:
        src = open(os.path.join(home, "tt_metal", "hw", "firmware", "src", "tt-1xx", "brisc.cc")).read()
        if re.search(r"RISCV_DEBUG_REG_DEST_CG_CTRL\)\s*=\s*0\s*;", src):
            out.append("the tt-metal tree turns Dest clock gating off (brisc.cc), +1.8 % at 110 workers and +1.9 % at 120 measured "
                       f"with the patch (mean over 4 P300c chips): {dispatch.PATCH_DOC}")
    except OSError:
        pass
    try:
        src = open(os.path.join(home, "tt_metal", "third_party", "umd", "tt-umd", "src", "pcie", "power_state.hpp")).read()
        m = re.search(r"BUSY_POWER_FLAGS\s*=([^;]*);", src)
        if m and "L2CPU" in m.group(1):
            out.append("tt-metal's UMD keeps the L2CPU clocks on while the miner holds a chip (power_state.hpp), +0.4 % measured "
                       f"with the patch (2 P300c chips): {dispatch.PATCH_DOC}")
    except OSError:
        pass
    return out


# ---------------------------------------------------------------------------------------------- per-chip decisions
def gddr_text(env, ident=None) -> str:
    try:
        mode, banks = gddr._env_mode(env), gddr._env_banks(env)
    except ValueError as e:
        return f"configuration error: {e}"
    if mode == "off":
        return "stock placement on all banks, nothing parked (PB_GDDR_PARK=0)"
    off = gddr.default_off(ident if ident and ident[0] != "unknown" else None) if mode == "default" else ""
    if off:
        return f"stock placement on all banks, nothing parked: {off} (PB_GDDR_PARK=1 forces it)"
    b = banks or gddr.DEFAULT_BANKS
    return f"banks 0-{b - 1} in use, the other instances parked once the chip is open (default)" if b > 1 else \
        "bank 0 in use, the other instances parked once the chip is open"


def run_tool(args: list, env, stderr=None) -> tuple:
    """miner/undervolt with --json; its progress goes to stderr (this process's, or a log file). Returns (rc, JSON object or {})."""
    cmd = [env.get("PEARL_UNDERVOLT_TOOL", os.path.join(ROOT, "miner", "undervolt"))] + [str(a) for a in args] + ["--json"]
    if env.get("PEARL_UNDERVOLT_UNTESTED") == "1":
        cmd.append("--board-untested")
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr, text=True, env=env)
    except OSError as e:
        return -1, dict(reason=repr(e))
    RUNNING.append(p)
    try:
        out = p.communicate()[0]
    finally:
        RUNNING.remove(p)
    try:
        obj = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        obj = {}
    return p.returncode, obj if isinstance(obj, dict) else {}


RUNNING = []   # tool processes under way: an interrupt or a hangup of this process is passed on to them


def stop_tools():
    """SIGINT to every tool still running: it stops its offline miner by the stop file and restores the chip."""
    for p in list(RUNNING):
        if p.poll() is None:
            p.send_signal(signal.SIGINT)


def profile_text(p: dict) -> str:
    kind = "quick-verified" if p.get("quick") else "searched"
    return f"{p['chosen_mv']} mV, mode {p['mode']} ({kind} profile of {p.get('date')}, {p.get('workers') or '?'} workers)"


def reset_hint(c: int) -> str:
    return f"tt-smi -r {c // 2 * 2},{c // 2 * 2 + 1} --no_reinit"


class Chip:
    def __init__(self, c, env):
        self.c, self.env = c, env
        self.ident = identity(c, env)
        self.uv = ""            # the under-volting line of the summary
        self.uv_off = ""        # why the supervisor keeps this chip at defaults ("" = it applies the setting)
        self.needs_reset, self.blocked = "", ""
        self.verify, self.point, self.verify_s = False, uvlib.V_QUICK, 0.0


def uv_decide(ch: Chip, mode: str, why: str, dry: bool, say):
    """The under-volting line of one chip; in mode auto a quick verification where the chip has no profile yet."""
    env, c = ch.env, ch.c
    if mode == "off":
        ch.uv, ch.uv_off = f"at defaults: {why}", why
        return
    held = os.path.exists(os.path.join(env.get("PEARL_LOGDIR", ""), f"chip{c}", "HOLD"))
    if held:
        ch.uv, ch.uv_off = "left alone: the chip is held (HOLD file)", "held"
        return
    if not tested(ch.ident) and env.get("PEARL_UNDERVOLT_UNTESTED") != "1":
        r = f"board {ch.ident[0]}, firmware {ch.ident[1]} is untested (PEARL_UNDERVOLT_UNTESTED=1 overrides at your own risk)"
        ch.uv, ch.uv_off = f"at defaults: {r}", r
        return
    if mode.isdigit():
        ch.uv = f"{mode} mV, mode pin (one value for every chip, PEARL_UNDERVOLT={mode})"
        return
    try:
        drv = uvlib.Driver(c, sysfs_root(env))
        store = uvlib.Store(drv)
        rec, cal, t = store.state(), store.has_cal(), drv.telemetry()
    except (OSError, uvlib.Refused) as e:
        ch.uv, ch.uv_off = f"at defaults: the chip's driver files cannot be read ({e})", "driver files unreadable"
        return
    fresh = uvlib.fresh_reset(t)
    try:
        prof = store.profile(untested=env.get("PEARL_UNDERVOLT_UNTESTED") == "1")
    except uvlib.NoProfile as e:
        prof, note = None, str(e)
    raw = store.raw_profile() or {}
    if rec is not None:   # the supervisor restores a recorded state before anything else
        ch.uv = (f"{profile_text(prof)}, after the supervisor restores the setting on record" if prof else
                 f"at defaults this start: a setting is on record ({rec.get('set_mv')} mV) and is restored first")
        ch.uv_off = "" if prof else "setting on record, restored first"
        return
    if prof:
        if cal or calibrate(ch, fresh, dry, say):
            ch.uv = profile_text(prof)
        return
    # a disabled profile, a failed verification or mode profile is not retried by itself: profiling is a user action
    if raw.get("disabled"):
        r = (f"under-volting is disabled for this chip ({str(raw['disabled'])[:160]}); auto does not enable it again. To use it "
             f"again, profile it with the chip closed: miner/undervolt profile {c} --quick --mode force (verifies "
             f"{uvlib.quick_point(raw)} mV), or the full search miner/undervolt profile {c} --mode force --margin 15")
        ch.uv, ch.uv_off = f"at defaults: {r}", "profile disabled"
        return
    if mode == "profile" or (raw.get("fw_version") == ch.ident[1] and raw.get("chosen_mv") is None):
        r = note.split(": ", 1)[-1]
        ch.uv, ch.uv_off = f"at defaults: {r}", r
        return
    # mode auto, no profile for this chip and firmware yet: verify the conservative point before mining
    if not cal and not fresh:
        r = (f"no default reading of this chip is on file, so the tool cannot tell its voltage; reset its board ({reset_hint(c)}) "
             f"and start again within {uvlib.CAL_RESET_S // 60} minutes")
        ch.uv, ch.uv_off = f"at defaults: {r}", "no default reading on file"
        return
    # taken now, before any verification: the window after a reset could close while the board's other chip is verified
    if not cal and not calibrate(ch, fresh, dry, say):
        return
    ch.point = uvlib.quick_point(raw)
    if dry:
        ch.uv, ch.uv_off = f"would be verified at {ch.point} mV before mining (dry run: nothing is run)", "dry run"
        return
    # the curve first (read-only messages to the closed chip): a chip that does not sit on the floor is not verified
    rc, st = run_tool(["status", c], env)
    if rc == 0 and st.get("on_floor") is False:
        r = "its firmware voltage curve lies above 700 mV at every clock from 800 MHz, so it does not sit on the firmware's floor"
        ch.uv, ch.uv_off = f"at defaults: {r}", r
        return
    ch.verify = True


def verify(ch: Chip, logdir: str):
    """The quick verification of one chip; its progress goes to LOGDIR/startup-verify-chipN.log."""
    c, env = ch.c, ch.env
    t0 = time.time()
    try:
        os.makedirs(logdir, exist_ok=True)
        log = open(os.path.join(logdir, f"startup-verify-chip{c}.log"), "a")
    except OSError:
        log = subprocess.DEVNULL
    rc, out = run_tool(["profile", c, "--quick", "--mode", QUICK_MODE, "--minutes", QUICK_MINUTES], env, stderr=log)
    ch.verify_s = time.time() - t0
    if rc == 0 and out.get("chosen_mv"):
        ch.uv = profile_text(out)
        return
    if rc == uvlib.RC_PERMANENT and out.get("kind") == "NotOnFloor":
        r = "its firmware voltage curve lies above 700 mV at every clock from 800 MHz, so it does not sit on the firmware's floor"
    elif rc == uvlib.RC_HANG:
        r = f"device hang during the verification; its board is reset before mining ({reset_hint(c)})"
        ch.needs_reset = r
    elif rc == uvlib.RC_RESET_FAILED:
        r = f"over-voltage reading during the verification and the board reset was not confirmed: do not use the board; reset it by hand ({reset_hint(c)})"
        ch.blocked = r
    elif rc == uvlib.RC_NOT_CLEAN:
        f = out.get("first_failure") or {}
        r = f"the verification at {ch.point} mV was not clean ({f.get('why') or out.get('note') or 'see the profile log'})"
    else:
        r = f"the verification did not run to the end (undervolt exit code {rc}: {str(out.get('reason') or out.get('note') or '')[:200]})"
    ch.uv, ch.uv_off = f"at defaults: {r}", r


def verify_all(todo: list, logdir: str, say):
    """Boards in parallel, the chips of one board one after the other; after a hang the board's next chip is skipped."""
    boards = {}
    for ch in todo:
        boards.setdefault(ch.c // 2 * 2, []).append(ch)
    per = max(len(v) for v in boards.values())
    say(f"under-volting: verifying chip(s) {' '.join(str(ch.c) for ch in todo)} at their quick point before they mine "
        f"(golden mode, then {QUICK_MINUTES} minutes of checked offline mining per chip; boards in parallel, the chips of one board "
        f"one after the other): expected wait about {per * QUICK_EST_MIN} minutes. Ctrl-C stops it and restores the defaults; "
        f"progress in {logdir}/startup-verify-chipN.log")

    def board(chs):
        for i, ch in enumerate(chs):
            if any(x.needs_reset or x.blocked for x in chs[:i]):
                r = "its board needs a reset after a hang of the other chip's verification"
                ch.uv, ch.uv_off = f"at defaults: {r}", r
                continue
            verify(ch, logdir)
            say(f"chip {ch.c}: verification done in {ch.verify_s / 60:.1f} min: {ch.uv}")
    threads = [threading.Thread(target=board, args=(v,), daemon=True) for v in boards.values()]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(0.5)
    except KeyboardInterrupt:   # passed on (a hangup reaches only this process): the tools stop their miners and restore
        stop_tools()
        say("interrupted: waiting for the verifications to stop and restore the defaults")
        for t in threads:
            t.join()
        raise


def calibrate(ch: Chip, fresh: bool, dry: bool, say) -> bool:
    """A profile but no default reading on file: take it now if the board was reset recently, else say what to do."""
    c = ch.c
    if not fresh:
        r = (f"no default reading of this chip is on file, so its profile cannot be applied; reset its board ({reset_hint(c)}) "
             f"and start again within {uvlib.CAL_RESET_S // 60} minutes")
        ch.uv, ch.uv_off = f"at defaults: {r}", "no default reading on file"
        return False
    if dry:
        return True
    say(f"chip {c}: taking the chip's default reading (its board was reset in the last {uvlib.CAL_RESET_S // 60} minutes; no message is sent)")
    rc, out = run_tool(["calibrate", c], ch.env)
    if rc != 0:
        r = f"its default reading could not be taken (undervolt exit code {rc}: {str(out.get('reason', ''))[:200]})"
        ch.uv, ch.uv_off = f"at defaults: {r}", r
        return False
    return True


def block(c: int, ident, grid: str, disp: str, gddr_line: str, uv_line: str) -> list:
    t = "tested" if tested(ident) else "untested"
    return [f"chip {c}: {ident[0]}, firmware {ident[1]} ({t})",
            f"  workers     {grid}",
            f"  dispatch    {disp}",
            f"  GDDR        {gddr_line}",
            f"  under-volt  {uv_line}"]


def print_line(m: str):
    try:
        print(m, flush=True)
    except OSError:   # the terminal is gone: the work goes on, the start record and the logs keep it
        pass


def on_hangup(signum, frame):
    raise KeyboardInterrupt


def prepare(chips, logdir: str, env, dry: bool = False, say=None) -> dict:
    say = say or print_line
    mode, why = env.get("PEARL_UNDERVOLT", "off") or "off", env.get("PEARL_UNDERVOLT_WHY", "")
    d = dispatch.resolve(env)
    disp = d["text"]
    if mode == "auto" and not dry:
        say(f"under-volting: auto ({why}); a chip without a profile is verified once before it mines")
    if mode != "off" and not dry:
        try:   # the board reset the tool relies on must be a known command (tt-smi 3.1.1, or PEARL_UNDERVOLT_RESET_CMD)
            uvlib.check_reset_tool()
        except uvlib.Refused as e:
            if mode != "auto":   # asked for explicitly: refused, as the supervisor would refuse it
                raise ValueError(f"under-volting refused: {e} (--no-undervolt starts at the firmware's defaults)")
            mode, why = "off", f"the board reset command is not usable for under-volting: {e}"
    rec = dict(t=now_s(), version=version(), undervolt=mode, undervolt_why=why, dispatch=d, tuning=TUNING_DOC, chips={})
    chs = [Chip(c, env) for c in chips]
    for ch in chs:
        uv_decide(ch, mode, why, dry, say)
    todo = [ch for ch in chs if ch.verify]
    if todo:
        verify_all(todo, logdir, say)
    for ch in chs:
        c = ch.c
        g = gddr_text(env, ch.ident)
        rec["chips"][str(c)] = dict(board=ch.ident[0], fw=ch.ident[1], tested=tested(ch.ident), dispatch=disp, gddr=g, undervolt=ch.uv,
                                    uv_off=ch.uv_off, needs_reset=ch.needs_reset, blocked=ch.blocked, verify_s=round(ch.verify_s),
                                    block=block(c, ch.ident, "from the device at open (./mine.sh status)", disp, g, ch.uv))
    rec["notices"] = missing_patches(env)
    for c in chips:
        for line in rec["chips"][str(c)]["block"]:
            say(line)
    for n in rec["notices"]:
        say(f"notice: {n}")
    say(f"further tuning (dispatch, GDDR, under-volting, patches): {TUNING_DOC}")
    if not dry:
        try:
            os.makedirs(logdir, exist_ok=True)
            with open(os.path.join(logdir, "startup.json.tmp"), "w") as f:
                json.dump(rec, f, indent=1)
            os.replace(os.path.join(logdir, "startup.json.tmp"), os.path.join(logdir, "startup.json"))
        except OSError as e:
            say(f"the start record could not be written ({e}); the supervisor starts without it")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="startup.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("consent")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("prepare")
    p.add_argument("--logdir", required=True)
    p.add_argument("--chips", type=int, nargs="+", required=True)
    p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    env = dict(os.environ)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGHUP, on_hangup)   # a closed terminal: stop the verifications cleanly, start nothing
    try:
        if a.cmd == "consent":
            r = consent(env, tty=sys.stdin.isatty() and sys.stderr.isatty(), dry=a.dry_run)
            print(shell_assignments(r))
            return 0
        prepare(a.chips, a.logdir, env, dry=a.dry_run)
        return 0
    except ValueError as e:
        print(f"startup: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        try:
            print("startup: interrupted; nothing is started", file=sys.stderr)
        except OSError:
            pass
        return 130


if __name__ == "__main__":
    sys.exit(main())
