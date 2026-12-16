#!/usr/bin/env python3
"""Supervisor for continuous pool mining: one pool client plus one miner process per chip.

- Restarts a chip miner after a clean exit; a configuration error (exit code 6) disables the chip at once, with the
  miner's message in the status. Blackhole: chips 2i and 2i+1 are one P300 board; on a hang (rc 124 or a
  stalled heartbeat) it stops the board partner cleanly, resets only that board with tt-smi (at most once per board per
  hour) and restarts both. Wormhole: the unit is a board (one process drives both chips of an n300 as a 1 x 2 mesh); on
  a hang it stops every board and then resets all of them, because a single-board reset on a 4-board host left that
  board unable to open (Ethernet heartbeat timeout). At most one reset per hour; otherwise everything stays stopped.
  It never sends SIGKILL; a process that does not exit is left alone and its board stays stopped.
- Stops everything on an ASIC temperature above --max-temp-c or a rise in a thermal-trip count (THERMAL_HALT).
  It watches every chip of the host; --watch-own-boards (PEARL_WATCH_OWN_BOARDS=1, Blackhole) limits the thermal check
  to the boards in the chip list. The check keeps running while the supervisor waits for a tool or a reset command.
- Never opens a chip whose board pair is held by a process other than our own miners or an allowed holder
  (--allow-holder, e.g. a read-only power-monitoring daemon).
- Restarts the pool client with backoff; a pool-client halt (HALT file: cert_version change, invalid share, rejects)
  stops the miners and is not cleared automatically.
- `pearl-miner stop` creates SUPERVISOR_STOP: all miners drain and close, then the pool client stops, then this exits.
- chipN/HOLD keeps chip N stopped (drained and closed) until the file is removed, e.g. for experiments on that chip.
- --pool2-config runs a second pool client (own worker name, logdir L/pool2, socket) for the chips in --pool2-chips.
- Blackhole, dispatch auto (PB_DISPATCH_ETH unset): a miner that tt-metal refused Ethernet dispatch (exit code 7) is
  started again at once with Tensix dispatch, and so is every later start of the run; once, so it cannot loop.
- --start-record (Blackhole, from pearl-miner start): the entry script's per-chip decisions (startup.py); after each
  open the chip's summary block (workers, dispatch, GDDR, under-volting) is printed, kept in the status and the record.
- --undervolt auto|profile|MV (PEARL_UNDERVOLT; Blackhole, experimental, decided by the entry script, which asks the user
  once; auto is profile here, the entry script has verified the chips that needed it): miner/undervolt lowers a chip's core
  voltage right before its miner starts (the chip is closed and idle then) and restores the defaults when the miner has
  exited; never while it mines. A board reset returns a chip to defaults, so the next start applies it again.
  A thermal-trip count that rises on an under-volted chip (or its board leaving the bus) is decided by a re-test, not
  by a temperature rule: the evidence is logged, the board is reset once both chips have stopped, and the chip runs at
  firmware defaults under watch for --uv-retest-min minutes of mining. A second trip in that time is a thermal halt.
  A clean watch attributes the event to the voltage: it is recorded in the chip's profile file and the operating point
  is raised by --uv-step-mv for the next start; two more such events at the raised value disable under-volting for
  the chip until it is profiled again. Only an event with the chip within --uv-limit-margin-c of its own temperature
  limit (the lower of --max-temp-c and the driver's hwmon maximum) skips the re-test and halts at once.
  A readback above 760 mV (any value above it) on an under-volted chip that one of its miners runs on stops both
  miners of its board, resets the board at once and verifies the reset on both chips (heartbeat restarted, default
  readback); the chip's profile is disabled until it is profiled again. The board stays stopped for a person either way;
  until the reset is verified the 760 mV check stays armed and the reset is repeated, at most once a minute. The tool's
  exit code for an over-voltage reading whose reset could not be confirmed stops and disables both chips of the board.
  A refusal of the tool that repeating cannot change (exit code 9) switches under-volting off for that chip, with the
  reason in the status; a chip that was not changed mines at defaults after any refusal.
  At start, a chip in the chip list without a HOLD file that has a recorded under-volt state is restored first. A
  process other than our miner that opens an under-volted chip is logged and shown in the status; the chip cannot be
  restored while that process holds it, so the restore is retried before the chip's next start.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rlog import DailyLog, write_atomic  # noqa: E402
import undervolt as uvlib  # noqa: E402
import startup  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TT_SMI = os.environ.get("PEARL_TT_SMI", "tt-smi")
SYSFS = os.environ.get("PEARL_SYSFS", "/sys/class/tenstorrent")
SYS = SYSFS + "/tenstorrent!{}"
ARCH = os.environ.get("PEARL_ARCH", "blackhole")
EXIT_CONFIG = 6   # a miner's configuration error (pbcommon.EXIT_CONFIG): the chip is disabled, not restarted
EXIT_DISPATCH_REFUSED = 7   # pbcommon.EXIT_DISPATCH_REFUSED: dispatch auto, Ethernet refused; restarted with Tensix
UV_TOOL = os.environ.get("PEARL_UNDERVOLT_TOOL", os.path.join(ROOT, "miner", "undervolt"))
UV_TEMP_SANE_MC = 150000   # hwmon temperatures above this are a board that left the bus, not a reading
UV_HISTORY_S = 600         # temperature history kept per chip as evidence for an under-volt event
UV_HB_REFRESH_S = 30       # how often the heartbeat counter in an under-volted chip's record is moved forward
UV_OVERVOLT_RETRY_S = 60   # an over-voltage reading whose reset is not verified: the reset is repeated this often


def check_uv_options(a) -> str:
    """The trip-policy settings must stay inside what the policy was written for; the error text, or ''."""
    if not all(math.isfinite(x) for x in (a.uv_step_mv, a.uv_retest_min, a.uv_limit_margin_c)):
        return "--uv-step-mv, --uv-retest-min and --uv-limit-margin-c must be finite numbers"
    if not 0 < a.uv_step_mv <= 20:
        return f"--uv-step-mv {a.uv_step_mv}: must be more than 0 and at most 20 mV"
    if a.uv_retest_min < 5:
        return f"--uv-retest-min {a.uv_retest_min:g}: must be at least 5 minutes"
    if a.uv_limit_margin_c < 0:
        return f"--uv-limit-margin-c {a.uv_limit_margin_c:g}: must not be negative"
    return ""


def undervolt_arg(v: str) -> str:
    """--undervolt / PEARL_UNDERVOLT: off, auto, profile, or a set value in mV inside the tool's default range. For the
    supervisor auto is profile: the entry script (startup.py) has verified the chips that needed it."""
    v = (v or "off").strip().lower()
    if v in ("off", "0", "", "profile", "auto"):
        return "off" if v in ("0", "") else v
    if not v.isdigit() or not uvlib.V_FLOOR <= int(v) <= uvlib.V_FW:
        raise argparse.ArgumentTypeError(f"--undervolt / PEARL_UNDERVOLT must be off, auto, profile or {uvlib.V_FLOOR}..{uvlib.V_FW} (mV), not {v!r}")
    return v


def devs():
    """/dev/tenstorrent indices in PCI address order (the order tt-metal's TT_VISIBLE_DEVICES counts boards in)."""
    slots = []
    for d in glob.glob(SYSFS + "/tenstorrent!*"):
        try:
            for line in open(d + "/device/uevent"):
                if line.startswith("PCI_SLOT_NAME="):
                    slots.append((line.strip().split("=")[1], int(d.rsplit("!", 1)[1])))
        except OSError:
            continue
    return [i for _, i in sorted(slots)]


def pair_devs(pair):
    """/dev/tenstorrent indices of a board: Blackhole chips pair and pair + 1, Wormhole board pair (PCI address order)."""
    if ARCH == "blackhole":
        return [pair, pair + 1]
    return [devs()[pair]]


def now_s():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def holders(chips):
    """PIDs holding the device files of the given chips (via /proc, like fuser)."""
    targets = {os.path.realpath(f"/dev/tenstorrent/{c}") for c in chips}
    out = {}
    for p in glob.glob("/proc/[0-9]*"):
        try:
            for fd in os.listdir(p + "/fd"):
                try:
                    if os.readlink(f"{p}/fd/{fd}") in targets:
                        pid = int(p[6:])
                        out[pid] = open(f"{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")[:200]
                        break
                except OSError:
                    continue
        except OSError:
            continue
    return out


def split_args(s):
    """Argument string split on spaces or commas (commas survive the unquoted PEARL_SUP_ARGS expansion in start.sh)."""
    return [x for x in re.split(r"[ ,]+", s) if x]


def read_int(path):
    try:
        return int(open(path).read().strip())
    except (OSError, ValueError):
        return None


class Chip:
    def __init__(self, c):
        self.c = c
        self.pair = c // 2 * 2 if ARCH == "blackhole" else c   # recovery key: the board
        self.state = "IDLE"          # IDLE, RUNNING, STOPPING, HANG_WAIT, DISABLED, BACKOFF
        self.proc = None
        self.t_start = 0.0
        self.t_next = 0.0
        self.restarts = 0
        self.fails = []              # times of abnormal exits
        self.last_rc = None
        self.note = ""
        self.t_stop_req = 0.0
        self.hang = False
        self.uv = None               # the applied under-volt setting (set_mv, mode, pin_mhz), None at firmware defaults
        self.uv_off = ""             # why under-volting is off for this chip in this run
        self.uv_skipped = ""         # why it was not applied at the last start (a refusal for now); tried again next time
        self.uv_restore_due = False  # a restore was refused (chip held by another process): retried before the next start
        self.uv_foreign = ""         # another process seen holding this chip while it is under-volted
        self.uv_retest = None        # after a trip while under-volted: the watch at firmware defaults (done_s, need_s, ...)
        self.t_foreign = 0.0
        self.dispatch_auto = False   # started with dispatch auto: a refused Ethernet open falls back
        self.chosen = []             # the summary block of what this chip runs with, from its last open


class Supervisor:
    def __init__(self, a):
        self.a = a
        self.L = a.logdir
        os.makedirs(self.L, exist_ok=True)
        self.log = DailyLog(self.L, "supervisor", "log", sync_s=2)
        self.chips = {c: Chip(c) for c in a.chips}
        self.pools = [dict(name="pool", config=a.config, logdir=self.L, socket=a.socket, args=split_args(a.pool_args), proc=None, t_start=0.0, fail=0, next=0.0)]
        if a.pool2_config:
            d = os.path.join(self.L, "pool2")
            self.pools.append(dict(name="pool2", config=a.pool2_config, logdir=d, socket=os.path.join(d, "pool.sock"),
                                   args=split_args(a.pool2_args), proc=None, t_start=0.0, fail=0, next=0.0))
        self.trip0 = {c: read_int(SYS.format(c) + "/tt_therm_trip_count") for c in devs()}
        self.stop_all = False
        self.thermal = None
        self.resets = self._load_resets()
        self.t_last_start = 0.0
        self.foreign_logged = {}
        self.pair_recover = {}        # pair -> dict(state, t)
        self.undervolt = getattr(a, "undervolt", "off") if ARCH == "blackhole" else "off"
        self.uv_events = {}           # pair -> under-volt event waiting for the board reset
        self.last_temp = {}           # chip -> last plausible hwmon temperature (m C)
        self.temp_hist = {}           # chip -> [(time, m C)] of the last UV_HISTORY_S seconds
        self.vrb = {}                 # chip -> last hwmon regulator reading (mV)
        self.limit_cache = {}
        self.t_retest = time.time()
        self.insane = {}              # chip -> consecutive implausible temperature readings
        self.uv_given_up = set()      # pairs whose reset after an under-volt event did not happen
        self.blocked = {}             # pair -> why its chips must not be started (over-voltage, reset not confirmed)
        self.resetting = set()        # boards (pair) whose reset command is running: their chips' readings are not valid
        self.uv_reacting = {}         # pair -> time of the last over-voltage reaction (inf while one runs)
        self.uv_unverified = set()    # boards with an over-voltage reading whose reset is not verified yet
        self.hb_seen = {}             # chip -> heartbeat counter last seen on an under-volted chip, and when it was recorded
        self.verify_s = uvlib.RESET_VERIFY_S
        self.poll_s = 0.5             # how often the thermal check runs while a tool or reset command is awaited
        self.dispatch_fallback = ""   # Blackhole, dispatch auto: why every later start uses Tensix dispatch
        self.start_rec_path = getattr(a, "start_record", "") or ""
        self.start_rec = self._load_start_record()

    # ---------- helpers
    def say(self, msg):
        line = f"{now_s()} {msg}"
        self.log.line(line)
        print(line, flush=True)

    def _load_start_record(self) -> dict:
        """The entry script's per-chip decisions (startup.py prepare), only when passed with --start-record."""
        if not self.start_rec_path or ARCH != "blackhole":
            return {}
        try:
            r = json.load(open(self.start_rec_path))
        except (OSError, ValueError):
            return {}
        return r if isinstance(r, dict) and isinstance(r.get("chips"), dict) else {}

    def start_choices(self):
        """Before the first start: chips the entry script left at defaults, boards it found blocked or hung."""
        for c, ch in self.chips.items():
            r = self.start_rec.get("chips", {}).get(str(c)) or {}
            if r.get("uv_off") and self.undervolt != "off":
                ch.uv_off = r["uv_off"]
            if r.get("blocked"):
                self.blocked[ch.pair] = r["blocked"]
                self.say(f"chip {c}: board {ch.pair},{ch.pair + 1} blocked at start: {r['blocked']}")
            elif r.get("needs_reset") and ch.pair not in self.pair_recover:
                self.say(f"chip {c}: {r['needs_reset']}")
                self.pair_recover[ch.pair] = dict(state="STOP_PARTNER", t=time.time(), why=f"chip {c}: hang during the start-up verification")

    def note_chosen(self, ch: Chip):
        """After an open: the chip's summary block from its heartbeat (grid, dispatch, GDDR) and its under-volt state."""
        try:
            hb = json.load(open(os.path.join(self.chip_dir(ch.c), "heartbeat.json")))
        except (OSError, ValueError):
            return
        lay = hb.get("layout") if hb.get("pid") == (ch.proc.pid if ch.proc else None) else None
        if not lay:
            return
        r = self.start_rec.get("chips", {}).get(str(ch.c)) or {}
        m = re.search(r"(\d+) x (\d+) = (\d+) workers", lay)
        grid = f"{m.group(1)} Tensix columns x {m.group(2)} rows = {m.group(3)} workers" if m else lay.split(",")[0]
        used = "Ethernet" if "Ethernet dispatch" in lay else "Tensix"
        try:
            why = startup.dispatch.explain(used, os.environ, self.dispatch_fallback)
        except ValueError as e:
            why = str(e)
        g = hb.get("gddr") or {}
        gl = (f"banks {g['banks']} of {g['of']} in use, " + (f"instances {g['parked']} parked" if g.get("state") == "parked" else
              f"nothing parked ({g.get('why') or g.get('state')})")) if g.get("of") else "no GDDR report"
        uvl = (f"{ch.uv['set_mv']} mV, mode {ch.uv['mode']} ({ch.uv.get('origin')})" if ch.uv and ch.uv.get("set_mv") else
               f"at defaults: {ch.uv_off or ch.uv_skipped or r.get('undervolt', '').replace('at defaults: ', '') or 'under-volting off'}")
        ident = startup.gddr.board_identity(ch.c, SYSFS) or (r.get("board", "unknown"), r.get("fw", "unknown"))
        b = startup.block(ch.c, ident, grid, f"{used} ({why})", gl, uvl)
        if b != ch.chosen:
            ch.chosen = b
            for line in b:
                self.say(line)
            self._save_start_record(ch)

    def _save_start_record(self, ch: Chip):
        if not self.start_rec_path:
            return
        self.start_rec.setdefault("chips", {}).setdefault(str(ch.c), {})["opened"] = dict(t=now_s(), block=ch.chosen)
        try:
            write_atomic(self.start_rec_path, self.start_rec)
        except OSError:
            pass

    def _load_resets(self):
        r = {}
        try:
            for line in open(os.path.join(self.L, "resets.jsonl")):
                o = json.loads(line)
                r[o["pair"]] = max(r.get(o["pair"], 0), o["t"])
        except OSError:
            pass
        return r

    def pool_of(self, c):
        return self.pools[1] if len(self.pools) > 1 and c in self.a.pool2_chips else self.pools[0]

    def pool_status(self, pool):
        try:
            return json.load(open(os.path.join(pool["logdir"], "pool-status.json")))
        except (OSError, ValueError):
            return {}

    def halted(self):
        return any(os.path.exists(os.path.join(p["logdir"], "HALT")) for p in self.pools)

    def held(self, c):
        return os.path.exists(os.path.join(self.chip_dir(c), "HOLD"))

    def chip_dir(self, c):
        return os.path.join(self.L, f"chip{c}")

    def stop_file(self, c):
        return os.path.join(self.chip_dir(c), "STOP")

    def our_pids(self):
        return {ch.proc.pid for ch in self.chips.values() if ch.proc and ch.proc.poll() is None}

    def allowed(self, cmd):
        return any(h in cmd for h in self.a.allow_holder)

    # ---------- thermal
    def watched(self):
        """Chips whose hwmon the thermal check reads: every PCIe-attached chip, or with --watch-own-boards (Blackhole)
        only the chips of the boards this supervisor mines on."""
        if ARCH != "blackhole" or not getattr(self.a, "watch_own_boards", False):
            return devs()
        mine = {x for ch in self.chips.values() for x in (ch.pair, ch.pair + 1)}
        return [c for c in devs() if c in mine]

    def thermal_check(self):
        if not self.thermal and os.path.exists(os.path.join(self.L, "THERMAL_HALT")):
            self.thermal = "THERMAL_HALT file present (remove it after checking the cause)"
            self.say(self.thermal)
            self.stop_all = True
        for c in self.watched():
            if c // 2 * 2 in self.resetting:   # only while the reset command of its own board runs
                continue
            d = SYS.format(c)
            temps = glob.glob(d + "/device/hwmon/hwmon*/temp1_input")
            T = read_int(temps[0]) if temps else None
            tr = read_int(d + "/tt_therm_trip_count")
            if self.undervolt != "off":
                sane = T is not None and 0 < T < UV_TEMP_SANE_MC
                v = glob.glob(d + "/device/hwmon/hwmon*/in0_input")
                mv = read_int(v[0]) if v else None
                ch = self.chips.get(c)
                if ch and ch.uv:
                    self.uv_heartbeat(c)
                    # armed while our miner runs on the under-volted chip, or its board waits for a verified reset
                    armed = (ch.proc is not None and ch.proc.poll() is None) or c // 2 * 2 in self.uv_unverified
                    if armed and mv is not None and mv > uvlib.V_RESET and time.time() - self.uv_reacting.get(c // 2 * 2, 0) >= UV_OVERVOLT_RETRY_S:
                        self.uv_overvolt(c, mv)   # before anything that skips this chip
                        continue
                # a board that waits for its reset after an under-volt event: only a real over-temperature still counts
                if c // 2 * 2 in self.uv_events and not (sane and T > self.a.max_temp_c * 1000):
                    continue
                rise = tr is not None and tr != self.trip0.get(c)
                self.insane[c] = 0 if sane else self.insane.get(c, 0) + 1
                if sane:
                    self.vrb[c] = mv
                    h = self.temp_hist.setdefault(c, [])
                    h.append((time.time(), T))
                    while h and h[0][0] < time.time() - UV_HISTORY_S:
                        h.pop(0)
                if sane and not rise:
                    self.last_temp[c] = T
                elif c // 2 * 2 not in self.uv_events and self.uv_event(c, T, tr, rise, sane):
                    continue
                elif rise and c in self.chips and self.chips[c].uv_retest:
                    self.uv_decision(c, "thermal halt: the trip repeated at firmware defaults during the re-test, so it is not attributed to the voltage",
                                     dict(trips=[self.trip0.get(c), tr], temp_c=T / 1000 if sane else None, retest=self.uv_retest_text(self.chips[c]),
                                          first_event=self.chips[c].uv_retest["evidence"]))
                    self.chips[c].uv_off, self.chips[c].uv_retest = "trip repeated at defaults", None
            if (T is not None and T > self.a.max_temp_c * 1000) or (tr is not None and tr != self.trip0.get(c)):
                why = f"chip {c} temp {T} trip {tr} (was {self.trip0.get(c)})"
                if not self.thermal:
                    self.thermal = why
                    self.say(f"THERMAL HALT: {why}; stopping all chips")
                    with open(os.path.join(self.L, "THERMAL_HALT"), "a") as f:
                        f.write(f"{now_s()} {why}\n")
                    self.stop_all = True
        for c in self.chips:   # firmware telemetry in the heartbeat (where the library offers it: every chip of the process)
            try:
                hb = json.load(open(os.path.join(self.chip_dir(c), "heartbeat.json")))
            except (OSError, ValueError):
                continue
            for i, t in enumerate(hb.get("tels") or ([hb["tel"]] if hb.get("tel") else [])):
                T = t.get("asic_c")
                if T and time.time() - hb.get("t", 0) < 60 and T > self.a.max_temp_c and not self.thermal:
                    self.thermal = f"unit {c} chip {i} firmware ASIC temperature {T:.1f} C"
                    self.say(f"THERMAL HALT: {self.thermal}; stopping all chips")
                    with open(os.path.join(self.L, "THERMAL_HALT"), "a") as f:
                        f.write(f"{now_s()} {self.thermal}\n")
                    self.stop_all = True

    # ---------- under-volting (Blackhole, after a yes to the start-up question)
    def uv_wanted(self, ch: Chip) -> bool:
        return self.undervolt != "off" and not ch.uv_off

    def run_watched(self, cmd, timeout_s: float):
        """Run a command while the thermal check keeps running (twice a second). Returns (rc, stdout, stderr). The
        output goes to temporary files: a pipe nobody reads would stop the command once it is full. Its own session:
        a Ctrl-C at the supervisor's terminal does not interrupt a tool or reset command halfway."""
        with tempfile.TemporaryFile("w+") as fo, tempfile.TemporaryFile("w+") as fe:
            try:
                p = subprocess.Popen(cmd, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as e:
                return -1, "", repr(e)
            end = time.time() + timeout_s
            while p.poll() is None:
                if time.time() > end:
                    p.send_signal(signal.SIGINT)
                    break
                self.thermal_check()
                time.sleep(self.poll_s)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                return -1, "", "the command did not end"
            fo.seek(0)
            fe.seek(0)
            return p.returncode, fo.read(), fe.read()

    def reset_cmd(self, pair: int) -> list:
        if os.environ.get("PEARL_UNDERVOLT_RESET_CMD") is not None and ARCH == "blackhole":
            return uvlib.reset_command(f"{pair},{pair + 1}")   # validated at start: exactly one {chips} placeholder
        return [TT_SMI, "-r", f"{pair},{pair + 1}", "--no_reinit"]

    def reset_pair_now(self, pair: int, why: str) -> int:
        """The board reset command under the board's lock (shared with the tool), with the thermal check running for
        the other boards. Returns its exit code; 125 if another reset of the board held the lock."""
        cmd = uvlib.reset_argv(self.reset_cmd(pair))
        self.say(f"pair {pair}: running {' '.join(cmd)}")
        self.resetting.add(pair)
        lock, busy = None, ""
        try:
            try:
                serial = open(SYS.format(pair) + "/tt_serial").read().strip()
            except OSError:
                serial = ""
            try:
                lock = uvlib.board_lock(serial or f"pair{pair}", tick=self.thermal_check).__enter__()
            except uvlib.Refused as e:
                busy = str(e)
            except OSError as e:
                self.say(f"pair {pair}: reset without the board lock ({e})")
            rc, out, err = (125, "", busy) if busy else self.run_watched(cmd, uvlib.RESET_CMD_S + uvlib.RESET_KILL_S + 20)
        finally:
            if lock:
                lock.__exit__()
            self.resetting.discard(pair)
        self.resets[pair] = time.time()
        with open(os.path.join(self.L, "resets.jsonl"), "a") as f:
            f.write(json.dumps(dict(t=time.time(), pair=pair, rc=rc, why=why)) + "\n")
        self.say(f"pair {pair}: reset command rc {rc}; output tail: {(out + err)[-600:]!r}")
        return rc

    def uv_preflight(self):
        """Before under-volting is used: the reset command must be a known one, and each chip's board must be the pair
        this supervisor resets. Raises SystemExit / switches under-volting off per chip otherwise."""
        if os.environ.get("PEARL_UNDERVOLT_RESET_CMD") is not None:   # it also replaces the hang-recovery reset
            try:
                uvlib.reset_command("0,1")
            except uvlib.Refused as e:
                self.say(f"refused: {e}")
                raise SystemExit(2)
        if self.undervolt == "off":
            return
        try:
            self.say(f"under-volting: board reset command checked ({uvlib.check_reset_tool()})")
        except uvlib.Refused as e:
            if self.undervolt == "auto":   # the default never keeps a chip from mining at firmware defaults
                self.say(f"under-volting off for every chip: {e}")
                for ch in self.chips.values():
                    ch.uv_off = ch.uv_off or f"refused for good: {str(e)[:200]}"
                return
            self.say(f"under-volting refused: {e}")
            raise SystemExit(2)
        for ch in self.chips.values():
            try:
                board = uvlib.Driver(ch.c, SYSFS).pair()
            except (OSError, uvlib.Refused) as e:
                board = str(e)
            if board != [ch.pair, ch.pair + 1]:
                ch.uv_off = f"its board's chips are not {ch.pair},{ch.pair + 1} by the driver ({board})"
                self.say(f"chip {ch.c}: under-volting off: {ch.uv_off}")

    def uv_block(self, pair: int, why: str):
        """An over-voltage reading whose reset is not confirmed: stop the board's miners and never start them."""
        self.blocked[pair] = why + "; over-voltage, reset not confirmed: reset the board by hand"
        self.uv_unverified.add(pair)
        self.say(f"pair {pair}: OVER-VOLTAGE, BOARD NOT CONFIRMED RESET: {why}; both chips stay stopped; reset the board by hand: "
                 f"{' '.join(self.reset_cmd(pair))}")
        for c in (pair, pair + 1):
            ch = self.chips.get(c)
            if not ch:
                continue
            ch.uv_off = "over-voltage, reset not confirmed"
            if ch.state == "RUNNING":
                self.request_stop(ch, "over-voltage on its board")
            elif not (ch.proc and ch.proc.poll() is None):
                ch.state, ch.note = "DISABLED", f"OVER-VOLTAGE on board {pair},{pair + 1}, reset not confirmed: reset it by hand"

    def uv_reset_verified(self, pair: int, t_reset: float, hb_before: dict):
        """As the tool verifies a reset, on both chips of the board: heartbeat counter below its value before the reset
        or restarted after the command was started (t_reset: monotonic), and a default readback for that chip. Waits up
        to verify_s with the thermal check running. The two readings, or None."""
        end = time.time() + self.verify_s
        cal = {}
        for x in (pair, pair + 1):
            try:
                cal[x] = uvlib.Store(uvlib.Driver(x, SYSFS)).cal_doc()
            except (OSError, uvlib.Refused):
                cal[x] = None
        while True:
            good = {}
            for x in (pair, pair + 1):
                try:
                    t = uvlib.Driver(x, SYSFS).telemetry()
                except OSError:
                    break
                if uvlib.reset_seen_since(t, time.monotonic() - t_reset + 1, hb_before.get(x)) and uvlib.reset_reading_ok(cal[x], t):
                    good[x] = t
            if len(good) == 2:
                return good
            if time.time() >= end:
                return None
            self.thermal_check()
            time.sleep(self.poll_s)

    def uv_overvolt(self, c: int, mv: int):
        """The periodic check found an under-volted chip above the reset threshold: stop the board's miners, reset the
        board at once and verify the reset. The check stays armed (uv kept) until a reset is verified."""
        pair = c // 2 * 2
        why = f"over-voltage reading {mv} mV on chip {c}"
        self.uv_reacting[pair] = float("inf")   # the nested thermal checks below do not start a second reaction
        self.say(f"chip {c}: OVER-VOLTAGE READING {mv} mV on an under-volted chip (limit {uvlib.V_RESET} mV): resetting board {pair},{pair + 1} now")
        self.blocked[pair] = f"{why}; board reset not confirmed yet"
        self.uv_given_up.add(pair)
        board = [self.chips[x] for x in (pair, pair + 1) if x in self.chips]
        for ch in board:
            ch.uv_off = why
            self.request_stop(ch, why)
        hb_before = {x: read_int(SYS.format(x) + "/tt_heartbeat") for x in (pair, pair + 1)}
        for x in (pair, pair + 1):   # the tool's marker, before the reset: the tool and a later supervisor refuse the board too
            try:
                st = uvlib.Store(uvlib.Driver(x, SYSFS))
                st.mark_overvolt(why, hb_before[x])
                if x == c:
                    st.record_overvolt_event(why)   # the chip's profile is disabled until it is profiled again
            except (OSError, uvlib.Refused) as e:
                self.say(f"chip {x}: the over-voltage marker or event could not be written ({e})")
        try:
            t_reset = time.monotonic()
            rc = self.reset_pair_now(pair, why)
            seen = self.uv_reset_verified(pair, t_reset, hb_before) if rc == 0 else None
        finally:
            self.uv_reacting[pair] = time.time()
        if not seen:
            self.uv_block(pair, f"reading {mv} mV on chip {c}, reset command rc {rc}" + (", reset not verified" if rc == 0 else ""))
            return
        self.uv_unverified.discard(pair)
        for ch in board:
            ch.uv = None   # only now: the 760 mV check ends with a verified reset
        for x in (pair, pair + 1):   # at defaults now: marker and record go, the chip's default reading is taken again
            try:
                st = uvlib.Store(uvlib.Driver(x, SYSFS))
                st.clear_state(marker=True)
                st.save_cal(uvlib.default_offset(seen[x]), seen[x])
            except (OSError, uvlib.Refused):
                pass
        self.blocked[pair] = f"{why}; board reset and verified (heartbeat restarted, default readback on both chips); left stopped for a person"
        for ch in board:   # a note from an earlier unconfirmed reset would contradict the board's state now
            if ch.state == "DISABLED":
                ch.note = f"board {pair},{pair + 1}: {self.blocked[pair]}"
        self.say(f"pair {pair}: board reset verified after the over-voltage reading; both chips stay stopped for a person")

    def uv_heartbeat(self, c: int):
        """Telemetry only, for an under-volted chip: a heartbeat counter that restarted marks the tool's record (the
        chip was reset), otherwise the record's counter is moved forward every UV_HB_REFRESH_S seconds."""
        hb = read_int(SYS.format(c) + "/tt_heartbeat")
        if hb is None:
            return
        seen = self.hb_seen.setdefault(c, dict(hb=hb, t=0.0, reset=False))
        if hb < seen["hb"] and not seen["reset"]:
            seen["reset"] = True
            self.say(f"chip {c}: heartbeat counter restarted ({seen['hb']} -> {hb}) while under-volted: the chip was reset; its record is marked")
        seen["hb"] = hb
        if seen["reset"] != seen.get("noted", False) or (not seen["reset"] and time.time() - seen["t"] >= UV_HB_REFRESH_S):
            try:
                ok = uvlib.Store(uvlib.Driver(c, SYSFS)).note_heartbeat(hb, reset_seen=seen["reset"])
            except (OSError, uvlib.Refused):
                ok = False
            if ok:
                seen.update(t=time.time(), noted=seen["reset"])

    def uv_record(self, ch: Chip):
        """The tool's record for this chip, or None."""
        try:
            return uvlib.Store(uvlib.Driver(ch.c, SYSFS)).state()
        except (OSError, uvlib.Refused):
            return None

    def uv_tool(self, *args):
        """Run miner/undervolt; returns (rc, the JSON object it printed or {}, its messages). The thermal check keeps
        running. A tool that ended in any way with its over-voltage marker on file counts as an unconfirmed reset."""
        cmd = [UV_TOOL] + [str(x) for x in args] + ["--json"]
        if os.environ.get("PEARL_UNDERVOLT_UNTESTED") == "1":
            cmd.append("--board-untested")
        rc, out, err = self.run_watched(cmd, uvlib.TOOL_BUDGET_S)
        try:
            obj = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            obj = {}
        obj = obj if isinstance(obj, dict) else {}
        msg = " | ".join(err.strip().splitlines()[-3:]) or str(obj.get("reason", ""))
        if rc != uvlib.RC_RESET_FAILED and (self.uv_record(self.chips[int(args[1])]) or {}).get("overvolt_reset_failed"):
            msg, rc = f"the tool ended with rc {rc} and left its over-voltage marker: {msg}", uvlib.RC_RESET_FAILED
        return rc, obj, msg

    def uv_reset_hint(self, ch: Chip) -> str:
        return f"a board reset returns it to defaults: {TT_SMI} -r {ch.pair},{ch.pair + 1} --no_reinit"

    def uv_apply(self, ch: Chip) -> bool:
        """Lower the chip's voltage before its miner starts. False: the chip must not start now."""
        if self.undervolt in ("profile", "auto"):
            args = ("apply", ch.c, "--profile")
        else:   # one value for all chips, plus what this chip's recorded trip events added
            try:
                f = uvlib.Store(uvlib.Driver(ch.c, SYSFS)).raw_profile() or {}
            except (OSError, uvlib.Refused):
                f = {}
            mv = int(self.undervolt) + int(f.get("raised_mv", 0))
            if f.get("disabled") or mv >= uvlib.V_FW:
                ch.uv_off = f"disabled: {f.get('disabled') or 'raised to the firmware floor'}"
                self.say(f"chip {ch.c}: under-volting off, starting at defaults: {ch.uv_off}")
                return True
            args = ("apply", ch.c, "--set", mv, "--mode", self.a.undervolt_mode)
        rc, obj, msg = self.uv_tool(*args)
        ch.uv_skipped = ""
        if rc == 0 and obj.get("set_mv"):
            ch.uv = dict(set_mv=obj["set_mv"], mode=obj.get("mode"), pin_mhz=obj.get("pin_mhz"), origin=obj.get("origin"))
            self.hb_seen.pop(ch.c, None)   # a new record: its heartbeat is followed from here
            self.say(f"chip {ch.c}: under-volt applied: set {ch.uv['set_mv']} mV, mode {ch.uv['mode']}, host fmax {ch.uv['pin_mhz']} MHz ({ch.uv['origin']})")
            return True
        if rc == uvlib.RC_NO_PROFILE:
            ch.uv_off = "no usable profile"
            self.say(f"chip {ch.c}: under-volting off, starting at defaults: {msg}")
            return True
        if rc == uvlib.RC_RESET_FAILED:
            self.uv_block(ch.pair, f"chip {ch.c}: {msg}")
            return False
        if rc == uvlib.RC_OVERVOLT:   # the tool reset the board: the partner's miner hangs and is recovered as a hang
            ch.uv_off = "over-voltage reading during apply; the tool reset the board"
            ch.t_next = time.time() + 60
            self.say(f"chip {ch.c}: UNDER-VOLT APPLY: {msg}; under-volting off for this chip")
            return False
        # a refusal comes before any change unless a record exists or the tool could not tell the chip's state
        unchanged = rc in (uvlib.RC_REFUSED, uvlib.RC_PERMANENT) and obj.get("state") != "unknown" and self.uv_record(ch) is None
        if rc == uvlib.RC_PERMANENT:
            ch.uv_off = f"refused for good: {msg[-240:]}"
            self.say(f"chip {ch.c}: UNDER-VOLTING OFF for this chip: {msg}")
        if unchanged and rc == uvlib.RC_REFUSED:
            ch.uv_skipped = msg[-240:]
            self.say(f"chip {ch.c}: under-volt not applied at this start (refused for now: {msg}); tried again at its next start")
        if unchanged:
            return True   # starts at defaults
        self.say(f"chip {ch.c}: under-volt apply failed (rc {rc}): {msg}; restoring defaults")
        ch.uv_off = ch.uv_off or f"apply failed (rc {rc})"
        ch.uv = dict(set_mv=None, mode=None, pin_mhz=None, origin="failed apply")
        return self.uv_restore(ch, "failed apply")

    def uv_restore(self, ch: Chip, why: str) -> bool:
        """Back to firmware defaults after the miner has exited (best effort). False: the chip stays stopped."""
        rc, obj, msg = self.uv_tool("restore", ch.c)
        if rc == 0:
            self.say(f"chip {ch.c}: defaults restored ({why}): readback {obj.get('readback_mv')} mV")
            ch.uv, ch.uv_restore_due, ch.uv_foreign, ch.note = None, False, "", ""
            return True
        if rc == uvlib.RC_RESET_FAILED:
            self.uv_block(ch.pair, f"chip {ch.c}: {msg}")
            return False
        if rc == uvlib.RC_PERMANENT:   # repeating cannot help: the chip may still be under-volted and stays stopped
            ch.uv_restore_due = False
            ch.uv_off = ch.uv_off or f"restore refused for good: {msg[-200:]}"
            ch.state, ch.note = "DISABLED", f"under-volt restore refused for good: {msg[-200:]}; {self.uv_reset_hint(ch)}"
            self.say(f"chip {ch.c}: UNDER-VOLT RESTORE REFUSED FOR GOOD: {msg}; the chip may still be under-volted; {self.uv_reset_hint(ch)}")
            return False
        if rc == uvlib.RC_REFUSED:   # held by another process, or not idle: nothing was sent; try again before the next start
            ch.uv_restore_due, ch.t_next = True, time.time() + 30
            ch.note = "under-volt restore waiting: " + msg[-160:]
            if why != "retry":
                self.say(f"chip {ch.c}: UNDER-VOLT RESTORE REFUSED ({msg}); the chip keeps its lowered voltage and clock limit until it is closed "
                         f"and idle; retrying before its next start; {self.uv_reset_hint(ch)}")
            return False
        ch.state, ch.note = "DISABLED", f"under-volt restore failed (rc {rc}); {self.uv_reset_hint(ch)}"
        self.say(f"chip {ch.c}: UNDER-VOLT RESTORE FAILED (rc {rc}): {msg}; the chip may still be under-volted; {self.uv_reset_hint(ch)}")
        return False

    def uv_startup(self):
        """Before any miner starts: a chip with a recorded under-volt state (left by a killed supervisor, or by hand)
        goes back to defaults, whatever --undervolt says now; chips without a record get no message at all."""
        for ch in self.chips.values():
            try:
                st = uvlib.Store(uvlib.Driver(ch.c, SYSFS)).state()
            except (OSError, uvlib.Refused):
                continue
            if st is None:
                continue
            if self.held(ch.c):   # a held chip gets no message
                self.say(f"chip {ch.c}: an under-volt state is on record (set {st.get('set_mv')} mV) but the chip is held (HOLD file): left alone")
                continue
            self.say(f"chip {ch.c}: an under-volt state is on record from before this start (set {st.get('set_mv')} mV, mode {st.get('mode')}, "
                     f"{st.get('t')}); restoring defaults first")
            ch.uv = dict(set_mv=st.get("set_mv"), mode=st.get("mode"), pin_mhz=st.get("pin_mhz"), origin="left from before this start")
            self.uv_restore(ch, "state left from before this start")

    def uv_watch_foreign(self, ch: Chip):
        """A process that is not ours on an under-volted chip: it runs at the lowered voltage under the clock limit."""
        if not ch.uv or time.time() - ch.t_foreign < 10:
            return
        ch.t_foreign = time.time()
        foreign = {p: cmd for p, cmd in holders([ch.c]).items() if not self.allowed(cmd) and p not in self.our_pids()}
        text = "; ".join(f"pid {p}: {cmd[:100]}" for p, cmd in sorted(foreign.items()))
        if text and text != ch.uv_foreign:
            self.say(f"chip {ch.c}: FOREIGN HOLDER ON AN UNDER-VOLTED CHIP ({ch.uv['set_mv']} mV, host fmax {ch.uv['pin_mhz']} MHz): {text}. "
                     "It runs at the lowered voltage and clock limit; the defaults cannot be restored while it holds the chip")
        ch.uv_foreign = text

    def limit_mc(self, c: int) -> int:
        """The chip's own temperature limit (m C): the supervisor's halt temperature, or the driver's hwmon maximum if lower."""
        if c not in self.limit_cache:
            m = glob.glob(SYS.format(c) + "/device/hwmon/hwmon*/temp1_max")
            v = read_int(m[0]) if m else None
            lim = int(self.a.max_temp_c * 1000)
            self.limit_cache[c] = v if v is not None and 0 < v < lim else lim
        return self.limit_cache[c]

    def uv_decision(self, c: int, decision: str, evidence: dict):
        """Every decision of the trip policy goes to the supervisor log and, with its evidence, to undervolt-events.log."""
        self.say(f"UNDER-VOLT DECISION chip {c}: {decision}")
        with open(os.path.join(self.L, "undervolt-events.log"), "a") as f:
            f.write(json.dumps(dict(t=now_s(), chip=c, decision=decision, evidence=evidence)) + "\n")

    def uv_evidence(self, pair: int, c: int, T, tr, rise: bool, sane: bool) -> dict:
        """What is known at the event: per chip of the board the temperature history against its own limit, the
        under-volt setting and loaded readback, the trip counters, and whether the chip is still on the bus."""
        ev = dict(trigger_chip=c, trigger="thermal-trip count rose" if rise and sane else "board left the bus", chips={})
        for x in (pair, pair + 1):
            h = self.temp_hist.get(x, [])
            last = h[-1][1] if h else None
            old = next((v for t, v in h if t >= time.time() - 300), None)
            ch = self.chips.get(x)
            m60 = [v for t, v in h if t >= time.time() - 60]
            ev["chips"][x] = dict(temp_c=last / 1000 if last is not None else None, temp_max_c=max(v for _, v in h) / 1000 if h else None,
                                  temp_max_60s_c=max(m60) / 1000 if m60 else None,
                                  to_limit_60s_c=round((self.limit_mc(x) - max(m60)) / 1000, 1) if m60 else None,
                                  trend_c_per_5min=round((last - old) / 1000, 1) if last is not None and old is not None else None,
                                  limit_c=self.limit_mc(x) / 1000, to_limit_c=round((self.limit_mc(x) - last) / 1000, 1) if last is not None else None,
                                  undervolt=dict(ch.uv) if ch and ch.uv else None, readback_mv=self.vrb.get(x),
                                  trips=[self.trip0.get(x), tr if x == c else read_int(SYS.format(x) + "/tt_therm_trip_count")],
                                  on_bus=self.insane.get(x, 0) == 0)
        return ev

    def uv_event(self, c: int, T, tr, rise: bool, sane: bool) -> bool:
        """A trip-count rise on an under-volted chip, or its board gone from the bus. True: handled here (board reset,
        then a re-test at defaults decides). False: a thermal halt, as for any chip at defaults."""
        pair = c // 2 * 2
        uvc = [x for x in (pair, pair + 1) if x in self.chips and self.chips[x].uv]
        if not uvc or pair in self.uv_given_up or (sane and c not in uvc):
            return False
        if not sane and self.insane.get(c, 0) < 3:
            return True   # one unreadable sample is not a board that left the bus yet
        ev = self.uv_evidence(pair, c, T, tr, rise, sane)
        margin = self.a.uv_limit_margin_c
        near = [x for x in uvc if ev["chips"][x]["to_limit_60s_c"] is not None and ev["chips"][x]["to_limit_60s_c"] <= margin]
        if near:
            self.uv_decision(c, f"thermal halt without a re-test: chip(s) {near} within {margin:g} C of their own temperature limit in the 60 s before the event", ev)
            return False
        self.uv_decision(c, f"board {pair},{pair + 1} is reset once its chips have stopped; under-volted chip(s) {uvc} then run at firmware defaults "
                            f"for {self.a.uv_retest_min:g} min of mining; a trip in that time is a thermal halt, none attributes the event to the voltage", ev)
        self.uv_events[pair] = dict(chips=uvc, evidence=ev)
        self.pair_recover[pair] = dict(state="STOP_PARTNER", t=time.time(), why=f"under-volt event, chip {c}: {ev['trigger']}")
        return True

    def uv_after_reset(self, pair: int):
        """After a successful board reset: chips are at defaults. Under-volted chips of an event (those whose trip count
        rose, else all of them) start their re-test at defaults; the trip check is re-armed for them."""
        board = [x for x in (pair, pair + 1) if x in self.chips]
        e = self.uv_events.pop(pair, None)
        now = {x: read_int(SYS.format(x) + "/tt_therm_trip_count") for x in (pair, pair + 1)}
        rose = [x for x in now if now[x] is not None and self.trip0.get(x) is not None and now[x] != self.trip0[x]]
        if e is None:   # a hang recovery during which the trip count of an under-volted chip rose
            uvc = [x for x in board if self.chips[x].uv and x in rose]
            if uvc:
                e = dict(chips=uvc, evidence=self.uv_evidence(pair, uvc[0], None, now[uvc[0]], True, True))
                e["evidence"]["trigger"] = "thermal-trip count rose across a hang recovery"
                margin = self.a.uv_limit_margin_c
                if any(e["evidence"]["chips"][x]["to_limit_60s_c"] is not None and e["evidence"]["chips"][x]["to_limit_60s_c"] <= margin for x in uvc):
                    self.uv_decision(uvc[0], f"thermal halt without a re-test: within {margin:g} C of the temperature limit before the event", e["evidence"])
                    e = None
        blame = ([x for x in e["chips"] if x in rose] or e["chips"]) if e else []
        for x in blame:
            ch = self.chips[x]
            ch.uv_retest = dict(done_s=0.0, need_s=self.a.uv_retest_min * 60.0, uv=dict(ch.uv or {}), trips=[self.trip0.get(x), now[x]],
                                evidence=e["evidence"], temp_max_mc=0)
            ch.uv_off = "re-test at defaults after a trip"
            self.say(f"chip {x}: trip count {self.trip0.get(x)} -> {now[x]} while under-volted at {ch.uv_retest['uv'].get('set_mv')} mV; "
                     f"restarting at firmware defaults for a re-test of {self.a.uv_retest_min:g} min")
        for x in board:
            self.chips[x].uv = None
            self.hb_seen.pop(x, None)
        for x in (pair, pair + 1):
            if e and now[x] is not None and (x in blame or x not in rose):
                self.trip0[x] = now[x]   # a later rise, now at defaults, is a thermal halt

    def uv_retest_text(self, ch: Chip) -> str:
        r = ch.uv_retest
        return f"re-test at defaults after trip, {int(r['done_s'] // 60)} of {r['need_s'] / 60:g} min" if r else ""

    def uv_retest_tick(self):
        """Counts mining time at defaults for chips under re-test; a clean watch attributes the event to the voltage."""
        dt, self.t_retest = min(5.0, time.time() - self.t_retest), time.time()
        for ch in self.chips.values():
            r = ch.uv_retest
            if not r or ch.state != "RUNNING" or ch.uv:
                continue
            r["done_s"] += dt
            r["temp_max_mc"] = max(r["temp_max_mc"], self.last_temp.get(ch.c, 0))
            if r["done_s"] < r["need_s"]:
                continue
            info = dict(set_mv=r["uv"].get("set_mv"), mode=r["uv"].get("mode"), trips=r["trips"], evidence=r["evidence"],
                        retest=dict(minutes=r["need_s"] / 60, temp_max_c=r["temp_max_mc"] / 1000, trips_after=read_int(SYS.format(ch.c) + "/tt_therm_trip_count")))
            try:
                res = uvlib.Store(uvlib.Driver(ch.c, SYSFS)).record_voltage_event(info, int(self.a.uv_step_mv))
            except (OSError, uvlib.Refused) as err:
                res = dict(events=0, raised_mv=0, chosen_mv=None, disabled=f"the event could not be recorded ({err!r})")
            ch.uv_retest = None
            ch.uv_off = f"disabled: {res['disabled']}" if res["disabled"] else ""
            self.uv_decision(ch.c, f"no trip in {info['retest']['minutes']:g} min at firmware defaults (up to {info['retest']['temp_max_c']:.1f} C): the event is "
                                   f"attributed to the voltage ({info['set_mv']} mV set); event {res['events']} on record; "
                                   + (f"under-volting DISABLED for this chip until it is profiled again ({res['disabled']})" if res["disabled"] else
                                      f"operating point for the next start raised by {res['raised_mv']} mV in total"
                                      + (f" ({res['chosen_mv']} mV)" if res["chosen_mv"] else "")), info)

    # ---------- pool client
    def manage_pool(self):
        for P in self.pools:
            if P["proc"] and P["proc"].poll() is not None:
                rc = P["proc"].returncode
                up = time.time() - P["t_start"]
                self.say(f"{P['name']} client exited rc {rc} after {up:.0f} s")
                P["proc"] = None
                P["fail"] = 0 if up > 600 else P["fail"] + 1
                P["next"] = time.time() + min(300, 5 * 2 ** P["fail"])
            if P["proc"] is None and not self.stop_all and not self.halted() and time.time() >= P["next"]:
                os.makedirs(P["logdir"], exist_ok=True)
                out = open(os.path.join(P["logdir"], f"pool_client-{time.strftime('%Y%m%d', time.gmtime())}.out"), "a")
                P["proc"] = subprocess.Popen([self.a.python, os.path.join(HERE, "pool_client.py"), "--config", P["config"], "--logdir", P["logdir"],
                                              "--socket", P["socket"]] + P["args"], stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                P["t_start"] = time.time()
                self.say(f"{P['name']} client started pid {P['proc'].pid} ({' '.join(P['args'])})")

    # ---------- chips
    def start_chip(self, ch: Chip):
        foreign = {p: cmd for p, cmd in holders(pair_devs(ch.pair)).items() if not self.allowed(cmd) and p not in self.our_pids()}
        if foreign:
            if time.time() - self.foreign_logged.get(ch.c, 0) > 600:
                self.say(f"chip {ch.c}: NOT starting, its board is held by foreign process(es): {foreign}")
                self.foreign_logged[ch.c] = time.time()
            return
        if ch.pair in self.blocked:
            ch.state, ch.note = "DISABLED", f"board {ch.pair},{ch.pair + 1}: {self.blocked[ch.pair]}"
            return
        if ch.uv_restore_due and not self.uv_restore(ch, "retry"):
            return
        if ch.uv and not self.uv_wanted(ch) and not self.uv_restore(ch, "under-volting is off for this chip"):
            return
        if self.uv_wanted(ch) and not self.uv_apply(ch):
            return
        d = self.chip_dir(ch.c)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(self.stop_file(ch.c)):
            os.unlink(self.stop_file(ch.c))
        out = open(os.path.join(d, f"run-{time.strftime('%Y%m%d', time.gmtime())}.out"), "a")
        cmd = [os.path.join(self.a.root, "miner", "run_chip.sh"), str(ch.c), d, "--stop-file", self.stop_file(ch.c), "--socket",
               self.pool_of(ch.c)["socket"]] + self.a.miner_args
        if self.pool_of(ch.c)["name"] == "pool2":
            cmd += split_args(self.a.pool2_miner_args)
        # the miner records what it runs under in its own logs
        env = dict(os.environ, PEARL_UNDERVOLT_APPLIED=f"{ch.uv['set_mv']} mV, mode {ch.uv['mode']}, host fmax {ch.uv['pin_mhz']} MHz" if ch.uv else "")
        if ARCH == "blackhole" and self.dispatch_fallback:
            env["PB_DISPATCH_ETH"], env["PEARL_DISPATCH_FALLBACK"] = "0", "1"
        ch.dispatch_auto = ARCH == "blackhole" and env.get("PB_DISPATCH_ETH", "").strip().lower() in ("", "auto")
        ch.proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        ch.t_start = self.t_last_start = time.time()
        ch.state, ch.hang, ch.note = "RUNNING", False, ""
        ch.restarts += 1
        self.say(f"chip {ch.c}: started pid {ch.proc.pid} ({' '.join(cmd[3:])}), under-volt "
                 + (f"{ch.uv['set_mv']} mV {ch.uv['mode']}" if ch.uv else f"off{' (' + ch.uv_off + ')' if ch.uv_off else ''}"))

    def request_stop(self, ch: Chip, why: str):
        if ch.state == "RUNNING":
            open(self.stop_file(ch.c), "a").close()
            ch.state, ch.t_stop_req = "STOPPING", time.time()
            self.say(f"chip {ch.c}: stop requested ({why})")

    def config_error(self, c) -> str:
        """The miner's last CONFIG ERROR line from its event log, or a pointer to its log."""
        try:
            lines = [x.split("CONFIG ERROR: ", 1)[1].strip() for x in open(os.path.join(self.chip_dir(c), "events.log")) if "CONFIG ERROR: " in x]
        except OSError:
            lines = []
        return lines[-1][:300] if lines else f"see {self.chip_dir(c)}"

    def heartbeat_age(self, ch: Chip):
        try:
            return time.time() - json.load(open(os.path.join(self.chip_dir(ch.c), "heartbeat.json")))["t"]
        except (OSError, ValueError, KeyError):
            return None

    def on_exit(self, ch: Chip, rc: int):
        ch.last_rc = rc
        ch.proc = None
        self.say(f"chip {ch.c}: exited rc {rc} after {time.time() - ch.t_start:.0f} s")
        if ch.pair in self.blocked:
            ch.state, ch.note = "DISABLED", f"board {ch.pair},{ch.pair + 1}: {self.blocked[ch.pair]}"
            self.say(f"chip {ch.c}: DISABLED, {ch.note}")
            return
        if ch.uv and (rc == 124 or ch.hang or ch.pair in self.uv_events):
            self.say(f"chip {ch.c}: under-volt setting left as it is; the board reset that follows returns the chip to defaults")
        elif ch.uv:
            self.uv_restore(ch, f"miner exited rc {rc}")
        if rc == 124 or ch.hang:
            self.say(f"chip {ch.c}: HANG (rc {rc}); recovering " + (f"board pair {ch.pair},{ch.pair + 1}" if ARCH == "blackhole" else "every board"))
            self.pair_recover[ch.pair] = dict(state="STOP_PARTNER", t=time.time(), why=f"chip {ch.c} rc {rc}")
            ch.state = "HANG_WAIT"
            return
        if ch.state == "DISABLED":   # a failed under-volt restore
            return
        if ch.uv_restore_due:        # refused: retried at the next start, never before 30 s
            ch.state = "IDLE"
            return
        if rc == EXIT_DISPATCH_REFUSED and ARCH == "blackhole" and ch.dispatch_auto and ch.state != "STOPPING":   # the process has exited: a fresh open
            if not self.dispatch_fallback:
                self.dispatch_fallback = (f"auto: tt-metal refused Ethernet dispatch at this start; Ethernet dispatch ({startup.dispatch.ETH_GAIN}) "
                                          "needs the tt-metal patch in patches/README.md")
                self.say(f"DISPATCH: tt-metal refused Ethernet dispatch on chip {ch.c}; every chip of this run uses Tensix dispatch. "
                         "Ethernet dispatch needs the tt-metal patch in patches/README.md")
            ch.state, ch.t_next = "IDLE", time.time()
            return
        if rc == 0 or rc == 3 or ch.state == "STOPPING":
            ch.state, ch.t_next = "IDLE", time.time() + 10
            return
        if rc == EXIT_DISPATCH_REFUSED and ARCH == "blackhole":   # refused without auto (cannot loop): as a configuration error
            ch.state, ch.note = "DISABLED", "configuration error: tt-metal refused the dispatch type; " + self.config_error(ch.c)
            self.say(f"chip {ch.c}: DISABLED, {ch.note}")
            return
        if rc == EXIT_CONFIG:
            ch.state, ch.note = "DISABLED", "configuration error: " + self.config_error(ch.c)
            self.say(f"chip {ch.c}: DISABLED, {ch.note}")
            return
        ch.fails = [t for t in ch.fails if t > time.time() - 3600] + [time.time()]
        if len(ch.fails) >= 5:
            ch.state, ch.note = "DISABLED", f"{len(ch.fails)} abnormal exits in an hour (last rc {rc}); left stopped"
            self.say(f"chip {ch.c}: {ch.note}")
        else:
            ch.state, ch.t_next = "IDLE", time.time() + 60 * 2 ** (len(ch.fails) - 1)

    def recover_pair(self, pair: int):
        r = self.pair_recover[pair]
        chips = [self.chips.get(pair), self.chips.get(pair + 1)]
        if ARCH == "wormhole":   # every board is stopped and reset together (see the module docstring)
            chips = list(self.chips.values())
        if r["state"] == "STOP_PARTNER":
            for ch in chips:
                if ch and ch.state == "RUNNING":
                    self.request_stop(ch, f"board reset needed ({r['why']}); stopping before it")
            alive = [ch for ch in chips if ch and ch.proc and ch.proc.poll() is None]
            if not alive:
                r["state"] = "RESET"
            elif time.time() - r["t"] > 300:
                self.say(f"pair {pair}: a process did not exit within 300 s after a hang; NOT killing it, left stopped")
                self.disable_pair(pair, "process did not exit after a hang; manual attention needed")
            return
        if r["state"] == "RESET":
            targets = pair_devs(pair) if ARCH == "blackhole" else devs()
            foreign = {p: cmd for p, cmd in holders(targets).items() if not self.allowed(cmd)}
            if foreign:
                self.disable_pair(pair, f"cannot reset, device held by {foreign}")
                return
            last = self.resets.get(pair, 0) if ARCH == "blackhole" else max(self.resets.values(), default=0)
            if time.time() - last < 3600:
                self.disable_pair(pair, f"a reset already ran at {time.strftime('%H:%M:%SZ', time.gmtime(last))}; at most one per hour")
                return
            if ARCH == "blackhole":
                rc = self.reset_pair_now(pair, r["why"])
            else:
                cmd = ["timeout", "-s", "INT", "600", TT_SMI, "-r"]   # every board, with re-initialisation
                self.say(f"pair {pair}: running {' '.join(cmd)}")
                q = subprocess.run(cmd, capture_output=True, text=True)
                rc = q.returncode
                self.resets[pair] = time.time()
                with open(os.path.join(self.L, "resets.jsonl"), "a") as f:
                    f.write(json.dumps(dict(t=time.time(), pair=pair, rc=rc, why=r["why"])) + "\n")
                self.say(f"pair {pair}: tt-smi rc {rc}; output tail: {(q.stdout + q.stderr)[-600:]!r}")
            del self.pair_recover[pair]
            if rc != 0:
                self.disable_pair(pair, f"tt-smi reset failed rc {rc}")
                return
            if ARCH == "blackhole":
                self.uv_after_reset(pair)
            for ch in chips:
                if ch and (ARCH == "blackhole" or (ch.state != "DISABLED" and not (ch.proc and ch.proc.poll() is None))):
                    ch.state, ch.t_next, ch.hang = "IDLE", time.time() + 30, False

    def disable_pair(self, pair, why):
        if ARCH == "wormhole":   # all boards stop together: leave every one stopped, then exit
            self.pair_recover.clear()
            for ch in self.chips.values():
                if ch.state != "RUNNING":
                    ch.state, ch.note = "DISABLED", why
            self.stop_all = True
            self.say(f"ALL BOARDS DISABLED: {why}")
            return
        self.pair_recover.pop(pair, None)
        if self.uv_events.pop(pair, None):   # no reset happened: what the readings show from here on is for a person
            self.uv_given_up.add(pair)
        for c in (pair, pair + 1):
            ch = self.chips.get(c)
            if ch and ch.uv:
                self.say(f"chip {c}: still under-volted ({ch.uv['set_mv']} mV); {self.uv_reset_hint(ch)}")
            if ch and ch.state != "RUNNING":
                ch.state, ch.note = "DISABLED", why
        self.say(f"pair {pair}: DISABLED: {why}")

    def manage_chips(self):
        ready = {}
        for P in self.pools:
            ps = self.pool_status(P)
            ready[P["name"]] = ps.get("state") == "READY" and time.time() - ps.get("t", 0) < 30
        self.uv_retest_tick()
        for ch in self.chips.values():
            if ch.proc and ch.proc.poll() is not None:
                self.on_exit(ch, ch.proc.returncode)
            pool_ready = ready[self.pool_of(ch.c)["name"]]
            want_stop = self.stop_all or self.halted() or self.held(ch.c)
            self.uv_watch_foreign(ch)
            if ch.state == "RUNNING":
                if want_stop:
                    self.request_stop(ch, "stop all" if self.stop_all else ("pool HALT" if self.halted() else "HOLD file"))
                    continue
                if ARCH == "blackhole":
                    self.note_chosen(ch)
                age = self.heartbeat_age(ch)
                if time.time() - ch.t_start > 300 and (age is None or age > self.a.stall_s):
                    self.say(f"chip {ch.c}: heartbeat stalled ({age} s); sending SIGTERM (the miner exits without close, rc 124)")
                    ch.hang = True
                    ch.proc.send_signal(signal.SIGTERM)
                    ch.state, ch.t_stop_req = "STOPPING", time.time()
            elif ch.state == "STOPPING":
                if time.time() - ch.t_stop_req > 300 and ch.note != "slow stop":
                    ch.note = "slow stop"
                    self.say(f"chip {ch.c}: still running 300 s after the stop request; not killing it")
            elif ch.state == "IDLE" and not want_stop and pool_ready and time.time() >= ch.t_next and ch.pair not in self.pair_recover \
                    and not (ARCH == "wormhole" and self.pair_recover):
                if time.time() - self.t_last_start >= self.a.stagger_s:
                    self.start_chip(ch)
        for pair in list(self.pair_recover):
            self.recover_pair(pair)

    def all_exited(self) -> bool:
        return all(ch.proc is None for ch in self.chips.values())

    def write_status(self):
        st = dict(t=time.time(), stop_all=self.stop_all, thermal=self.thermal, halted=self.halted(),
                  pool={P["name"]: P["proc"].pid if P["proc"] else None for P in self.pools},
                  chips={c: dict(state=ch.state, pid=ch.proc.pid if ch.proc else None, restarts=ch.restarts, last_rc=ch.last_rc, note=ch.note,
                                 held=self.held(c), pool=self.pool_of(c)["name"], uv=ch.uv, uv_off=ch.uv_off, uv_skipped=ch.uv_skipped,
                                 uv_foreign=ch.uv_foreign, uv_retest=self.uv_retest_text(ch), chosen=ch.chosen)
                         for c, ch in self.chips.items()},
                  blocked={str(k): dict(chips=pair_devs(k), why=v) for k, v in self.blocked.items()}, pair_recover=self.pair_recover, resets={str(k): v for k, v in self.resets.items()}, undervolt=self.undervolt,
                  dispatch_fallback=self.dispatch_fallback, notices=self.start_rec.get("notices", []), tuning=self.start_rec.get("tuning"))
        write_atomic(os.path.join(self.L, "supervisor-status.json"), st)

    def run(self):
        self.say(f"supervisor start: arch {ARCH}, chips {self.a.chips}, root {self.a.root}, miner args {self.a.miner_args}, "
                 f"pool2 {self.a.pool2_config or None} chips {self.a.pool2_chips} args {self.a.pool2_args!r}, "
                 f"thermal watch {'own boards only' if self.watched() != devs() else 'every chip'}, under-volt {self.undervolt}" + (f" (mode {self.a.undervolt_mode})" if self.undervolt.isdigit() else ""))
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *x: open(os.path.join(self.L, "SUPERVISOR_STOP"), "a").close())
        t_stat = 0.0
        if ARCH == "blackhole":
            self.start_choices()
            self.uv_preflight()
            self.uv_startup()
        while True:
            self.thermal_check()
            if os.path.exists(os.path.join(self.L, "SUPERVISOR_STOP")) and not self.stop_all:
                self.say("SUPERVISOR_STOP seen: stopping all chips")
                self.stop_all = True
            self.manage_pool()
            self.manage_chips()
            if time.time() - t_stat > 2:
                self.write_status()
                t_stat = time.time()
            # a process slot is emptied by on_exit, which also runs the restore: not before every slot is empty
            if self.stop_all and self.all_exited() and not self.pair_recover:
                break
            time.sleep(1)
        for P in self.pools:
            if P["proc"] and P["proc"].poll() is None:
                self.say(f"stopping {P['name']} client (SIGINT)")
                P["proc"].send_signal(signal.SIGINT)
                try:
                    P["proc"].wait(60)
                except subprocess.TimeoutExpired:
                    self.say(f"{P['name']} client did not exit within 60 s; leaving it")
        self.write_status()
        self.say("supervisor exit")
        self.log.sync()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--logdir", default=os.environ.get("PEARL_LOGDIR", os.path.join(ROOT, "logs", "pool")))
    ap.add_argument("--config", required=True)
    ap.add_argument("--socket", default=None, help="default: LOGDIR/pool.sock")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--max-temp-c", type=float, default=85 if ARCH == "blackhole" else 80)
    ap.add_argument("--stall-s", type=float, default=120)
    ap.add_argument("--stagger-s", type=float, default=20)
    ap.add_argument("--allow-holder", action="append",
                    default=[h for h in os.environ.get("PEARL_ALLOWED_HOLDERS", "").split(",") if h],
                    help="substring of a command line that may hold the chips besides our miners (repeatable)")
    ap.add_argument("--pool-args", default="", help="extra pool_client.py arguments for the main client")
    ap.add_argument("--pool2-config", default="", help="second pool client (own worker name) for --pool2-chips")
    ap.add_argument("--pool2-chips", type=int, nargs="*", default=[])
    ap.add_argument("--pool2-args", default="", help="extra pool_client.py arguments for the second client")
    ap.add_argument("--pool2-miner-args", default="", help="extra pool_miner.py arguments for the --pool2-chips")
    ap.add_argument("--undervolt", type=undervolt_arg, default=os.environ.get("PEARL_UNDERVOLT", "off"),
                    help="Blackhole, experimental: auto or profile (each chip's profile file) or a set value in mV; default off "
                         "(PEARL_UNDERVOLT, decided by the entry script)")
    ap.add_argument("--undervolt-mode", choices=["pin", "force"], default=os.environ.get("PEARL_UNDERVOLT_MODE", "pin"),
                    help="the mode used with a set value in mV (a profile carries its own)")
    ap.add_argument("--watch-own-boards", action="store_true", default=os.environ.get("PEARL_WATCH_OWN_BOARDS") == "1",
                    help="Blackhole: thermal check only on the boards of --chips; a temperature or thermal trip on another board "
                         "no longer stops mining (PEARL_WATCH_OWN_BOARDS=1)")
    ap.add_argument("--uv-limit-margin-c", type=float, default=os.environ.get("PEARL_UNDERVOLT_LIMIT_MARGIN_C", "5"),
                    help="a trip on an under-volted chip within this many C of its own temperature limit is a thermal halt without a re-test (default 5)")
    ap.add_argument("--uv-retest-min", type=float, default=os.environ.get("PEARL_UNDERVOLT_RETEST_MIN", "15"),
                    help="minutes of mining at firmware defaults after such a trip before it is attributed to the voltage (default 15)")
    ap.add_argument("--uv-step-mv", type=int, default=os.environ.get("PEARL_UNDERVOLT_STEP_MV", "10"),
                    help="how much a voltage-attributed trip raises the chip's operating point for the next start (default 10)")
    ap.add_argument("--start-record", default="", help="Blackhole: the entry script's start record (startup.py prepare): per-chip "
                    "decisions are taken from it and the summary of each open is added to it")
    ap.add_argument("miner_args", nargs=argparse.REMAINDER, help="after --: extra pool_miner.py arguments")
    a = ap.parse_args()
    a.miner_args = [x for x in a.miner_args if x != "--"]
    a.socket = a.socket or os.path.join(a.logdir, "pool.sock")
    a.undervolt = undervolt_arg(a.undervolt)   # also checks a value that came from the environment
    err = check_uv_options(a)
    if err:
        ap.error(err)
    Supervisor(a).run()


if __name__ == "__main__":
    main()
