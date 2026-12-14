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
- Never opens a chip whose board pair is held by a process other than our own miners or an allowed holder
  (--allow-holder, e.g. a read-only power-monitoring daemon).
- Restarts the pool client with backoff; a pool-client halt (HALT file: cert_version change, invalid share, rejects)
  stops the miners and is not cleared automatically.
- `pearl-miner stop` creates SUPERVISOR_STOP: all miners drain and close, then the pool client stops, then this exits.
- chipN/HOLD keeps chip N stopped (drained and closed) until the file is removed, e.g. for experiments on that chip.
- --pool2-config runs a second pool client (own worker name, logdir L/pool2, socket) for the chips in --pool2-chips.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rlog import DailyLog, write_atomic  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TT_SMI = os.environ.get("PEARL_TT_SMI", "tt-smi")
SYSFS = os.environ.get("PEARL_SYSFS", "/sys/class/tenstorrent")
SYS = SYSFS + "/tenstorrent!{}"
ARCH = os.environ.get("PEARL_ARCH", "blackhole")
EXIT_CONFIG = 6   # a miner's configuration error (pbcommon.EXIT_CONFIG): the chip is disabled, not restarted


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

    # ---------- helpers
    def say(self, msg):
        line = f"{now_s()} {msg}"
        self.log.line(line)
        print(line, flush=True)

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
    def thermal_check(self):
        if not self.thermal and os.path.exists(os.path.join(self.L, "THERMAL_HALT")):
            self.thermal = "THERMAL_HALT file present (remove it after checking the cause)"
            self.say(self.thermal)
            self.stop_all = True
        for c in devs():   # hwmon of every PCIe-attached chip
            d = SYS.format(c)
            temps = glob.glob(d + "/device/hwmon/hwmon*/temp1_input")
            T = read_int(temps[0]) if temps else None
            tr = read_int(d + "/tt_therm_trip_count")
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
        d = self.chip_dir(ch.c)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(self.stop_file(ch.c)):
            os.unlink(self.stop_file(ch.c))
        out = open(os.path.join(d, f"run-{time.strftime('%Y%m%d', time.gmtime())}.out"), "a")
        cmd = [os.path.join(self.a.root, "miner", "run_chip.sh"), str(ch.c), d, "--stop-file", self.stop_file(ch.c), "--socket",
               self.pool_of(ch.c)["socket"]] + self.a.miner_args
        if self.pool_of(ch.c)["name"] == "pool2":
            cmd += split_args(self.a.pool2_miner_args)
        ch.proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        ch.t_start = self.t_last_start = time.time()
        ch.state, ch.hang, ch.note = "RUNNING", False, ""
        ch.restarts += 1
        self.say(f"chip {ch.c}: started pid {ch.proc.pid} ({' '.join(cmd[3:])})")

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
        if rc == 124 or ch.hang:
            self.say(f"chip {ch.c}: HANG (rc {rc}); recovering " + (f"board pair {ch.pair},{ch.pair + 1}" if ARCH == "blackhole" else "every board"))
            self.pair_recover[ch.pair] = dict(state="STOP_PARTNER", t=time.time(), why=f"chip {ch.c} rc {rc}")
            ch.state = "HANG_WAIT"
            return
        if rc == 0 or rc == 3 or ch.state == "STOPPING":
            ch.state, ch.t_next = "IDLE", time.time() + 10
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
                    self.request_stop(ch, f"board hung ({r['why']}); stopping before its reset")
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
                cmd = ["timeout", "-s", "INT", "180", TT_SMI, "-r", f"{pair},{pair + 1}", "--no_reinit"]
            else:
                cmd = ["timeout", "-s", "INT", "600", TT_SMI, "-r"]   # every board, with re-initialisation
            self.say(f"pair {pair}: running {' '.join(cmd)}")
            p = subprocess.run(cmd, capture_output=True, text=True)
            self.resets[pair] = time.time()
            with open(os.path.join(self.L, "resets.jsonl"), "a") as f:
                f.write(json.dumps(dict(t=time.time(), pair=pair, rc=p.returncode, why=r["why"])) + "\n")
            self.say(f"pair {pair}: tt-smi rc {p.returncode}; output tail: {(p.stdout + p.stderr)[-600:]!r}")
            del self.pair_recover[pair]
            if p.returncode != 0:
                self.disable_pair(pair, f"tt-smi reset failed rc {p.returncode}")
                return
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
        for c in (pair, pair + 1):
            ch = self.chips.get(c)
            if ch and ch.state != "RUNNING":
                ch.state, ch.note = "DISABLED", why
        self.say(f"pair {pair}: DISABLED: {why}")

    def manage_chips(self):
        ready = {}
        for P in self.pools:
            ps = self.pool_status(P)
            ready[P["name"]] = ps.get("state") == "READY" and time.time() - ps.get("t", 0) < 30
        for ch in self.chips.values():
            if ch.proc and ch.proc.poll() is not None:
                self.on_exit(ch, ch.proc.returncode)
            pool_ready = ready[self.pool_of(ch.c)["name"]]
            want_stop = self.stop_all or self.halted() or self.held(ch.c)
            if ch.state == "RUNNING":
                if want_stop:
                    self.request_stop(ch, "stop all" if self.stop_all else ("pool HALT" if self.halted() else "HOLD file"))
                    continue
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

    def write_status(self):
        st = dict(t=time.time(), stop_all=self.stop_all, thermal=self.thermal, halted=self.halted(),
                  pool={P["name"]: P["proc"].pid if P["proc"] else None for P in self.pools},
                  chips={c: dict(state=ch.state, pid=ch.proc.pid if ch.proc else None, restarts=ch.restarts, last_rc=ch.last_rc, note=ch.note,
                                 held=self.held(c), pool=self.pool_of(c)["name"])
                         for c, ch in self.chips.items()},
                  pair_recover=self.pair_recover, resets={str(k): v for k, v in self.resets.items()})
        write_atomic(os.path.join(self.L, "supervisor-status.json"), st)

    def run(self):
        self.say(f"supervisor start: arch {ARCH}, chips {self.a.chips}, root {self.a.root}, miner args {self.a.miner_args}, "
                 f"pool2 {self.a.pool2_config or None} chips {self.a.pool2_chips} args {self.a.pool2_args!r}")
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *x: open(os.path.join(self.L, "SUPERVISOR_STOP"), "a").close())
        t_stat = 0.0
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
            running = [ch for ch in self.chips.values() if ch.proc and ch.proc.poll() is None]
            if self.stop_all and not running and not self.pair_recover:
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
    ap.add_argument("miner_args", nargs=argparse.REMAINDER, help="after --: extra pool_miner.py arguments")
    a = ap.parse_args()
    a.miner_args = [x for x in a.miner_args if x != "--"]
    a.socket = a.socket or os.path.join(a.logdir, "pool.sock")
    Supervisor(a).run()


if __name__ == "__main__":
    main()
