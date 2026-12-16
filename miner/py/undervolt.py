#!/usr/bin/env python3
"""Per-chip under-volting of a Blackhole chip (experimental; the miner asks once before using it). Entry point: miner/undervolt.

Under the 125 W cap a P300c chip can sit on the firmware's 700 mV floor; a lower core voltage lets the clock rise at
the same power. The firmware's SET_VOLTAGE message has no range check and the regulator reported a maximum output
setting of 2300 mV, so every voltage write here goes through one function (Undervolt.write_step) with these rules:

- only with no miner holding the chip, at idle clock and idle current, after a message-path health check;
- only values in [floor, 700] mV (floor 670 by default, 650 with the expert option), never the memory rail;
- one message per step of at most 5 mV from the recorded value, which must itself be at or above the floor;
- the result is read from the driver's hwmon (not a message), from a sample newer than the write; above 760 mV, or
  if no fresh sample can be read, the board is reset at once and the reset is verified.

The 5 mV rule holds against the recorded value. After a record was dropped (the chip was reset, or the readback
contradicts the record) the chip is taken to be at 700 mV, so the first write (695 mV) can be a larger step upward.
No message of any kind is sent while a miner holds a chip whose set value is below 670 mV. Returning to the automatic
voltage is FORCE_VDD 0 after stepping back to 700 mV, or a board reset. Stdlib only; messages use the driver's ioctl.

Exit codes: 0 done; 1 profile found no operating point; 2 refused for now (chip held or not idle, lock busy, state
unknown); 3 message path unhealthy; 4 over-voltage reading, board reset and verified; 5 no usable profile; 7 over-voltage
reading, reset not confirmed; 8 board gone; 9 refused for good until something is changed (reset tool, board, firmware,
driver, calibration, option); 10 configuration directory not writable; 11 other I/O error; 124 hang; 130 interrupted.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import glob
import json
import os
import re
import math
import shlex
import signal
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

V_FW = 700            # the firmware's own floor target (mV); nothing above it is ever written
V_FLOOR = 670         # default lowest set value
V_FLOOR_EXPERT = 650  # lowest value --floor accepts
V_MSG_MIN = 670       # below this set value no message goes to a chip a miner holds
V_STEP = 5
V_RESET = 760         # hwmon reading above this after a write: board reset
V_CHOSEN_MIN = 675    # an operating point is never chosen below this
MARGIN = 10           # operating point = lowest clean value + this
MAX_TEMP_C = 85.0     # the supervisor's halt temperature on Blackhole (--max-temp-c)
V_QUICK = 685         # --quick verifies this point: the default floor plus the 15 mV margin of the four-chip run
IDLE_MHZ, IDLE_A = 810, 80.0
# hwmon reading against the set value: +20.5 mV at no load, -0.199 mV per A (measured)
RB_OFFSET, RB_SLOPE, RB_TOL = 20.5, -0.199, 12.0
DEFAULT_WINDOW = (703, 728)   # hwmon reading of a chip at firmware defaults, idle (before the chip's own offset is known)
# Tolerance against the chip's own default reading: twice the 4 mV spread seen at idle on one chip (714-718 mV)
DEFAULT_TOL = 8
CAL_RESET_S = 600             # a chip counts as freshly reset (so: at defaults) for this long after its heartbeat restarted
# Once the heartbeat shows a reset: the idle reading must lie within RESET_TOL of the chip's own default one on file,
# else anywhere in DEFAULT_ABS (a chip whose curve lies above the floor idles higher); never outside DEFAULT_ABS.
RESET_TOL, DEFAULT_ABS = 2 * DEFAULT_TOL, (700, 755)
FLOOR_MHZ_RANGE = (850, 1100)  # plausible range of the floor-crossing frequency
FORCE_PIN_OFFSET = 20  # mode force: host fmax = floor-crossing frequency + this (MHz)
TESTED = (("p300c", "19.15.0.0"),)
CURVE_MHZ = (800, 850, 900, 950, 1000, 1100, 1200, 1350)

MSG_SET_VOLTAGE = 0x12
MSG_GET_VOLTAGE = 0x13
MSG_SET_ASIC_HOST_FMAX = 0x23
MSG_GET_FREQ_CURVE_FROM_VOLTAGE = 0x30
MSG_GET_AICLK = 0x34
MSG_FORCE_VDD = 0x39
MSG_GET_VOLTAGE_CURVE_FROM_FREQ = 0xA6
VCORE_ADDR, VCOREM_ADDR = 0x64, 0x65
READ_MSGS = (MSG_GET_VOLTAGE_CURVE_FROM_FREQ, MSG_GET_FREQ_CURVE_FROM_VOLTAGE, MSG_GET_AICLK, MSG_GET_VOLTAGE)

RC_REFUSED, RC_UNHEALTHY, RC_OVERVOLT, RC_NO_PROFILE, RC_NOT_CLEAN, RC_HANG = 2, 3, 4, 5, 1, 124
RC_RESET_FAILED = 7    # an over-voltage reading whose board reset could not be confirmed: the board must not be used
RC_BOARD_GONE = 8      # the driver's telemetry or device file stopped answering
RC_PERMANENT = 9       # a refusal that repeating the command cannot change
RC_CONFIG_DIR = 10     # the configuration directory could not be written
RC_IO = 11             # any other I/O error
RC_INTERRUPTED = 130   # SIGINT, SIGTERM or SIGHUP with no over-voltage marker on file
HB_HZ = 10.0           # the firmware heartbeat counter advances about this often per second (measured)
TT_SMI_TESTED = ("3.1.1",)   # versions whose "-r A,B" numbering (PCI indices) was verified
LOCK_WAIT_S = 10.0
# Time budget of the over-voltage reaction: per attempt the board lock, the reset command (plus its kill grace) and the
# verification. TOOL_BUDGET_S is what a caller must allow one tool command: the whole reaction plus its normal work.
RESET_LOCK_WAIT_S, RESET_CMD_S, RESET_KILL_S, RESET_VERIFY_S, RESET_ATTEMPTS = 30, 180, 10, 30, 2
REACTION_MAX_S = RESET_ATTEMPTS * (RESET_LOCK_WAIT_S + RESET_CMD_S + RESET_KILL_S + RESET_VERIFY_S)
TOOL_BUDGET_S = REACTION_MAX_S + 160


class Refused(Exception):
    """A guard refused the action; no message was sent for it."""


class Permanent(Refused):
    """A refusal that stands until the reset tool, board, firmware, driver, calibration or option is changed."""


class NotOnFloor(Permanent):
    """The chip's firmware curve does not cross the floor: at defaults it does not sit on the floor."""


class Unknown(Refused):
    """The chip's voltage state is not known (no record, readback not the default); restore establishes it."""


class Unhealthy(Exception):
    """The message path did not answer or answered wrongly; no further message is sent."""


class Overvolt(Exception):
    """The hwmon reading after a write was above the reset threshold; the board was reset."""


class ResetFailed(Exception):
    """An over-voltage reading, and the board reset that must follow could not be confirmed."""


class BoardGone(OSError):
    """The driver's telemetry or device file stopped answering (the board left the bus)."""


class NoHeartbeat(BoardGone):
    """The driver has no heartbeat attribute for this chip: a sample cannot be told from an older one."""


class ConfigError(OSError):
    """The configuration directory (profiles, records, locks) could not be written."""


class Interrupted(BaseException):
    """SIGINT, SIGTERM or SIGHUP arrived (SIGHUP: the terminal went away)."""


class NoProfile(Exception):
    """No usable profile for this chip (missing, disabled, or made for another chip or firmware)."""


# ---------------------------------------------------------------------------------------------------------------- driver
class Driver:
    """One chip through the kernel driver: SMC messages by ioctl, telemetry and identity from sysfs."""

    IOCTL_SMC_MSG = (0xFA << 8) | 17
    POST, POLL, ABANDON = 1, 2, 4
    FMT = "<4I8I"

    def __init__(self, chip: int, sysfs: str | None = None):
        self.chip = chip
        self.sysroot = sysfs or os.environ.get("PEARL_SYSFS", "/sys/class/tenstorrent")
        self.sysfs = self.sysroot + f"/tenstorrent!{chip}"
        # PEARL_DEV_DIR: where the device files are; the tests point it at a directory that does not exist
        self.dev = os.path.join(os.environ.get("PEARL_DEV_DIR", "/dev/tenstorrent"), str(chip))
        self.proc = os.environ.get("PEARL_PROC_DIR", "/proc")

    def pair(self) -> list:
        """The chips of this chip's board, from the driver: every chip with the same board serial (1 or 2 chips)."""
        me = self.serial()
        out = []
        for d in glob.glob(self.sysroot + "/tenstorrent!*"):
            try:
                if open(d + "/tt_serial").read().strip() == me:
                    out.append(int(d.rsplit("!", 1)[1]))
            except (OSError, ValueError):
                continue
        out.sort()
        if not me or me.strip("0") == "" or self.chip not in out or len(out) > 2:
            raise Permanent(f"chip {self.chip}: the chips of its board cannot be established from the driver (serial {me!r}, chips {out}); "
                          "without that a board reset cannot be aimed")
        return out

    def attr(self, name: str) -> str:
        try:
            with open(os.path.join(self.sysfs, name)) as f:
                return f.read().strip()
        except OSError as e:
            if name == "tt_heartbeat" and os.path.isdir(self.sysfs):
                raise NoHeartbeat(f"chip {self.chip}: the driver does not provide {name} in sysfs ({os.strerror(e.errno or 0)}); "
                                  "under-volting needs a driver that does (measured with 2.11.0)")
            raise BoardGone(f"chip {self.chip}: {os.path.join(self.sysfs, name)} cannot be read ({os.strerror(e.errno or 0)})")

    def check_driver(self):
        """The heartbeat counter is what tells a fresh sample and a reset: without it nothing is changed."""
        try:
            self.attr("tt_heartbeat")
        except NoHeartbeat as e:
            raise Permanent(str(e))

    def card_type(self) -> str:
        return self.attr("tt_card_type").lower()

    def fw_version(self) -> str:
        return self.attr("tt_fw_bundle_ver")

    def serial(self) -> str:
        return self.attr("tt_serial")

    def asic_id(self) -> str:
        return self.attr("tt_asic_id")

    def telemetry(self) -> dict:
        """Driver telemetry (no message): clock, core power, current, regulator output, temperature, trip count."""
        h = glob.glob(os.path.join(self.sysfs, "device", "hwmon", "hwmon*"))
        if not h:
            raise BoardGone(f"chip {self.chip}: the driver exposes no hwmon directory")
        rd = lambda p: int(open(p).read())  # noqa: E731
        try:
            return dict(aiclk=int(self.attr("tt_aiclk").split()[0]), power_w=rd(h[0] + "/power1_input") / 1e6,
                        cur_a=rd(h[0] + "/curr1_input") / 1e3, vcore_mv=rd(h[0] + "/in0_input"),
                        temp_c=rd(h[0] + "/temp1_input") / 1e3, trips=int(self.attr("tt_therm_trip_count")),
                        heartbeat=int(self.attr("tt_heartbeat")))
        except NoHeartbeat:
            raise
        except (OSError, ValueError, IndexError) as e:
            raise BoardGone(f"chip {self.chip}: driver telemetry unreadable ({e!r})")

    def temp_max_c(self):
        """The driver's hwmon maximum for the ASIC temperature (C), or None."""
        try:
            h = glob.glob(os.path.join(self.sysfs, "device", "hwmon", "hwmon*", "temp1_max"))
            return int(open(h[0]).read()) / 1000 if h else None
        except (OSError, ValueError):
            return None

    def holders(self) -> dict:
        """Other processes that have this chip's device file open (pid -> command), minus PEARL_ALLOWED_HOLDERS: names
        that must equal the program's file name. A process of this user whose descriptors cannot be read counts as a
        holder unless its name is on that list; with PEARL_UNDERVOLT_STRICT_HOLDERS=1 so does any other user's."""
        target = os.path.realpath(self.dev)
        allow = {h for h in os.environ.get("PEARL_ALLOWED_HOLDERS", "").split(",") if h}
        strict = os.environ.get("PEARL_UNDERVOLT_STRICT_HOLDERS") == "1"
        out = {}
        for p in glob.glob(self.proc + "/[0-9]*"):
            pid = int(os.path.basename(p))
            try:
                argv = open(f"{p}/cmdline", "rb").read().split(b"\0")
                names = {os.path.basename(a.decode(errors="replace")) for a in argv[:2] if a}
                names.add(open(f"{p}/comm").read().strip())
            except OSError:
                argv, names = [], set()
            try:
                fds = os.listdir(p + "/fd")
            except FileNotFoundError:
                continue
            except OSError:
                if _exited(p):   # a zombie has closed all its descriptors; that alone makes its fd directory unreadable
                    continue
                try:
                    mine = os.stat(p).st_uid == os.getuid()
                except OSError:
                    continue
                if (mine or strict) and not names & allow:
                    out[pid] = f"{b' '.join(argv).decode(errors='replace')[:120]} (descriptors not readable: cannot tell whether it holds the chip)"
                continue
            try:
                if any(os.readlink(f"{p}/fd/{fd}") == target for fd in fds) and not names & allow:
                    out[pid] = b" ".join(argv).decode(errors="replace")[:200]
            except OSError:
                continue
        return out

    def msg(self, code: int, *words: int, timeout: float = 3.0) -> tuple:
        """One SMC message; returns the 8 response words. Raises Unhealthy on no answer or a non-zero status.
        The device file is open only for the message, so the tool never counts as a holder of the chip."""
        size = struct.calcsize(self.FMT)
        m = [code & 0xFF] + list(words) + [0] * (7 - len(words))
        try:
            fd = os.open(self.dev, os.O_RDWR | os.O_CLOEXEC)
        except OSError as e:
            raise Unhealthy(f"message 0x{code:02x}: cannot open {self.dev} ({os.strerror(e.errno)})")
        try:
            try:
                fcntl.ioctl(fd, self.IOCTL_SMC_MSG, bytearray(struct.pack(self.FMT, size, self.POST, 0, 0, *m)))
            except OSError as e:
                raise Unhealthy(f"message 0x{code:02x}: post failed ({os.strerror(e.errno)})")
            end = time.monotonic() + timeout
            while True:
                buf = bytearray(struct.pack(self.FMT, size, self.POLL, 0, 0, *([0] * 8)))
                try:
                    fcntl.ioctl(fd, self.IOCTL_SMC_MSG, buf)
                    break
                except OSError as e:
                    if e.errno != errno.EAGAIN:
                        raise Unhealthy(f"message 0x{code:02x}: poll failed ({os.strerror(e.errno)})")
                    if time.monotonic() > end:
                        try:
                            fcntl.ioctl(fd, self.IOCTL_SMC_MSG, bytearray(struct.pack(self.FMT, size, self.ABANDON, 0, 0, *([0] * 8))))
                        except OSError as e2:
                            raise Unhealthy(f"message 0x{code:02x}: no answer in {timeout} s, and it could not be abandoned ({os.strerror(e2.errno)})")
                        raise Unhealthy(f"message 0x{code:02x}: no answer in {timeout} s")
                    time.sleep(0.002)
        finally:
            os.close(fd)
        r = struct.unpack(self.FMT, bytes(buf))[4:]
        if r[0] & 0xFF:
            raise Unhealthy(f"message 0x{code:02x}: firmware status 0x{r[0]:08x}")
        return r

    def reset_cmd(self) -> list:
        """The board reset command: PEARL_UNDERVOLT_RESET_CMD with {chips} replaced, else tt-smi with PCI indices."""
        return reset_command(",".join(str(c) for c in self.pair()))

    def reset_board(self) -> int:
        """Reset this chip's board (every chip of it); everything returns to firmware defaults. Returns the exit code."""
        try:
            return subprocess.run(reset_argv(self.reset_cmd())).returncode
        except OSError:
            return 127


def _exited(proc_dir: str) -> bool:
    """The process has exited (zombie or dead, /proc/PID/stat state Z or X); an unreadable stat counts as running."""
    try:
        s = open(os.path.join(proc_dir, "stat")).read()
        return s[s.rindex(")") + 2] in "ZX"
    except (OSError, ValueError, IndexError):
        return False


def reset_argv(cmd: list) -> list:
    """The reset command under a time limit: SIGINT at RESET_CMD_S, SIGKILL RESET_KILL_S later."""
    return ["timeout", "-s", "INT", "-k", str(RESET_KILL_S), str(RESET_CMD_S)] + cmd


def reset_command(chips: str) -> list:
    """The reset command for the chips "A,B" of one board. An override must be a command with exactly one {chips}
    placeholder: without it the command would not be aimed at one board."""
    over = os.environ.get("PEARL_UNDERVOLT_RESET_CMD")
    if over is None:
        return [os.environ.get("PEARL_TT_SMI", "tt-smi"), "-r", chips, "--no_reinit"]
    try:
        words = shlex.split(over)
    except ValueError as e:
        raise Permanent(f"PEARL_UNDERVOLT_RESET_CMD cannot be parsed ({e})")
    if not words or over.count("{chips}") != 1 or words[0].count("{chips}"):
        raise Permanent("PEARL_UNDERVOLT_RESET_CMD must be a command with exactly one {chips} placeholder among its arguments "
                      f"(it becomes the board's chip numbers, e.g. 2,3); got {over!r}")
    return [w.replace("{chips}", chips) for w in words]


def check_reset_tool():
    """The reset command must be one whose chip numbering is known: a tested tt-smi version, or an explicit override."""
    if os.environ.get("PEARL_UNDERVOLT_RESET_CMD") is not None:
        reset_command("0,1")
        return "override"
    smi = os.environ.get("PEARL_TT_SMI", "tt-smi")
    try:
        out = subprocess.run([smi, "--version"], capture_output=True, text=True, timeout=30)
        m = re.findall(r"\b(\d+\.\d+\.\d+)\b", out.stdout + out.stderr)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Permanent(f"the board reset command {smi!r} cannot be run ({e!r}); set PEARL_TT_SMI, or PEARL_UNDERVOLT_RESET_CMD")
    ver = m[-1] if m else None
    if ver not in TT_SMI_TESTED:
        raise Permanent(f"{smi} reports version {ver}; the '-r A,B' chip numbering this tool relies on was verified for tt-smi "
                      f"{', '.join(TT_SMI_TESTED)} only. Point PEARL_TT_SMI at that version, or name the reset command yourself: "
                      "PEARL_UNDERVOLT_RESET_CMD='CMD ... {chips}' ({chips} becomes the board's chip numbers, comma-separated)")
    return ver


# ----------------------------------------------------------------------------------------------------------------- files
def config_dir() -> str:
    """Where profiles live: PEARL_CONFIG_DIR, else the user's configuration directory. Never inside the repository."""
    d = os.environ.get("PEARL_CONFIG_DIR")
    if not d:
        d = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"), "tensix-pearl-miner")
    return os.path.join(d, "undervolt")


def write_json(path: str, obj: dict):
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError as e:
        raise ConfigError(f"{path} cannot be written ({os.strerror(e.errno or 0)})")


class FileLock:
    """An exclusive lock on a file in the configuration directory, waited for briefly; tick runs while waiting."""

    def __init__(self, path: str, wait_s: float, busy: str, tick=None):
        self.path, self.wait_s, self.busy, self.tick, self.f = path, wait_s, busy, tick, None

    def __enter__(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self.f = open(self.path, "a")
        except OSError as e:
            raise ConfigError(f"{self.path} cannot be created ({os.strerror(e.errno or 0)})")
        end = time.monotonic() + self.wait_s
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.monotonic() >= end:
                    self.f.close()
                    self.f = None
                    raise Refused(f"{self.busy} ({self.path})")
                if self.tick:
                    self.tick()
                time.sleep(0.2)

    def __exit__(self, *exc):
        if self.f:
            self.f.close()
            self.f = None


def board_lock(serial: str, d: str | None = None, wait_s: float | None = None, tick=None) -> FileLock:
    """One reset command per board at a time, whoever runs it (this tool for either chip, or the supervisor)."""
    name = "".join(ch for ch in serial if ch.isalnum()) or "unknown"
    return FileLock(os.path.join(d or config_dir(), f"board-{name}.reset.lock"), RESET_LOCK_WAIT_S if wait_s is None else wait_s,
                    f"another reset of board {serial} is running", tick)


def read_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def chip_key(drv) -> str:
    """Board serial and ASIC id: the name of this chip's profile file."""
    key = f"{drv.serial()}-{drv.asic_id()}"
    if not key.replace("-", "").isalnum():
        raise Permanent(f"chip {drv.chip}: unusable serial / ASIC id {key!r}")
    return key


class Store:
    """Profile (KEY.json) and applied-state (KEY.state.json) files of one chip."""

    def __init__(self, drv, d: str | None = None):
        self.drv, self.dir = drv, d or config_dir()
        self.key = chip_key(drv)
        self.profile_path = os.path.join(self.dir, self.key + ".json")
        self.state_path = os.path.join(self.dir, self.key + ".state.json")
        self.cal_path = os.path.join(self.dir, self.key + ".cal.json")
        self.lock_path = os.path.join(self.dir, self.key + ".lock")
        self._lock = None

    def lock(self, wait_s: float = LOCK_WAIT_S):
        """One tool command per chip at a time: an exclusive lock, waited for briefly."""
        self._lock = FileLock(self.lock_path, wait_s, f"chip {self.drv.chip}: another undervolt command is running on this chip").__enter__()

    def unlock(self):
        if self._lock:
            self._lock.__exit__()
            self._lock = None

    def cal_doc(self):
        """The calibration file if it holds a usable offset, else None."""
        return read_json(self.cal_path) if self.has_cal() else None

    def has_cal(self) -> bool:
        """The chip's own default reading is on file and usable: a finite offset inside the tolerance of the load line."""
        c = (read_json(self.cal_path) or {}).get("rb_cal")
        return isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) and abs(c) <= RB_TOL

    def cal(self) -> float:
        return float(read_json(self.cal_path)["rb_cal"]) if self.has_cal() else 0.0

    def mark_overvolt(self, why: str, hb=None):
        """The marker of an over-voltage reading, written before the board reset: while it is on file every command on
        the chip refuses. Only positive evidence of a reset removes it (Undervolt.check_marker)."""
        st = self.state() or {}
        st.update(overvolt_reset_failed=f"{now_s()} {why}", marker_stamp=stamp(), chip=self.drv.chip)
        if isinstance(hb, int):
            st["marker_hb"] = hb
        self.save_state(st)

    def note_heartbeat(self, hb: int, reset_seen: bool = False) -> bool:
        """Telemetry only, for the supervisor's poll while the chip mines: move the record's heartbeat forward, or mark
        the record once the counter was seen to restart. False: no record, or a tool command holds the chip's lock."""
        try:
            self.lock(wait_s=0)
        except Refused:
            return False
        try:
            st = self.state()
            if not isinstance(st, dict) or "set_mv" not in st or st.get("overvolt_reset_failed"):
                return False
            below = isinstance(st.get("heartbeat"), int) and hb < st["heartbeat"]   # never moved backward: that is a reset
            if reset_seen or below or st.get("reset_seen"):
                st.setdefault("reset_seen", now_s())
            else:
                st.update(heartbeat=hb, hb_stamp=stamp())
            self.save_state(st)
            return True
        finally:
            self.unlock()

    def save_cal(self, c: float, t: dict | None = None):
        """c: the clamped offset; t: the reading it came from, kept as the chip's own default reading."""
        doc = dict(rb_cal=round(c, 1), t=now_s())
        if t:
            doc.update(default_mv=t["vcore_mv"], default_a=round(t["cur_a"], 1))
        write_json(self.cal_path, doc)

    def state(self):
        return read_json(self.state_path)

    def save_state(self, st: dict):
        write_json(self.state_path, st)

    def clear_state(self, marker: bool = False):
        """Remove the record. A record with an over-voltage marker goes only with marker=True (positive evidence of a
        reset): a marker the supervisor wrote while a command ran is not removed by that command's own end."""
        st = self.state()
        if isinstance(st, dict) and st.get("overvolt_reset_failed") and not marker:
            return
        try:
            os.unlink(self.state_path)
        except OSError:
            pass

    def raw_profile(self):
        return read_json(self.profile_path)

    def save_profile(self, p: dict):
        write_json(self.profile_path, p)

    def profile(self, untested: bool = False, floor: int = V_FLOOR) -> dict:
        """The chip's profile, checked: this chip, this board type and firmware, a point inside the write range."""
        p = self.raw_profile()
        if p is None:
            raise NoProfile(f"chip {self.drv.chip}: no profile ({self.profile_path}); run: miner/undervolt profile {self.drv.chip}")
        if p.get("serial") != self.drv.serial() or p.get("asic_id") != self.drv.asic_id():
            raise NoProfile(f"chip {self.drv.chip}: {self.profile_path} belongs to another chip")
        if p.get("disabled"):
            raise NoProfile(f"chip {self.drv.chip}: under-volting is disabled for this chip ({p['disabled']}); run the profile again to re-enable it")
        mv, mode = p.get("chosen_mv"), p.get("mode")
        if not isinstance(mv, int) or isinstance(mv, bool) or mode not in ("pin", "force"):
            raise NoProfile(f"chip {self.drv.chip}: the profile holds no operating point ({p.get('note') or 'no clean step'})")
        if not floor <= mv <= V_FW:
            raise NoProfile(f"chip {self.drv.chip}: profile value {mv} mV is outside [{floor}, {V_FW}]")
        if not untested and (p.get("card_type"), p.get("fw_version")) != (self.drv.card_type(), self.drv.fw_version()):
            raise NoProfile(f"chip {self.drv.chip}: the profile was made on {p.get('card_type')} firmware {p.get('fw_version')}, "
                            f"this is {self.drv.card_type()} firmware {self.drv.fw_version()}; run the profile again")
        return p

    def record_overvolt_event(self, why: str):
        """An over-voltage reading on this chip: kept in its profile file, which is disabled until the chip is profiled again."""
        p = self.raw_profile() or dict(version=1, serial=self.drv.serial(), asic_id=self.drv.asic_id(), chosen_mv=None,
                                       note="no profile; created by an over-voltage event")
        p.setdefault("overvolt_events", []).append(dict(t=now_s(), why=why))
        p["disabled"] = f"over-voltage reading ({why}, {now_s()}); profile the chip again to re-enable it"
        self.save_profile(p)

    def record_voltage_event(self, info: dict, step_mv: int = 10) -> dict:
        """A trip attributed to the voltage: recorded in the chip's file. The first one raises the operating point by
        step_mv; two more at the raised value disable under-volting for the chip until it is profiled again."""
        p = self.raw_profile() or dict(version=1, serial=self.drv.serial(), asic_id=self.drv.asic_id(), chosen_mv=None,
                                       note="no profile; created by a trip event")
        raised = int(p.get("raised_mv", 0))
        ev = p.setdefault("trip_events", [])
        ev.append(dict(info, t=now_s(), raised_mv_at=raised))
        if raised == 0:
            p["raised_mv"] = raised = step_mv
            if isinstance(p.get("chosen_mv"), int):
                p.setdefault("chosen_mv_profiled", p["chosen_mv"])
                p["chosen_mv"] += step_mv
                if p["chosen_mv"] >= V_FW:
                    p["disabled"] = f"raised to {p['chosen_mv']} mV by a trip event: nothing left below the firmware's {V_FW} mV"
        elif sum(1 for e in ev if e.get("raised_mv_at") == raised) >= 2:
            p["disabled"] = f"2 trip events attributed to the voltage at the raised value, last {ev[-1]['t']}"
        self.save_profile(p)
        return dict(events=len(ev), raised_mv=raised, chosen_mv=p.get("chosen_mv"), disabled=p.get("disabled", ""))

def now_s() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def boot_id():
    try:
        with open(os.environ.get("PEARL_BOOT_ID_FILE", "/proc/sys/kernel/random/boot_id")) as f:
            return f.read().strip() or None
    except OSError:
        return None


def stamp() -> dict:
    """A point in time for later ages: this boot's id and the monotonic clock, which a wall-clock step does not move."""
    return dict(boot=boot_id(), mono=time.monotonic())


def age_s(s):
    """Seconds since a stamp of this boot; None for a stamp of another boot, or none at all."""
    if isinstance(s, dict) and s.get("boot") and s["boot"] == boot_id() and isinstance(s.get("mono"), (int, float)):
        return time.monotonic() - s["mono"]
    return None


def reset_seen_since(t: dict, age, hb_before=None) -> bool:
    """Positive evidence of a reset within the last `age` seconds: the heartbeat counter is below its value before
    (hb_before), or below what a counter that ran through would show (it advances about HB_HZ per second)."""
    hb = t["heartbeat"]
    if hb < 0:
        return False
    if isinstance(hb_before, int) and not isinstance(hb_before, bool) and hb < hb_before:
        return True
    return age is not None and hb < 0.9 * HB_HZ * age + 2 * HB_HZ


def reset_window(cal, cur_a: float) -> tuple:
    """(low, high) of the idle reading of a chip whose heartbeat shows a reset; cal: its calibration file or None."""
    centre = None
    if isinstance(cal, dict) and isinstance(cal.get("default_mv"), (int, float)) and isinstance(cal.get("default_a"), (int, float)):
        centre = cal["default_mv"] + RB_SLOPE * (cur_a - cal["default_a"])
    elif isinstance(cal, dict) and isinstance(cal.get("rb_cal"), (int, float)):
        centre = V_FW + RB_OFFSET + RB_SLOPE * cur_a + cal["rb_cal"]
    if centre is None or not math.isfinite(centre):
        return DEFAULT_ABS
    return max(DEFAULT_ABS[0], centre - RESET_TOL), min(DEFAULT_ABS[1], centre + RESET_TOL)


def reset_reading_ok(cal, t: dict) -> bool:
    lo, hi = reset_window(cal, t["cur_a"])
    return lo <= t["vcore_mv"] <= hi


class held_signals:
    """SIGINT, SIGTERM and SIGHUP are dropped while the check after a write runs (the interrupt that led here is passed on
    afterwards). A handler swap, not a signal mask: Python runs handlers in the main thread whichever thread got it."""
    SIGS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def __enter__(self):
        self.prev = {}
        for s in self.SIGS:
            try:
                self.prev[s] = signal.signal(s, lambda *a: None)
            except ValueError:   # not the main thread
                pass
        return self

    def __exit__(self, *exc):
        for s, h in self.prev.items():
            signal.signal(s, h)


def fresh_reset(t: dict) -> bool:
    """The heartbeat counter restarted less than CAL_RESET_S ago: the board was reset and nothing is recorded since."""
    return 0 <= t["heartbeat"] < HB_HZ * CAL_RESET_S


def default_offset(t: dict) -> float:
    """A reading of a chip known to be at defaults against the measured load line: the chip's own offset."""
    return max(-RB_TOL, min(RB_TOL, t["vcore_mv"] - (V_FW + RB_OFFSET + RB_SLOPE * t["cur_a"])))


def in_default_window(t: dict) -> bool:
    """The idle reading of any measured chip at firmware defaults; for a chip with neither record nor calibration."""
    return DEFAULT_WINDOW[0] <= t["vcore_mv"] <= DEFAULT_WINDOW[1]


def quick_point(p) -> int:
    """The point --quick verifies: V_QUICK, or a chip's own earlier operating point if that is higher (more conservative)."""
    mv = (p or {}).get("chosen_mv")
    ok = isinstance(mv, int) and not isinstance(mv, bool) and mv % V_STEP == 0 and V_CHOSEN_MIN <= mv < V_FW
    return max(V_QUICK, mv) if ok else V_QUICK


def choose_point(lowest_clean, margin: int = MARGIN):
    """Operating point from the lowest clean set value: that plus the margin, never below 675; None if no gain is left."""
    if lowest_clean is None:
        return None
    mv = max(lowest_clean + margin, V_CHOSEN_MIN)
    return mv if mv < V_FW else None


# ---------------------------------------------------------------------------------------------------------------- guards
class Undervolt:
    def __init__(self, drv, store: Store | None = None, floor: int = V_FLOOR, untested: bool = False, log=print, sleep=time.sleep):
        if not V_FLOOR_EXPERT <= floor <= V_FW:
            raise Permanent(f"floor {floor} mV is outside [{V_FLOOR_EXPERT}, {V_FW}]; this tool writes nothing below {V_FLOOR_EXPERT} mV")
        self.drv, self.store, self.floor, self.untested, self.log, self.sleep = drv, store or Store(drv), floor, untested, log, sleep
        self.last_hb = None    # the last heartbeat counter a sample showed
        self.silent = None     # set once a message went unanswered: no further message from this object
        self.set_mv = None     # the recorded set value, once known (current_set)
        self.rb_cal = self.store.cal()   # this chip's hwmon offset from the measured load line, taken at firmware defaults
        self._gated = False

    # ----- checks
    def gate(self):
        """Board type and firmware must be a tested combination unless the user passed the untested flag; the board's
        chips and the reset command must be established before anything is changed."""
        card, fw = self.drv.card_type(), self.drv.fw_version()
        if (card, fw) not in TESTED:
            what = f"board type {card}, firmware {fw}"
            if not self.untested:
                raise Permanent(f"chip {self.drv.chip}: {what} is untested (tested: {', '.join(c + ' firmware ' + f for c, f in TESTED)}). "
                              "Nothing else was tested; --board-untested overrides this at your own risk")
            self.log(f"WARNING: {what} is untested; continuing because --board-untested was given")
        self.drv.check_driver()
        self.drv.pair()
        check_reset_tool()

    def gate_once(self):
        if not self._gated:
            self.gate()
            self._gated = True

    def closed(self):
        h = self.drv.holders()
        if h:
            raise Refused(f"chip {self.drv.chip} is held by {h}; voltage and clock-limit changes need the chip closed")

    def idle(self):
        t = self.drv.telemetry()
        if t["aiclk"] > IDLE_MHZ or t["cur_a"] > IDLE_A:
            raise Refused(f"chip {self.drv.chip} is not idle (clock {t['aiclk']} MHz, {t['cur_a']:.0f} A)")
        return t

    def messages_allowed(self) -> bool:
        """No message while a miner holds a chip that is, or may be, below 670 mV set."""
        if not self.drv.holders():
            return True
        st = self.store.state()
        if st is not None:
            return min(st.get("set_mv", 0), st.get("pending_mv", V_FW)) >= V_MSG_MIN
        t = self.drv.telemetry()   # no record: judge by the loaded readback
        return t["vcore_mv"] >= self.expected_readback(V_MSG_MIN, t["cur_a"]) - 3

    def _read(self, code: int, *words: int) -> tuple:
        """A read-only message, subject to the no-message rule and the silence latch."""
        assert code in READ_MSGS
        if self.silent:
            raise Unhealthy(f"no further messages: {self.silent}")
        if not self.messages_allowed():
            raise Refused(f"chip {self.drv.chip}: a miner holds it below {V_MSG_MIN} mV set; no message is sent in that state")
        if code == MSG_GET_VOLTAGE and self.drv.holders():
            raise Refused("the regulator read-back message is only sent to a closed chip")
        try:
            return self.drv.msg(code, *words)
        except Unhealthy as e:
            self.silent = str(e)
            raise

    def _control(self, code: int, *words: int):
        """Host fmax and FORCE_VDD: closed and idle chip only; FORCE_VDD only with 0 or the firmware floor."""
        assert code in (MSG_SET_ASIC_HOST_FMAX, MSG_FORCE_VDD)
        assert code != MSG_FORCE_VDD or words in ((0,), (V_FW,))
        if self.silent:
            raise Unhealthy(f"no further messages: {self.silent}")
        self.closed()
        self.idle()
        try:
            self.drv.msg(code, *words)
        except Unhealthy as e:
            self.silent = str(e)
            raise

    def curve(self, mhz: int) -> int:
        return self._read(MSG_GET_VOLTAGE_CURVE_FROM_FREQ, mhz)[1]

    def health(self):
        """Message-path check: two identical curve queries and a frequency query must agree and be plausible."""
        a, b = self.curve(900), self.curve(900)
        f = self._read(MSG_GET_FREQ_CURVE_FROM_VOLTAGE, V_FW)[1]
        if a != b or not 600 < a < 800 or not 600 <= f <= 1400:
            self.silent = f"message path check failed (curve at 900 MHz {a} / {b} mV, frequency for {V_FW} mV {f} MHz)"
            raise Unhealthy(self.silent)

    def expected_readback(self, mv: int, cur_a: float) -> float:
        return mv + RB_OFFSET + RB_SLOPE * cur_a + self.rb_cal

    def at_defaults(self, t: dict) -> bool:
        """The idle reading of a chip at firmware defaults: within DEFAULT_TOL of this chip's own default reading. With
        no such reading on file nothing is concluded from the readback."""
        return self.store.has_cal() and abs(t["vcore_mv"] - self.expected_readback(V_FW, t["cur_a"])) <= DEFAULT_TOL

    # ----- over-voltage reaction
    def reset_ok(self, t: dict) -> bool:
        return reset_reading_ok(self.store.cal_doc(), t)

    def reset_locked(self):
        """The board reset under the board's lock. Returns the exit code, or None if another reset of the board held the
        lock for too long. A lock that cannot be created does not stop the reset."""
        try:
            lock = board_lock(self.drv.serial(), self.store.dir)
            with lock:
                return self.drv.reset_board()
        except Refused as e:
            self.log(f"board reset not started: {e}")
            return None
        except OSError as e:
            self.log(f"board reset without its lock ({e})")
            return self.drv.reset_board()

    def overvolt(self, why: str):
        """A reading above the threshold, or no reading at all, after a write: mark the chip, reset the board now, and
        confirm the reset (command succeeded, heartbeat restarted, default readback); retry once. The marker is removed
        only on that confirmation; otherwise it stays and every later command refuses."""
        self.log(f"OVER-VOLTAGE REACTION on chip {self.drv.chip}: {why}; resetting the board now")
        self.set_mv = None
        hb_before = self.last_hb
        for write in (lambda: self.store.mark_overvolt(why, hb_before), lambda: self.store.record_overvolt_event(why)):
            try:   # the marker before the reset: an interrupted reaction leaves it; the event disables the profile
                write()
            except OSError as e:
                self.log(f"the marker or the event could not be written ({e}); resetting anyway")
        st = self.store.state() or {}
        rc = None
        for attempt in range(1, RESET_ATTEMPTS + 1):
            t_reset = time.monotonic()
            rc = self.reset_locked()
            for _ in range(RESET_VERIFY_S if rc == 0 else 0):   # a reset command that failed is not waited for
                self.sleep(1.0)
                try:
                    t = self.drv.telemetry()
                except BoardGone:
                    continue
                if reset_seen_since(t, time.monotonic() - t_reset + 1, hb_before) and self.reset_ok(t):
                    self.store.clear_state(marker=True)
                    try:
                        self.calibrate(t)   # a verified reset: the chip is at defaults
                    except ConfigError:
                        pass
                    raise Overvolt(f"chip {self.drv.chip}: {why}; board reset and verified (attempt {attempt}): firmware defaults")
            self.log(f"board reset attempt {attempt} not confirmed (exit code {rc})")
        st.update(overvolt_reset_failed=f"{now_s()} {why}; reset exit code {rc}")
        try:
            self.store.save_state(st)
        except ConfigError:
            pass
        raise ResetFailed(f"chip {self.drv.chip}: {why}; THE BOARD RESET COULD NOT BE CONFIRMED (exit code {rc}). Do not open either chip of this "
                          f"board; reset it by hand: {' '.join(self.drv.reset_cmd())}")

    def sample(self, what: str, newer_than: int | None = None) -> dict:
        """A telemetry sample taken where the chip must be at or below the firmware's default voltage. An unreadable
        sample, one that is not newer than the write, or one above 760 mV triggers the over-voltage reaction."""
        t = None
        for _ in range(25):
            try:
                t = self.drv.telemetry()
            except BoardGone as e:
                self.overvolt(f"telemetry unreadable {what} ({e})")
            self.last_hb = t["heartbeat"]
            if newer_than is None or t["heartbeat"] > newer_than:
                break
            self.sleep(0.2)
        else:
            self.overvolt(f"no telemetry sample newer than the write {what} (heartbeat stays at {t['heartbeat']})")
        if t["vcore_mv"] > V_RESET:
            self.overvolt(f"readback {t['vcore_mv']} mV {what}")
        return t

    def check_marker(self):
        """The marker of an unconfirmed over-voltage reset goes away only on positive evidence: telemetry readable and
        advancing, a heartbeat counter that restarted after the marker was written, and a default readback."""
        st = self.store.state()
        if not (st and st.get("overvolt_reset_failed")):
            return
        ok, b = False, None
        try:
            a = self.drv.telemetry()
            self.sleep(0.5)
            b = self.drv.telemetry()
            restarted = reset_seen_since(b, age_s(st.get("marker_stamp")), st.get("marker_hb"))
            ok = b["heartbeat"] > a["heartbeat"] and restarted and self.reset_ok(b)
        except BoardGone:
            ok = False
        if not ok:
            raise ResetFailed(f"chip {self.drv.chip}: an over-voltage reading was recorded and its board reset was not confirmed "
                              f"({st['overvolt_reset_failed']}); reset the board by hand, then run a command of this tool soon after it "
                              f"(the heartbeat counter must show the reset): {' '.join(self.drv.reset_cmd())}")
        self.log(f"chip {self.drv.chip}: the board was reset since the over-voltage reading on record (heartbeat restarted, default readback); marker cleared")
        self.store.clear_state(marker=True)
        self.calibrate(b)

    # ----- recorded state
    def heartbeat_restarted(self, st: dict, t: dict) -> bool:
        """A reset since the record: the supervisor's poll marked one, or the heartbeat counter is below the recorded
        one, or it has advanced much less than the time since then allows. A host reboot alone decides nothing."""
        hb, age = st.get("heartbeat"), age_s(st.get("hb_stamp"))
        if st.get("reset_seen") or not isinstance(hb, int) or t["heartbeat"] < hb:
            return True
        return age is not None and t["heartbeat"] - hb < 0.5 * HB_HZ * age - 5 * HB_HZ

    def state_matches(self, st: dict, t: dict):
        """(the record still describes the chip, a reset was seen)."""
        reset_seen = self.heartbeat_restarted(st, t)
        self.rb_cal = float(st.get("rb_cal", self.rb_cal)) if abs(st.get("rb_cal", 0.0)) <= RB_TOL else self.rb_cal
        low = min(st["set_mv"], st.get("pending_mv", st["set_mv"]))
        ok = abs(t["vcore_mv"] - self.expected_readback(st["set_mv"], t["cur_a"])) <= RB_TOL or \
            abs(t["vcore_mv"] - self.expected_readback(low, t["cur_a"])) <= RB_TOL
        return not reset_seen and ok, reset_seen

    def no_calibration(self, t: dict) -> Permanent:
        return Permanent(f"chip {self.drv.chip}: this chip's own default reading is not on file (or the file is invalid) and nothing is recorded, so its "
                         f"readback ({t['vcore_mv']} mV) does not tell its voltage. A board reset establishes the state: "
                         f"{' '.join(self.drv.reset_cmd())}, then within {CAL_RESET_S // 60} minutes: miner/undervolt calibrate {self.drv.chip}")

    def current_set(self):
        """The recorded state if it still describes the chip, else None (firmware defaults). A reset is detected by the
        heartbeat counter; a record that the readback contradicts is dropped and the chip treated as at 700 mV, from
        where every write goes upward or starts again at 700 mV. With no record the chip must read as at defaults."""
        self.check_marker()
        t = self.idle()
        st = self.store.state()
        if st is not None:
            ok, reset_seen = self.state_matches(st, t)
            if ok:
                self.set_mv = min(st["set_mv"], st.get("pending_mv", st["set_mv"]))
                return st
            self.log(f"chip {self.drv.chip}: the recorded setting ({st['set_mv']} mV) " + ("is gone (chip reset)" if reset_seen else
                     f"does not match the readback ({t['vcore_mv']} mV)") + "; treating the chip as at firmware defaults")
            self.store.clear_state()
            self.rb_cal = self.store.cal()
            self.set_mv = V_FW
            if reset_seen and self.reset_ok(t):
                self.calibrate(t)   # a reset shown by the heartbeat: the chip is at defaults
            return None
        if not self.store.has_cal():
            if not (fresh_reset(t) and in_default_window(t)):
                raise self.no_calibration(t)
            self.calibrate(t)
        elif not self.at_defaults(t):
            raise Unknown(f"chip {self.drv.chip}: readback {t['vcore_mv']} mV at idle is not the firmware default and no state is recorded; "
                          f"run restore, or reset the board: {' '.join(self.drv.reset_cmd())}")
        self.set_mv = V_FW
        return None

    def recalibrate(self) -> dict:
        """Take the chip's own default reading again. Only a chip whose heartbeat shows a board reset in the last
        CAL_RESET_S seconds is known to be at defaults; no message is sent."""
        self.closed()
        self.check_marker()
        t = self.idle()
        st = self.store.state()
        if st is not None and not self.heartbeat_restarted(st, t):
            raise Refused(f"chip {self.drv.chip} has a setting on record ({st.get('set_mv')} mV); restore first")
        if not (fresh_reset(t) and self.reset_ok(t)):
            raise Permanent(f"chip {self.drv.chip}: calibration needs a chip known to be at firmware defaults: heartbeat counter {t['heartbeat']} "
                            f"(a reset in the last {CAL_RESET_S // 60} minutes shows less than {int(HB_HZ * CAL_RESET_S)}), readback {t['vcore_mv']} mV "
                            f"(at defaults it must read {DEFAULT_ABS[0]} to {DEFAULT_ABS[1]}). Reset the board first: {' '.join(self.drv.reset_cmd())}")
        self.store.clear_state()
        self.calibrate(t)
        self.set_mv = V_FW
        return dict(chip=self.drv.chip, calibrated=True, readback_mv=t["vcore_mv"], rb_cal=round(self.rb_cal, 1))

    def calibrate(self, t: dict):
        """Chips differ by some mV in this reading: later readings are judged against the chip's own default one."""
        self.rb_cal = default_offset(t)
        self.store.save_cal(self.rb_cal, t)

    def save(self, **kw):
        st = self.store.state() or {}
        st.update(kw, rb_cal=round(self.rb_cal, 1), chip=self.drv.chip, t=now_s(), heartbeat=self.drv.telemetry()["heartbeat"],
                  hb_stamp=stamp())
        st = {k: v for k, v in st.items() if v is not None}
        self.store.save_state(st)

    # ----- the only voltage write
    def write_step(self, mv: int, floor: int | None = None, resync: bool = False):
        """One SET_VOLTAGE message for the core rail, after every guard; then a sample newer than the write is checked.
        resync: write the value the chip is believed to be at (restore without a record), so the first real step is small."""
        floor = self.floor if floor is None else floor
        if not isinstance(mv, int) or isinstance(mv, bool):
            raise Refused(f"voltage {mv!r} is not an integer number of millivolts")
        if mv > V_FW:
            raise Refused(f"{mv} mV is above {V_FW} mV; returning to the automatic voltage is restore (FORCE_VDD 0) or a board reset")
        if mv < max(floor, V_FLOOR_EXPERT):
            raise Refused(f"{mv} mV is below the floor of {max(floor, V_FLOOR_EXPERT)} mV")
        cur = self.set_mv
        if cur is None:
            raise Refused("the current set value is not known")
        if cur < max(floor, V_FLOOR_EXPERT):
            raise Refused(f"the chip is at {cur} mV set, below the floor of {floor} mV; no write from that state")
        if abs(mv - cur) > V_STEP or (mv == cur and not resync):
            raise Refused(f"a step from {cur} to {mv} mV is not a single step of at most {V_STEP} mV")
        self.gate_once()
        self.closed()
        self.idle()
        self.health()
        self.save(set_mv=cur, pending_mv=mv)   # the intent is recorded first: a crash leaves at most one step of doubt
        t0 = self.sample(f"before writing {mv} mV")
        if self.silent:   # anything that went wrong up to here: no write
            raise Unhealthy(f"no further messages: {self.silent}")

        def send():
            try:
                self.drv.msg(MSG_SET_VOLTAGE, VCORE_ADDR, mv)
            except Unhealthy as e:   # the answer was lost: the write may have happened, with any value
                self.silent = str(e)
                raise
            self.set_mv = mv
        t = self._sent_and_sampled(f"after writing {mv} mV", send, t0["heartbeat"])   # driver telemetry, not a message
        if abs(t["vcore_mv"] - self.expected_readback(mv, t["cur_a"])) > RB_TOL:
            self.sleep(1.0)
            t = self.sample(f"after writing {mv} mV (second sample)", newer_than=t["heartbeat"])
            if abs(t["vcore_mv"] - self.expected_readback(mv, t["cur_a"])) > RB_TOL:
                self.silent = f"readback {t['vcore_mv']} mV does not follow the written {mv} mV"
                raise Unhealthy(f"chip {self.drv.chip}: {self.silent}; no further writes. Reset the board: {' '.join(self.drv.reset_cmd())}")
        self.save(set_mv=mv, pending_mv=None)   # confirmed: the pending entry goes
        self.log(f"chip {self.drv.chip}: set {mv} mV, readback {t['vcore_mv']} mV")

    def _sent_and_sampled(self, what: str, send, hb: int) -> dict:
        """send() posts a message that changes the chip; then a sample newer than hb is checked (above 760 mV: the
        reaction). A lost answer, or SIGINT / SIGTERM before that sample, still gets it first, with signals held; a
        reaction it starts decides the exit code, otherwise the interrupt or the error is passed on."""
        try:
            try:
                send()
            except Unhealthy:
                self.sleep(1.0)
                self.sample(f"{what}, whose answer was lost", newer_than=hb)
                raise
            self.sleep(1.0)
            return self.sample(what, newer_than=hb)
        except (KeyboardInterrupt, Interrupted):
            for _ in range(3):
                if (self.store.state() or {}).get("overvolt_reset_failed"):
                    raise   # the reaction itself was interrupted: its marker decides
                try:
                    with held_signals():
                        self.sleep(1.0)
                        self.sample(f"{what} (interrupted)", newer_than=hb)
                    break
                except (KeyboardInterrupt, Interrupted):
                    continue
            raise

    def step_to(self, goal: int, floor: int | None = None):
        while self.set_mv != goal:
            self.write_step(max(goal, self.set_mv - V_STEP) if goal < self.set_mv else min(goal, self.set_mv + V_STEP), floor)
        self.sleep(1.0)
        return self.sample(f"after the last step to {goal} mV")

    # ----- curve
    def floor_mhz(self) -> int:
        """The highest clock whose firmware voltage target is still the 700 mV floor (bisection on the curve message)."""
        lo, hi = 800, 1200
        if self.curve(lo) > V_FW or self.curve(hi) <= V_FW:
            raise NotOnFloor(f"chip {self.drv.chip}: the firmware curve does not cross {V_FW} mV between {lo} and {hi} MHz ({self.curve(lo)} mV at {lo} MHz). "
                          f"A chip whose curve lies above {V_FW} mV at every clock does not sit on the firmware's floor; this tool does not under-volt it")
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if self.curve(mid) <= V_FW else (lo, mid)
        if not FLOOR_MHZ_RANGE[0] <= lo <= FLOOR_MHZ_RANGE[1]:
            raise Permanent(f"chip {self.drv.chip}: floor-crossing frequency {lo} MHz is outside the plausible range {FLOOR_MHZ_RANGE}")
        return lo

    # ----- commands
    def apply(self, mv: int, mode: str = "pin", origin: str = "manual") -> dict:
        """Clock limit first, then the voltage down in steps. mode pin: host fmax at the floor-crossing frequency.
        mode force: FORCE_VDD 700 fixes the firmware target, host fmax 20 MHz above the floor-crossing frequency.
        The clock limit (and FORCE_VDD) are sent on every apply, whatever a record says, and recorded once acknowledged."""
        if mode not in ("pin", "force"):
            raise Permanent(f"mode {mode!r} is not pin or force")
        if not isinstance(mv, int) or not self.floor <= mv <= V_FW:
            raise Permanent(f"{mv} mV is outside [{self.floor}, {V_FW}]")
        self.gate_once()
        self.closed()
        st = self.current_set()
        self.health()
        if st is not None and st.get("mode") != mode:
            raise Refused(f"chip {self.drv.chip} has a {st.get('mode')} profile applied; restore first")
        f0 = self.floor_mhz()
        pin = f0 if mode == "pin" else f0 + FORCE_PIN_OFFSET
        self._control(MSG_SET_ASIC_HOST_FMAX, pin, 0)
        self.save(set_mv=self.set_mv, mode=mode, pin_mhz=pin, floor_mhz=f0, origin=origin, pin_acked=True)
        if mode == "force":
            t0 = self.drv.telemetry()
            t = self._sent_and_sampled(f"after FORCE_VDD {V_FW}", lambda: self._control(MSG_FORCE_VDD, V_FW), t0["heartbeat"])
            self.save(force_acked=True)
            if st is None:
                if not self.at_defaults(t):
                    raise Unhealthy(f"chip {self.drv.chip}: readback {t['vcore_mv']} mV left the default window after FORCE_VDD {V_FW}")
        self.log(f"chip {self.drv.chip}: host fmax {pin} MHz (floor-crossing frequency {f0} MHz), mode {mode}")
        t = self.step_to(mv)
        st = self.store.state()
        return dict(chip=self.drv.chip, set_mv=mv, mode=mode, pin_mhz=st["pin_mhz"], floor_mhz=st["floor_mhz"], readback_mv=t["vcore_mv"], origin=origin)

    def restore(self) -> dict:
        """Back to firmware defaults: voltage up in steps to 700 mV, FORCE_VDD 0, host fmax off; then verified. Without a
        usable record the set value is taken from the readback and written first, before anything else is changed."""
        self.closed()
        self.check_marker()
        t = self.idle()
        had = self.store.state()
        st, cur, resync = None, None, False
        if had is not None:
            ok, reset_seen = self.state_matches(had, t)
            if ok:
                st, cur = had, min(had["set_mv"], had.get("pending_mv", had["set_mv"]))
            elif reset_seen and self.reset_ok(t):
                self.log(f"chip {self.drv.chip}: the recorded setting ({had['set_mv']} mV) is gone (chip reset): firmware defaults")
                self.calibrate(t)
                cur = V_FW
            else:
                self.log(f"chip {self.drv.chip}: the recorded setting ({had['set_mv']} mV) does not match the readback ({t['vcore_mv']} mV)")
                self.rb_cal = self.store.cal()
        if cur is None and not self.store.has_cal():
            if not (fresh_reset(t) and in_default_window(t)):
                raise self.no_calibration(t)
            self.calibrate(t)
            cur = V_FW
        if cur is None and self.at_defaults(t):
            cur = V_FW
        if cur is None:
            # no usable record: the set value is taken from the idle readback with this chip's own offset and written
            # first as it is, so that the clock limit and FORCE_VDD stay until the voltage is back up
            cur = min(V_FW, int(round((t["vcore_mv"] - RB_OFFSET - RB_SLOPE * t["cur_a"] - self.rb_cal) / V_STEP)) * V_STEP)
            if cur < V_FLOOR_EXPERT:
                raise Permanent(f"chip {self.drv.chip}: readback {t['vcore_mv']} mV gives no usable set value; reset the board: {' '.join(self.drv.reset_cmd())}")
            self.log(f"chip {self.drv.chip}: no usable record; set value taken from the readback: {cur} mV")
            st, resync = dict(set_mv=cur), True
        self.set_mv = cur
        wrote = resync or cur != V_FW
        try:
            self.health()
            if resync:
                self.write_step(cur, floor=min(self.floor, cur), resync=True)
            if self.set_mv != V_FW:
                self.step_to(V_FW, floor=min(self.floor, self.set_mv))
            t0 = self.drv.telemetry()
            t = self._sent_and_sampled("after restore", lambda: (self._control(MSG_FORCE_VDD, 0), self._control(MSG_SET_ASIC_HOST_FMAX, 0, 1)),
                                       t0["heartbeat"])
        except Unhealthy as e:
            raise Unhealthy(f"{e}. The message path is not healthy: only a board reset restores the defaults: {' '.join(self.drv.reset_cmd())}")
        # after its own verified writes up to 700 mV the reading is held to the write tolerance, else to the default one
        if abs(t["vcore_mv"] - self.expected_readback(V_FW, t["cur_a"])) > (RB_TOL if wrote else DEFAULT_TOL) or t["aiclk"] > IDLE_MHZ:
            raise Unhealthy(f"chip {self.drv.chip}: after restore the readback is {t['vcore_mv']} mV at {t['aiclk']} MHz, not the defaults; "
                            f"reset the board: {' '.join(self.drv.reset_cmd())}")
        self.store.clear_state()
        self.set_mv = V_FW
        if wrote:
            self.calibrate(t)   # written to 700 mV and verified: the chip's default reading as it is now
        self.log(f"chip {self.drv.chip}: firmware defaults restored (readback {t['vcore_mv']} mV, automatic voltage, no host fmax)")
        return dict(chip=self.drv.chip, restored=True, was=st or had, readback_mv=t["vcore_mv"])

    def status(self, quiet: str = "") -> dict:
        """Read-only. quiet: a reason to send no message at all (driver telemetry only)."""
        d = self.drv
        t = d.telemetry()
        out = dict(chip=d.chip, card_type=d.card_type(), fw_version=d.fw_version(), serial=d.serial(), asic_id=d.asic_id(),
                   tested=(d.card_type(), d.fw_version()) in TESTED, telemetry=t, holders=d.holders(), applied=self.store.state(),
                   profile_file=self.store.profile_path)
        try:
            out["board_chips"] = d.pair()
        except Refused as e:
            out["board_chips"] = str(e)
        if out["applied"] is not None and not self.state_matches(out["applied"], t)[0]:
            out["applied_stale"] = True   # the chip was reset, or its voltage is not the recorded one
        try:
            p = self.store.profile(untested=True, floor=V_FLOOR_EXPERT)
            out["profile"] = {k: p.get(k) for k in ("chosen_mv", "mode", "pin_mhz", "floor_mhz", "lowest_clean_mv", "date", "fw_version", "quick", "rate_note", "workers")}
        except NoProfile as e:
            out["profile"] = None
            out["profile_note"] = str(e)
        out["trip_events"] = len((self.store.raw_profile() or {}).get("trip_events", []))
        out["overvolt_events"] = len((self.store.raw_profile() or {}).get("overvolt_events", []))
        if quiet or not self.messages_allowed():
            out["messages"] = f"none sent: {quiet or f'a miner holds the chip below {V_MSG_MIN} mV set'} (driver telemetry only)"
            return out
        try:
            out["curve_mv"] = {f: self.curve(f) for f in CURVE_MHZ}
            out["mhz_for_700mv"] = self._read(MSG_GET_FREQ_CURVE_FROM_VOLTAGE, V_FW)[1]
            a = self._read(MSG_GET_AICLK)
            out["aiclk_msg"] = dict(mhz=a[1], mode={1: "uncontrolled", 2: "forced", 3: "automatic"}.get(a[2], str(a[2])))
            if not out["holders"]:
                out["regulator_mv"] = dict(vcore=self._read(MSG_GET_VOLTAGE, VCORE_ADDR)[1], vcorem=self._read(MSG_GET_VOLTAGE, VCOREM_ADDR)[1])
            try:
                out["floor_mhz"], out["on_floor"] = self.floor_mhz(), True
            except NotOnFloor as e:   # read-only: the curve shows the chip does not sit on the floor
                out["on_floor"], out["floor_note"] = False, str(e)
        except (Unhealthy, Refused) as e:
            out["messages"] = f"stopped: {e}"
        return out


# --------------------------------------------------------------------------------------------------------------- profile
class MinerRunner:
    """Runs the offline driver on one chip (miner/pearl-miner offline) for the profile search."""

    def __init__(self, chip: int, root: str = ROOT):
        self.chip, self.root = chip, root
        self.current = None    # the offline miner process last started (its own session: a hangup does not reach it)

    def _cmd(self, logdir, tmo, *args):
        os.makedirs(logdir, exist_ok=True)
        env = dict(os.environ, TMO=str(int(tmo)))
        out = open(os.path.join(logdir, "run.log"), "a")
        self.current = subprocess.Popen([os.path.join(self.root, "miner", "pearl-miner"), "offline", str(self.chip), "--logdir", logdir] + [str(a) for a in args],
                                        stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        return self.current

    def golden(self, logdir: str, m: int, panels: int, nonces: int) -> dict:
        """Golden mode: every hash tile against the reference model. Returns rc and the passes that were exact / wrong."""
        rc = self._cmd(logdir, 600, "--mode", "golden", "--m", m, "--panels", panels, "--nonces", nonces, "--tag", "golden").wait()
        recs = [r for r in read_jsonl(os.path.join(logdir, "golden.jsonl")) if r.get("kind") == "golden"]
        return dict(rc=rc, ok=sum(1 for r in recs if r["ok"]), bad=sum(1 for r in recs if not r["ok"]),
                    bad_tiles=sum(r["jackpot_bad"] + r["hash_bad"] for r in recs), nonces=nonces)

    def mine_start(self, logdir: str, minutes: float, check_every: int, stop_file: str):
        return self._cmd(logdir, minutes * 60 + 600, "--mode", "mine", "--tag", "mine", "--minutes", minutes, "--job-seconds", 60,
                         "--check-every", check_every, "--nominal-tmacs-core", 0.818, "--run-seed", 1000 + self.chip, "--stop-file", stop_file)

    def mine_result(self, logdir: str) -> dict:
        return mine_verdict(logdir)


def read_jsonl(path: str) -> list:
    try:
        with open(path) as f:
            return [json.loads(x) for x in f if x.strip()]
    except (OSError, ValueError):
        return []


def mine_verdict(logdir: str) -> dict:
    """Exactness counters of an offline mining run: verified shares, wrong-nonce controls, completeness checks."""
    mine = read_jsonl(os.path.join(logdir, "mine.jsonl"))
    shares = [s for s in read_jsonl(os.path.join(logdir, "shares.jsonl")) if s.get("kind") == "share"]
    checks = [c for c in read_jsonl(os.path.join(logdir, "checks.jsonl")) if c.get("kind") == "check"]
    summ = next((r for r in mine if r.get("kind") == "summary"), None)
    cfg = next((r for r in mine if r.get("kind") == "config"), {})
    s_ok = sum(1 for s in shares if s.get("ok") and s.get("golden_hash_equal"))
    c_ok = sum(1 for c in checks if c.get("sets_equal") and c.get("hashes_equal") and c.get("bias_ok", True))
    ctrl_bad = sum(1 for s in shares if s.get("ctrl_wrong_nonce_ok") or s.get("ctrl_header_ok"))
    exact = summ is not None and s_ok == len(shares) and c_ok == len(checks) and len(checks) > 0 and ctrl_bad == 0
    return dict(finished=summ is not None, tmacs=round(summ["eff_hs_all"] / 1e12, 2) if summ else None, wall0=summ["wall0"] if summ else None,
                wall_s=summ["wall_s"] if summ else None, shares=len(shares), shares_ok=s_ok, checks=len(checks), checks_ok=c_ok,
                controls_accepted=ctrl_bad, exact=exact, workers=cfg.get("ncores"), layout=cfg.get("layout"))


GOLDEN_SHAPES = ((256, 4, 5), (512, 4, 3))


class Profiler:
    """The search: from 700 mV down in 5 mV steps; per step golden mode at the pinned clock, then offline mining with
    frequent completeness checks. Stops at the first wrong tile, failed check, message problem, trip or hang."""

    def __init__(self, uv: Undervolt, runner, logdir: str, minutes: float = 5.0, check_every: int = 20, margin: int = MARGIN,
                 mode: str = "pin", quick: bool = False, poll_s: float = 1.0, probe_s: float = 60.0, clock=time.time, quick_mv: int = V_QUICK,
                 max_temp_c: float = MAX_TEMP_C):
        self.uv, self.runner, self.logdir, self.minutes, self.check_every = uv, runner, logdir, minutes, check_every
        self.margin, self.mode, self.quick, self.poll_s, self.probe_s, self.clock = margin, mode, quick, poll_s, probe_s, clock
        if quick and (not isinstance(quick_mv, int) or quick_mv % V_STEP or not max(V_CHOSEN_MIN, uv.floor) <= quick_mv < V_FW):
            raise Permanent(f"--quick-mv {quick_mv}: must be a multiple of {V_STEP} mV from {max(V_CHOSEN_MIN, uv.floor)} to {V_FW - V_STEP}")
        self.quick_mv = quick_mv
        self.max_temp_c, self._limit = max_temp_c, None
        self.hang = False
        self.board_gone = False
        self.mining = None     # (process, stop file) of the offline miner while one runs

    def temp_limit_c(self) -> float:
        """The supervisor's rule: its halt temperature, or the driver's hwmon maximum of the chip if that is lower."""
        if self._limit is None:
            hw = getattr(self.uv.drv, "temp_max_c", lambda: None)()
            self._limit = min(self.max_temp_c, hw) if hw and hw > 0 else self.max_temp_c
        return self._limit

    def say(self, msg):
        self.uv.log(f"{now_s()} {msg}")
        os.makedirs(self.logdir, exist_ok=True)
        with open(os.path.join(self.logdir, "profile.log"), "a") as f:
            f.write(f"{now_s()} {msg}\n")

    def step(self, mv: int, trips0: int) -> dict:
        d = os.path.join(self.logdir, f"v{mv}")
        r = dict(set_mv=mv, clean=False, why="")
        drv = self.uv.drv
        for m, p, n in GOLDEN_SHAPES:
            g = self.runner.golden(os.path.join(d, f"g{m}"), m, p, n)
            r[f"golden_m{m}"] = f"{g['ok']}/{n}"
            if g["rc"] == RC_HANG:
                self.hang = True
                r["why"] = f"hang in golden mode (m {m})"
                return r
            if g["rc"] != 0 or g["bad"] or g["ok"] != n:
                r["why"] = f"golden mode m {m}: rc {g['rc']}, {g['bad']} of {n} passes wrong ({g['bad_tiles']} tiles)"
                return r
        md = os.path.join(d, "mine")
        os.makedirs(md, exist_ok=True)
        stop = os.path.join(md, "STOP")
        if os.path.exists(stop):
            os.unlink(stop)
        proc = self.runner.mine_start(md, self.minutes, self.check_every, stop)
        self.mining = (proc, stop)
        t0 = t_probe = self.clock()
        rows, problem = [], ""
        with open(os.path.join(d, "telemetry.csv"), "a") as tel:
            while proc.poll() is None:
                self.uv.sleep(self.poll_s)
                try:
                    t = drv.telemetry()
                except (OSError, ValueError, Refused, BoardGone) as e:
                    self.board_gone = True
                    t, problem = None, problem or f"driver telemetry unreadable ({e}): the board left the bus"
                if t:
                    tel.write(f"{self.clock():.1f},{t['aiclk']},{t['power_w']:.1f},{t['cur_a']:.1f},{t['vcore_mv']},{t['temp_c']:.1f},{t['trips']}\n")
                    rows.append((time.time(), t))
                    if t["vcore_mv"] > V_RESET:   # the supervisor's comparison, here while the search mines (driver hwmon only)
                        open(stop, "a").close()
                        self.uv.overvolt(f"readback {t['vcore_mv']} mV while the offline miner ran at {mv} mV set")
                    if t["trips"] != trips0:
                        problem = problem or f"thermal-trip count {trips0} -> {t['trips']}"
                    if t["temp_c"] > self.temp_limit_c():
                        problem = problem or f"temperature {t['temp_c']:.1f} C above the limit of {self.temp_limit_c():g} C"
                # message-silence detector: one arithmetic query a minute, and none at all below 670 mV set
                if not problem and mv >= V_MSG_MIN and self.clock() - t_probe >= self.probe_s:
                    t_probe = self.clock()
                    try:
                        self.uv.curve(900)
                    except (Unhealthy, Refused) as e:
                        problem = f"message path: {e}"
                if problem and not os.path.exists(stop):
                    self.say(f"chip {drv.chip} {mv} mV: {problem}; stopping the miner cleanly")
                    open(stop, "a").close()
        rc, self.mining = proc.returncode, None
        v = self.runner.mine_result(md)
        # means over the mining window only (after its first minute): the process may outlive it while checks finish
        if v.get("wall0") and v.get("wall_s"):
            rows = [t for ts, t in rows if v["wall0"] + 60 <= ts <= v["wall0"] + v["wall_s"]] or [t for _, t in rows]
        else:
            rows = [t for _, t in rows]
        mean = lambda k: round(sum(x[k] for x in rows) / len(rows), 1) if rows else None  # noqa: E731
        r.update(rc=rc, workers=v.get("workers"), tmacs=v["tmacs"], shares=f"{v['shares_ok']}/{v['shares']}", checks=f"{v['checks_ok']}/{v['checks']}",
                 controls_accepted=v["controls_accepted"], aiclk=mean("aiclk"), power_w=mean("power_w"), cur_a=mean("cur_a"),
                 readback_mv=mean("vcore_mv"), temp_c=mean("temp_c"), temp_max_c=max((x["temp_c"] for x in rows), default=None))
        if rc == RC_HANG:
            self.hang = True
            r["why"] = "hang while mining (pass timeout)"
        elif problem:
            r["why"] = problem
        elif rc != 0:
            r["why"] = f"miner rc {rc}"
        elif not v["exact"]:
            r["why"] = f"not exact: shares {r['shares']}, checks {r['checks']}, controls accepted {v['controls_accepted']}"
        else:
            r["clean"] = True
        return r

    def interrupted(self):
        """Ctrl-C, SIGTERM or SIGHUP during the search: the offline miner is stopped by its stop file (never killed), a
        golden-mode run is waited for (it ends by itself), and the chip goes back to defaults."""
        uv, drv = self.uv, self.uv.drv
        cur = getattr(self.runner, "current", None)
        if not self.mining and cur is not None and cur.poll() is None:
            self.say(f"chip {drv.chip}: interrupted; waiting for the golden-mode run to end")
            end = time.monotonic() + 660
            while cur.poll() is None and time.monotonic() < end:
                time.sleep(self.poll_s)
            if cur.poll() is None:
                self.say(f"chip {drv.chip}: the golden-mode run did not end; the chip keeps its setting. After it has ended: miner/undervolt restore {drv.chip}")
                return
        if self.mining:
            proc, stop = self.mining
            self.say(f"chip {drv.chip}: interrupted; stopping the offline miner cleanly")
            open(stop, "a").close()
            end = time.monotonic() + 300
            while proc.poll() is None and time.monotonic() < end:
                time.sleep(self.poll_s)
            if proc.poll() is None:
                self.say(f"chip {drv.chip}: the offline miner did not stop; the chip keeps its setting. After it has ended: miner/undervolt restore {drv.chip}")
                return
            self.mining = None
        try:
            uv.silent = None
            uv.restore()
        except (Refused, Unhealthy, Overvolt, OSError) as e:
            self.say(f"chip {drv.chip}: restore after the interrupt failed: {e}")

    def run(self) -> dict:
        try:
            return self.search()
        except (KeyboardInterrupt, Interrupted):
            self.interrupted()
            raise

    def search(self) -> dict:
        uv, drv = self.uv, self.uv.drv
        uv.gate_once()
        uv.closed()
        t0 = uv.idle()
        if uv.current_set() is not None:
            raise Refused(f"chip {drv.chip} has a profile applied; restore first")
        if not uv.at_defaults(t0):   # a dropped record leaves the chip where it was: the first row would not be 700 mV
            raise Unknown(f"chip {drv.chip}: readback {t0['vcore_mv']} mV at idle is not the firmware default; run restore first")
        uv.health()
        curve = {f: uv.curve(f) for f in CURVE_MHZ}
        ident = dict(serial=drv.serial(), asic_id=drv.asic_id(), card_type=drv.card_type(), fw_version=drv.fw_version())
        targets = [self.quick_mv] if self.quick else list(range(V_FW, uv.floor - 1, -V_STEP))
        self.say(f"chip {drv.chip} profile start: mode {self.mode}, steps {targets}, {self.minutes} min of mining per step, curve {curve}, "
                 f"idle {t0['vcore_mv']} mV {t0['temp_c']:.1f} C, trips {t0['trips']}")
        steps, stuck = [], ""
        applied = uv.apply(V_FW, self.mode, origin="profile")
        # the starting state is written, not assumed: 700 mV, whose reading is the chip's default one as it is today
        uv.write_step(V_FW, resync=True)
        uv.calibrate(uv.sample("at the start of the profile"))
        for mv in targets:
            try:
                uv.closed()
                uv.step_to(mv)
            except (Refused, Unhealthy) as e:
                steps.append(dict(set_mv=mv, clean=False, why=f"step refused: {e}"))
                self.say(f"chip {drv.chip} {mv} mV: {steps[-1]['why']}")
                break
            r = self.step(mv, t0["trips"])
            steps.append(r)
            self.say(f"chip {drv.chip} step {json.dumps(r)}")
            if not r["clean"]:
                break
        if self.board_gone:   # nothing more can be read or sent: no profile is written from a search that ended like this
            self.say(f"chip {drv.chip} profile ABORTED: the board left the bus at {steps[-1]['set_mv']} mV ({steps[-1]['why']}); no profile written. "
                     f"Reset the board: {' '.join(drv.reset_cmd())}")
            raise BoardGone(f"chip {drv.chip}: the board left the bus during the search at {steps[-1]['set_mv']} mV; no profile written; "
                            f"reset the board: {' '.join(drv.reset_cmd())}")
        if self.hang:
            stuck = f"device hang: reset the board before any other open: {' '.join(drv.reset_cmd())} (this also restores the defaults)"
        else:
            uv.silent = None   # a silent message path answers again once the miner has closed; restore re-checks it first
            try:
                uv.restore()
            except (Refused, Unhealthy, Overvolt) as e:
                stuck = f"restore failed: {e}"
        clean = [s["set_mv"] for s in steps if s["clean"]]
        lowest = min(clean) if clean and clean == targets[:len(clean)] else None
        chosen = (lowest if lowest is not None and lowest < V_FW else None) if self.quick else choose_point(lowest, self.margin)
        t1 = drv.telemetry() if not self.hang else t0   # raises BoardGone if the board left the bus: then no profile is written
        # a chip that reaches the host fmax at 700 mV already has nothing to gain in rate from a lower voltage in mode pin
        top, rate_note = steps[0], ""
        if self.mode == "pin" and top.get("clean") and top["set_mv"] == V_FW and top["aiclk"] >= applied["pin_mhz"] - 10:
            rate_note = (f"at {V_FW} mV the clock already sits at the host fmax ({top['aiclk']:.0f} MHz at {top['power_w']:.0f} W): on this chip "
                         f"mode pin lowers power, not rate; mode force raises the clock limit by {FORCE_PIN_OFFSET} MHz")
        p = dict(version=1, **ident,
                 date=now_s(), mode=self.mode, pin_mhz=applied["pin_mhz"], floor_mhz=applied["floor_mhz"], curve_mv=curve,
                 minutes_per_step=self.minutes, check_every=self.check_every, quick=self.quick, margin_mv=0 if self.quick else self.margin,
                 floor_mv=uv.floor, workers=next((x.get("workers") for x in steps if x.get("workers")), None), steps=steps, lowest_clean_mv=lowest, chosen_mv=chosen,
                 first_failure=next((dict(set_mv=s["set_mv"], why=s["why"]) for s in steps if not s["clean"]), None),
                 temp_idle_c=t0["temp_c"], temp_max_c=max((s.get("temp_max_c") or 0 for s in steps), default=0) or None,
                 trips_before=t0["trips"], trips_after=t1["trips"], miner_version=open(os.path.join(ROOT, "VERSION")).read().strip(),
                 note=stuck or ("" if chosen else "no operating point: no clean step low enough to gain anything"), rate_note=rate_note)
        if (uv.store.raw_profile() or {}).get("overvolt_events"):   # the history stays; a new profile enables the chip again
            p["overvolt_events"] = uv.store.raw_profile()["overvolt_events"]
        uv.store.save_profile(p)
        self.say(f"chip {drv.chip} profile done: lowest clean {lowest} mV, operating point {chosen} mV, mode {self.mode}, "
                 f"pin {applied['pin_mhz']} MHz; file {uv.store.profile_path}" + (f"; {stuck}" if stuck else "") + (f"; NOTE: {rate_note}" if rate_note else ""))
        p["stuck"], p["hang"] = stuck, self.hang
        return p


# ------------------------------------------------------------------------------------------------------------------- CLI
def print_status(s: dict):
    t = s["telemetry"]
    print(f"chip {s['chip']}: {s['card_type']} firmware {s['fw_version']} ({'tested' if s['tested'] else 'UNTESTED combination'}), "
          f"serial {s['serial']}, ASIC id {s['asic_id']}")
    print(f"  now: VCORE readback {t['vcore_mv']} mV, {t['cur_a']:.0f} A, {t['power_w']:.0f} W, clock {t['aiclk']} MHz, {t['temp_c']:.1f} C, "
          f"thermal-trip count {t['trips']}")
    print(f"  held by: {s['holders'] or 'no process (closed)'}")
    a = s["applied"]
    if s.get("applied_stale"):
        print(f"  applied: nothing; the record of {a['set_mv']} mV ({a.get('t')}) no longer matches the chip (it was reset): firmware defaults")
        a = None
    else:
        print("  applied: " + (f"set {a['set_mv']} mV, mode {a.get('mode')}, host fmax {a.get('pin_mhz')} MHz, since {a.get('t')} ({a.get('origin')}); "
                           "the firmware cannot report the host fmax, this is the tool's record" if a else "nothing (firmware defaults, as far as this tool recorded)"))
    if "curve_mv" in s:
        print("  firmware curve: " + ", ".join(f"{f} MHz {v} mV" for f, v in s["curve_mv"].items()))
        print(f"  floor-crossing frequency (highest clock with a 700 mV target): {s.get('floor_mhz', 'none')} MHz; firmware's frequency for 700 mV: {s['mhz_for_700mv']} MHz")
        print(f"  clock by message: {s['aiclk_msg']['mhz']} MHz, {s['aiclk_msg']['mode']}")
    if "regulator_mv" in s:
        print(f"  regulator readback by message: VCORE {s['regulator_mv']['vcore']} mV, VCOREM {s['regulator_mv']['vcorem']} mV (the memory rail is never written)")
    elif "curve_mv" in s:
        print("  regulator readback by message: not sent while a process holds the chip")
    if s["tested"]:
        print("  vdd limits: 700 / 900 mV (from the public firmware table for the tested firmware, not read from the chip)")
    if s.get("messages"):
        print(f"  messages: {s['messages']}")
    p = s["profile"]
    print(f"  profile: " + (f"{p['chosen_mv']} mV, mode {p['mode']}, host fmax {p['pin_mhz']} MHz, lowest clean {p['lowest_clean_mv']} mV, "
                            f"made {p['date']} on firmware {p['fw_version']} with {p.get('workers') or '?'} workers{' (quick)' if p.get('quick') else ''}" if p else s.get("profile_note", "none"))
          + f"; trip events recorded: {s['trip_events']}" + (f"; OVER-VOLTAGE EVENTS: {s['overvolt_events']}" if s.get("overvolt_events") else ""))
    if p and p.get("rate_note"):
        print(f"  note: {p['rate_note']}")
    print(f"  profile file: {s['profile_file']}")


def drv_state(drv):
    try:
        return Store(drv).state()
    except (OSError, Refused):
        return None


def _on_signal(signum, frame):
    raise Interrupted(signal.Signals(signum).name)


HAZARD = """Experimental. The firmware's voltage message has no range check and the regulator has no ceiling this tool could set:
a corrupted write could command an over-voltage and damage the chip. The tool writes only to a closed, idle chip after a
message-path check, in single steps, and resets the board if the reading is too high. The risk is not zero; you accept it."""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="undervolt", description="Per-chip under-volting for Blackhole (P300c). " + HAZARD,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, floor=True):
        p.add_argument("chip", type=int, metavar="CHIP", help="chip number (/dev/tenstorrent/CHIP)")
        p.add_argument("--board-untested", action="store_true", help="run on a board type or firmware that was never tested (tested: P300c, firmware 19.15.0.0)")
        p.add_argument("--json", action="store_true", help="print the result as one JSON line")
        if floor:
            p.add_argument("--floor", type=int, default=V_FLOOR, metavar="MV",
                           help=f"expert: lowest set value, default {V_FLOOR}, at least {V_FLOOR_EXPERT}. Below {V_FLOOR} mV under load, host writes into "
                                "the chip's firmware memory were seen corrupted and the board dropped off the bus further down")

    p = sub.add_parser("status", help="curve, floor-crossing frequency, voltages, clock, applied profile, trip counter (read-only)")
    common(p, floor=False)
    p = sub.add_parser("apply", help="lower the core voltage of a closed, idle chip")
    common(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--set", type=int, metavar="MV", help=f"set value in mV, {V_FLOOR} to {V_FW}")
    g.add_argument("--profile", action="store_true", help="use the chip's profile file (value and mode)")
    p.add_argument("--mode", choices=["pin", "force"], default=None,
                   help="pin (default): host fmax at the floor-crossing frequency. force: FORCE_VDD 700 and host fmax 20 MHz above it")
    p = sub.add_parser("restore", help="step back to 700 mV, FORCE_VDD 0, remove the host fmax, verify the defaults")
    common(p, floor=False)
    p = sub.add_parser("calibrate", help="after a board reset: record the chip's own readback at firmware defaults (no message is sent)")
    common(p, floor=False)
    p = sub.add_parser("profile", help="search the lowest clean set value of a chip and write its profile file")
    common(p)
    p.add_argument("--mode", choices=["pin", "force"], default="pin")
    p.add_argument("--minutes", type=float, default=5.0, help="offline mining per step (default 5)")
    p.add_argument("--check-every", type=int, default=20, help="completeness check every Nth nonce (default 20)")
    p.add_argument("--margin", type=int, default=MARGIN, help=f"operating point = lowest clean value + this (default {MARGIN} mV; never below {V_CHOSEN_MIN} mV)")
    p.add_argument("--quick", action="store_true", help=f"only verify one point (--quick-mv, default {V_QUICK}) for --minutes and use it if clean")
    p.add_argument("--quick-mv", type=int, default=None, metavar="MV",
                   help=f"the point --quick verifies (default {V_QUICK}, or the chip's earlier operating point if higher; at least {V_CHOSEN_MIN})")
    p.add_argument("--logdir", default=None, help="run logs (default logs/undervolt/chipN-TIME)")
    a = ap.parse_args(argv)

    if os.environ.get("PEARL_ARCH", "blackhole") != "blackhole":
        print("undervolt: Blackhole only", file=sys.stderr)
        return RC_PERMANENT
    log = (lambda m: print(m, file=sys.stderr, flush=True)) if a.json else (lambda m: print(m, flush=True))
    drv = Driver(a.chip)
    out, rc, err = None, 0, {}
    old = {}
    for sig in held_signals.SIGS:   # an interrupt unwinds like an exception: the marker decides the exit code
        try:
            old[sig] = signal.signal(sig, _on_signal)
        except ValueError:
            pass
    try:
        store = Store(drv)
        quiet = ""
        if a.cmd == "status":   # read-only, but its messages must not fall into another command's sequence
            try:
                store.lock(wait_s=0)
            except Refused:
                quiet = "another undervolt command holds this chip's lock"
            except ConfigError as e:
                quiet = f"the chip's lock cannot be taken ({e})"
        else:
            store.lock()
        floor = getattr(a, "floor", V_FLOOR)
        if floor < V_FLOOR:
            log(f"WARNING: expert floor {floor} mV. Below {V_FLOOR} mV set under load the message path was seen corrupted (it blocks until "
                "the miner closes) and near 645 mV set the board dropped off the bus with a thermal-trip count. Nothing fails softly there.")
        uv = Undervolt(drv, store, floor=floor, untested=a.board_untested, log=log)
        if a.cmd == "status":
            out = uv.status(quiet)
            if not a.json:
                print_status(out)
        elif a.cmd == "apply":
            if a.profile:
                p = uv.store.profile(untested=a.board_untested, floor=floor)
                out = uv.apply(p["chosen_mv"], a.mode or p["mode"], origin=f"profile of {p.get('date')}")
            else:
                out = uv.apply(a.set, a.mode or "pin")
            log(f"chip {a.chip}: applied {out['set_mv']} mV, mode {out['mode']}, host fmax {out['pin_mhz']} MHz. Undo: miner/undervolt restore {a.chip}")
        elif a.cmd == "restore":
            out = uv.restore()
        elif a.cmd == "calibrate":
            out = uv.recalibrate()
            log(f"chip {a.chip}: default reading {out['readback_mv']} mV on file (offset {out['rb_cal']:+.1f} mV from the usual load line)")
        elif a.cmd == "profile":
            logdir = a.logdir or os.path.join(ROOT, "logs", "undervolt", f"chip{a.chip}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
            out = Profiler(uv, MinerRunner(a.chip), logdir, minutes=a.minutes, check_every=a.check_every, margin=a.margin, mode=a.mode,
                           quick=a.quick, quick_mv=a.quick_mv if a.quick_mv is not None else quick_point(store.raw_profile())).run()
            rc = RC_HANG if out["hang"] else (RC_UNHEALTHY if out["stuck"] else (0 if out["chosen_mv"] else RC_NOT_CLEAN))
    except Permanent as e:
        log(f"refused, and repeating the command will not change it: {e}")
        rc, err = RC_PERMANENT, dict(reason=str(e), kind=type(e).__name__)
    except Refused as e:
        log(f"refused: {e}")
        rc, err = RC_REFUSED, dict(reason=str(e), state="unknown" if isinstance(e, Unknown) else "")
        if a.cmd in ("apply", "profile") and drv_state(drv):
            log(f"the chip is partly changed; return to defaults with: miner/undervolt restore {a.chip}")
    except NoProfile as e:
        log(f"no profile: {e}")
        rc, err = RC_NO_PROFILE, dict(reason=str(e))
    except Unhealthy as e:
        log(f"message path: {e}")
        rc = RC_UNHEALTHY
    except Overvolt as e:
        log(f"OVER-VOLTAGE READING: {e}")
        rc = RC_OVERVOLT
    except ResetFailed as e:
        log(f"OVER-VOLTAGE READING, RESET NOT CONFIRMED: {e}")
        rc = RC_RESET_FAILED
    except NoHeartbeat as e:
        log(f"refused, and repeating the command will not change it: {e}")
        rc, err = RC_PERMANENT, dict(reason=str(e))
    except BoardGone as e:
        log(f"board gone: {e}")
        rc = RC_BOARD_GONE
    except ConfigError as e:
        log(f"configuration directory: {e}; nothing further is changed. A step already written stays on record as pending; "
            "run restore once the directory can be written (PEARL_CONFIG_DIR moves it)")
        rc = RC_CONFIG_DIR
    except OSError as e:
        log(f"I/O error: {e!r}")
        rc = RC_IO
    except (KeyboardInterrupt, Interrupted) as e:
        # the marker is written before the reset: an interrupted reaction is an unconfirmed reset
        marked = bool((drv_state(drv) or {}).get("overvolt_reset_failed"))
        log(f"interrupted ({e or 'SIGINT'})" + ("; AN OVER-VOLTAGE READING IS ON RECORD AND ITS BOARD RESET WAS NOT CONFIRMED: do not open either chip "
                                               "of this board; reset it by hand" if marked else ""))
        rc = RC_RESET_FAILED if marked else RC_INTERRUPTED
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)
    if a.json:
        print(json.dumps(out if out is not None and (rc == 0 or a.cmd == "profile") else dict(err, error=True, rc=rc)), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
