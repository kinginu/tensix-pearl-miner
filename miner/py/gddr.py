"""GDDR bank subset and parking (Blackhole).

plan() runs before the device is opened: it decides on how many DRAM banks the device library places its buffers
(PB_DRAM_BANKS, banks 0..N-1). attach() runs after the open: it powers the GDDR instances the miner does not use down
through each instance's memory-controller message register, watches the per-side GDDR IO telemetry for a wake-up
(any power message of the driver wakes every instance) and parks them again, and wakes every parked instance before
the device is closed, on every exit path that can still act. blackhole/README.md ("GDDR bank subset and parking")
describes the sequence, its sources and what was measured.

Switches: PB_GDDR_PARK (unset or 1: on, 0: off: stock placement, nothing parked), PB_DRAM_BANKS (bank count, default
2; the chip's bank count means stock placement, nothing parked). On by default on every Blackhole board; measured on
TESTED only, so on any other board a start-up self-check and the fallbacks below carry the safety.
"""
from __future__ import annotations

import atexit
import ctypes
import os
import threading
import time

TESTED = {("p300c", "19.15.0.0")}   # (board type, firmware bundle) the feature was measured on; only logged
DEFAULT_BANKS = 2
MSG_REG = (1 << 40) | 0xFFB14018    # message register (0: idle; the controller clears it when done)
INIT_REG = (1 << 40) | 0xFFB14010   # initialisation status
INIT_FINISHED = 0xDEADBEEF
OP_DOWN, OP_UP = 1, 2
TAG_GDDR_STATUS = 22
TAG_IO = {"west": 73, "east": 74}
MSG_TIMEOUT_S = 1.0                 # the firmware's own limit for a power message
SETTLE_S = 3.0                      # telemetry window after a park or a wake-up
MIN_DELTA_W = 3.0                   # parked side must read at least this much below awake, or nothing can be supervised
TICK_S = 1.0
WAKE_TICKS = 2                      # consecutive readings above the threshold that count as a wake-up
MAX_REPARKS, REPARK_WINDOW_S = 5, 600.0
READ_FAILS = 3                      # supervision checks in a row whose reads failed before parking is given up

ACTIVE = None   # the Parker of this process, for the exit hooks


# Card types (tt_card_type) of the board families parking is on for by default: tt-kmd's names p100, p100a, p150a-c, p300a-c
PARK_FAMILIES = ("p100", "p150", "p300")


def _env_mode(env) -> str:
    """off, on (asked for explicitly) or default (unset: on for PARK_FAMILIES only)."""
    v = env.get("PB_GDDR_PARK", "").strip().lower()
    if v == "":
        return "default"
    if v in ("1", "on"):
        return "on"
    if v in ("0", "off"):
        return "off"
    raise ValueError(f"PB_GDDR_PARK must be 1 or 0, not '{env.get('PB_GDDR_PARK')}'")


def _env_banks(env):
    v = env.get("PB_DRAM_BANKS", "").strip()
    if not v:
        return None
    if not v.isdigit() or int(v) < 1:
        raise ValueError(f"PB_DRAM_BANKS must be a bank count of at least 1, not '{v}'")
    return int(v)


def board_identity(chip, sysroot: str | None = None):
    """(board type, firmware bundle) from the driver's sysfs, or None."""
    root = sysroot or os.environ.get("PEARL_SYSFS", "/sys/class/tenstorrent")
    try:
        d = os.path.join(root, f"tenstorrent!{int(chip)}")
        with open(os.path.join(d, "tt_card_type")) as f:
            card = f.read().strip().lower()
        with open(os.path.join(d, "tt_fw_bundle_ver")) as f:
            fw = f.read().strip()
        return card, fw
    except (OSError, ValueError, TypeError):
        return None


def default_off(ident) -> str:
    """Why parking is off by default on this board, or "" where it is on by default."""
    if not ident:
        return "board type unknown"
    card = ident[0]
    if card.startswith("galaxy"):
        return (f"board {card}: the public firmware turned the GDDR PHY power-down off on Galaxy systems (tt-zephyr-platforms "
                "release notes 19.16 and 19.17; lib/tenstorrent/bh_arc/gddr.c skips it when bh_chip_info_is_ubb())")
    if not card.startswith(PARK_FAMILIES):
        return f"board {card} is not a P100, P150 or P300 board"
    return ""


class Plan:
    """What the open will do: banks (None = stock placement) and whether parking may follow, with the reason if not."""

    def __init__(self, banks, park: bool, why: str = "", auto_banks: bool = False):
        self.banks, self.park, self.why, self.auto_banks = banks, park, why, auto_banks


def plan(arch: str, log, env=None, sysroot: str | None = None) -> Plan:
    """Decide the placement before the open and export PB_DRAM_BANKS for the device library. Raises ValueError."""
    env = os.environ if env is None else env
    if arch != "blackhole":
        return Plan(None, False, "")
    mode, banks = _env_mode(env), _env_banks(env)
    if mode == "off":
        return Plan(banks, False, "PB_GDDR_PARK=0")
    vis = env.get("TT_VISIBLE_DEVICES", "")
    ident = board_identity(vis, sysroot) if vis.isdigit() else None
    why = default_off(ident) if mode == "default" else ""
    if why:   # stock placement as well: a bank subset without parking saves nothing
        log(f"GDDR parking off by default: {why}; stock placement on all banks (PB_GDDR_PARK=1 forces it)")
        return Plan(banks, False, why)
    if ident not in TESTED:
        what = f"board {ident[0]}, firmware {ident[1]}" if ident else "board and firmware unknown"
        log(f"GDDR bank subset and parking on ({what}: not tested; checked at start, PB_GDDR_PARK=0 turns it off)")
    auto = banks is None
    banks = DEFAULT_BANKS if banks is None else banks
    env["PB_DRAM_BANKS"] = str(banks)
    return Plan(banks, True, auto_banks=auto)


class LibIo:
    """The device library's GDDR primitives (blackhole/gddr.cpp, dev.cpp)."""

    def __init__(self, lib):
        self.lib = lib
        P, U32, I = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int
        for name, args in (("pb_gddr_tiles", [P, I]), ("pb_gddr_rd32", [I, I, ctypes.c_uint64, P]),
                           ("pb_gddr_msg", [I, I, U32]), ("pb_fw_tel", [U32, P]), ("pb_dram", [P]), ("pb_open_device_id", []),
                           ("pb_dram_check", [U32])):
            f = getattr(lib, name)
            f.argtypes, f.restype = args, I

    def is_open(self) -> bool:
        return self.lib.pb_open_device_id() >= 0

    def dram(self):
        out = (ctypes.c_uint32 * 2)()
        self.lib.pb_dram(out)
        return int(out[0]), int(out[1])

    def dram_check(self, seed) -> int:
        return self.lib.pb_dram_check(seed)

    def tiles(self):
        buf = (ctypes.c_int32 * (12 * 32))()
        n = self.lib.pb_gddr_tiles(buf, 32)
        if n < 0:
            return None
        return [[tuple(buf[12 * c + 4 * p: 12 * c + 4 * p + 4]) for p in range(3)] for c in range(n)]

    def rd32(self, x, y, addr):
        v = ctypes.c_uint32()
        return None if self.lib.pb_gddr_rd32(x, y, addr, ctypes.byref(v)) else int(v.value)

    def msg(self, x, y, op) -> bool:
        return self.lib.pb_gddr_msg(x, y, op) == 0

    def tel(self, tag):
        v = ctypes.c_uint32()
        return int(v.value) if self.lib.pb_fw_tel(tag, ctypes.byref(v)) == 0 else None


def _ranges(xs) -> str:
    xs, out = sorted(xs), []
    for x in xs:
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out) or "-"


class HandshakeError(Exception):
    pass


class ReadError(HandshakeError):
    """A read that kept failing for MSG_TIMEOUT_S (the driver gives up on slow reads while the link is busy)."""


class Parker:
    """Parking of the unused GDDR instances of one open chip. Every failure ends in all instances awake."""

    def __init__(self, io, plan_: Plan, log, clock=time.monotonic, sleep=time.sleep):
        self.io, self.log, self.clock, self.sleep = io, log, clock, sleep
        self.plan = plan_
        self.used, self.nbanks = [], 0
        self.to_park, self.parked = [], []
        self.mrisc = {}            # instance -> translated (x, y) of its memory controller's tile
        self.tags_ok = set()
        self.sides = {}            # side -> instances
        self.watch = None          # side whose instances are all parked: its IO telemetry tells a wake-up
        self.awake_w = self.parked_w = self.threshold = None
        self.state = "off"
        self.why = plan_.why
        self.reparks, self.repark_t = 0, []
        self.high, self.t_tick = 0, None
        self.found_parked = False
        self.read_fails = 0
        self.closing = False

    # ---------------------------------------------------------------- summary
    def summary(self) -> dict:
        return dict(banks=_ranges(self.used), of=self.nbanks, parked=_ranges(self.parked), state=self.state,
                    why=self.why, reparks=self.reparks, watch=self.watch, awake_w=self.awake_w, parked_w=self.parked_w)

    def describe(self) -> str:
        if not self.nbanks:
            return ""
        place = f"DRAM banks {_ranges(self.used)} of {self.nbanks}" if len(self.used) < self.nbanks else f"DRAM banks all {self.nbanks} (stock placement)"
        if self.state == "parked":
            return f"{place}, GDDR instances {_ranges(self.parked)} parked"
        return place + (f", GDDR parking off: {self.why}" if self.why else "")

    # ---------------------------------------------------------------- device access
    def _retry(self, f, what):
        t0 = self.clock()
        while True:
            v = f()
            if v is not None:
                return v
            if self.clock() - t0 > MSG_TIMEOUT_S:
                raise ReadError(f"{what} cannot be read")
            self.sleep(0.01)

    def _tel(self, tag):
        if tag not in self.tags_ok:   # a tag the firmware does not publish is no transient failure
            if self.io.tel(tag) is None and self.io.tel(tag) is None:
                raise HandshakeError(f"telemetry tag {tag} cannot be read")
            self.tags_ok.add(tag)
        return self._retry(lambda: self.io.tel(tag), f"telemetry tag {tag}")

    def _rd(self, i, addr):
        x, y = self.mrisc[i]
        return self._retry(lambda: self.io.rd32(x, y, addr), f"instance {i} register {addr & 0xFFFFFFFF:#x}")

    def _status_ok(self, insts, init=True):
        """Every instance trained, no error, BIST not failed (GDDR_STATUS), and initialised (its own status register)."""
        st = self._tel(TAG_GDDR_STATUS)
        for i in insts:
            if not (st >> (2 * i)) & 1 or (st >> (2 * i + 1)) & 1 or (st >> (17 + 2 * i)) & 1:
                return f"instance {i} not trained or in error (GDDR_STATUS {st:#010x})"
            if init:
                v = self._rd(i, INIT_REG)
                if v != INIT_FINISHED:
                    return f"instance {i} initialisation status {v:#x}, not {INIT_FINISHED:#x}"
        return ""

    def _handshake(self, i, op) -> float:
        """The firmware's sequence for one instance: wait for an idle register, write the opcode, wait until cleared."""
        x, y = self.mrisc[i]
        t0 = self.clock()
        while True:
            v = self._rd(i, MSG_REG)
            if v == 0:
                break
            if self.clock() - t0 > MSG_TIMEOUT_S:
                raise HandshakeError(f"instance {i}: message register busy ({v:#x})")
            self.sleep(0.001)
        if not self.io.msg(x, y, op):
            raise HandshakeError(f"instance {i}: opcode {op} could not be written")
        t1 = self.clock()
        while True:
            v = self._rd(i, MSG_REG)
            if v == 0:
                return self.clock() - t1
            if self.clock() - t1 > MSG_TIMEOUT_S:
                raise HandshakeError(f"instance {i}: opcode {op} not completed within {MSG_TIMEOUT_S:.0f} s")
            self.sleep(0.001)

    def _io(self) -> float:
        """Mean IO power of the watched side over SETTLE_S (the reading after a power change settles)."""
        tag, vals = TAG_IO[self.watch], []
        t_end = self.clock() + SETTLE_S
        while True:
            vals.append(self._tel(tag))
            if self.clock() >= t_end:
                break
            self.sleep(0.25)
        tail = vals[len(vals) // 2:]
        return sum(tail) / len(tail)

    # ---------------------------------------------------------------- attach
    def attach(self):
        used, self.nbanks = self.io.dram()
        self.used = list(range(used))
        if not self.plan.park or used >= self.nbanks:
            self.why = self.why or ("" if used >= self.nbanks else "parking not planned")
            return
        try:
            self._layout()
            self._park_first()
        except HandshakeError as e:
            self.disable(str(e))

    def _layout(self):
        tiles = self.io.tiles()
        if not tiles or len(tiles) != self.nbanks:
            raise HandshakeError(f"the DRAM tiles of the chip cannot be read ({len(tiles or [])} channels for {self.nbanks} banks)")
        xs = sorted({t[0][0] for t in tiles})
        if len(xs) != 2:
            raise HandshakeError(f"DRAM tiles in {len(xs)} NoC columns, not two (west and east)")
        for i, t in enumerate(tiles):
            side = "west" if t[0][0] == xs[0] else "east"
            # the controller's port (board firmware): 2 for instance 0, else 0; ports count up the row west, down east
            port = 2 if i == 0 else 0
            rows = sorted(t, key=lambda c: (c[3], c[2]))
            tile = rows[port if side == "west" else 2 - port]
            self.mrisc[i] = (tile[2], tile[3])
            self.sides.setdefault(side, []).append(i)
        self.to_park = [i for i in range(len(tiles)) if i not in self.used]
        full = [s for s, insts in self.sides.items() if all(i in self.to_park for i in insts)]
        if not full:
            raise HandshakeError("no side of the chip would be fully parked, so a wake-up could not be told from telemetry")
        self.watch = "east" if "east" in full else full[0]

    def _check_banks(self, seed, when):
        rc = self.io.dram_check(seed)
        if rc != 0:
            raise HandshakeError(f"pattern check of the banks in use {when}: " + ("data differ" if rc == 1 else "not possible"))

    def _park_first(self):
        why = self._status_ok(range(len(self.mrisc)))
        if why:
            raise HandshakeError(why)
        for i in self.to_park:   # self-check before any write: every register idle, as the firmware expects it
            v = self._rd(i, MSG_REG)
            if v != 0:
                raise HandshakeError(f"instance {i}: message register reads {v:#x} before parking, not 0")
        self._check_banks(0x5EED, "before parking")
        before = self._io()
        for i in self.to_park:   # a previous run that died parked leaves them so: wake first (a no-op when awake)
            self._handshake(i, OP_UP)
        self.awake_w = self._io()
        if before < self.awake_w - MIN_DELTA_W:
            self.found_parked = True
            self.log(f"GDDR: instances {_ranges(self.to_park)} were parked at the start ({self.watch} IO {before:.1f} W -> {self.awake_w:.1f} W after wake-up)")
        self._park()
        self._check_banks(0xC0FFEE, "after parking")
        self.parked_w = self._io()
        if self.awake_w - self.parked_w < MIN_DELTA_W:
            raise HandshakeError(f"{self.watch} IO reads {self.awake_w:.1f} W awake and {self.parked_w:.1f} W parked: a wake-up could not be told")
        self.threshold = (self.awake_w + self.parked_w) / 2
        self.state, self.why = "parked", ""
        self.t_tick = self.clock()
        self.log(f"GDDR: banks {_ranges(self.used)} of {self.nbanks} in use, instances {_ranges(self.parked)} parked "
                 f"({self.watch} IO {self.awake_w:.1f} W awake, {self.parked_w:.1f} W parked)")

    def _park(self):
        for i in self.to_park:
            self.parked.append(i)   # counted before the message: a failed handshake still gets a wake-up
            self._handshake(i, OP_DOWN)

    # ---------------------------------------------------------------- supervision
    def tick(self):
        """Between passes: re-park after a wake-up, fall back if that keeps failing or the instances look unwell."""
        if self.state != "parked" or self.closing:
            return
        now = self.clock()
        if self.t_tick is not None and now - self.t_tick < TICK_S:
            return
        self.t_tick = now
        try:
            w = self._tel(TAG_IO[self.watch])
            why = self._status_ok(range(len(self.mrisc)), init=False)
            if why:
                raise HandshakeError(why)
            self.read_fails = 0
            if w <= self.threshold:
                self.high = 0
                return
            self.high += 1
            if self.high < WAKE_TICKS:
                return
            self.high = 0
            self.repark_t = [t for t in self.repark_t if now - t < REPARK_WINDOW_S] + [now]
            if len(self.repark_t) > MAX_REPARKS:
                raise HandshakeError(f"woken {len(self.repark_t)} times within {REPARK_WINDOW_S / 60:.0f} minutes")
            why = self._status_ok(range(len(self.mrisc)))
            if why:
                raise HandshakeError(why)
            for i in self.parked:
                self._handshake(i, OP_DOWN)
            self.reparks += 1
            after = self._io()
            self.log(f"GDDR: wake-up seen ({self.watch} IO {w} W), instances {_ranges(self.parked)} parked again ({after:.1f} W)")
            if after > self.threshold:
                raise HandshakeError(f"{self.watch} IO still {after:.1f} W after parking again")
        except ReadError as e:   # the driver gave up on a read while the link was busy: three ticks in a row count
            self.read_fails += 1
            if self.read_fails >= READ_FAILS:
                self.disable(f"{e} in {READ_FAILS} checks in a row")
        except HandshakeError as e:
            self.disable(str(e))

    # ---------------------------------------------------------------- wake-up
    def wake_all(self, reason: str, verify: bool = True) -> bool:
        """Wake every instance this process parked; True when they report awake (or nothing was parked)."""
        if not self.parked:
            return True
        if not self.io.is_open():
            self.log(f"GDDR: device already closed with instances {_ranges(self.parked)} parked ({reason}); the next start wakes them")
            return False
        failed = []
        for i in list(self.parked):
            try:
                # a board reset under a running miner (over-voltage reaction) re-initialises the controllers: no opcode then
                v = self._rd(i, INIT_REG)
                if v != INIT_FINISHED:
                    raise HandshakeError(f"instance {i}: initialisation status {v:#x}, not {INIT_FINISHED:#x}; nothing sent")
                self._handshake(i, OP_UP)
                self.parked.remove(i)
            except HandshakeError as e:
                failed.append(str(e))
        state = "awake"
        if not failed and verify:
            try:
                why = self._status_ok(range(len(self.mrisc)))
                w = self._io() if self.threshold is not None else None
                if why:
                    state = why
                elif w is not None and w <= self.threshold:
                    state = f"{self.watch} IO {w:.1f} W, below the awake level"
                elif w is not None:
                    state = f"awake ({self.watch} IO {w:.1f} W)"
            except HandshakeError as e:
                state = str(e)
        ok = not failed and state.startswith("awake")
        self.state = "off" if self.state == "parked" else self.state
        self.log(f"GDDR: wake-up before {reason}: " + (state if ok else "FAILED: " + "; ".join(failed + ([state] if not failed else [])) +
                                                       "; the next start of the miner wakes them, or reset the board"))
        return ok

    def disable(self, why: str):
        """Fallback: every instance awake, no more parking, mining continues."""
        self.why = why
        if self.parked:
            self.wake_all("parking was refused", verify=False)
        self.state = "off"
        self.log(f"GDDR parking off: {why}; all instances awake, mining continues")


class _Off:
    """Stand-in when the feature does not apply (Wormhole, or a library without the GDDR primitives)."""
    state, parked = "off", []

    def tick(self):
        pass

    def summary(self):
        return None

    def describe(self):
        return ""


def attach_device(dev, plan_: Plan, log, io=None):
    """After the open: park, and make every later pb_close wake the parked instances first. Returns the Parker."""
    global ACTIVE
    lib = dev.lib
    if io is None:
        if not hasattr(lib, "pb_gddr_msg"):
            return _Off()
        io = LibIo(lib)
    p = Parker(io, plan_, log)
    p.attach()
    ACTIVE = p
    close = lib.pb_close

    def pb_close():
        p.closing = True
        p.wake_all("close")
        return close()

    lib.pb_close = pb_close
    return p


EXIT_WAKE_S = 10.0   # a wake-up on an exit path gives up after this long (device access itself may hang)


def on_exit(reason: str):
    """Exit paths that skip pb_close (hang exit, interpreter exit): wake whatever is still parked, bounded in time."""
    p = ACTIVE
    if p is None or not p.parked:
        return
    p.closing = True
    th = threading.Thread(target=p.wake_all, args=(reason,), daemon=True)
    th.start()
    th.join(EXIT_WAKE_S)
    if th.is_alive():
        p.log(f"GDDR: wake-up before {reason} did not finish within {EXIT_WAKE_S:.0f} s; the next start wakes them, or reset the board")


atexit.register(on_exit, "process exit")
