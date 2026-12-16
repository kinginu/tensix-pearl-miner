"""GDDR bank subset and parking (miner/py/gddr.py) against a fake device; no test can reach a real one.

Run from the repository root: .venv/bin/python -m pytest -q miner/tests/test_gddr.py
"""

import builtins
import ctypes
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "py"))
import gddr  # noqa: E402

REAL = ("/dev/tenstorrent", "/sys/class/tenstorrent", "/sys/bus/pci")


@pytest.fixture(autouse=True)
def no_real_device(monkeypatch, tmp_path):
    """Any open of a device or sysfs path, any library load and any subprocess fails the test."""
    real_open, real_os_open = builtins.open, os.open

    def guard(path):
        if any(str(path).startswith(p) for p in REAL):
            raise AssertionError(f"test touched a real device path: {path}")

    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (guard(f), real_open(f, *a, **k))[1])
    monkeypatch.setattr(os, "open", lambda f, *a, **k: (guard(f), real_os_open(f, *a, **k))[1])

    def refuse(*a, **k):
        raise AssertionError(f"test tried to load a library or run a program: {a}")

    monkeypatch.setattr(ctypes, "CDLL", refuse)
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setenv("PEARL_SYSFS", str(tmp_path / "sysfs"))
    monkeypatch.setenv("PEARL_DEV_DIR", str(tmp_path / "no-dev"))
    monkeypatch.setattr(gddr, "ACTIVE", None)
    yield


def fake_sysfs(tmp_path, chip=2, card="p300c", fw="19.15.0.0"):
    d = tmp_path / "sysfs" / f"tenstorrent!{chip}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "tt_card_type").write_text(card + "\n")
    (d / "tt_fw_bundle_ver").write_text(fw + "\n")


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeIo:
    """8 GDDR instances, 0-3 west and 4-7 east; a side's IO reads 2 W + 2 W per awake instance."""

    def __init__(self, clock, used=2, nch=8):
        self.clock = clock
        self.used, self.nch = used, nch
        self.awake = [True] * nch
        self.msg_reg = [0] * nch
        self.pending = [None] * nch        # (op, reads left until done)
        self.never_done, self.busy, self.write_fails = set(), set(), set()
        self.down_never_done = set()       # power-down of these never completes (wake-up does)
        self.status = sum(1 << (2 * i) for i in range(nch)) | sum(1 << (16 + 2 * i) for i in range(nch))
        self.init = [gddr.INIT_FINISHED] * nch
        self.missing_tags = set()
        self.open = True
        self.msgs = []                     # (instance, op) in order
        self.io_noise = 0.0
        self.idle_awake_w = 2.0
        self.check_rc = [0, 0]             # pattern check before / after the first park
        self.checks = 0

    def dram_check(self, seed):
        rc = self.check_rc[min(self.checks, 1)]
        self.checks += 1
        return rc

    def inst_at(self, x, y):
        for i in range(self.nch):   # the controller's tile: row 2 for instance 0, row 0 west, row 2 east
            if self.row_tile(i, 2 if i == 0 or i >= 4 else 0)[2:] == (x, y):
                return i
        raise AssertionError(f"access to ({x}, {y}), which is no memory controller tile")

    def tile(self, i, p):   # subchannel p; listed in a scrambled order, as the driver lists them
        r, q = i % 4, (p + i) % 3
        return (0 if i < 4 else 9, 1 + 3 * r + q, 17 if i < 4 else 18, 12 + 3 * r + q)

    def row_tile(self, i, row):
        return next(self.tile(i, p) for p in range(3) if self.tile(i, p)[3] == 12 + 3 * (i % 4) + row)

    def is_open(self):
        return self.open

    def dram(self):
        return self.used, self.nch

    def tiles(self):
        return [[self.tile(i, p) for p in range(3)] for i in range(self.nch)] if self.open else None

    def rd32(self, x, y, addr):
        assert self.open, "read with the device closed"
        i = self.inst_at(x, y)
        if addr == gddr.INIT_REG:
            return self.init[i]
        assert addr == gddr.MSG_REG
        if i in self.busy:
            return 7
        if self.pending[i]:
            op, n = self.pending[i]
            if n <= 0 and i not in self.never_done and not (op == gddr.OP_DOWN and i in self.down_never_done):
                self.awake[i] = op == gddr.OP_UP
                self.pending[i] = None
                self.msg_reg[i] = 0
            else:
                self.pending[i] = (op, n - 1)
        return self.msg_reg[i]

    def msg(self, x, y, op):
        assert self.open, "message with the device closed"
        i = self.inst_at(x, y)
        assert i >= self.used, f"message to instance {i}, which the miner uses"
        if i in self.write_fails:
            return False
        self.msgs.append((i, op))
        self.msg_reg[i] = op
        self.pending[i] = (op, 2)
        return True

    def tel(self, tag):
        if tag in self.missing_tags or not self.open:
            return None
        if tag == gddr.TAG_GDDR_STATUS:
            return self.status
        side = range(0, min(4, self.nch)) if tag == gddr.TAG_IO["west"] else range(4, self.nch)
        return self.idle_awake_w + 2 * sum(self.awake[i] for i in side) + self.io_noise

    def foreign_power_message(self):
        """What the driver's power message does: every instance woken."""
        self.awake = [True] * self.nch


def make(tmp_path, used=2, **kw):
    clock = Clock()
    io = FakeIo(clock, used=used, **kw)
    logs = []
    p = gddr.Parker(io, gddr.Plan(used, True), logs.append, clock=clock, sleep=clock.sleep)
    return p, io, logs, clock


# ------------------------------------------------------------------------------------------------ board gate (plan)
def test_plan_tested_board_sets_banks(tmp_path):
    fake_sysfs(tmp_path)
    env, logs = {"TT_VISIBLE_DEVICES": "2"}, []
    pl = gddr.plan("blackhole", logs.append, env=env)
    assert pl.park and pl.banks == 2 and env["PB_DRAM_BANKS"] == "2" and not logs


def test_plan_untested_board_stays_on_with_a_notice(tmp_path):
    for card, fw in (("p150a", "19.15.0.0"), ("p300c", "19.17.0.0")):
        fake_sysfs(tmp_path, card=card, fw=fw)
        env, logs = {"TT_VISIBLE_DEVICES": "2"}, []
        pl = gddr.plan("blackhole", logs.append, env=env)
        assert pl.park and env["PB_DRAM_BANKS"] == "2"
        assert len(logs) == 1 and "not tested" in logs[0] and "PB_GDDR_PARK=0" in logs[0]


def test_plan_unknown_board_is_off_by_default_with_a_notice(tmp_path):
    env, logs = {"TT_VISIBLE_DEVICES": "0,1"}, []
    pl = gddr.plan("blackhole", logs.append, env=env)
    assert not pl.park and "PB_DRAM_BANKS" not in env and len(logs) == 1 and "unknown" in logs[0] and "PB_GDDR_PARK=1" in logs[0]
    env, logs = {"TT_VISIBLE_DEVICES": "0,1", "PB_GDDR_PARK": "1"}, []
    assert gddr.plan("blackhole", logs.append, env=env).park and env["PB_DRAM_BANKS"] == "2"   # forced: on, with the notice


@pytest.mark.parametrize("card,on", [("galaxy-blackhole", False), ("galaxy-wormhole", False), ("unknown", False), ("x400", False),
                                     ("p100", True), ("p100a", True), ("p150a", True), ("p150c", True), ("p300a", True), ("p300c", True)])
def test_plan_default_by_board_family(tmp_path, card, on):
    """Galaxy: the public firmware turned this power-down off there; other unknown types: off until tested."""
    fake_sysfs(tmp_path, card=card)
    env, logs = {"TT_VISIBLE_DEVICES": "2"}, []
    pl = gddr.plan("blackhole", logs.append, env=env)
    assert pl.park == on and (env.get("PB_DRAM_BANKS") == "2") == on    # off: stock placement too
    if not on:
        assert len(logs) == 1 and "PB_GDDR_PARK=1 forces it" in logs[0]
        if card.startswith("galaxy"):
            assert "release notes 19.16 and 19.17" in logs[0] and "bh_chip_info_is_ubb" in logs[0]
        env = {"TT_VISIBLE_DEVICES": "2", "PB_GDDR_PARK": "1"}
        assert gddr.plan("blackhole", logs.append, env=env).park


def test_plan_off_and_banks(tmp_path):
    fake_sysfs(tmp_path)
    env = {"TT_VISIBLE_DEVICES": "2", "PB_DRAM_BANKS": "4"}
    pl = gddr.plan("blackhole", print, env=env)
    assert pl.park and pl.banks == 4 and env["PB_DRAM_BANKS"] == "4"
    env = {"TT_VISIBLE_DEVICES": "2", "PB_GDDR_PARK": "0"}
    pl = gddr.plan("blackhole", print, env=env)
    assert not pl.park and "PB_DRAM_BANKS" not in env     # off: the stock placement, byte for byte
    assert not gddr.plan("wormhole", print, env={"PB_DRAM_BANKS": "2"}).park


@pytest.mark.parametrize("var,val", [("PB_GDDR_PARK", "yes"), ("PB_GDDR_PARK", "force"), ("PB_DRAM_BANKS", "0"), ("PB_DRAM_BANKS", "two")])
def test_plan_rejects_bad_values(tmp_path, var, val):
    fake_sysfs(tmp_path)
    with pytest.raises(ValueError):
        gddr.plan("blackhole", print, env={"TT_VISIBLE_DEVICES": "2", var: val})


# ------------------------------------------------------------------------------------------------ handshake and attach
def test_attach_parks_only_unused_instances(tmp_path):
    p, io, logs, _ = make(tmp_path)
    p.attach()
    assert p.state == "parked" and p.parked == [2, 3, 4, 5, 6, 7] and p.watch == "east"
    assert io.awake == [True, True] + [False] * 6
    assert all(i >= 2 for i, _ in io.msgs)
    assert p.describe() == "DRAM banks 0-1 of 8, GDDR instances 2-7 parked"
    assert p.summary()["parked"] == "2-7"


def test_stock_placement_parks_nothing(tmp_path):
    p, io, _, _ = make(tmp_path, used=8)
    p.attach()
    assert p.state == "off" and not io.msgs and p.describe() == "DRAM banks all 8 (stock placement)"


@pytest.mark.parametrize("fault", ["busy", "never_done", "write_fails"])
def test_handshake_failure_falls_back_to_all_awake(tmp_path, fault):
    p, io, logs, _ = make(tmp_path)
    getattr(io, fault).add(5)
    p.attach()
    assert p.state == "off" and not p.parked
    if fault == "busy":   # the self-check reads every register before any write
        assert not io.msgs
    if fault != "never_done":   # an instance that never completes stays as the firmware left it; the others are awake
        assert all(io.awake)
    else:
        assert all(io.awake[i] for i in range(8) if i != 5)
    assert sum("GDDR parking off" in x and "mining continues" in x for x in logs) == 1


def test_failure_in_the_middle_of_parking_wakes_the_ones_already_parked(tmp_path):
    p, io, logs, _ = make(tmp_path)
    io.down_never_done.add(5)
    p.attach()
    assert p.state == "off" and p.parked == [5]   # its register stays busy: reported, the rest woken
    assert any("FAILED" in x and "instance 5" in x for x in logs)
    assert [i for i, op in io.msgs if op == gddr.OP_DOWN] == [2, 3, 4, 5]
    assert all(io.awake[i] for i in (2, 3, 4)) and io.awake[6] and io.awake[7]


def test_pattern_check_failing_before_parking_refuses_without_messages(tmp_path):
    for rc in (1, -1):
        p, io, logs, _ = make(tmp_path)
        io.check_rc = [rc, 0]
        p.attach()
        assert p.state == "off" and not io.msgs and "pattern check" in p.why


def test_pattern_check_failing_after_parking_wakes_everything(tmp_path):
    p, io, logs, _ = make(tmp_path)
    io.check_rc = [0, 1]
    p.attach()
    assert p.state == "off" and not p.parked and all(io.awake) and "after parking" in p.why
    assert sum("GDDR parking off" in x for x in logs) == 1


@pytest.mark.parametrize("nch,harvested", [(7, 3), (7, 6), (7, 7), (4, None)])
def test_other_instance_counts(tmp_path, nch, harvested):
    """A chip with fewer instances: the count comes from the device; a status that does not fit refuses parking."""
    p, io, logs, _ = make(tmp_path, nch=nch)
    if harvested is not None:   # the firmware reports a harvested instance as 0b00, by its physical number
        io.status = sum(1 << (2 * i) for i in range(nch + 1) if i != harvested)
    p.attach()
    assert not any(i < 2 for i, _ in io.msgs)
    if nch == 4:   # 0-3 one column: no second side to read a wake-up from
        assert p.state == "off" and not io.msgs
    elif harvested < nch:   # logical channels shift past the harvested one: the status does not fit, refused
        assert p.state == "off" and not io.msgs and f"instance {harvested} not trained" in p.why
    else:
        assert p.state == "parked" and p.parked == list(range(2, nch))


def test_unexpected_status_word_refuses(tmp_path):
    p, io, _, _ = make(tmp_path)
    io.status |= 1 << (17 + 2 * 2)   # BIST failed on instance 2
    p.attach()
    assert p.state == "off" and not io.msgs


def test_untrained_instance_refuses_before_any_message(tmp_path):
    p, io, logs, _ = make(tmp_path)
    io.status &= ~(1 << (2 * 6))
    p.attach()
    assert p.state == "off" and not io.msgs and "instance 6 not trained" in p.why


def test_init_status_not_finished_refuses(tmp_path):
    p, io, _, _ = make(tmp_path)
    io.init[3] = 0xFA11
    p.attach()
    assert p.state == "off" and not io.msgs


def test_missing_telemetry_refuses(tmp_path):
    p, io, _, _ = make(tmp_path)
    io.missing_tags.add(gddr.TAG_IO["east"])
    p.attach()
    assert p.state == "off" and not p.parked and all(io.awake)


def test_no_fully_parked_side_refuses(tmp_path):
    p, io, _, _ = make(tmp_path, used=5)   # 0-4 used: no side has only parked instances
    p.attach()
    assert p.state == "off" and not io.msgs and "fully parked" in p.why


def test_telemetry_that_cannot_tell_parked_from_awake_falls_back(tmp_path):
    p, io, _, _ = make(tmp_path)
    orig = io.tel
    io.tel = lambda tag: 10.0 if tag == gddr.TAG_IO["east"] else orig(tag)
    p.attach()
    assert p.state == "off" and not p.parked and all(io.awake)


def test_channel_count_must_match_the_banks(tmp_path):
    p, io, _, _ = make(tmp_path)
    io.tiles = lambda: [[io.tile(i, k) for k in range(3)] for i in range(7)]
    p.attach()
    assert p.state == "off" and not io.msgs


# ------------------------------------------------------------------------------------------------ supervision
def test_foreign_power_message_is_reparked(tmp_path):
    p, io, logs, clock = make(tmp_path)
    p.attach()
    io.foreign_power_message()
    for _ in range(3):
        clock.sleep(1.1)
        p.tick()
    assert p.state == "parked" and p.reparks == 1 and io.awake == [True, True] + [False] * 6
    assert any("parked again" in x for x in logs)


def test_single_high_reading_is_not_a_wakeup(tmp_path):
    p, io, _, clock = make(tmp_path)
    p.attach()
    n = len(io.msgs)
    io.io_noise = 6.0
    clock.sleep(1.1)
    p.tick()
    io.io_noise = 0.0
    clock.sleep(1.1)
    p.tick()
    assert len(io.msgs) == n and p.reparks == 0


def test_repeated_wakeups_give_up_with_all_awake(tmp_path):
    p, io, logs, clock = make(tmp_path)
    p.attach()
    for _ in range(gddr.MAX_REPARKS + 2):
        io.foreign_power_message()
        for _ in range(2):
            clock.sleep(1.1)
            p.tick()
    assert p.state == "off" and all(io.awake) and "woken" in p.why


def test_instance_turning_untrained_falls_back(tmp_path):
    p, io, _, clock = make(tmp_path)
    p.attach()
    io.status |= 1 << (2 * 4 + 1)   # error bit of instance 4
    clock.sleep(1.1)
    p.tick()
    assert p.state == "off" and all(io.awake)


# ------------------------------------------------------------------------------------------------ wake on every exit
class FakeLib:
    def __init__(self, io):
        self.io, self.calls = io, []

    def pb_close(self):
        self.calls.append(("close", list(self.io.awake)))
        self.io.open = False
        return 0


class FakeDev:
    def __init__(self, io):
        self.lib = FakeLib(io)


def attached(tmp_path):
    clock = Clock()
    io = FakeIo(clock)
    dev = FakeDev(io)
    logs = []
    orig = gddr.Parker.__init__

    def init(self, io_, plan_, log, clock_=None, sleep=None):
        orig(self, io_, plan_, log, clock=clock, sleep=clock.sleep)

    gddr.Parker.__init__ = init
    try:
        p = gddr.attach_device(dev, gddr.Plan(2, True), logs.append, io=io)
    finally:
        gddr.Parker.__init__ = orig
    return p, io, dev, logs


def test_close_wakes_every_instance_first(tmp_path):
    p, io, dev, logs = attached(tmp_path)
    assert p.state == "parked"
    dev.lib.pb_close()
    assert dev.lib.calls == [("close", [True] * 8)]
    assert any("wake-up before close: awake" in x for x in logs)


def test_hang_and_interpreter_exit_wake(tmp_path):
    for reason in ("hang exit", "process exit"):
        p, io, dev, logs = attached(tmp_path)
        gddr.on_exit(reason)
        assert all(io.awake) and not p.parked and any(f"wake-up before {reason}" in x for x in logs)
        dev.lib.pb_close()                     # a later close has nothing left to wake
        assert dev.lib.calls[-1] == ("close", [True] * 8)


def test_wake_with_device_already_closed_reports_it(tmp_path):
    p, io, dev, logs = attached(tmp_path)
    io.open = False
    assert p.wake_all("close") is False and any("next start wakes them" in x for x in logs)


def test_next_start_wakes_instances_left_parked(tmp_path):
    # a process that died parked: the instances stay powered down until a power message or the next start wakes them
    p, io, logs, _ = make(tmp_path)
    io.awake = [True, True] + [False] * 6
    p.attach()
    assert p.found_parked and p.state == "parked"
    assert io.msgs[:6] == [(i, gddr.OP_UP) for i in range(2, 8)]
    assert any("were parked at the start" in x for x in logs)


def test_failed_wake_is_reported(tmp_path):
    p, io, dev, logs = attached(tmp_path)
    io.busy.add(7)
    assert p.wake_all("close") is False
    assert any("FAILED" in x and "instance 7" in x for x in logs)
    assert p.parked == [7]


def test_wake_after_a_board_reset_sends_nothing_to_a_reinitialising_instance(tmp_path):
    # the board was reset under the running miner (over-voltage reaction): controllers re-initialise, all awake
    p, io, dev, logs = attached(tmp_path)
    io.awake = [True] * 8
    io.init = [gddr.INIT_FINISHED] * 5 + [0, 0, 0]
    n = len(io.msgs)
    assert p.wake_all("close") is False
    assert io.msgs[n:] == [(i, gddr.OP_UP) for i in (2, 3, 4)]   # only to instances that report their init finished
    assert p.parked == [5, 6, 7] and any("FAILED" in x and "instance 5: initialisation status 0x0" in x for x in logs)


def test_off_stand_in_is_inert():
    o = gddr._Off()
    o.tick()
    assert o.summary() is None and o.describe() == "" and o.parked == []


def test_transient_read_stalls_do_not_end_parking(tmp_path):
    """The driver gives up on a slow read while the link is busy: a few failed reads are retried, parking stays."""
    p, io, logs, clock = make(tmp_path)
    p.attach()
    orig, n = io.rd32, [0]

    def flaky(x, y, addr):
        n[0] += 1
        return None if n[0] % 3 else orig(x, y, addr)

    io.rd32 = flaky
    io.foreign_power_message()
    for _ in range(3):
        clock.sleep(1.1)
        p.tick()
    assert p.state == "parked" and p.reparks == 1


def test_persistent_read_failures_end_parking_after_three_checks(tmp_path):
    p, io, logs, clock = make(tmp_path)
    p.attach()
    orig = io.tel
    io.tel = lambda tag: None if tag == gddr.TAG_IO["east"] else orig(tag)
    for k in range(gddr.READ_FAILS):
        assert p.state == "parked"
        clock.sleep(1.1)
        p.tick()
    io.tel = orig
    assert p.state == "off" and all(io.awake) and "in 3 checks in a row" in p.why
