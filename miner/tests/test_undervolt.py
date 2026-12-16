"""Under-volting guard rails, tested without a device: a fake driver that models the firmware's messages and the
regulator, a fake offline miner for the profile search, and the supervisor's policy with a fake tool and fake sysfs.

Run from the repository root: .venv/bin/python -m pytest -q miner/tests/test_undervolt.py
"""

import argparse
import json
import os
import signal
import stat
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.dirname(HERE), "py")
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PY)
# No test may reach a real device: the device directory does not exist, and the reset command is a no-op.
os.environ["PEARL_DEV_DIR"] = "/nonexistent/tensix-pearl-miner-tests"
os.environ["PEARL_PROC_DIR"] = "/nonexistent/tensix-pearl-miner-tests-proc"   # nor depend on the host's processes
os.environ["PEARL_SYSFS"] = "/nonexistent/tensix-pearl-miner-tests-sys"       # nor read the host's chips
os.environ["PEARL_UNDERVOLT_RESET_CMD"] = "true {chips}"
os.environ.pop("PEARL_TT_SMI", None)

import undervolt as uv  # noqa: E402

CURVE = ((800, 690), (850, 693), (900, 697), (950, 702), (1000, 709), (1100, 725), (1200, 767), (1350, 808))


class FakeDriver:
    """The firmware as far as the tool sees it: curve, regulator, host fmax, FORCE_VDD, telemetry, device holders."""

    def __init__(self, chip=1, card="p300c", fw="19.15.0.0"):
        self.chip, self.card, self.fw = chip, card, fw
        self.vreg, self.vcorem, self.forced, self.pin = 700, 850, 0, None
        self.aiclk, self.cur, self.temp, self.trips, self.hb = 800, 16.0, 40.0, 0, 1000
        self.held, self.sent, self.resets = {}, [], 0
        self.silent = False        # messages go unanswered
        self.write_as = None       # the regulator takes this instead of the written value (a corrupted write)
        self.curve_noise = 0       # second identical query answers differently (a corrupted read)
        self.rb_shift = 0          # this chip's hwmon reading sits this many mV off the usual load line
        self.reset_ok, self.reset_rc = True, 0   # whether a reset takes effect, and what the reset command returns
        self.tel_fail = False      # telemetry unreadable (the board left the bus)
        self.freeze_hb = False     # telemetry stops updating
        self.tel_hook = None       # called on every telemetry read (to change the chip at a chosen moment)
        self.msg_fail = ()         # message codes that go unanswered

    def pair(self):
        return [self.chip // 2 * 2, self.chip // 2 * 2 + 1]

    def check_driver(self):
        pass

    def card_type(self):
        return self.card

    def fw_version(self):
        return self.fw

    def serial(self):
        return "0000012345678ABE"

    def asic_id(self):
        return f"0123456789ABCDE{self.chip}"

    def telemetry(self):
        if self.tel_hook:
            self.tel_hook(self)
        if self.tel_fail:
            raise uv.BoardGone("chip 1: driver telemetry unreadable (fake)")
        if not self.freeze_hb:
            self.hb += 1
        return dict(aiclk=self.aiclk, power_w=self.cur * 0.7, cur_a=self.cur, vcore_mv=round(self.vreg + 20.5 - 0.199 * self.cur) + self.rb_shift,
                    temp_c=self.temp, trips=self.trips, heartbeat=self.hb)

    def holders(self):
        return dict(self.held)

    def curve(self, f):
        for (f0, v0), (f1, v1) in zip(CURVE, CURVE[1:]):
            if f0 <= f <= f1:
                return int(v0 + (v1 - v0) * (f - f0) / (f1 - f0))
        raise AssertionError(f)

    def msg(self, code, *w, timeout=3.0):
        self.sent.append((code,) + tuple(w))
        if self.silent or code in self.msg_fail:
            raise uv.Unhealthy(f"message 0x{code:02x}: no answer in {timeout} s")
        if code == uv.MSG_GET_VOLTAGE_CURVE_FROM_FREQ:
            v = self.curve(w[0]) + self.curve_noise * (len([s for s in self.sent if s == (code,) + tuple(w)]) % 2)
            return (0, v, 0, 0, 0, 0, 0, 0)
        if code == uv.MSG_GET_FREQ_CURVE_FROM_VOLTAGE:
            return (0, 930, 0, 0, 0, 0, 0, 0)
        if code == uv.MSG_GET_AICLK:
            return (0, self.aiclk, 2, 0, 0, 0, 0, 0)
        if code == uv.MSG_GET_VOLTAGE:
            return (0, {uv.VCORE_ADDR: self.vreg + 13, uv.VCOREM_ADDR: self.vcorem + 20}[w[0]], 0, 0, 0, 0, 0, 0)
        if code == uv.MSG_SET_VOLTAGE:
            if w[0] == uv.VCORE_ADDR:
                self.vreg = self.write_as or w[1]
            else:
                self.vcorem = w[1]
        elif code == uv.MSG_SET_ASIC_HOST_FMAX:
            self.pin = None if w[1] else w[0]
        elif code == uv.MSG_FORCE_VDD:
            self.forced = w[0]
        else:
            raise AssertionError(f"unexpected message 0x{code:02x}")
        return (0,) * 8

    def reset_cmd(self):
        return ["tt-smi", "-r", "0,1", "--no_reinit"]

    def reset_board(self):
        self.resets += 1
        if self.reset_ok:
            self.vreg, self.forced, self.pin, self.hb, self.tel_fail, self.freeze_hb, self.write_as = 700, 0, None, 5, False, False, None
        return self.reset_rc

    def writes(self):
        return [s for s in self.sent if s[0] == uv.MSG_SET_VOLTAGE]


FLOOR_MHZ = 939   # highest clock of CURVE with an integer value of at most 700


def ago(s):
    """A record stamp s seconds old (this boot, monotonic clock)."""
    return dict(uv.stamp(), mono=time.monotonic() - s)


@pytest.fixture
def rig(tmp_path):
    drv = FakeDriver()
    log = []
    u = uv.Undervolt(drv, uv.Store(drv, str(tmp_path / "cfg")), log=log.append, sleep=lambda s: None)
    u.log_lines = log
    return drv, u


def fresh(drv, tmp_path, **kw):
    return uv.Undervolt(drv, uv.Store(drv, str(tmp_path / "cfg")), log=lambda m: None, sleep=lambda s: None, **kw)


# ----------------------------------------------------------------------------------------------------- the write rules
def test_apply_steps_down_one_message_per_step(rig):
    drv, u = rig
    r = u.apply(675, "pin")
    assert drv.writes() == [(uv.MSG_SET_VOLTAGE, uv.VCORE_ADDR, v) for v in (695, 690, 685, 680, 675)]
    assert drv.vreg == 675 and drv.vcorem == 850 and drv.forced == 0
    assert r["pin_mhz"] == FLOOR_MHZ == drv.pin and r["set_mv"] == 675 and r["mode"] == "pin"
    codes = [s[0] for s in drv.sent]
    assert codes.index(uv.MSG_SET_ASIC_HOST_FMAX) < codes.index(uv.MSG_SET_VOLTAGE)   # clock limit first, voltage second
    assert 0x33 not in codes                                                          # FORCE_AICLK is never sent
    st = u.store.state()
    assert st["set_mv"] == 675 and st["mode"] == "pin" and st["pin_mhz"] == FLOOR_MHZ


def test_health_check_precedes_every_write(rig):
    drv, u = rig
    u.apply(690, "pin")
    for i, s in enumerate(drv.sent):
        if s[0] == uv.MSG_SET_VOLTAGE:
            assert [x[0] for x in drv.sent[i - 3:i]] == [uv.MSG_GET_VOLTAGE_CURVE_FROM_FREQ] * 2 + [uv.MSG_GET_FREQ_CURVE_FROM_VOLTAGE]


def test_force_mode_fixes_the_firmware_target_first(rig):
    drv, u = rig
    r = u.apply(670, "force")
    codes = [s[0] for s in drv.sent]
    assert (uv.MSG_FORCE_VDD, 700) in drv.sent and codes.index(uv.MSG_FORCE_VDD) < codes.index(uv.MSG_SET_VOLTAGE)
    assert drv.forced == 700 and drv.pin == FLOOR_MHZ + uv.FORCE_PIN_OFFSET == r["pin_mhz"] and drv.vreg == 670
    assert u.store.state()["force_acked"] is True and u.store.state()["pin_acked"] is True


@pytest.mark.parametrize("mv", [701, 705, 750, 2300])
def test_no_value_above_700_is_ever_written(rig, mv):
    drv, u = rig
    u.current_set()
    with pytest.raises(uv.Refused):
        u.write_step(mv)
    with pytest.raises(uv.Refused):
        u.apply(mv, "pin")
    assert not drv.writes()


def test_floor_default_and_expert(rig, tmp_path):
    drv, u = rig
    with pytest.raises(uv.Refused):
        u.apply(665, "pin")
    assert not drv.writes()
    u.apply(670, "pin")
    with pytest.raises(uv.Refused):
        u.write_step(665)                       # one more step would leave the default floor
    assert min(w[2] for w in drv.writes()) == 670
    e = fresh(drv, tmp_path, floor=650)
    e.apply(650, "pin")
    assert drv.vreg == 650
    with pytest.raises(uv.Refused):
        e.write_step(645)
    with pytest.raises(uv.Refused):
        fresh(drv, tmp_path, floor=645)         # nothing below 650 in this tool


def test_no_write_from_a_state_below_the_floor(rig, tmp_path):
    drv, u = rig
    fresh(drv, tmp_path, floor=650).apply(660, "pin")
    n = len(drv.writes())
    d = fresh(drv, tmp_path)                     # default floor 670 again
    d.current_set()
    with pytest.raises(uv.Refused):
        d.write_step(665)
    assert len(drv.writes()) == n
    d.restore()                                  # restore may climb out of it
    assert drv.vreg == 700


@pytest.mark.parametrize("mv", [700, 690, 685, 710])
def test_step_size(rig, mv):
    drv, u = rig
    u.current_set()                              # at 700
    with pytest.raises(uv.Refused):
        u.write_step(mv)
    assert not drv.writes()


def test_non_integer_value_refused(rig):
    drv, u = rig
    u.current_set()
    for bad in (695.0, "695", True, None):
        with pytest.raises(uv.Refused):
            u.write_step(bad)
    assert not drv.writes()


def test_no_write_while_a_miner_holds_the_chip(rig):
    drv, u = rig
    drv.held = {4242: "python miner/py/pool_miner.py --logdir chip1"}
    with pytest.raises(uv.Refused):
        u.apply(695, "pin")
    drv.held = {}
    u.apply(695, "pin")
    drv.held = {4242: "python miner/py/pool_miner.py"}
    with pytest.raises(uv.Refused):
        u.write_step(690)
    with pytest.raises(uv.Refused):
        u.restore()
    assert drv.writes() == [(uv.MSG_SET_VOLTAGE, uv.VCORE_ADDR, 695)] and drv.pin == FLOOR_MHZ


@pytest.mark.parametrize("aiclk,cur", [(931, 16.0), (800, 120.0)])
def test_no_write_unless_idle(rig, aiclk, cur):
    drv, u = rig
    u.apply(695, "pin")
    drv.aiclk, drv.cur = aiclk, cur
    with pytest.raises(uv.Refused):
        u.write_step(690)
    assert len(drv.writes()) == 1


def test_no_write_after_a_failed_health_check(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.curve_noise = 7                          # two identical queries disagree
    with pytest.raises(uv.Unhealthy):
        u.write_step(690)
    drv.curve_noise = 0
    with pytest.raises(uv.Unhealthy):            # latched: this object sends nothing more
        u.write_step(690)
    assert len(drv.writes()) == 1


def test_silent_message_path_stops_everything(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.silent = True
    n = len(drv.sent)
    with pytest.raises(uv.Unhealthy):
        u.write_step(690)
    assert len(drv.sent) == n + 1                # one unanswered message, no retry
    with pytest.raises(uv.Unhealthy):
        u.curve(900)
    assert len(drv.sent) == n + 1


def test_readback_above_760_resets_the_board_at_once(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.write_as = 1714                          # one flipped high bit of 690
    with pytest.raises(uv.Overvolt):
        u.write_step(690)
    assert drv.resets == 1 and u.store.state() is None and u.set_mv is None
    assert len(drv.writes()) == 2                # nothing was written after the bad reading


def test_readback_that_does_not_follow_stops_without_reset(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.write_as = 730                           # wrong, but below the reset threshold
    with pytest.raises(uv.Unhealthy) as e:
        u.write_step(690)
    assert drv.resets == 0 and "tt-smi -r 0,1 --no_reinit" in str(e.value)
    with pytest.raises(uv.Unhealthy):
        u.write_step(685)
    assert len(drv.writes()) == 2


def test_memory_rail_is_never_written(rig):
    drv, u = rig
    u.apply(670, "force")
    u.restore()
    u.status()
    assert all(s[1] == uv.VCORE_ADDR for s in drv.writes()) and drv.vcorem == 850


# ---------------------------------------------------------------------------------------------------- restore, state
def test_restore_returns_to_defaults(rig):
    drv, u = rig
    u.apply(675, "force")
    n = len(drv.writes())
    r = u.restore()
    assert [w[2] for w in drv.writes()[n:]] == [680, 685, 690, 695, 700]
    assert drv.vreg == 700 and drv.forced == 0 and drv.pin is None and u.store.state() is None and r["restored"]
    codes = [s[0] for s in drv.sent]
    assert codes[-2:] == [uv.MSG_FORCE_VDD, uv.MSG_SET_ASIC_HOST_FMAX]   # voltage first, FORCE_VDD 0, the pin last


def test_restore_with_unhealthy_messages_names_the_reset(rig):
    drv, u = rig
    u.apply(675, "pin")
    drv.silent = True
    with pytest.raises(uv.Unhealthy) as e:
        u.restore()
    assert "only a board reset restores the defaults" in str(e.value) and "tt-smi -r 0,1 --no_reinit" in str(e.value)
    assert drv.vreg == 675


def test_restore_without_a_record_uses_the_readback(rig, tmp_path):
    drv, u = rig
    u.apply(680, "pin")
    u.store.clear_state()
    r = fresh(drv, tmp_path)
    with pytest.raises(uv.Refused):
        r.apply(675, "pin")                      # unknown state: nothing but restore
    r = fresh(drv, tmp_path)
    r.restore()
    assert drv.vreg == 700 and drv.pin is None


def test_chip_reset_drops_the_recorded_state(rig, tmp_path):
    drv, u = rig
    u.apply(675, "pin")
    drv.reset_board()                            # heartbeat restarts, voltage back at the default
    n = fresh(drv, tmp_path)
    assert n.status()["applied_stale"] and n.store.state() is not None   # status reports it and changes nothing
    assert n.current_set() is None and n.store.state() is None and n.set_mv == 700
    n.apply(695, "pin")
    assert drv.writes()[-1][2] == 695 and drv.pin == FLOOR_MHZ


def test_reapply_continues_from_the_recorded_value(rig, tmp_path):
    drv, u = rig
    u.apply(685, "pin")
    n = fresh(drv, tmp_path)
    n.apply(675, "pin")
    assert [w[2] for w in drv.writes()] == [695, 690, 685, 680, 675]
    with pytest.raises(uv.Refused):
        fresh(drv, tmp_path).apply(675, "force")  # another mode: restore first


def test_no_message_while_mining_below_670(rig, tmp_path):
    drv, u = rig
    fresh(drv, tmp_path, floor=650).apply(660, "force")
    drv.held, drv.aiclk, drv.cur = {7: "pool_miner.py"}, 1000, 190.0
    n = len(drv.sent)
    s = fresh(drv, tmp_path)
    out = s.status()
    assert len(drv.sent) == n and "none sent" in out["messages"] and out["telemetry"]["aiclk"] == 1000
    with pytest.raises(uv.Refused):
        s.curve(900)
    assert len(drv.sent) == n


def test_status_reads_only(rig):
    drv, u = rig
    s = u.status()
    assert s["floor_mhz"] == FLOOR_MHZ and s["curve_mv"][900] == 697 and s["regulator_mv"]["vcorem"] == 870 and s["applied"] is None
    assert not [x for x in drv.sent if x[0] not in uv.READ_MSGS]
    u.apply(690, "pin")
    drv.held, drv.aiclk, drv.cur = {7: "pool_miner.py"}, 931, 185.0
    s = uv.Undervolt(drv, uv.Store(drv, u.store.dir), log=lambda m: None, sleep=lambda s: None).status()
    assert s["applied"]["set_mv"] == 690 and "regulator_mv" not in s and "curve_mv" in s   # no regulator message to a held chip
    assert s["floor_mhz"] == FLOOR_MHZ and "messages" not in s                              # ... and the rest of the read-out is complete


# -------------------------------------------------------------------------------------------------------- board gate
@pytest.mark.parametrize("card,fw", [("p150a", "19.15.0.0"), ("p150b", "19.15.0.0"), ("p300c", "19.16.0.0"), ("p300c", "18.12.0.0")])
def test_untested_board_or_firmware_needs_the_flag(tmp_path, card, fw):
    drv = FakeDriver(card=card, fw=fw)
    u = fresh(drv, tmp_path)
    with pytest.raises(uv.Refused) as e:
        u.apply(695, "pin")
    assert "untested" in str(e.value) and "--board-untested" in str(e.value) and not drv.sent
    with pytest.raises(uv.Refused):
        uv.Profiler(fresh(drv, tmp_path), None, str(tmp_path / "log")).run()
    assert not drv.sent
    log = []
    u = uv.Undervolt(drv, uv.Store(drv, str(tmp_path / "cfg")), untested=True, log=log.append, sleep=lambda s: None)
    u.apply(695, "pin")
    assert drv.vreg == 695 and any("untested" in x for x in log)


# ----------------------------------------------------------------------------------------------------- profile files
def good_profile(drv, **kw):
    return dict(dict(version=1, serial=drv.serial(), asic_id=drv.asic_id(), card_type=drv.card, fw_version=drv.fw, date="2026-12-15T00:00:00Z",
                     mode="pin", pin_mhz=FLOOR_MHZ, floor_mhz=FLOOR_MHZ, chosen_mv=680, lowest_clean_mv=670), **kw)


def test_profile_file_is_keyed_by_serial_and_asic_id(tmp_path):
    a, b = FakeDriver(chip=0), FakeDriver(chip=1)
    sa, sb = uv.Store(a, str(tmp_path)), uv.Store(b, str(tmp_path))
    assert sa.profile_path != sb.profile_path and os.path.basename(sb.profile_path) == "0000012345678ABE-0123456789ABCDE1.json"
    sb.save_profile(good_profile(b))
    assert sb.profile()["chosen_mv"] == 680
    with pytest.raises(uv.NoProfile):
        sa.profile()
    os.replace(sb.profile_path, sa.profile_path)          # a file copied from another chip
    with pytest.raises(uv.NoProfile) as e:
        sa.profile()
    assert "another chip" in str(e.value)


@pytest.mark.parametrize("change,word", [(dict(chosen_mv=665), "outside"), (dict(chosen_mv=705), "outside"), (dict(chosen_mv=None), "no operating point"),
                                         (dict(chosen_mv=680.5), "no operating point"), (dict(mode="watch"), "no operating point"),
                                         (dict(fw_version="19.14.0.0"), "run the profile again"), (dict(card_type="p150a"), "run the profile again"),
                                         (dict(disabled="2 thermal-trip events"), "disabled")])
def test_profile_file_checks(tmp_path, change, word):
    drv = FakeDriver()
    st = uv.Store(drv, str(tmp_path))
    st.save_profile(good_profile(drv, **change))
    with pytest.raises(uv.NoProfile) as e:
        st.profile()
    assert word in str(e.value)


def test_broken_profile_file_is_no_profile(tmp_path):
    drv = FakeDriver()
    st = uv.Store(drv, str(tmp_path))
    os.makedirs(tmp_path, exist_ok=True)
    open(st.profile_path, "w").write("{not json")
    with pytest.raises(uv.NoProfile):
        st.profile()


def test_config_dir_is_outside_the_repository(monkeypatch, tmp_path):
    monkeypatch.delenv("PEARL_CONFIG_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert uv.config_dir() == str(tmp_path / "tensix-pearl-miner" / "undervolt")
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "x"))
    assert uv.config_dir() == str(tmp_path / "x" / "undervolt")
    monkeypatch.delenv("PEARL_CONFIG_DIR")
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert not os.path.abspath(uv.config_dir()).startswith(ROOT + os.sep)


def test_voltage_events_raise_the_point_then_disable(tmp_path):
    drv = FakeDriver()
    st = uv.Store(drv, str(tmp_path))
    st.save_profile(good_profile(drv))                                   # 680 mV
    r = st.record_voltage_event(dict(set_mv=680), 10)
    assert r == dict(events=1, raised_mv=10, chosen_mv=690, disabled="") and st.profile()["chosen_mv"] == 690
    assert st.raw_profile()["chosen_mv_profiled"] == 680
    r = st.record_voltage_event(dict(set_mv=690), 10)                    # first event at the raised value: kept
    assert r["chosen_mv"] == 690 and not r["disabled"] and st.profile()["chosen_mv"] == 690
    r = st.record_voltage_event(dict(set_mv=690), 10)                    # second at the raised value: disabled
    assert r["events"] == 3 and "2 trip events" in r["disabled"]
    with pytest.raises(uv.NoProfile) as e:
        st.profile()
    assert "disabled" in str(e.value)
    hi = uv.Store(FakeDriver(chip=2), str(tmp_path))                     # a point that a raise takes to the firmware floor
    hi.save_profile(good_profile(hi.drv, chosen_mv=695))
    assert "nothing left" in hi.record_voltage_event(dict(set_mv=695), 10)["disabled"]
    top = uv.Store(FakeDriver(chip=3), str(tmp_path))                    # raised to exactly 700 mV: nothing left either
    top.save_profile(good_profile(top.drv, chosen_mv=690))
    assert "nothing left" in top.record_voltage_event(dict(set_mv=690), 10)["disabled"]
    st2 = uv.Store(FakeDriver(chip=0), str(tmp_path))                    # a chip without a profile still gets its events recorded
    r = st2.record_voltage_event(dict(set_mv=675), 5)
    assert r["events"] == 1 and r["raised_mv"] == 5 and st2.raw_profile()["chosen_mv"] is None


@pytest.mark.parametrize("lowest,margin,want", [(670, 10, 680), (665, 10, 675), (650, 10, 675), (660, 5, 675), (680, 10, 690), (690, 10, None),
                                                (700, 10, None), (None, 10, None), (670, 5, 675), (670, 0, 675), (685, 0, 685)])
def test_operating_point_rule(lowest, margin, want):
    assert uv.choose_point(lowest, margin) == want


# ---------------------------------------------------------------------------------------------------- profile search
class FakeProc:
    def __init__(self, runner, stop):
        self.r, self.stop, self.n, self.returncode = runner, stop, 0, None

    def poll(self):
        r, d = self.r, self.r.drv
        if self.returncode is not None:
            return self.returncode
        self.n += 1
        fail = r.kind if r.fail_at is not None and d.vreg <= r.fail_at else None
        if fail == "trip" and self.n == 3:
            d.trips += 1
        if fail == "silent" and self.n == 3:
            d.silent = True
        if self.n >= 8 or os.path.exists(self.stop):
            r.stopped_early = self.n < 8
            d.held, d.aiclk, d.cur, d.silent = {}, 800, 16.0, False     # the miner closed: messages answer again
            self.returncode = 124 if fail == "hang" else 0
        return self.returncode


class FakeRunner:
    """Stands in for the offline miner: fails in a chosen way at and below a chosen set value."""

    def __init__(self, drv, fail_at=None, kind=None):
        self.drv, self.fail_at, self.kind, self.ran, self.stopped_early = drv, fail_at, kind, [], False
        self.below_pin = 4   # MHz below the host fmax while mining

    def failing(self, kind):
        return self.kind == kind and self.fail_at is not None and self.drv.vreg <= self.fail_at

    def golden(self, logdir, m, panels, nonces):
        assert not self.drv.held and self.drv.pin is not None      # golden mode runs at the pinned clock
        self.ran.append(("golden", self.drv.vreg, m))
        if self.failing("golden_hang"):
            return dict(rc=124, ok=0, bad=0, bad_tiles=0, nonces=nonces)
        bad = 1 if self.failing("tile") else 0
        return dict(rc=1 if bad else 0, ok=nonces - bad, bad=bad, bad_tiles=82 * bad, nonces=nonces)

    def mine_start(self, logdir, minutes, check_every, stop_file):
        self.ran.append(("mine", self.drv.vreg, minutes))
        self.drv.held, self.drv.aiclk, self.drv.cur = {99: "miner.py"}, self.drv.pin - self.below_pin, 185.0
        return FakeProc(self, stop_file)

    def mine_result(self, logdir):
        bad = 1 if self.failing("check") else 0
        return dict(finished=True, tmacs=100.0, wall0=0, wall_s=300, shares=100, shares_ok=100, checks=60, checks_ok=60 - bad,
                    controls_accepted=0, exact=not bad)


def run_profile(tmp_path, fail_at=None, kind=None, **kw):
    drv = FakeDriver()
    u = fresh(drv, tmp_path, **({"floor": kw.pop("floor")} if "floor" in kw else {}))
    runner = FakeRunner(drv, fail_at, kind)
    clock = iter(range(0, 10 ** 9, 30))
    p = uv.Profiler(u, runner, str(tmp_path / "log"), clock=lambda: next(clock), **kw).run()
    return drv, u, runner, p


def test_profile_clean_to_the_floor(tmp_path):
    drv, u, runner, p = run_profile(tmp_path)
    assert [s["set_mv"] for s in p["steps"]] == [700, 695, 690, 685, 680, 675, 670] and all(s["clean"] for s in p["steps"])
    assert p["lowest_clean_mv"] == 670 and p["chosen_mv"] == 680 and p["mode"] == "pin" and p["pin_mhz"] == FLOOR_MHZ
    assert drv.vreg == 700 and drv.pin is None and u.store.state() is None            # defaults restored at the end
    f = u.store.profile()
    assert f["chosen_mv"] == 680 and f["fw_version"] == "19.15.0.0" and f["card_type"] == "p300c" and f["curve_mv"]["900"] == 697
    assert f["serial"] == drv.serial() and f["date"] and f["temp_idle_c"] == 40.0 and f["trips_before"] == f["trips_after"] == 0
    assert [r for r in runner.ran if r[0] == "golden" and r[1] == 675] == [("golden", 675, 256), ("golden", 675, 512)]
    assert all(w[2] >= 670 for w in drv.writes())
    assert "lowers power, not rate" in f["rate_note"]                                  # the fake chip runs at the host fmax at 700 mV
    assert (uv.MSG_GET_VOLTAGE_CURVE_FROM_FREQ, 900) in drv.sent


@pytest.mark.parametrize("kind,word,stopped", [("tile", "golden mode", False), ("check", "not exact", False), ("trip", "thermal-trip count", True),
                                               ("silent", "message path", True)])
def test_profile_stops_at_the_first_failure(tmp_path, kind, word, stopped):
    drv, u, runner, p = run_profile(tmp_path, fail_at=680, kind=kind)
    assert [s["set_mv"] for s in p["steps"]] == [700, 695, 690, 685, 680] and not p["steps"][-1]["clean"]
    assert word in p["steps"][-1]["why"] and p["first_failure"]["set_mv"] == 680
    assert p["lowest_clean_mv"] == 685 and p["chosen_mv"] == 695 and min(w[2] for w in drv.writes()) == 680
    assert runner.stopped_early == stopped                                             # the miner is stopped cleanly, not killed
    assert drv.vreg == 700 and drv.pin is None and not p["hang"]


@pytest.mark.parametrize("kind", ["hang", "golden_hang"])
def test_profile_hang_asks_for_a_reset_and_sends_nothing_more(tmp_path, kind):
    drv, u, runner, p = run_profile(tmp_path, fail_at=685, kind=kind)
    assert p["hang"] and "reset the board" in p["stuck"] and "tt-smi -r 0,1 --no_reinit" in p["stuck"]
    assert p["lowest_clean_mv"] == 690 and p["chosen_mv"] is None and drv.vreg == 685   # left as it is: the reset restores it
    assert drv.sent[-1][0] in (uv.MSG_SET_VOLTAGE, uv.MSG_GET_VOLTAGE_CURVE_FROM_FREQ)


def test_profile_failing_at_once_gives_no_point(tmp_path):
    drv, u, runner, p = run_profile(tmp_path, fail_at=700, kind="tile")
    assert p["lowest_clean_mv"] is None and p["chosen_mv"] is None and [w[2] for w in drv.writes()] == [700]   # only the starting state
    with pytest.raises(uv.NoProfile):
        u.store.profile()


def test_profile_notes_when_pin_mode_can_gain_rate(tmp_path):
    drv = FakeDriver()
    runner = FakeRunner(drv)
    runner.below_pin = 60                                # power-limited well below the host fmax at 700 mV
    clock = iter(range(0, 10 ** 9, 30))
    p = uv.Profiler(fresh(drv, tmp_path), runner, str(tmp_path / "log"), clock=lambda: next(clock)).run()
    assert p["rate_note"] == "" and p["chosen_mv"] == 680


def test_profile_quick_verifies_685_only(tmp_path):
    drv, u, runner, p = run_profile(tmp_path, quick=True, minutes=20)
    assert [s["set_mv"] for s in p["steps"]] == [685] and p["chosen_mv"] == 685 and p["quick"] and p["margin_mv"] == 0
    assert [r for r in runner.ran if r[0] == "mine"] == [("mine", 685, 20)]
    assert [w[2] for w in drv.writes()] == [700, 695, 690, 685, 690, 695, 700]   # steps down without mining, then back
    drv, u, runner, p = run_profile(tmp_path / "b", quick=True, fail_at=685, kind="check")
    assert p["chosen_mv"] is None
    drv, u, runner, p = run_profile(tmp_path / "c", quick=True, quick_mv=675)
    assert [s["set_mv"] for s in p["steps"]] == [675] and p["chosen_mv"] == 675
    for bad in (670, 672, 700):   # below the lowest operating point, not a step, or no point at all
        with pytest.raises(uv.Permanent):
            run_profile(tmp_path / f"d{bad}", quick=True, quick_mv=bad)


def test_profile_sends_no_message_while_mining_below_670(tmp_path):
    drv, u, runner, p = run_profile(tmp_path, floor=660)
    assert [s["set_mv"] for s in p["steps"]][-2:] == [665, 660] and p["chosen_mv"] == 675   # 660 + 10 would be below 675
    i = drv.sent.index((uv.MSG_SET_VOLTAGE, uv.VCORE_ADDR, 665))
    j = drv.sent.index((uv.MSG_SET_VOLTAGE, uv.VCORE_ADDR, 660))
    # between the write of 665 and the health check before the next write (the chip is closed again by then): nothing
    assert drv.sent[i + 1:j] == [(uv.MSG_GET_VOLTAGE_CURVE_FROM_FREQ, 900)] * 2 + [(uv.MSG_GET_FREQ_CURVE_FROM_VOLTAGE, 700)]


def test_profile_refuses_a_chip_that_is_not_at_defaults(tmp_path):
    drv = FakeDriver()
    fresh(drv, tmp_path).apply(690, "pin")
    with pytest.raises(uv.Refused):
        uv.Profiler(fresh(drv, tmp_path), FakeRunner(drv), str(tmp_path / "log")).run()


def test_mine_verdict_reads_the_miner_logs(tmp_path):
    d = str(tmp_path)

    def put(name, recs):
        open(os.path.join(d, name), "w").write("".join(json.dumps(r) + "\n" for r in recs))
    put("mine.jsonl", [dict(kind="summary", eff_hs_all=102.3e12, wall0=1.0, wall_s=300.0)])
    put("shares.jsonl", [dict(kind="share", ok=True, golden_hash_equal=True, ctrl_wrong_nonce_ok=False)] * 3)
    put("checks.jsonl", [dict(kind="check", sets_equal=True, hashes_equal=True, bias_ok=True)] * 2)
    v = uv.mine_verdict(d)
    assert v["exact"] and v["tmacs"] == 102.3 and v["shares_ok"] == 3 and v["checks_ok"] == 2
    put("checks.jsonl", [dict(kind="check", sets_equal=False, hashes_equal=True)])
    assert not uv.mine_verdict(d)["exact"]
    put("checks.jsonl", [])
    assert not uv.mine_verdict(d)["exact"]                 # no check at all proves nothing
    put("checks.jsonl", [dict(kind="check", sets_equal=True, hashes_equal=True)])
    put("shares.jsonl", [dict(kind="share", ok=True, golden_hash_equal=True, ctrl_wrong_nonce_ok=True)])
    assert not uv.mine_verdict(d)["exact"]                 # a wrong-nonce control that verifies


# --------------------------------------------------------------------------------------------------------------- CLI
def test_cli_help_states_the_hazard():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "miner", "undervolt"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "no range check" in r.stdout and "risk is not zero" in r.stdout
    for sub in ("status", "apply", "restore", "profile"):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "miner", "undervolt"), sub, "--help"], capture_output=True, text=True)
        assert r.returncode == 0 and "--board-untested" in r.stdout


def fake_sysfs(tmp_path, card="p300c", fw="19.15.0.0", temp=60000, temp_max=90000):
    for i, slot in enumerate(["0000:01:00.0", "0000:02:00.0", "0000:41:00.0", "0000:42:00.0"]):
        d = tmp_path / f"tenstorrent!{i}"
        (d / "device" / "hwmon" / "hwmon0").mkdir(parents=True)
        (d / "device" / "uevent").write_text(f"PCI_SLOT_NAME={slot}\n")
        (d / "device" / "device").write_text("0xb140\n")
        for name, val in (("tt_card_type", card), ("tt_fw_bundle_ver", fw), ("tt_serial", f"0000012345678AB{i // 2}"), ("tt_asic_id", f"0123456789ABCDE{i}"),
                          ("tt_therm_trip_count", "0"), ("tt_aiclk", "800"), ("tt_heartbeat", "100")):
            (d / name).write_text(val + "\n")
        for name, val in (("temp1_input", temp), ("temp1_max", temp_max), ("in0_input", 718), ("curr1_input", 16000), ("power1_input", 11000000)):
            (d / "device" / "hwmon" / "hwmon0" / name).write_text(f"{val}\n")
    return str(tmp_path)


def test_cli_refuses_an_untested_board_before_any_message(tmp_path):
    env = dict(os.environ, PEARL_SYSFS=fake_sysfs(tmp_path / "sys", card="p150a"), PEARL_CONFIG_DIR=str(tmp_path / "cfg"), PEARL_ARCH="blackhole")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "miner", "undervolt"), "apply", "9", "--set", "695"], env=env, capture_output=True, text=True)
    assert r.returncode != 0
    r = subprocess.run([sys.executable, os.path.join(ROOT, "miner", "undervolt"), "apply", "1", "--set", "695"], env=env, capture_output=True, text=True)
    assert r.returncode == uv.RC_PERMANENT and "untested" in r.stdout and "Nothing else was tested" in r.stdout
    r = subprocess.run([sys.executable, os.path.join(ROOT, "miner", "undervolt"), "apply", "1", "--profile", "--json"], env=env, capture_output=True, text=True)
    assert r.returncode == uv.RC_NO_PROFILE and json.loads(r.stdout)["error"]
    env["PEARL_ARCH"] = "wormhole"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "miner", "undervolt"), "status", "1"], env=env, capture_output=True, text=True)
    assert r.returncode == uv.RC_PERMANENT and "Blackhole only" in r.stderr


@pytest.mark.parametrize("args,env,good,word", [(["--undervolt", "--accept-undervolt-risk"], {}, True, "under-volting: profile"),
                                                ([], {"PEARL_UNDERVOLT": "675", "PEARL_ACCEPT_UNDERVOLT_RISK": "1"}, True, "under-volting: 675"),
                                                ([], {}, True, None), ([], {"PEARL_UNDERVOLT": "660"}, False, "PEARL_UNDERVOLT"),
                                                ([], {"PEARL_UNDERVOLT": "705"}, False, "PEARL_UNDERVOLT"), ([], {"PEARL_UNDERVOLT": "on"}, False, "PEARL_UNDERVOLT")])
def test_mine_sh_undervolt_option(tmp_path, args, env, good, word):
    e = dict(os.environ, PEARL_ARCH="blackhole", PEARL_SYSFS=fake_sysfs(tmp_path / "sys"), TT_METAL_HOME=str(tmp_path), PEARL_LOGDIR=str(tmp_path / "logs"),
             PEARL_POOL_CONFIG=str(tmp_path / "cfg.json"), PEARL_CONFIG_DIR=str(tmp_path / "uvcfg"), **env)
    for v in ("PEARL_UNDERVOLT", "PEARL_ACCEPT_UNDERVOLT_RISK"):
        if v not in env:
            e.pop(v, None)
    (tmp_path / "tt_metal").mkdir()
    (tmp_path / "cfg.json").write_text('{"host": "pool.invalid", "port": 1, "worker": "w"}')
    r = subprocess.run([os.path.join(ROOT, "mine.sh"), "prl1pqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqen4g90", "--dry-run", "--skip-selfcheck"] + args,
                       env=e, capture_output=True, text=True)
    if not good:
        assert r.returncode == 2 and word in r.stderr
    elif word:
        assert r.returncode == 0 and word in r.stdout and "EXPERIMENTAL" in r.stdout and "PEARL_UNDERVOLT=" in r.stdout
    else:   # the default: asked once at a terminal; a dry run neither asks nor records
        assert r.returncode == 0 and "== under-volting: off (dry run: the first start at a terminal asks once)" in r.stdout
        assert "EXPERIMENTAL" not in r.stdout and not (tmp_path / "uvcfg").exists()


def test_mine_sh_undervolt_is_blackhole_only(tmp_path):
    for i in range(2):
        d = tmp_path / "sys" / f"tenstorrent!{i}" / "device"
        d.mkdir(parents=True)
        (d / "uevent").write_text(f"PCI_SLOT_NAME=0000:0{i + 1}:00.0\n")
        (tmp_path / "sys" / f"tenstorrent!{i}" / "tt_card_type").write_text("n300\n")
    e = dict(os.environ, PEARL_ARCH="wormhole", PEARL_SYSFS=str(tmp_path / "sys"), TT_METAL_HOME=str(tmp_path), PEARL_LOGDIR=str(tmp_path / "logs"))
    r = subprocess.run([os.path.join(ROOT, "mine.sh"), "prl1pqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqen4g90", "--dry-run", "--undervolt"],
                       env=e, capture_output=True, text=True)
    assert r.returncode == 2 and "Blackhole option" in r.stderr


# ------------------------------------------------------------------------------------------------ supervisor policy
TOOL = """#!/usr/bin/env python3
import json, os, sys
d = os.environ["FAKE_UV_DIR"]
open(os.path.join(d, "calls.log"), "a").write(" ".join(sys.argv[1:]) + "\\n")
cmd, chip = sys.argv[1], sys.argv[2]
try:
    rc = int(open(os.path.join(d, cmd + ".rc")).read())
except OSError:
    rc = 0
try:
    extra = json.load(open(os.path.join(d, cmd + ".json")))
except OSError:
    extra = {}
if os.path.exists(os.path.join(d, cmd + ".out")):
    print(open(os.path.join(d, cmd + ".out")).read())
elif rc:
    print("refused: fake failure", file=sys.stderr)
    print(json.dumps(dict(extra, error=True, rc=rc)))
elif cmd == "apply":
    print(json.dumps(dict(chip=int(chip), set_mv=680, mode="pin", pin_mhz=935, floor_mhz=935, readback_mv=698, origin="profile of test")))
else:
    print(json.dumps(dict(chip=int(chip), restored=True, readback_mv=718)))
sys.exit(rc)
"""
RUN_CHIP = """#!/bin/bash
# run_chip.sh CHIP LOGDIR --stop-file F ...: a miner that only waits for its stop file
mkdir -p "$2"; echo "$PEARL_UNDERVOLT_APPLIED" >> "$2/applied.txt"
[ -e "$2/EXIT_RC" ] && exit "$(cat "$2/EXIT_RC")"
while [ ! -e "$4" ]; do sleep 0.05; done
exit 0
"""


def script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


class Sup:
    """A supervisor on fake sysfs with a fake miner, a fake under-volt tool and a fake tt-smi."""

    def __init__(self, tmp_path, monkeypatch, undervolt="profile", chips=(0, 1), temp=60000, temp_max=90000, retest_min=0.01, own_boards=False):
        import supervisor
        tmp_path = tmp_path / f"sup{len(list(tmp_path.glob('sup*')))}"   # several supervisors in one test
        tmp_path.mkdir()
        self.m, self.tmp = supervisor, tmp_path
        self.sys = fake_sysfs(tmp_path / "sys", temp=temp, temp_max=temp_max)
        self.uvdir = tmp_path / "uv"
        self.uvdir.mkdir()
        monkeypatch.setenv("FAKE_UV_DIR", str(self.uvdir))
        monkeypatch.delenv("PEARL_UNDERVOLT_RESET_CMD", raising=False)   # the supervisor's own reset goes to the fake tt-smi below
        self.smi = script(tmp_path / "tool" / "tt-smi", f"#!/bin/bash\n[ \"$1\" = --version ] && {{ echo 3.1.1; exit 0; }}\necho \"$@\" >> {self.uvdir}/resets.log\n")
        monkeypatch.setenv("PEARL_TT_SMI", self.smi)                     # in every case: nothing resolves the name tt-smi
        monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg"))
        monkeypatch.setattr(supervisor, "SYSFS", self.sys)
        monkeypatch.setattr(supervisor, "SYS", self.sys + "/tenstorrent!{}")
        monkeypatch.setattr(supervisor, "ARCH", "blackhole")
        self.foreign = {}                                              # chip -> {pid: command} of pretended other holders
        # the real host's device holders are not part of the test
        monkeypatch.setattr(supervisor, "holders", lambda chips: {p: c for x in chips for p, c in self.foreign.get(x, {}).items()})
        monkeypatch.setattr(supervisor, "UV_TOOL", script(tmp_path / "tool" / "undervolt", TOOL))
        monkeypatch.setattr(supervisor, "TT_SMI", self.smi)
        script(tmp_path / "root" / "miner" / "run_chip.sh", RUN_CHIP)
        self.L = tmp_path / "logs"
        a = argparse.Namespace(chips=list(chips), root=str(tmp_path / "root"), logdir=str(self.L), config="none", socket=str(self.L / "pool.sock"),
                               python=sys.executable, max_temp_c=85, stall_s=120, stagger_s=0, allow_holder=[], pool_args="", pool2_config="",
                               pool2_chips=[], pool2_args="", pool2_miner_args="", miner_args=[], undervolt=undervolt, undervolt_mode="pin",
                               uv_limit_margin_c=5.0, uv_retest_min=retest_min, uv_step_mv=10, watch_own_boards=own_boards)
        self.s = supervisor.Supervisor(a)
        self.s.poll_s = 0.02
        self.s.verify_s = 0.2
        self.s.say = lambda msg: self.said.append(msg)
        self.said = []

    def ready(self):
        self.L.mkdir(exist_ok=True)
        (self.L / "pool-status.json").write_text(json.dumps(dict(state="READY", t=time.time())))

    def tick(self, n=1):
        for _ in range(n):
            self.ready()
            for ch in self.s.chips.values():
                ch.t_next = 0
            self.s.t_last_start = 0
            self.s.thermal_check()
            self.s.manage_chips()

    def until(self, cond, what, timeout=20):
        end = time.time() + timeout
        while not cond():
            assert time.time() < end, f"timeout waiting for {what}: {self.said}"
            self.tick()
            time.sleep(0.05)

    def calls(self):
        p = self.uvdir / "calls.log"
        return p.read_text().splitlines() if p.exists() else []

    def resets(self):
        p = self.uvdir / "resets.log"
        return p.read_text().splitlines() if p.exists() else []

    def sysfile(self, chip, name):
        return self.tmp / "sys" / f"tenstorrent!{chip}" / name

    def set_trips(self, chip, n):
        self.sysfile(chip, "tt_therm_trip_count").write_text(f"{n}\n")

    def set_temp(self, chip, mc):
        (self.tmp / "sys" / f"tenstorrent!{chip}" / "device" / "hwmon" / "hwmon0" / "temp1_input").write_text(f"{mc}\n")

    def applied(self, chip):
        return (self.L / f"chip{chip}" / "applied.txt").read_text().splitlines()

    def decisions(self):
        p = self.L / "undervolt-events.log"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def running(self, chip):
        return self.s.chips[chip].state == "RUNNING"

    def stop(self):
        self.s.stop_all = True
        self.until(lambda: not any(ch.proc and ch.proc.poll() is None for ch in self.s.chips.values()) and
                   not any(ch.state in ("RUNNING", "STOPPING") for ch in self.s.chips.values()), "all miners stopped")


@pytest.fixture
def sup(tmp_path, monkeypatch):
    made = []

    def make(**kw):
        made.append(Sup(tmp_path, monkeypatch, **kw))
        return made[-1]
    yield make
    for x in made:
        for ch in x.s.chips.values():
            if ch.proc and ch.proc.poll() is None:
                open(x.s.stop_file(ch.c), "a").close()
                ch.proc.wait(10)


def test_supervisor_off_by_default_never_calls_the_tool(sup):
    x = sup(undervolt="off")
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.set_trips(1, 1)
    x.tick()
    assert x.s.thermal and (x.L / "THERMAL_HALT").exists()          # the old behaviour: a trip is a thermal halt
    x.stop()
    assert x.calls() == [] and x.applied(1) == [""]
    assert x.m.undervolt_arg(None) == "off" and x.m.undervolt_arg("profile") == "profile" and x.m.undervolt_arg("675") == "675"
    for bad in ("665", "705", "on", "67o"):
        with pytest.raises(argparse.ArgumentTypeError):
            x.m.undervolt_arg(bad)


def test_supervisor_applies_before_start_and_restores_after_exit(sup):
    x = sup()
    x.until(lambda: x.running(1), "chip 1 started")
    assert x.calls()[:2] == ["apply 0 --profile --json", "apply 1 --profile --json"]
    assert x.applied(1) == ["680 mV, mode pin, host fmax 935 MHz"] and x.s.chips[1].uv["set_mv"] == 680
    x.s.write_status()
    st = json.load(open(x.L / "supervisor-status.json"))
    assert st["undervolt"] == "profile" and st["chips"]["1"]["uv"] == dict(set_mv=680, mode="pin", pin_mhz=935, origin="profile of test")
    n = len(x.calls())
    x.tick(3)
    assert len(x.calls()) == n                                         # nothing is sent while the chip mines
    x.stop()
    assert sorted(x.calls()[n:]) == ["restore 0 --json", "restore 1 --json"] and x.s.chips[1].uv is None
    assert any("chip 1: under-volt applied: set 680 mV, mode pin" in m for m in x.said)


def test_supervisor_set_value_mode(sup):
    x = sup(undervolt="675", chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    assert x.calls() == ["apply 1 --set 675 --mode pin --json"]


def test_supervisor_reapplies_after_a_restart(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    open(x.s.stop_file(1), "a").close()                                # the miner exits by itself (rc 0)
    x.until(lambda: len(x.applied(1)) == 2 and x.running(1), "chip 1 restarted")
    assert x.calls() == ["apply 1 --profile --json", "restore 1 --json", "apply 1 --profile --json"]


def test_supervisor_hang_leaves_restore_to_the_board_reset(sup):
    x = sup(chips=(1,))
    (x.L / "chip1").mkdir(parents=True)
    (x.L / "chip1" / "EXIT_RC").write_text("124")
    x.until(lambda: x.resets(), "board reset")
    assert x.resets() == ["-r 0,1 --no_reinit"] and "restore 1 --json" not in x.calls()
    assert x.s.chips[1].uv is None and not x.s.chips[1].uv_off          # defaults after the reset; it will be applied again
    (x.L / "chip1" / "EXIT_RC").unlink()
    x.until(lambda: x.running(1), "chip 1 restarted")
    assert x.calls() == ["apply 1 --profile --json"] * 2 and not x.s.thermal


def chip_profile(x, chip, **kw):
    st = uv.Store(uv.Driver(chip, x.sys))
    st.save_profile(dict(dict(version=1, serial=st.drv.serial(), asic_id=st.drv.asic_id(), card_type="p300c", fw_version="19.15.0.0", mode="pin",
                              chosen_mv=680), **kw))
    return st


def test_supervisor_trip_is_decided_by_a_retest_at_defaults(sup):
    """A trip on an under-volted chip: reset, re-test at defaults; clean -> attributed to the voltage, point raised."""
    x = sup(retest_min=0.02)
    st = chip_profile(x, 1)
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.tick(3)
    n = len(x.calls())
    x.set_trips(1, 1)                                                   # at 60 C, limit 85 C
    x.until(lambda: x.resets(), "board reset")
    assert not x.s.thermal and not (x.L / "THERMAL_HALT").exists() and not x.s.stop_all
    assert x.resets() == ["-r 0,1 --no_reinit"] and x.calls()[n:] == []   # reset after both stopped; no message before it
    ch = x.s.chips[1]
    assert ch.uv_retest and ch.uv is None and x.s.trip0[1] == 1 and not x.s.chips[0].uv_retest
    assert "trip_events" not in st.raw_profile()                        # nothing is attributed before the re-test
    d = x.decisions()[0]
    e = d["evidence"]["chips"]["1"]
    assert "run at firmware defaults" in d["decision"] and d["evidence"]["trigger"] == "thermal-trip count rose"
    assert e["temp_c"] == 60.0 and e["limit_c"] == 85.0 and e["to_limit_c"] == 25.0 and e["undervolt"]["set_mv"] == 680
    assert e["readback_mv"] == 718 and e["trips"] == [0, 1] and e["on_bus"] and d["evidence"]["chips"]["0"]["trips"] == [0, 0]
    x.until(lambda: x.running(1) and len(x.applied(1)) == 2, "chip 1 restarted")
    assert x.applied(1)[-1] == ""                                       # at defaults
    x.s.write_status()
    assert "re-test at defaults after trip, 0 of" in json.load(open(x.L / "supervisor-status.json"))["chips"]["1"]["uv_retest"]
    x.until(lambda: ch.uv_retest is None, "re-test finished", timeout=30)
    p = st.raw_profile()
    assert len(p["trip_events"]) == 1 and p["trip_events"][0]["set_mv"] == 680 and p["chosen_mv"] == 690 and p["raised_mv"] == 10
    assert p["trip_events"][0]["evidence"]["chips"]["1"]["temp_c"] == 60.0 and p["trip_events"][0]["retest"]["trips_after"] == 1
    assert ch.uv_off == "" and not x.s.thermal and "attributed to the voltage" in x.decisions()[-1]["decision"]
    assert x.running(1) and x.applied(1)[-1] == ""                      # not restarted for it: the raised point is for the next start
    k = len(x.calls())
    open(x.s.stop_file(1), "a").close()
    x.until(lambda: len(x.applied(1)) == 3 and x.running(1), "chip 1 next start")
    assert x.calls()[k:] == ["apply 1 --profile --json"] and x.applied(0)[-1].startswith("680 mV")
    x.stop()


def test_supervisor_trip_that_repeats_at_defaults_is_a_thermal_halt(sup):
    x = sup(retest_min=5)
    st = chip_profile(x, 1)
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.set_trips(1, 1)
    x.until(lambda: x.resets() and x.running(1) and x.s.chips[1].uv_retest, "re-test running")
    x.tick(3)
    assert not x.s.thermal
    x.set_trips(1, 2)                                                   # again, at defaults, inside the watch period
    x.tick()
    assert x.s.thermal and (x.L / "THERMAL_HALT").exists() and x.s.stop_all and len(x.resets()) == 1
    assert "repeated at firmware defaults" in x.decisions()[-1]["decision"] and "trip_events" not in st.raw_profile()
    assert st.profile()["chosen_mv"] == 680                             # the profile is untouched: the voltage was not the cause shown
    x.stop()


def test_supervisor_third_voltage_event_disables_the_chip(sup):
    x = sup(chips=(1,), retest_min=0.01)
    st = chip_profile(x, 1, chosen_mv=690, chosen_mv_profiled=680, raised_mv=10,
                      trip_events=[dict(set_mv=680, raised_mv_at=0), dict(set_mv=690, raised_mv_at=10)])
    x.until(lambda: x.running(1), "chip 1 started")
    x.set_trips(1, 1)
    x.until(lambda: x.resets() and x.s.chips[1].uv_retest is None and len(st.raw_profile()["trip_events"]) == 3, "third event recorded", timeout=30)
    assert st.raw_profile()["disabled"] and x.s.chips[1].uv_off.startswith("disabled") and not x.s.thermal
    with pytest.raises(uv.NoProfile):
        st.profile()
    assert "DISABLED" in x.decisions()[-1]["decision"]


@pytest.mark.parametrize("temp_max,temp,halt", [(90000, 79000, False),   # P300c: limit 85 C (the halt temperature), 6 C away: re-test
                                                 (90000, 81000, True),    # 4 C away: halt at once
                                                 (70000, 60000, False),   # a board whose own limit is 70 C: 10 C away
                                                 (70000, 66000, True),    # 4 C from that board's limit, far below 85 C
                                                 (110000, 81000, True)])  # a higher driver limit does not raise the halt temperature
def test_supervisor_only_a_trip_near_the_chips_own_limit_skips_the_retest(sup, temp_max, temp, halt):
    x = sup(temp=temp, temp_max=temp_max, chips=(1,))
    chip_profile(x, 1)
    x.until(lambda: x.running(1), "chip 1 started")
    x.tick(2)
    x.set_trips(1, 1)
    x.tick()
    d = x.decisions()[-1]
    assert d["evidence"]["chips"]["1"]["limit_c"] == min(85.0, temp_max / 1000)
    if halt:
        assert x.s.thermal and (x.L / "THERMAL_HALT").exists() and not x.resets() and "without a re-test" in d["decision"]
        x.stop()
    else:
        assert not x.s.thermal and 0 in x.s.uv_events and "run at firmware defaults" in d["decision"]


def test_supervisor_trip_on_a_chip_at_defaults_is_a_thermal_halt(sup):
    x = sup()
    (x.uvdir / "apply.rc").write_text(str(uv.RC_NO_PROFILE))            # no chip has a profile: all run at defaults
    x.until(lambda: x.running(0) and x.running(1), "both started")
    assert x.s.chips[1].uv is None and x.s.chips[1].uv_off == "no usable profile" and x.applied(1) == [""]
    x.set_trips(1, 1)
    x.tick()
    assert x.s.thermal and not x.resets()
    x.stop()
    assert not [c for c in x.calls() if c.startswith("restore")]


def test_supervisor_trip_on_the_partner_at_defaults_is_a_thermal_halt(sup):
    x = sup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.s.chips[0].uv = None                                              # chip 0 at defaults, chip 1 under-volted
    x.set_trips(0, 1)
    x.tick()
    assert x.s.thermal and not x.resets()
    x.stop()


def test_supervisor_dropped_board_is_an_undervolt_event(sup):
    x = sup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.tick()
    for c in (0, 1):                                                    # the board left the bus: telemetry reads all ones
        x.set_temp(c, 4294967295)
        x.set_trips(c, 4294967295)
    x.tick(2)
    assert not x.s.thermal and not x.s.uv_events                        # two bad samples are not a dropped board yet
    x.tick(2)
    assert 0 in x.s.uv_events and not x.s.thermal
    for c in (0, 1):                                                    # what the reset brings back
        x.set_temp(c, 45000)
        x.set_trips(c, 1 if c == 1 else 0)
    x.until(lambda: x.resets(), "board reset")
    assert x.s.chips[1].uv_retest and not x.s.chips[0].uv_retest and not x.s.thermal   # only the chip whose count rose is re-tested
    d = x.decisions()[0]
    assert d["evidence"]["trigger"] == "board left the bus" and not d["evidence"]["chips"]["1"]["on_bus"] and d["evidence"]["chips"]["1"]["temp_c"] == 60.0
    x.until(lambda: x.running(0) and x.running(1), "both restarted")
    assert x.applied(1)[-1] == "" and x.applied(0)[-1].startswith("680 mV")


def test_supervisor_failed_apply_falls_back_to_defaults(sup):
    x = sup(chips=(1,))
    (x.uvdir / "apply.rc").write_text(str(uv.RC_REFUSED))
    x.until(lambda: x.running(1), "chip 1 started")
    assert x.calls() == ["apply 1 --profile --json"] and x.applied(1) == [""]   # nothing was changed: no restore, mining at defaults


def test_supervisor_failed_restore_keeps_the_chip_stopped(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    (x.uvdir / "restore.rc").write_text(str(uv.RC_UNHEALTHY))
    open(x.s.stop_file(1), "a").close()
    x.until(lambda: x.s.chips[1].state == "DISABLED", "chip 1 disabled")
    assert "board reset" in x.s.chips[1].note and "-r 0,1 --no_reinit" in x.s.chips[1].note
    x.tick(3)
    assert x.calls().count("apply 1 --profile --json") == 1 and len(x.applied(1)) == 1    # not started again


def test_supervisor_untested_flag_is_passed_on(sup, monkeypatch):
    monkeypatch.setenv("PEARL_UNDERVOLT_UNTESTED", "1")
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    assert x.calls() == ["apply 1 --profile --json --board-untested"]


def test_supervisor_start_restores_a_state_left_behind(sup):
    x = sup(chips=(0, 1))
    uv.Store(uv.Driver(1, x.sys)).save_state(dict(set_mv=680, mode="pin", pin_mhz=949, t="2026-12-15T00:00:00Z", heartbeat=1))
    x.s.uv_startup()                                                    # as run() does before the first miner starts
    assert x.calls() == ["restore 1 --json"] and x.s.chips[1].uv is None and x.s.chips[0].uv is None
    x.until(lambda: x.running(0) and x.running(1), "both started")
    assert x.calls()[1:] == ["apply 0 --profile --json", "apply 1 --profile --json"]
    assert any("on record from before this start" in m for m in x.said)


def test_supervisor_start_restores_a_leftover_even_when_switched_off(sup):
    x = sup(undervolt="off", chips=(0, 1))
    uv.Store(uv.Driver(1, x.sys)).save_state(dict(set_mv=675, mode="force", pin_mhz=969, t="2026-12-15T00:00:00Z", heartbeat=1))
    x.s.uv_startup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    assert x.calls() == ["restore 1 --json"] and x.applied(1) == [""]    # chip 0, without a record, got no message


def test_supervisor_start_leftover_that_cannot_be_restored_stays_stopped(sup):
    x = sup(chips=(1,))
    uv.Store(uv.Driver(1, x.sys)).save_state(dict(set_mv=680, mode="pin", pin_mhz=949, t="2026-12-15T00:00:00Z", heartbeat=1))
    (x.uvdir / "restore.rc").write_text(str(uv.RC_UNHEALTHY))
    x.s.uv_startup()
    x.tick(3)
    assert x.s.chips[1].state == "DISABLED" and not (x.L / "chip1" / "applied.txt").exists()


def test_supervisor_restore_refused_is_retried_not_given_up(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    (x.uvdir / "restore.rc").write_text(str(uv.RC_REFUSED))             # another process holds the chip
    open(x.s.stop_file(1), "a").close()
    x.until(lambda: x.s.chips[1].uv_restore_due, "restore refused")
    x.tick(3)
    ch = x.s.chips[1]
    assert ch.state == "IDLE" and ch.uv and len(x.applied(1)) == 1 and "restore waiting" in ch.note   # not started under-volted, not disabled
    assert x.calls().count("apply 1 --profile --json") == 1 and any("UNDER-VOLT RESTORE REFUSED" in m for m in x.said)
    (x.uvdir / "restore.rc").unlink()                                   # the chip is closed again
    x.until(lambda: x.running(1) and len(x.applied(1)) == 2, "chip 1 restarted")
    assert x.calls()[-2:] == ["restore 1 --json", "apply 1 --profile --json"] and not ch.uv_restore_due and ch.note == ""


def test_supervisor_reports_a_foreign_holder_on_an_undervolted_chip(sup):
    x = sup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    n = len(x.calls())
    x.foreign = {1: {777: "python probe.py"}}
    x.s.chips[1].t_foreign = 0
    x.tick()
    assert [m for m in x.said if "FOREIGN HOLDER ON AN UNDER-VOLTED CHIP" in m and "pid 777: python probe.py" in m and "chip 1" in m]
    x.s.write_status()
    st = json.load(open(x.L / "supervisor-status.json"))
    assert "pid 777" in st["chips"]["1"]["uv_foreign"] and st["chips"]["0"]["uv_foreign"] == ""
    assert x.running(1) and len(x.calls()) == n and not x.s.thermal     # reported, nothing sent, the miner keeps running
    k = len([m for m in x.said if "FOREIGN HOLDER" in m])
    x.s.chips[1].t_foreign = 0
    x.tick()
    assert len([m for m in x.said if "FOREIGN HOLDER" in m]) == k       # logged once per holder set
    x.foreign = {}
    x.s.chips[1].t_foreign = 0
    x.tick()
    assert x.s.chips[1].uv_foreign == ""
    x.stop()


def test_supervisor_no_foreign_report_for_a_chip_at_defaults(sup):
    x = sup(undervolt="off")
    x.until(lambda: x.running(1), "chip 1 started")
    x.foreign = {1: {777: "python probe.py"}}
    x.tick(2)
    assert not [m for m in x.said if "FOREIGN HOLDER" in m]
    x.stop()


def test_status_screen_shows_setting_and_foreign_holder(tmp_path):
    L = tmp_path / "logs"
    L.mkdir()
    chips = {"1": dict(state="RUNNING", pid=5, restarts=1, last_rc=None, note="", held=False, pool="pool",
                       uv=dict(set_mv=680, mode="pin", pin_mhz=949), uv_off="", uv_foreign="pid 777: python probe.py")}
    (L / "supervisor-status.json").write_text(json.dumps(dict(t=time.time(), stop_all=False, thermal=None, halted=False, pool={}, chips=chips,
                                                               pair_recover={}, resets={}, undervolt="profile")))
    r = subprocess.run([sys.executable, os.path.join(PY, "status.py"), str(L)], capture_output=True, text=True, env=dict(os.environ, PEARL_ARCH="blackhole"))
    assert r.returncode == 0, r.stderr
    row = [x for x in r.stdout.splitlines() if x.split()[:2] == ["1", "RUNNING"]][0]
    assert " 680 " in row and " pin " in row and "FOREIGN HOLDER on this under-volted chip: pid 777" in row and "under-volt profile" in r.stdout


def test_overvoltage_reset_runs_the_reset_command_at_once(tmp_path, monkeypatch):
    """The real driver's reset: the board's reset command, directly, with no lock, wait or holder check before it."""
    log = tmp_path / "reset.log"
    monkeypatch.delenv("PEARL_UNDERVOLT_RESET_CMD")
    monkeypatch.setenv("PEARL_TT_SMI", script(tmp_path / "tt-smi", f"#!/bin/bash\n[ \"$1\" = --version ] && {{ echo 3.1.1; exit 0; }}\necho \"$@\" >> {log}\n"))
    drv = uv.Driver(3, fake_sysfs(tmp_path / "sys"))
    drv.holders = lambda: {1: "a miner on this chip", 2: "a miner on the board's other chip"}
    t0 = time.time()
    assert drv.reset_board() == 0 and log.read_text().split("\n")[0] == "-r 2,3 --no_reinit" and time.time() - t0 < 5

    class Hot(FakeDriver):                       # a write that lands far too high, with the real reset command behind it
        def reset_board(self):
            drv.reset_board()
            return FakeDriver.reset_board(self)
    h = Hot()
    u = fresh(h, tmp_path)
    u.apply(695, "pin")
    h.write_as = 1714
    with pytest.raises(uv.Overvolt):
        u.write_step(690)
    assert len(log.read_text().splitlines()) == 2


@pytest.mark.parametrize("shift", [-10, 10])
def test_readback_is_judged_against_the_chips_own_default_reading(tmp_path, shift):
    drv = FakeDriver()
    drv.rb_shift = shift                         # a chip whose hwmon reads 10 mV off the others, at every voltage
    u = fresh(drv, tmp_path)
    u.apply(670, "pin")
    assert drv.vreg == 670 and abs(u.store.state()["rb_cal"] - shift) <= 1
    drv.cur = 30.0                               # idle current moves between calls
    n = fresh(drv, tmp_path)
    assert n.current_set()["set_mv"] == 670      # a later call still recognises its record
    drv.write_as = 700                           # a write that does not take: 30 mV off, calibrated or not
    with pytest.raises(uv.Unhealthy):
        n.write_step(675)
    drv.write_as = None
    drv2 = FakeDriver()
    drv2.rb_shift, drv2.write_as = shift, 1714   # the reset threshold does not move with the calibration
    u2 = fresh(drv2, tmp_path / "b")
    u2.current_set()
    with pytest.raises(uv.Overvolt):
        u2.write_step(695)
    assert drv2.resets == 1


def test_chip_whose_curve_is_above_the_floor_is_refused(tmp_path):
    """The firmware asks for more than 700 mV at every clock: the chip does not run at the floor, so it is refused."""
    drv = FakeDriver()
    drv.curve = lambda f: 710 + (f - 800) // 12
    drv.msg_orig = drv.msg
    drv.msg = lambda code, *w, timeout=3.0: (0, 799, 0, 0, 0, 0, 0, 0) if code == uv.MSG_GET_FREQ_CURVE_FROM_VOLTAGE else drv.msg_orig(code, *w)
    for mode in ("pin", "force"):
        with pytest.raises(uv.Refused) as e:
            fresh(drv, tmp_path).apply(690, mode)
        assert "does not sit on the firmware's floor" in str(e.value)
    with pytest.raises(uv.Refused):
        uv.Profiler(fresh(drv, tmp_path), FakeRunner(drv), str(tmp_path / "log")).run()
    assert not drv.writes() and drv.pin is None and drv.forced == 0 and fresh(drv, tmp_path).store.state() is None
    assert "floor_mhz" not in fresh(drv, tmp_path).status()      # status still works, without a floor-crossing clock


def test_supervisor_leaves_other_boards_alone(sup):
    """Mining on chips 0 and 1 with --watch-own-boards: nothing on board 2,3 stops it; nothing is sent or reset there."""
    x = sup(chips=(0, 1), own_boards=True)
    for c in (2, 3):                                                    # leftovers on the other board
        uv.Store(uv.Driver(c, x.sys)).save_state(dict(set_mv=680, mode="pin", pin_mhz=949, t="2026-12-15T00:00:00Z", heartbeat=1))
    x.foreign = {2: {900: "an unrelated probe"}, 3: {900: "an unrelated probe"}}
    x.s.uv_startup()
    x.until(lambda: x.running(0) and x.running(1), "both started")       # foreign holders of board 2,3 do not block board 0,1
    x.set_trips(3, 7)                                                   # a trip, a dropped board and heat on the other board
    x.set_temp(2, 4294967295)
    x.set_temp(3, 99000)
    x.tick(5)
    assert not x.s.thermal and not (x.L / "THERMAL_HALT").exists() and x.running(0) and x.running(1)
    assert not x.resets() and all(c.split()[1] in ("0", "1") for c in x.calls())
    assert x.s.watched() == [0, 1]
    x.set_temp(1, 99000)                                                # its own board still halts it
    x.tick()
    assert x.s.thermal
    x.stop()
    assert all(c.split()[1] in ("0", "1") for c in x.calls()) and not x.resets()


def test_supervisor_start_leaves_a_held_chip_alone(sup):
    x = sup(chips=(0, 1))
    uv.Store(uv.Driver(1, x.sys)).save_state(dict(set_mv=680, mode="pin", pin_mhz=949, t="2026-12-15T00:00:00Z", heartbeat=1))
    (x.L / "chip1").mkdir(parents=True)
    (x.L / "chip1" / "HOLD").write_text("")
    x.s.uv_startup()
    x.until(lambda: x.running(0), "chip 0 started")
    x.tick(3)
    assert x.calls() == ["apply 0 --profile --json"] and x.s.chips[1].state == "IDLE"


def test_supervisor_set_value_mode_applies_the_raise_and_the_disable(sup):
    x = sup(undervolt="675", chips=(0, 1))
    uv.Store(uv.Driver(0, x.sys)).record_voltage_event(dict(set_mv=675), 10)
    st = uv.Store(uv.Driver(1, x.sys))
    for _ in range(3):
        st.record_voltage_event(dict(set_mv=675), 10)
    x.until(lambda: x.running(0) and x.running(1), "both started")
    assert x.calls() == ["apply 0 --set 685 --mode pin --json"] and x.s.chips[1].uv_off.startswith("disabled") and x.applied(1) == [""]


def test_supervisor_trip_across_a_hang_recovery_is_retested_too(sup):
    x = sup(chips=(1,), retest_min=5)
    chip_profile(x, 1)
    (x.L / "chip1").mkdir(parents=True)
    (x.L / "chip1" / "EXIT_RC").write_text("124")
    script(x.tmp / "tool" / "tt-smi", f"#!/bin/bash\necho \"$@\" >> {x.uvdir}/resets.log\necho 1 > '{x.sysfile(1, 'tt_therm_trip_count')}'\n")
    x.until(lambda: x.resets(), "board reset")
    (x.L / "chip1" / "EXIT_RC").unlink()
    assert x.s.chips[1].uv_retest and not x.s.thermal and x.s.trip0[1] == 1
    assert x.s.chips[1].uv_retest["evidence"]["trigger"] == "thermal-trip count rose across a hang recovery"


@pytest.mark.parametrize("what", ["trip", "temp"])
def test_supervisor_watches_every_board_by_default(sup, what):
    """The default: a thermal trip or an over-temperature on any chip of the host halts mining, whatever the chip list."""
    x = sup(chips=(0, 1))
    x.until(lambda: x.running(0) and x.running(1), "both started")
    assert x.s.watched() == [0, 1, 2, 3]
    if what == "trip":
        x.set_trips(3, 1)
    else:
        x.set_temp(2, 99000)
    x.tick()
    assert x.s.thermal and (x.L / "THERMAL_HALT").exists() and x.s.stop_all
    x.stop()
    assert not x.resets() and all(c.split()[1] in ("0", "1") for c in x.calls())   # still nothing sent to the other board


def test_supervisor_watch_own_boards_option(monkeypatch):
    import supervisor
    monkeypatch.setattr(sys, "argv", ["supervisor.py", "--config", "x", "--chips", "0", "1"])
    for env, want in ((None, False), ("1", True), ("0", False)):
        monkeypatch.delenv("PEARL_WATCH_OWN_BOARDS", raising=False)
        if env is not None:
            monkeypatch.setenv("PEARL_WATCH_OWN_BOARDS", env)
        seen = []
        monkeypatch.setattr(supervisor, "Supervisor", lambda a: seen.append(a) or argparse.Namespace(run=lambda: None))
        supervisor.main()
        assert seen[0].watch_own_boards is want
    monkeypatch.setattr(sys, "argv", ["supervisor.py", "--config", "x", "--watch-own-boards"])
    monkeypatch.delenv("PEARL_WATCH_OWN_BOARDS", raising=False)
    seen = []
    monkeypatch.setattr(supervisor, "Supervisor", lambda a: seen.append(a) or argparse.Namespace(run=lambda: None))
    supervisor.main()
    assert seen[0].watch_own_boards is True


# ----------------------------------------------------------------------------- over-voltage reaction and its failures
def test_the_reset_threshold_is_760(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.write_as = 760 - 20 + 3                  # reads 760 at idle: not above the threshold, but it does not follow the write
    with pytest.raises(uv.Unhealthy):
        u.write_step(690)
    assert drv.resets == 0 and uv.V_RESET == 760
    drv2 = FakeDriver()
    u2 = uv.Undervolt(drv2, uv.Store(drv2, u.store.dir + "2"), log=lambda m: None, sleep=lambda s: None)
    u2.apply(695, "pin")
    drv2.write_as = 760 - 20 + 4                 # reads 761
    with pytest.raises(uv.Overvolt):
        u2.write_step(690)
    assert drv2.resets == 1


@pytest.mark.parametrize("rc,ok", [(1, False), (0, False), (124, False)])
def test_failed_reset_leaves_a_marker_and_refuses_everything(rig, tmp_path, rc, ok):
    """The reset command fails, or returns 0 without the chip showing a reset: retried once, then a marker stays."""
    drv, u = rig
    u.apply(695, "pin")
    drv.write_as, drv.reset_ok, drv.reset_rc = 1714, ok, rc
    with pytest.raises(uv.ResetFailed) as e:
        u.write_step(690)
    assert drv.resets == 2 and "COULD NOT BE CONFIRMED" in str(e.value)
    st = u.store.state()
    assert st and f"reset exit code {rc}" in st["overvolt_reset_failed"]   # the state is not cleared by a reset that did not happen
    n = len(drv.sent)
    for call in (lambda x: x.apply(695, "pin"), lambda x: x.restore(), lambda x: x.current_set()):
        with pytest.raises(uv.ResetFailed):
            call(fresh(drv, tmp_path))
    assert len(drv.sent) == n                                       # nothing is sent to that chip
    drv.reset_ok = True
    drv.reset_board()                                               # a person resets the board
    f = fresh(drv, tmp_path)
    assert f.current_set() is None and f.store.state() is None      # seen by the heartbeat: marker cleared
    f.apply(695, "pin")


def test_reset_is_verified_before_the_state_is_cleared(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.write_as = 1714
    with pytest.raises(uv.Overvolt) as e:
        u.write_step(690)
    assert "verified" in str(e.value) and drv.resets == 1 and u.store.state() is None and drv.vreg == 700


def test_telemetry_failure_after_a_write_is_treated_as_overvoltage(rig):
    drv, u = rig
    u.apply(695, "pin")

    def gone(d, n=[0]):
        n[0] += 1
        if d.vreg == 690:
            d.tel_fail = True                       # the first read after the write of 690 fails
    drv.tel_hook = gone
    with pytest.raises(uv.Overvolt):                # not a traceback, not "unhealthy": the board is reset
        u.write_step(690)
    assert drv.resets == 1


def test_stale_telemetry_after_a_write_is_not_accepted(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.tel_hook = lambda d: setattr(d, "freeze_hb", d.vreg == 690 or d.freeze_hb)   # the reading stops updating once 690 is written
    drv.write_as = None
    with pytest.raises(uv.Overvolt) as e:
        u.write_step(690)
    assert "newer than the write" in str(e.value) and drv.resets == 1


def test_every_sample_is_compared_with_the_threshold(tmp_path):
    def spike_on(n_after, start):                   # the reading jumps above 760 mV n telemetry reads after `start` holds
        c = [None]

        def hook(d):
            if c[0] is None and start(d):
                c[0] = 0
            if c[0] is not None:
                c[0] += 1
                d.rb_shift = 200 if c[0] > n_after and d.resets == 0 else 0
        return hook
    # the second sample after a write that did not follow
    d = FakeDriver()
    u = fresh(d, tmp_path / "a")
    u.apply(695, "pin")
    d.write_as = 730
    d.tel_hook = spike_on(1, lambda x: x.vreg == 730)
    with pytest.raises(uv.Overvolt):
        u.write_step(690)
    # the check after FORCE_VDD 700
    d = FakeDriver()
    d.tel_hook = spike_on(0, lambda x: x.forced == 700)
    with pytest.raises(uv.Overvolt):
        fresh(d, tmp_path / "b").apply(700, "force")
    assert d.resets == 1 and not d.writes()
    # the sample after the last step
    d = FakeDriver()
    d.tel_hook = spike_on(2, lambda x: x.vreg == 695)
    with pytest.raises(uv.Overvolt):
        fresh(d, tmp_path / "c").apply(695, "pin")
    assert d.resets == 1
    # restore's final check
    d = FakeDriver()
    fresh(d, tmp_path / "d").apply(695, "pin")
    d.tel_hook = spike_on(0, lambda x: x.pin is None and x.vreg == 700)
    with pytest.raises(uv.Overvolt):
        fresh(d, tmp_path / "d").restore()
    assert d.resets == 1


# ----------------------------------------------------------------------------------- guards the review found unprotected
def test_silence_latch_blocks_a_write(rig):
    drv, u = rig
    u.apply(695, "pin")
    u.silent = "earlier failure"
    n = len(drv.sent)
    with pytest.raises(uv.Unhealthy):
        u.write_step(690)
    assert len(drv.sent) == n


@pytest.mark.parametrize("code,words", [(uv.MSG_SET_ASIC_HOST_FMAX, (935, 0)), (uv.MSG_FORCE_VDD, (700,)), (uv.MSG_FORCE_VDD, (0,))])
def test_clock_limit_and_force_need_a_closed_idle_chip(rig, code, words):
    drv, u = rig
    drv.held = {5: "pool_miner.py"}
    with pytest.raises(uv.Refused):
        u._control(code, *words)
    drv.held, drv.aiclk = {}, 931
    with pytest.raises(uv.Refused):
        u._control(code, *words)
    drv.aiclk, u.silent = 800, "x"
    with pytest.raises(uv.Unhealthy):
        u._control(code, *words)
    assert not drv.sent
    u.silent = None
    u._control(code, *words)
    assert drv.sent == [(code,) + words]


@pytest.mark.parametrize("mv", [690, 705, 750, 1])
def test_force_vdd_only_takes_zero_or_the_floor(rig, mv):
    drv, u = rig
    with pytest.raises(AssertionError):
        u._control(uv.MSG_FORCE_VDD, mv)
    assert not drv.sent


def test_no_write_from_a_recorded_value_below_the_floor_sends_nothing(rig):
    drv, u = rig
    u.current_set()
    u.set_mv = 665                                  # a recorded value below the default floor
    for mv in (670, 665, 660):
        with pytest.raises(uv.Refused):
            u.write_step(mv)
    assert not drv.sent[3:] or all(x[0] != uv.MSG_SET_VOLTAGE for x in drv.sent)
    assert not drv.writes()


def test_restore_checks_the_defaults_at_the_end(rig, tmp_path):
    drv, u = rig
    u.apply(690, "pin")
    drv.tel_hook = lambda d: setattr(d, "rb_shift", -20 if d.pin is None and d.vreg == 700 else 0)   # ends 20 mV low
    with pytest.raises(uv.Unhealthy) as e:
        fresh(drv, tmp_path).restore()
    assert "not the defaults" in str(e.value) and u.store.state() is not None   # the record stays: the chip is not known to be at defaults


# -------------------------------------------------------------------------------------- state: acknowledged, re-sent, reset
def test_state_records_a_sub_step_only_after_its_acknowledgement(tmp_path):
    drv = FakeDriver()
    drv.msg_fail = (uv.MSG_SET_ASIC_HOST_FMAX,)
    with pytest.raises(uv.Unhealthy):
        fresh(drv, tmp_path).apply(690, "pin")
    assert fresh(drv, tmp_path).store.state() is None and drv.pin is None            # no record of a clock limit that was not set
    drv2 = FakeDriver()
    drv2.msg_fail = (uv.MSG_FORCE_VDD,)
    with pytest.raises(uv.Unhealthy):
        fresh(drv2, tmp_path / "b").apply(690, "force")
    st = fresh(drv2, tmp_path / "b").store.state()
    assert st["pin_acked"] and "force_acked" not in st and st["set_mv"] == 700 and not drv2.writes()


def test_a_later_apply_sends_the_clock_limit_again(rig, tmp_path):
    drv, u = rig
    u.apply(690, "force")
    drv.pin, drv.forced = None, 0                   # the record says they are set; the chip says otherwise
    n = fresh(drv, tmp_path)
    n.apply(685, "force")
    assert drv.pin == FLOOR_MHZ + uv.FORCE_PIN_OFFSET and drv.forced == 700 and drv.vreg == 685
    i = len(drv.sent) - 1 - drv.sent[::-1].index((uv.MSG_SET_VOLTAGE, uv.VCORE_ADDR, 685))
    before = [x[0] for x in drv.sent[:i]]
    assert before.count(uv.MSG_SET_ASIC_HOST_FMAX) == 2 and before.count(uv.MSG_FORCE_VDD) == 2   # both sent again before the write


def test_a_reset_is_seen_by_the_heartbeat_even_at_695(rig, tmp_path, monkeypatch):
    drv, u = rig
    u.apply(695, "pin")                             # 695 mV reads like the default at idle: the readback cannot tell
    drv.reset_board()
    n = fresh(drv, tmp_path)
    assert n.current_set() is None and n.store.state() is None
    n.apply(695, "pin")
    assert drv.pin == FLOOR_MHZ and drv.writes()[-1][2] == 695
    drv.reset_board()
    drv.hb = n.store.state()["heartbeat"] + 500     # long after: the counter has passed the recorded value again
    st = n.store.state()
    st["hb_stamp"] = ago(7200)              # ... but two hours have gone by: far too few counts for no reset
    n.store.save_state(st)
    m = fresh(drv, tmp_path)
    assert m.current_set() is None and m.store.state() is None and m.set_mv == 700
    m.apply(695, "pin")
    assert drv.pin == FLOOR_MHZ                     # the clock limit is there again after the unnoticed reset


def test_a_record_the_readback_contradicts_is_dropped(rig, tmp_path):
    drv, u = rig
    u.apply(680, "pin")
    drv.vreg = 700                                  # no reset seen, but the chip is not at the recorded value
    n = fresh(drv, tmp_path)
    assert n.current_set() is None and n.set_mv == 700 and n.store.state() is None
    n.apply(690, "pin")
    assert [w[2] for w in drv.writes()[-2:]] == [695, 690]


def test_restore_without_a_record_starts_with_the_value_it_reads(tmp_path):
    drv = FakeDriver()
    drv.rb_shift = 10                               # this chip reads 10 mV high
    fresh(drv, tmp_path).apply(680, "pin")
    uv.Store(drv, str(tmp_path / "cfg")).clear_state()
    n = len(drv.writes())
    fresh(drv, tmp_path).restore()
    assert [w[2] for w in drv.writes()[n:]] == [680, 685, 690, 695, 700]   # first the value it is at: no real step above 5 mV
    drv2 = FakeDriver()
    fresh(drv2, tmp_path / "b").apply(675, "pin")
    st = uv.Store(drv2, str(tmp_path / "b" / "cfg"))
    st.clear_state()
    os.unlink(st.cal_path)                          # without the chip's offset on file the value cannot be told to one step
    with pytest.raises(uv.Permanent) as e:
        fresh(drv2, tmp_path / "b").restore()
    assert "default reading is not on file" in str(e.value) and "calibrate 1" in str(e.value) and len(drv2.writes()) == 5


# ------------------------------------------------------------------------------------------- board, reset command, lock
def test_board_chips_come_from_the_driver(tmp_path):
    sysd = fake_sysfs(tmp_path / "sys")
    assert uv.Driver(2, sysd).pair() == [2, 3] and uv.Driver(1, sysd).pair() == [0, 1]
    (tmp_path / "sys" / "tenstorrent!3" / "tt_serial").write_text("0000012345678AB0\n")   # three chips with one serial
    with pytest.raises(uv.Refused):
        uv.Driver(0, sysd).pair()
    assert uv.Driver(2, sysd).pair() == [2]                                               # a board of one chip
    (tmp_path / "sys" / "tenstorrent!2" / "tt_serial").write_text("0000000000000000\n")
    with pytest.raises(uv.Refused):
        uv.Driver(2, sysd).pair()
    os.unlink(tmp_path / "sys" / "tenstorrent!2" / "tt_serial")
    with pytest.raises(OSError):
        uv.Driver(2, sysd).pair()


@pytest.mark.parametrize("version,ok", [("3.1.1", True), ("tt-smi 3.1.1", True), ("6.6.0", False), ("", False)])
def test_reset_tool_version_is_checked(tmp_path, monkeypatch, version, ok):
    monkeypatch.delenv("PEARL_UNDERVOLT_RESET_CMD")
    monkeypatch.setenv("PEARL_TT_SMI", script(tmp_path / "tt-smi", f"#!/bin/bash\necho '{version}'\n"))
    if ok:
        assert uv.check_reset_tool() == "3.1.1"
    else:
        with pytest.raises(uv.Refused) as e:
            uv.check_reset_tool()
        assert "PEARL_UNDERVOLT_RESET_CMD" in str(e.value)
        drv = FakeDriver()
        with pytest.raises(uv.Refused):
            fresh(drv, tmp_path).apply(695, "pin")           # nothing is changed with an unknown reset command
        assert not drv.sent
    monkeypatch.setenv("PEARL_UNDERVOLT_RESET_CMD", "/opt/reset --boards {chips} --now")
    assert uv.check_reset_tool() == "override"
    assert uv.Driver(3, fake_sysfs(tmp_path / "sys")).reset_cmd() == ["/opt/reset", "--boards", "2,3", "--now"]
    monkeypatch.setenv("PEARL_TT_SMI", "/nonexistent/tt-smi")
    monkeypatch.delenv("PEARL_UNDERVOLT_RESET_CMD")
    with pytest.raises(uv.Refused):
        uv.check_reset_tool()


def test_two_instances_on_one_chip(tmp_path):
    env = dict(os.environ, PEARL_SYSFS=fake_sysfs(tmp_path / "sys"), PEARL_CONFIG_DIR=str(tmp_path / "cfg"), PEARL_ARCH="blackhole")
    a = uv.Store(uv.Driver(1, env["PEARL_SYSFS"]), str(tmp_path / "cfg" / "undervolt"))
    a.lock()
    b = uv.Store(uv.Driver(1, env["PEARL_SYSFS"]), str(tmp_path / "cfg" / "undervolt"))
    with pytest.raises(uv.Refused) as e:
        b.lock(wait_s=0.3)
    assert "another undervolt command" in str(e.value)
    uv.Store(uv.Driver(0, env["PEARL_SYSFS"]), str(tmp_path / "cfg" / "undervolt")).lock(wait_s=0.3)   # another chip is free
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {PY!r}); import undervolt as u; u.LOCK_WAIT_S = 0.3; "
                        "sys.exit(u.main(['restore', '1']))"], env=env, capture_output=True, text=True)
    assert r.returncode == uv.RC_REFUSED and "another undervolt command" in r.stdout


def fake_proc(tmp_path, entries):
    """/proc as the holder check reads it: pid -> (command line words, files its descriptors point at)."""
    for pid, (argv, links) in entries.items():
        d = tmp_path / str(pid) / "fd"
        d.mkdir(parents=True)
        (tmp_path / str(pid) / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (tmp_path / str(pid) / "comm").write_text(os.path.basename(argv[0])[:15] + "\n")
        for i, target in enumerate(links):
            os.symlink(target, d / str(i))
    return str(tmp_path)


def test_holders_exact_names_and_unreadable_processes(tmp_path, monkeypatch):
    drv = uv.Driver(1, fake_sysfs(tmp_path / "sys"))
    dev = drv.dev
    drv.proc = fake_proc(tmp_path / "proc", {
        11: (["python3", "/opt/pm/tt_power_monitor.py", "--interval", "0.1"], [dev]),      # allowed: the script's file name
        12: (["python3", "/opt/x/not_tt_power_monitor.py"], [dev]),                         # a longer name is not it
        13: (["python3", "/opt/x/probe.py", "--note", "tt_power_monitor.py"], [dev]),       # nor a mention among the arguments
        14: (["/usr/bin/tt_power_monitor.py"], ["/dev/null"]),                              # does not hold the chip
        15: (["python3", "/opt/x/secret.py"], [dev])})
    monkeypatch.setenv("PEARL_ALLOWED_HOLDERS", "tt_power_monitor.py")
    assert sorted(drv.holders()) == [12, 13, 15]
    os.chmod(tmp_path / "proc" / "15" / "fd", 0)                                           # its descriptors cannot be read
    try:
        h = drv.holders()
        assert sorted(h) == [12, 13, 15] and "not readable" in h[15]
        os.chmod(tmp_path / "proc" / "12" / "fd", 0)
        os.chmod(tmp_path / "proc" / "13" / "fd", 0)
        os.chmod(tmp_path / "proc" / "11" / "fd", 0)                                       # the named program stays excused
        assert sorted(drv.holders()) == [12, 13, 15]
        u = uv.Undervolt(drv, uv.Store(drv, str(tmp_path / "cfg")), log=lambda m: None, sleep=lambda s: None)
        with pytest.raises(uv.Refused) as e:
            u.closed()                                                                     # not considered closed; the pids are named
        assert "15" in str(e.value) and "12" in str(e.value) and "not readable" in str(e.value)
        monkeypatch.setenv("PEARL_ALLOWED_HOLDERS", "tt_power_monitor.py,secret.py,probe.py,not_tt_power_monitor.py")
        assert drv.holders() == {}
        # a zombie of this user (exited, every descriptor closed) whose fd directory cannot be read is no holder;
        # the same process still running is one
        fake_proc(tmp_path / "proc", {16: (["sh"], [])})
        os.chmod(tmp_path / "proc" / "16" / "fd", 0)
        (tmp_path / "proc" / "16" / "stat").write_text("16 (s) h) Z 1 16 16 0 -1\n")
        assert drv.holders() == {}
        (tmp_path / "proc" / "16" / "stat").write_text("16 (s) h) S 1 16 16 0 -1\n")
        assert sorted(drv.holders()) == [16] and "not readable" in drv.holders()[16]
        os.unlink(tmp_path / "proc" / "16" / "stat")
        assert sorted(drv.holders()) == [16]
    finally:
        for pid in (11, 12, 13, 15, 16):
            os.chmod(tmp_path / "proc" / str(pid) / "fd", 0o755)


def test_the_test_suite_cannot_reach_a_device(tmp_path, monkeypatch):
    drv = uv.Driver(0)
    assert drv.sysfs.startswith("/nonexistent/") and __import__("supervisor").SYSFS.startswith("/nonexistent/")
    assert drv.dev.startswith("/nonexistent/") and not os.path.exists(os.path.dirname(drv.dev))
    with pytest.raises(uv.Unhealthy) as e:
        drv.msg(uv.MSG_GET_AICLK)
    assert "cannot open" in str(e.value)
    monkeypatch.setenv("PEARL_DEV_DIR", str(tmp_path))
    assert uv.Driver(7).dev == str(tmp_path / "7")


def test_message_that_cannot_be_abandoned_is_reported_not_raised_raw(tmp_path, monkeypatch):
    import errno as _errno
    monkeypatch.setenv("PEARL_DEV_DIR", str(tmp_path))
    (tmp_path / "1").write_text("")
    calls = []

    def ioctl(fd, req, buf):
        op = uv.struct.unpack(uv.Driver.FMT, bytes(buf))[1]
        calls.append(op)
        if op == uv.Driver.POLL:
            raise OSError(_errno.EAGAIN, "again")
        if op == uv.Driver.ABANDON:
            raise OSError(_errno.EIO, "gone")
    monkeypatch.setattr(uv.fcntl, "ioctl", ioctl)
    with pytest.raises(uv.Unhealthy) as e:
        uv.Driver(1).msg(uv.MSG_GET_AICLK, timeout=0.05)
    assert "could not be abandoned" in str(e.value) and calls[0] == uv.Driver.POST and calls[-1] == uv.Driver.ABANDON


# ------------------------------------------------------------------------------------------------- profile: board gone
def test_profile_writes_nothing_when_the_board_leaves_the_bus(tmp_path):
    drv = FakeDriver()
    u = fresh(drv, tmp_path)
    runner = FakeRunner(drv)
    orig = runner.mine_start

    def start(logdir, minutes, check_every, stop_file):
        p = orig(logdir, minutes, check_every, stop_file)
        if drv.vreg <= 685:
            drv.tel_fail = True                     # telemetry dies while the miner runs at 685 mV
        return p
    runner.mine_start = start
    clock = iter(range(0, 10 ** 9, 30))
    with pytest.raises(uv.BoardGone) as e:
        uv.Profiler(u, runner, str(tmp_path / "log"), clock=lambda: next(clock)).run()
    assert "no profile written" in str(e.value) and u.store.raw_profile() is None
    assert "ABORTED" in open(tmp_path / "log" / "profile.log").read()


def test_cli_exit_codes_for_a_gone_board_and_a_failed_reset(tmp_path, monkeypatch):
    sysd = fake_sysfs(tmp_path / "sys")
    monkeypatch.setenv("PEARL_SYSFS", sysd)
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("PEARL_ARCH", "blackhole")
    os.unlink(tmp_path / "sys" / "tenstorrent!1" / "device" / "hwmon" / "hwmon0" / "in0_input")
    assert uv.main(["status", "1", "--json"]) == uv.RC_BOARD_GONE
    st = uv.Store(uv.Driver(2, sysd))
    st.save_state(dict(set_mv=690, heartbeat=1, hb_stamp=ago(0),
                       overvolt_reset_failed="2026-12-15T00:00:00Z readback 1700 mV; reset exit code 1"))
    assert uv.main(["restore", "2", "--json"]) == uv.RC_RESET_FAILED
    assert uv.main(["apply", "2", "--set", "695", "--json"]) == uv.RC_RESET_FAILED


# ------------------------------------------------------------------------------------------------ supervisor, safety items
def test_supervisor_failed_reset_code_disables_both_chips(sup):
    x = sup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    (x.uvdir / "restore.rc").write_text(str(uv.RC_RESET_FAILED))        # chip 1's restore meets an over-voltage whose reset fails
    open(x.s.stop_file(1), "a").close()
    x.until(lambda: x.s.chips[1].state == "DISABLED" and x.s.chips[0].state == "DISABLED", "both disabled")
    assert 0 in x.s.blocked and "by hand" in x.s.chips[1].note
    n1, n0 = len(x.applied(1)), len(x.applied(0))
    x.tick(5)
    assert len(x.applied(1)) == n1 and len(x.applied(0)) == n0          # no miner is started on that board again
    assert "restore 0 --json" not in x.calls()                          # and nothing more is sent to it
    x.s.write_status()
    assert json.load(open(x.L / "supervisor-status.json"))["blocked"]["0"]
    (x.uvdir / "restore.rc").unlink()
    (x.uvdir / "apply.rc").write_text(str(uv.RC_RESET_FAILED))
    y_calls = len(x.calls())
    x.tick(3)
    assert len(x.calls()) == y_calls


def test_supervisor_failed_reset_code_at_apply(sup):
    x = sup(chips=(0, 1))
    (x.uvdir / "apply.rc").write_text(str(uv.RC_RESET_FAILED))
    x.tick(6)
    assert all(ch.state == "DISABLED" for ch in x.s.chips.values()) and not (x.L / "chip0" / "applied.txt").exists()
    assert len(x.calls()) == 1                                          # the second chip of the board is not even tried


def test_supervisor_poll_reacts_to_a_readback_above_760(sup):
    x = sup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.tick(2)
    assert not x.resets()
    (x.tmp / "sys" / "tenstorrent!1" / "device" / "hwmon" / "hwmon0" / "in0_input").write_text("761\n")
    x.tick()
    assert x.resets() == ["-r 0,1 --no_reinit"] and 0 in x.s.blocked and any("OVER-VOLTAGE READING 761 mV" in m for m in x.said)
    (x.tmp / "sys" / "tenstorrent!1" / "device" / "hwmon" / "hwmon0" / "in0_input").write_text("717\n")
    for c in (0, 1):                                                    # the miners, cut off by the reset, end
        open(x.s.stop_file(c), "a").close()
    x.until(lambda: all(ch.state == "DISABLED" for ch in x.s.chips.values()), "both disabled")
    x.tick(3)
    assert len(x.resets()) == 1 and len(x.applied(1)) == 1 and not [c for c in x.calls() if c.startswith("restore")]


def test_supervisor_poll_ignores_760_and_chips_at_defaults(sup):
    x = sup()
    (x.uvdir / "apply.rc").write_text(str(uv.RC_NO_PROFILE))
    x.until(lambda: x.running(0) and x.running(1), "both started")
    (x.tmp / "sys" / "tenstorrent!1" / "device" / "hwmon" / "hwmon0" / "in0_input").write_text("821\n")   # defaults at light load
    x.tick(2)
    assert not x.resets() and not x.s.blocked
    x.stop()
    y = sup()
    y.until(lambda: y.running(1), "started")
    (y.tmp / "sys" / "tenstorrent!1" / "device" / "hwmon" / "hwmon0" / "in0_input").write_text("760\n")
    y.tick(2)
    assert not y.resets()


def test_supervisor_restore_runs_before_the_exit(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    x.s.stop_all = True
    open(x.s.stop_file(1), "a").close()
    x.s.chips[1].proc.wait(10)                                          # the miner has exited between two polls
    assert not x.s.all_exited() and "restore 1 --json" not in x.calls() # the supervisor must not leave yet
    x.tick()
    assert x.s.all_exited() and "restore 1 --json" in x.calls()


def test_supervisor_run_checks_and_restores_before_the_first_start(sup, monkeypatch):
    x = sup(chips=(1,))
    order = []
    monkeypatch.setattr(x.s, "uv_preflight", lambda: order.append("preflight"))
    monkeypatch.setattr(x.s, "uv_startup", lambda: order.append("startup"))
    monkeypatch.setattr(x.s, "manage_chips", lambda: order.append("chips"))
    x.L.mkdir(exist_ok=True)
    (x.L / "SUPERVISOR_STOP").write_text("")
    x.s.run()
    assert order[:3] == ["preflight", "startup", "chips"]


def test_supervisor_preflight(sup, monkeypatch, tmp_path):
    x = sup(chips=(0, 1, 2))
    monkeypatch.setenv("PEARL_TT_SMI", script(tmp_path / "v" / "tt-smi", "#!/bin/bash\necho 6.6.0\n"))
    with pytest.raises(SystemExit):
        x.s.uv_preflight()
    monkeypatch.setenv("PEARL_TT_SMI", script(tmp_path / "v" / "tt-smi", "#!/bin/bash\necho 3.1.1\n"))
    x.sysfile(2, "tt_serial").write_text("0000012345678AB0\n")          # chip 2 claims the serial of board 0,1
    x.s.uv_preflight()
    assert all(x.s.chips[c].uv_off for c in (0, 1, 2))                  # none of the three boards is the pair the reset assumes
    y = sup(chips=(0, 1))
    y.sysfile(2, "tt_serial").write_text("0000012345678AB1\n")
    y.s.uv_preflight()
    assert not y.s.chips[0].uv_off and not y.s.chips[1].uv_off
    z = sup(undervolt="off")
    monkeypatch.setenv("PEARL_TT_SMI", "/nonexistent/tt-smi")
    z.s.uv_preflight()                                                  # nothing is checked when under-volting is off


def test_supervisor_thermal_check_runs_while_the_tool_runs(sup, tmp_path):
    x = sup(chips=(1,))
    slow = TOOL.replace('cmd, chip = sys.argv[1], sys.argv[2]', 'import time; time.sleep(1.5); open(os.path.join(d, "done"), "w").write(str(time.time()))\ncmd, chip = sys.argv[1], sys.argv[2]')
    script(x.tmp / "tool" / "undervolt", slow)
    import threading
    threading.Timer(0.3, lambda: x.set_temp(1, 99000)).start()          # the chip overheats while the tool is busy
    x.tick()
    assert x.s.thermal and (x.L / "THERMAL_HALT").stat().st_mtime < float((x.uvdir / "done").read_text())


def test_supervisor_overtemperature_counts_on_a_board_awaiting_reset(sup):
    x = sup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.s.uv_events[0] = dict(chips=[1], evidence={})
    x.set_trips(1, 9)
    x.tick()
    assert not x.s.thermal                                              # readings of a board that waits for its reset ...
    x.set_temp(0, 86000)
    x.s.thermal_check()
    assert x.s.thermal                                                  # ... except a real over-temperature
    x.s.uv_events.clear()
    x.stop()


@pytest.mark.parametrize("age_s,halt", [(30, True), (200, False)])
def test_supervisor_near_limit_rule_uses_the_last_minute(sup, age_s, halt):
    x = sup(chips=(1,), temp=70000)
    chip_profile(x, 1)
    x.until(lambda: x.running(1), "chip 1 started")
    x.tick(2)
    x.s.temp_hist[1].insert(0, (time.time() - age_s, 82000))            # 82 C that long ago, 70 C now; limit 85 C
    x.set_trips(1, 1)
    x.tick()
    d = x.decisions()[-1]
    assert d["evidence"]["chips"]["1"]["temp_c"] == 70.0
    if halt:
        assert x.s.thermal and "without a re-test" in d["decision"] and d["evidence"]["chips"]["1"]["temp_max_60s_c"] == 82.0
        x.stop()
    else:
        assert not x.s.thermal and 0 in x.s.uv_events


@pytest.mark.parametrize("step,retest,margin,ok", [(10, 15, 5, True), (20, 5, 0, True), (0, 15, 5, False), (25, 15, 5, False), (-5, 15, 5, False),
                                                    (10, 4.9, 5, False), (10, 0, 5, False), (10, 15, -1, False), (10, float("nan"), 5, False),
                                                    (10, float("inf"), 5, False), (10, 15, float("nan"), False), (10, 15, float("inf"), False)])
def test_policy_options_are_validated(step, retest, margin, ok):
    import supervisor
    a = argparse.Namespace(uv_step_mv=step, uv_retest_min=retest, uv_limit_margin_c=margin)
    assert (supervisor.check_uv_options(a) == "") is ok
    r = subprocess.run([sys.executable, os.path.join(PY, "supervisor.py"), "--config", "x", "--uv-step-mv", str(step), "--uv-retest-min", str(retest),
                        "--uv-limit-margin-c", str(margin), "--help"], capture_output=True, text=True)
    assert r.returncode == 0                                            # --help is not the place where it fails
    if not ok:
        r = subprocess.run([sys.executable, os.path.join(PY, "supervisor.py"), "--config", "/nonexistent", "--chips", "0", "--logdir", "/nonexistent/x",
                            "--uv-step-mv", str(step), "--uv-retest-min", str(retest), f"--uv-limit-margin-c={margin}"], capture_output=True, text=True)
        assert r.returncode == 2 and "--uv-" in r.stderr


def test_supervisor_partner_trip_baseline_is_rearmed_across_the_reset(sup):
    x = sup(retest_min=5)
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.tick()
    x.set_trips(1, 1)
    x.until(lambda: x.resets() and x.s.chips[1].uv_retest, "reset and re-test")
    assert x.s.trip0[0] == 0 and x.s.trip0[1] == 1
    x.until(lambda: x.running(0), "partner restarted")
    x.set_trips(0, 1)                                                   # the partner, under-volted again, trips later
    x.tick(2)
    assert (0 in x.s.uv_events or x.s.thermal) and any("chip 0" in d["decision"] or d["chip"] == 0 for d in x.decisions())


# ------------------------------------------------------------------------------------------- second review, H1 H2 H5 H6
def test_a_write_whose_answer_is_lost_is_still_checked(rig):
    """The write lands (far too high) and its answer never arrives: the regulator is looked at before the tool gives up."""
    drv, u = rig
    u.apply(695, "pin")
    orig = drv.msg

    def lossy(code, *w, timeout=3.0):
        if code == uv.MSG_SET_VOLTAGE:
            drv.vreg = 1700
            drv.sent.append((code,) + tuple(w))
            raise uv.Unhealthy("message 0x12: no answer in 3.0 s")
        return orig(code, *w, timeout=timeout)
    drv.msg = lossy
    with pytest.raises(uv.Overvolt):
        u.write_step(690)
    assert drv.resets == 1 and drv.vreg == 700
    drv2 = FakeDriver()                               # the answer is lost but the write did not happen: unhealthy, no reset
    u2 = uv.Undervolt(drv2, uv.Store(drv2, u.store.dir + "2"), log=lambda m: None, sleep=lambda s: None)
    u2.apply(695, "pin")
    drv2.msg_fail = (uv.MSG_SET_VOLTAGE,)
    with pytest.raises(uv.Unhealthy):
        u2.write_step(690)
    assert drv2.resets == 0 and u2.silent


def test_marker_is_written_before_the_reset_and_survives_an_interrupt(rig):
    drv, u = rig
    u.apply(695, "pin")
    seen = []

    def interrupted():
        seen.append(dict(u.store.state() or {}))
        raise KeyboardInterrupt
    drv.reset_board = interrupted
    drv.write_as = 1714
    with pytest.raises(KeyboardInterrupt):
        u.write_step(690)
    assert seen[0].get("overvolt_reset_failed") and u.store.state()["overvolt_reset_failed"]


def test_marker_is_cleared_only_by_positive_evidence(tmp_path):
    def marked(sub, **state):
        drv = FakeDriver()
        st = uv.Store(drv, str(tmp_path / sub / "cfg"))
        st.save_state(dict(dict(overvolt_reset_failed="2026-12-15T00:00:00Z readback 1700 mV", marker_stamp=ago(3600)), **state))
        return drv, st
    # no earlier record (so no recorded heartbeat), the regulator still high, the counter running through: stays
    drv, st = marked("a")
    drv.vreg, drv.hb = 1700, 400000
    for call in (lambda x: x.current_set(), lambda x: x.restore(), lambda x: x.apply(695, "pin")):
        with pytest.raises(uv.ResetFailed):
            call(fresh(drv, tmp_path / "a"))
    assert st.state()["overvolt_reset_failed"] and not drv.sent
    # default readback but the counter never restarted: stays
    drv, st = marked("b")
    drv.hb = 400000
    with pytest.raises(uv.ResetFailed):
        fresh(drv, tmp_path / "b").current_set()
    # counter low but frozen: stays
    drv, st = marked("c")
    drv.hb, drv.freeze_hb = 50, True
    with pytest.raises(uv.ResetFailed):
        fresh(drv, tmp_path / "c").current_set()
    # telemetry unreadable: stays
    drv, st = marked("d")
    drv.tel_fail = True
    with pytest.raises(uv.ResetFailed):
        fresh(drv, tmp_path / "d").current_set()
    # counter restarted but the readback is not the default: stays
    drv, st = marked("e")
    drv.hb, drv.vreg = 50, 740
    with pytest.raises(uv.ResetFailed):
        fresh(drv, tmp_path / "e").current_set()
    # a marker without its own timestamp: stays
    drv, st = marked("f", marker_stamp=None)
    drv.hb = 50
    with pytest.raises(uv.ResetFailed):
        fresh(drv, tmp_path / "f").current_set()
    # restarted after the marker, advancing, default readback: cleared
    drv, st = marked("g")
    drv.hb = 50
    assert fresh(drv, tmp_path / "g").current_set() is None and st.state() is None


@pytest.mark.parametrize("hb_after,v_after,rc,confirmed", [(5, 700, 0, True), (900000, 700, 0, False), (5, 740, 0, False), (5, 700, 3, False)])
def test_reset_verification_needs_all_three(tmp_path, hb_after, v_after, rc, confirmed):
    """Command succeeded, heartbeat restarted, default readback: each one alone missing means not confirmed."""
    drv = FakeDriver()
    u = fresh(drv, tmp_path)
    u.apply(695, "pin")
    drv.hb = 3                                        # a small counter before the reset must not make verification fail

    def reset():
        drv.resets += 1
        drv.vreg, drv.hb, drv.write_as, drv.pin = v_after, hb_after, None, None
        return rc
    drv.reset_board = reset
    drv.write_as = 1714
    with pytest.raises(uv.Overvolt if confirmed else uv.ResetFailed):
        u.write_step(690)
    assert (u.store.state() is None) is confirmed and drv.resets == (1 if confirmed else 2)


@pytest.mark.parametrize("cmd,ok", [("/opt/reset --boards {chips}", True), ("/opt/reset -r {chips} --no_reinit", True), ("/opt/reset --all", False),
                                    ("", False), ("   ", False), ("/opt/reset {chips} {chips}", False), ("{chips}", False), ("/opt/'reset {chips}", False)])
def test_reset_command_override_is_validated(tmp_path, monkeypatch, cmd, ok):
    monkeypatch.setenv("PEARL_UNDERVOLT_RESET_CMD", cmd)
    drv = uv.Driver(3, fake_sysfs(tmp_path / "sys"))
    if ok:
        assert uv.check_reset_tool() == "override" and "2,3" in drv.reset_cmd() and "{chips}" not in " ".join(drv.reset_cmd())
    else:
        with pytest.raises(uv.Refused):
            uv.check_reset_tool()
        with pytest.raises(uv.Refused):
            drv.reset_cmd()
        f = FakeDriver()
        with pytest.raises(uv.Refused):
            fresh(f, tmp_path).apply(695, "pin")
        assert not f.sent


def test_supervisor_refuses_a_bad_reset_override_even_without_undervolting(sup, monkeypatch):
    x = sup(undervolt="off")
    monkeypatch.setenv("PEARL_UNDERVOLT_RESET_CMD", "/opt/reset --all")
    with pytest.raises(SystemExit):
        x.s.uv_preflight()
    monkeypatch.setenv("PEARL_UNDERVOLT_RESET_CMD", "/opt/reset {chips}")
    x.s.uv_preflight()
    assert x.s.reset_cmd(2) == ["/opt/reset", "2,3"]


def test_supervisor_voltage_poll_runs_on_a_board_awaiting_its_reset(sup):
    x = sup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.s.uv_events[0] = dict(chips=[1], evidence={})                     # board 0,1 waits for an under-volt event reset
    (x.tmp / "sys" / "tenstorrent!1" / "device" / "hwmon" / "hwmon0" / "in0_input").write_text("900\n")
    x.s.thermal_check()
    assert x.resets() == ["-r 0,1 --no_reinit"] and 0 in x.s.blocked
    (x.tmp / "sys" / "tenstorrent!1" / "device" / "hwmon" / "hwmon0" / "in0_input").write_text("717\n")
    x.s.uv_events.clear()


# ------------------------------------------------------------------------- second review, remaining items: the tool
def test_tolerance_and_budgets_are_consistent():
    assert uv.DEFAULT_TOL == 8 and uv.DEFAULT_TOL < 2 * uv.V_STEP          # a chip two steps low never reads as at defaults
    per_attempt = uv.RESET_LOCK_WAIT_S + uv.RESET_CMD_S + uv.RESET_KILL_S + uv.RESET_VERIFY_S
    assert uv.REACTION_MAX_S == uv.RESET_ATTEMPTS * per_attempt and uv.TOOL_BUDGET_S >= uv.REACTION_MAX_S + 120
    assert uv.reset_argv(["x", "0,1"]) == ["timeout", "-s", "INT", "-k", str(uv.RESET_KILL_S), str(uv.RESET_CMD_S), "x", "0,1"]


def test_reaction_makes_two_attempts_of_bounded_length(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.write_as, drv.reset_ok = 1714, False
    naps = []
    u.sleep = naps.append
    with pytest.raises(uv.ResetFailed):
        u.write_step(690)
    assert drv.resets == uv.RESET_ATTEMPTS and sum(naps) <= uv.RESET_ATTEMPTS * uv.RESET_VERIFY_S + 5


class SignalDriver(FakeDriver):
    """A fake chip for uv.main(): the first write lands far too high, and a signal arrives at a chosen moment."""
    last, sig_in, high = None, "reset", True

    def __init__(self, chip):
        super().__init__(chip)
        self.write_as = 1714 if self.high else None
        SignalDriver.last = self

    def reset_board(self):
        if self.sig_in == "reset":
            os.kill(os.getpid(), self.sig)
            time.sleep(5)                            # the handler raises out of this
        return super().reset_board()

    def holders(self):
        if self.sig_in == "holders":
            os.kill(os.getpid(), self.sig)
            time.sleep(5)
        return {}

    def msg(self, code, *w, timeout=3.0):
        r = super().msg(code, *w, timeout=timeout)
        if (self.sig_in, code, w[-1:]) in (("write", uv.MSG_SET_VOLTAGE, w[-1:]), ("force", uv.MSG_FORCE_VDD, (700,)), ("restore", uv.MSG_FORCE_VDD, (0,))):
            if self.high:
                self.vreg = 1714                     # the message moved the regulator far too high
            os.kill(os.getpid(), self.sig)
            time.sleep(5)                            # the handler raises out of this, before the tool's own sample
        return r


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_cli_signal_during_the_reaction_leaves_the_marker(tmp_path, monkeypatch, capsys, sig):
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(uv, "Driver", SignalDriver)
    monkeypatch.setattr(SignalDriver, "sig", sig, raising=False)
    monkeypatch.setattr(SignalDriver, "sig_in", "reset")
    monkeypatch.setattr(uv.Undervolt.__init__, "__defaults__", (None, uv.V_FLOOR, False, print, lambda s: None))
    before = signal.getsignal(signal.SIGTERM)
    assert uv.main(["apply", "1", "--set", "695", "--json"]) == uv.RC_RESET_FAILED      # not a traceback, not rc 130
    drv = SignalDriver.last
    assert uv.Store(drv).state()["overvolt_reset_failed"] and drv.resets == 0
    io = capsys.readouterr()
    assert json.loads(io.out)["rc"] == uv.RC_RESET_FAILED and "RESET WAS NOT CONFIRMED" in io.err and "Traceback" not in io.err
    assert signal.getsignal(signal.SIGTERM) is before                                    # the handlers are put back
    monkeypatch.setattr(SignalDriver, "sig_in", "holders")                               # no reaction under way: a plain interrupt
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg2"))
    assert uv.main(["apply", "1", "--set", "695", "--json"]) == uv.RC_INTERRUPTED and not SignalDriver.last.sent


def test_board_reset_lock_is_shared_by_both_chips_of_a_board(tmp_path, monkeypatch):
    a, b, other = FakeDriver(chip=0), FakeDriver(chip=1), FakeDriver(chip=2)
    other.serial = lambda: "0000012345678ABF"
    d = str(tmp_path / "cfg")
    assert uv.board_lock(a.serial(), d).path == uv.board_lock(b.serial(), d).path != uv.board_lock(other.serial(), d).path
    u = fresh(b, tmp_path)
    u.apply(695, "pin")
    b.write_as = 1714
    monkeypatch.setattr(uv, "RESET_LOCK_WAIT_S", 0.3)
    with uv.board_lock(a.serial(), d):                                   # chip 0's command (or the supervisor) resets the board
        with pytest.raises(uv.ResetFailed):
            u.write_step(690)
        assert b.resets == 0 and u.store.state()["overvolt_reset_failed"]    # no second reset command beside the first
    b.hb = 5                                                             # what that other reset did
    b.vreg, b.write_as = 700, None
    f = fresh(b, tmp_path)
    assert f.current_set() is None and f.store.state() is None
    with uv.board_lock(other.serial(), d):                               # another board's reset does not stand in the way
        b.write_as = 1714
        with pytest.raises(uv.Overvolt):
            f.write_step(695)
    assert b.resets == 1


def test_default_reading_may_drift_and_the_calibration_follows(tmp_path):
    drv = FakeDriver()
    fresh(drv, tmp_path).apply(690, "pin")
    fresh(drv, tmp_path).restore()
    st = uv.Store(drv, str(tmp_path / "cfg"))
    assert abs(st.cal()) <= 1
    drv.hb = 900000                                  # long after any reset: only the calibration speaks for the chip
    drv.rb_shift = 5                                 # 5 mV of drift: still the defaults
    fresh(drv, tmp_path).apply(695, "pin")
    fresh(drv, tmp_path).restore()
    drv.rb_shift = 15                                # 10 mV more: not the defaults by the reading, and no record
    n = len(drv.sent)
    with pytest.raises(uv.Unknown) as e:
        fresh(drv, tmp_path).apply(695, "pin")
    assert "run restore" in str(e.value) and not isinstance(e.value, uv.Permanent) and len(drv.sent) == n
    w = len(drv.writes())
    fresh(drv, tmp_path).restore()                   # ... which restore settles: it writes 700 mV and takes the reading as the new default
    assert [x[2] for x in drv.writes()[w:]] == [700] and abs(st.cal() - 15) <= 1 or abs(st.cal() - uv.RB_TOL) < 0.1
    fresh(drv, tmp_path).apply(695, "pin")
    assert drv.vreg == 695


def test_a_good_reset_is_confirmed_whatever_the_drift_and_refreshes_the_calibration(tmp_path):
    drv = FakeDriver()
    u = fresh(drv, tmp_path)
    u.apply(695, "pin")
    drv.rb_shift, drv.write_as = 9, 1714             # the default reading has moved by 9 mV since the calibration
    with pytest.raises(uv.Overvolt):
        u.write_step(690)
    assert drv.resets == 1 and u.store.state() is None and abs(u.store.cal() - 9) <= 1
    drv2 = FakeDriver()                              # the same for a marker that a later command clears
    st = uv.Store(drv2, str(tmp_path / "b" / "cfg"))
    st.save_cal(0.0)
    st.save_state(dict(overvolt_reset_failed="x", marker_stamp=ago(60), marker_hb=70000))
    drv2.rb_shift, drv2.hb = 9, 30000                # below the counter at the marker: restarted since, whatever the rate
    assert fresh(drv2, tmp_path / "b").current_set() is None and st.state() is None and abs(st.cal() - 9) <= 1


def test_calibrate_needs_a_fresh_reset_and_sends_nothing(tmp_path, monkeypatch, capsys):
    drv = FakeDriver()
    u = fresh(drv, tmp_path)
    drv.hb = 400000
    with pytest.raises(uv.Permanent) as e:
        u.recalibrate()
    assert "Reset the board first" in str(e.value) and not u.store.has_cal()
    drv.hb, drv.rb_shift = 50, 6
    r = u.recalibrate()
    assert r["calibrated"] and abs(u.store.cal() - 6) <= 1 and not drv.sent
    drv.vreg = 740                                   # freshly reset by the counter, but not a default reading
    with pytest.raises(uv.Permanent):
        fresh(drv, tmp_path).recalibrate()
    drv.vreg = 700
    u.apply(695, "pin")
    with pytest.raises(uv.Refused) as e:
        fresh(drv, tmp_path).recalibrate()           # a setting is on record: restore first
    assert "restore first" in str(e.value)
    drv.held = {7: "pool_miner.py"}
    with pytest.raises(uv.Refused):
        fresh(drv, tmp_path).recalibrate()
    monkeypatch.setenv("PEARL_SYSFS", fake_sysfs(tmp_path / "sys"))
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cli"))
    assert uv.main(["calibrate", "1", "--json"]) == 0 and json.loads(capsys.readouterr().out)["readback_mv"] == 718
    assert uv.Store(uv.Driver(1)).has_cal()


@pytest.mark.parametrize("cal", [None, "x", 99, float("nan"), True])
def test_no_record_and_no_calibration_is_not_taken_as_defaults(tmp_path, cal):
    """A chip at 680 mV whose reading sits 12 mV high reads inside the default window: that alone proves nothing."""
    drv = FakeDriver()
    drv.vreg, drv.rb_shift, drv.pin, drv.hb = 680, 12, FLOOR_MHZ, 400000
    st = uv.Store(drv, str(tmp_path / "cfg"))
    if cal is not None:
        uv.write_json(st.cal_path, dict(rb_cal=cal))
    assert uv.DEFAULT_WINDOW[0] <= drv.telemetry()["vcore_mv"] <= uv.DEFAULT_WINDOW[1] and not st.has_cal()
    for call in (lambda x: x.apply(675, "pin"), lambda x: x.restore(), lambda x: x.current_set()):
        with pytest.raises(uv.Permanent) as e:
            call(fresh(drv, tmp_path))
        assert "board reset establishes" in str(e.value) and "calibrate 1" in str(e.value)
    with pytest.raises(uv.Refused):
        uv.Profiler(fresh(drv, tmp_path), FakeRunner(drv), str(tmp_path / "log")).run()
    assert not drv.sent and drv.vreg == 680 and drv.pin == FLOOR_MHZ and st.state() is None and not st.has_cal()   # left as it was
    drv.reset_board()                                # the reset the message asks for
    drv.rb_shift = 0
    fresh(drv, tmp_path).apply(695, "pin")
    assert st.has_cal() and drv.vreg == 695


def test_host_reboot_alone_does_not_drop_the_record(rig, tmp_path):
    drv, u = rig
    u.apply(680, "force")
    st = u.store.state()
    st["boot_id"] = "another-boot"                   # what a record of an earlier boot looks like
    u.store.save_state(st)
    n = fresh(drv, tmp_path)
    assert n.current_set()["set_mv"] == 680 and n.set_mv == 680      # heartbeat and readback agree with it: kept
    n.apply(675, "force")
    assert [w[2] for w in drv.writes()[-1:]] == [675]


@pytest.mark.parametrize("how", ["no heartbeat on record", "readback contradicts", "no record"])
def test_restore_without_a_usable_record_raises_the_voltage_first(rig, tmp_path, how):
    drv, u = rig
    u.apply(680, "force")
    drv.hb = 900000
    st = u.store.state()
    if how == "no heartbeat on record":
        st.pop("heartbeat")
        u.store.save_state(st)
    elif how == "readback contradicts":
        st.update(heartbeat=drv.hb, hb_stamp=ago(0))
        u.store.save_state(st)
        drv.vreg = 650                               # the lowest value the tool ever writes
    else:
        u.store.clear_state()
    low = drv.vreg
    n = len(drv.sent)
    fresh(drv, tmp_path, floor=650).restore()
    tail = drv.sent[n:]
    writes = [x[2] for x in tail if x[0] == uv.MSG_SET_VOLTAGE]
    assert writes == list(range(low, 701, 5))        # starts with the value the chip is at
    last_write = max(i for i, x in enumerate(tail) if x[0] == uv.MSG_SET_VOLTAGE)
    assert tail.index((uv.MSG_FORCE_VDD, 0)) > last_write and tail.index((uv.MSG_SET_ASIC_HOST_FMAX, 0, 1)) > last_write
    assert drv.vreg == 700 and drv.forced == 0 and drv.pin is None and u.store.state() is None


def test_reset_detection_rules(rig, tmp_path):
    drv, u = rig
    u.apply(695, "pin")                              # reads like the default: only the counter can tell a reset
    drv.hb = 100000

    def seen(**change):
        st = dict(u.store.state(), heartbeat=drv.hb, hb_stamp=ago(0), reset_seen=None)
        st.update(change)
        st = {k: v for k, v in st.items() if v is not None}
        u.store.save_state(st)
        return fresh(drv, tmp_path).heartbeat_restarted(u.store.state(), drv.telemetry())
    assert not seen()
    assert seen(heartbeat=drv.hb + 30)               # the counter is below the recorded one, by less than the rate rule's slack
    assert seen(heartbeat=None)                      # a record without a counter proves nothing
    assert seen(reset_seen="2026-12-15T00:00:00Z")   # the supervisor's poll saw the counter restart
    assert seen(heartbeat=drv.hb - 100, hb_stamp=ago(3600))      # an hour for 100 counts
    assert not seen(heartbeat=drv.hb - 36000, hb_stamp=ago(3600))
    assert seen(heartbeat=drv.hb + 30)
    n = fresh(drv, tmp_path)
    assert n.current_set() is None and n.store.state() is None


def test_a_reset_early_in_a_long_run_is_seen_through_the_supervisors_note(rig, tmp_path):
    drv, u = rig
    u.apply(695, "pin")
    st = u.store.state()
    st.update(heartbeat=1000, hb_stamp=ago(36000))               # recorded ten hours ago, 100 s after a reset
    u.store.save_state(st)
    drv.hb = 324000                                                      # reset one hour into the run: nine hours of counts
    assert not fresh(drv, tmp_path).heartbeat_restarted(u.store.state(), drv.telemetry())   # the rate rule alone does not see it
    assert u.store.note_heartbeat(40, reset_seen=True) and u.store.state()["reset_seen"]
    assert u.store.note_heartbeat(324100) and u.store.state()["heartbeat"] == 1000       # a marked record is not moved forward again
    n = fresh(drv, tmp_path)
    assert n.current_set() is None and n.store.state() is None
    u.apply(695, "pin")                                                  # a fresh record: the note moves its counter forward
    t0 = u.store.state()["hb_stamp"]["mono"]
    assert u.store.note_heartbeat(drv.hb + 300) and u.store.state()["heartbeat"] == drv.hb + 300 and u.store.state()["hb_stamp"]["mono"] >= t0
    other = uv.Store(drv, u.store.dir)
    other.lock()                                                         # a tool command is running on this chip
    before = u.store.state()
    assert not u.store.note_heartbeat(drv.hb + 999) and u.store.state() == before
    other.unlock()
    u.store.save_state(dict(u.store.state(), heartbeat=50000, hb_stamp=ago(0)))
    assert u.store.note_heartbeat(120) and u.store.state()["reset_seen"] and u.store.state()["heartbeat"] == 50000   # below the record: a reset
    u.store.save_state(dict(overvolt_reset_failed="x", set_mv=695))
    assert not u.store.note_heartbeat(5, reset_seen=True) and "reset_seen" not in u.store.state()   # a marker is left alone
    u.store.clear_state()
    assert u.store.state()["overvolt_reset_failed"]                      # ... and only positive evidence removes it
    u.store.clear_state(marker=True)
    assert not u.store.note_heartbeat(5) and u.store.state() is None


def test_permanent_and_transient_refusals_are_told_apart(rig, tmp_path, monkeypatch):
    drv, u = rig
    with pytest.raises(uv.Permanent):
        u.apply(695, "watch")                        # bad mode
    with pytest.raises(uv.Permanent):
        u.apply(660, "pin")                          # outside the range
    with pytest.raises(uv.Permanent):
        fresh(FakeDriver(card="p150a"), tmp_path / "b").apply(695, "pin")
    for transient in (dict(held={7: "x"}), dict(aiclk=900), dict(cur=120.0)):
        d = FakeDriver()
        for k, v in transient.items():
            setattr(d, k, v)
        with pytest.raises(uv.Refused) as e:
            fresh(d, tmp_path / "c").apply(695, "pin")
        assert not isinstance(e.value, uv.Permanent) and not d.sent
    u.apply(690, "pin")
    with pytest.raises(uv.Refused) as e:
        fresh(drv, tmp_path).apply(690, "force")     # another mode applied: restore first
    assert not isinstance(e.value, uv.Permanent)
    monkeypatch.delenv("PEARL_UNDERVOLT_RESET_CMD")
    monkeypatch.setenv("PEARL_TT_SMI", script(tmp_path / "tt-smi", "#!/bin/bash\necho 6.6.0\n"))
    with pytest.raises(uv.Permanent):
        fresh(FakeDriver(), tmp_path / "d").apply(695, "pin")


def cli(monkeypatch, tmp_path, capsys, args, sysfs=None):
    monkeypatch.setenv("PEARL_SYSFS", sysfs or fake_sysfs(tmp_path / f"sys{len(list(tmp_path.glob('sys*')))}"))
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("PEARL_ARCH", "blackhole")
    rc = uv.main(args)
    io = capsys.readouterr()
    return rc, io.out + io.err


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(uv, "LOCK_WAIT_S", 0.2)
    sysd = fake_sysfs(tmp_path / "sys")
    run = lambda *a: cli(monkeypatch, tmp_path, capsys, list(a), sysd)   # noqa: E731
    assert run("status", "9")[0] == uv.RC_BOARD_GONE                     # no such chip on the bus
    (tmp_path / "sys" / "tenstorrent!1" / "tt_aiclk").write_text("900\n")
    rc, out = run("apply", "1", "--set", "695")
    assert rc == uv.RC_REFUSED and "not idle" in out                     # for now
    (tmp_path / "sys" / "tenstorrent!1" / "tt_aiclk").write_text("800\n")
    (tmp_path / "sys" / "tenstorrent!1" / "tt_heartbeat").write_text("900000\n")
    rc, out = run("apply", "1", "--set", "695")
    assert rc == uv.RC_PERMANENT and "calibrate 1" in out and "repeating the command will not change it" in out   # no calibration, no fresh reset
    rc, out = run("apply", "1", "--set", "695", "--json")
    assert rc == uv.RC_PERMANENT and json.loads(out.splitlines()[0]) | {} and "calibrate 1" in json.loads([x for x in out.splitlines() if x.startswith("{")][0])["reason"]
    monkeypatch.setenv("PEARL_UNDERVOLT_RESET_CMD", "reset-everything")
    assert run("apply", "2", "--set", "695")[0] == uv.RC_PERMANENT       # a reset command that is not aimed at a board
    monkeypatch.setenv("PEARL_UNDERVOLT_RESET_CMD", "true {chips}")
    os.unlink(tmp_path / "sys" / "tenstorrent!3" / "tt_heartbeat")
    for cmd in (("status", "3"), ("apply", "3", "--set", "695"), ("restore", "3")):
        rc, out = run(*cmd)
        assert rc == uv.RC_PERMANENT and "the driver does not provide tt_heartbeat" in out and "board gone" not in out
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "file"))       # the configuration directory cannot be made
    monkeypatch.setenv("PEARL_SYSFS", sysd)
    rc = uv.main(["restore", "2"])
    out = capsys.readouterr().out
    assert rc == uv.RC_CONFIG_DIR and "configuration directory" in out and "board gone" not in out
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(uv.Undervolt, "restore", lambda self: (_ for _ in ()).throw(OSError(5, "Input/output error")))
    rc = uv.main(["restore", "2"])
    out = capsys.readouterr().out
    assert rc == uv.RC_IO and "I/O error" in out and "board gone" not in out
    assert len({uv.RC_REFUSED, uv.RC_UNHEALTHY, uv.RC_OVERVOLT, uv.RC_NO_PROFILE, uv.RC_NOT_CLEAN, uv.RC_HANG, uv.RC_RESET_FAILED, uv.RC_BOARD_GONE,
                uv.RC_PERMANENT, uv.RC_CONFIG_DIR, uv.RC_IO, uv.RC_INTERRUPTED, 0}) == 13


def test_cli_held_chip_is_a_transient_refusal(tmp_path, monkeypatch, capsys):
    sysd = fake_sysfs(tmp_path / "sys")
    dev = uv.Driver(1, sysd).dev
    monkeypatch.setenv("PEARL_PROC_DIR", fake_proc(tmp_path / "proc", {21: (["python3", "pool_miner.py"], [dev])}))
    rc, out = cli(monkeypatch, tmp_path, capsys, ["apply", "1", "--set", "695"], sysd)
    assert rc == uv.RC_REFUSED and "held by" in out


def test_status_sends_no_message_while_another_command_holds_the_lock(tmp_path, monkeypatch, capsys):
    made = []
    monkeypatch.setattr(uv, "Driver", lambda chip: made.append(FakeDriver(chip)) or made[-1])
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg"))
    busy = uv.Store(FakeDriver(1))
    busy.lock()
    assert uv.main(["status", "1", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert made[-1].sent == [] and "holds this chip's lock" in out["messages"] and "driver telemetry only" in out["messages"]
    assert out["telemetry"]["vcore_mv"] and "curve_mv" not in out
    assert uv.main(["status", "1"]) == 0 and "holds this chip's lock" in capsys.readouterr().out and made[-1].sent == []
    busy.unlock()
    assert uv.main(["status", "1", "--json"]) == 0
    assert made[-1].sent and "curve_mv" in json.loads(capsys.readouterr().out)
    busy.lock()                                      # ... and status itself held the lock only for its own run
    busy.unlock()


def test_profile_interrupted_stops_the_miner_and_restores(tmp_path):
    drv = FakeDriver()
    u = fresh(drv, tmp_path)
    runner = FakeRunner(drv)
    orig = runner.mine_start
    fired = []

    class Interrupting(FakeProc):
        def poll(self):
            if drv.vreg == 690 and self.n == 2 and not fired:
                fired.append(os.path.exists(self.stop))
                raise KeyboardInterrupt
            return super().poll()

    def start(logdir, minutes, check_every, stop_file):
        orig(logdir, minutes, check_every, stop_file)
        return Interrupting(runner, stop_file)
    runner.mine_start = start
    clock = iter(range(0, 10 ** 9, 30))
    with pytest.raises(KeyboardInterrupt):
        uv.Profiler(u, runner, str(tmp_path / "log"), clock=lambda: next(clock), poll_s=0.01).run()
    assert fired == [False] and runner.stopped_early and not drv.held          # stopped by its stop file, and it has closed the chip
    assert drv.vreg == 700 and drv.pin is None and drv.forced == 0 and u.store.state() is None and u.store.raw_profile() is None


def test_profile_starts_from_a_written_700_and_refuses_an_unknown_start(tmp_path):
    drv = FakeDriver()
    st = uv.Store(drv, str(tmp_path / "cfg"))
    st.save_cal(0.0)
    drv.rb_shift = 6                                 # the default reading has moved since the calibration
    clock = iter(range(0, 10 ** 9, 30))
    uv.Profiler(fresh(drv, tmp_path), FakeRunner(drv), str(tmp_path / "log"), clock=lambda: next(clock)).run()
    first = [x for x in drv.sent if x[0] in (uv.MSG_SET_VOLTAGE, uv.MSG_SET_ASIC_HOST_FMAX)][:2]
    assert first == [(uv.MSG_SET_ASIC_HOST_FMAX, FLOOR_MHZ, 0), (uv.MSG_SET_VOLTAGE, uv.VCORE_ADDR, 700)] and abs(st.cal() - 6) <= 1
    drv2 = FakeDriver()                              # a dropped record leaves the chip low: the 700 mV row must not run on it
    fresh(drv2, tmp_path / "b").apply(680, "pin")
    s2 = uv.Store(drv2, str(tmp_path / "b" / "cfg"))
    rec = s2.state()
    rec.pop("heartbeat")
    s2.save_state(rec)
    runner = FakeRunner(drv2)
    n = len(drv2.writes())
    with pytest.raises(uv.Refused) as e:
        uv.Profiler(fresh(drv2, tmp_path / "b"), runner, str(tmp_path / "log2")).run()
    assert "run restore first" in str(e.value) and not runner.ran and len(drv2.writes()) == n


def test_no_test_can_run_the_hosts_tt_smi(sup):
    import shutil

    import conftest
    assert shutil.which("tt-smi") == conftest.SHIM                       # the name resolves to the recording stand-in
    assert subprocess.run(["tt-smi", "--version"], capture_output=True).returncode == 97 and conftest.shim_calls()[-1] == "--version"
    open(conftest.SHIM_LOG, "w").close()                                 # this one call was the test's own
    for kw in (dict(), dict(undervolt="off"), dict(undervolt="675")):
        x = sup(**kw)
        assert os.environ["PEARL_TT_SMI"].startswith(str(x.tmp)) and x.m.TT_SMI.startswith(str(x.tmp))
        assert x.s.reset_cmd(0)[0].startswith(str(x.tmp)) and uv.reset_command("0,1")[0].startswith(str(x.tmp))
        x.s.uv_preflight()                                               # asks the fake for its version, never the name tt-smi
        assert x.s.reset_pair_now(2, "test") == 0 and x.resets() == ["-r 2,3 --no_reinit"]
    assert conftest.shim_calls() == []


# ------------------------------------------------------------------------- guards a mutation pass found unprotected
def test_board_and_reset_command_are_established_before_any_write(rig, tmp_path):
    drv, u = rig
    u.apply(690, "pin")
    n = len(drv.sent)

    def no_board():
        raise uv.Permanent("the chips of its board cannot be established")
    drv.pair = no_board
    with pytest.raises(uv.Permanent):
        fresh(drv, tmp_path).apply(685, "pin")
    with pytest.raises(uv.Permanent):
        fresh(drv, tmp_path).restore()               # restore's writes pass the same gate
    assert not [x for x in drv.sent[n:] if x[0] not in uv.READ_MSGS] and drv.vreg == 690


def test_strict_holder_mode_counts_other_users_unreadable_processes(tmp_path, monkeypatch):
    drv = uv.Driver(1, fake_sysfs(tmp_path / "sys"))
    drv.proc = fake_proc(tmp_path / "proc", {31: (["python3", "/opt/x/theirs.py"], [drv.dev])})
    os.chmod(tmp_path / "proc" / "31" / "fd", 0)
    try:
        assert sorted(drv.holders()) == [31]                             # this user's: a holder
        monkeypatch.setattr(uv.os, "getuid", lambda: os.stat(tmp_path).st_uid + 1)
        assert drv.holders() == {}                                       # another user's: not by default
        monkeypatch.setenv("PEARL_UNDERVOLT_STRICT_HOLDERS", "1")
        assert sorted(drv.holders()) == [31] and "not readable" in drv.holders()[31]
        monkeypatch.setenv("PEARL_UNDERVOLT_STRICT_HOLDERS", "0")
        assert drv.holders() == {}
    finally:
        os.chmod(tmp_path / "proc" / "31" / "fd", 0o755)


def test_a_step_is_on_record_as_pending_until_it_is_confirmed(rig, tmp_path):
    drv, u = rig
    u.apply(695, "pin")
    assert "pending_mv" not in u.store.state()
    orig = drv.msg

    def dies(code, *w, timeout=3.0):
        if code == uv.MSG_SET_VOLTAGE:
            orig(code, *w)
            raise KeyboardInterrupt                  # the tool dies right after the regulator took the value
        return orig(code, *w, timeout=timeout)
    drv.msg = dies
    with pytest.raises(KeyboardInterrupt):
        u.write_step(690)
    st = u.store.state()
    assert st["set_mv"] == 695 and st["pending_mv"] == 690 and drv.vreg == 690
    drv.msg = orig
    n = fresh(drv, tmp_path)
    assert n.current_set()["set_mv"] == 695 and n.set_mv == 690          # continues from the lower of the two
    n.apply(685, "pin")
    assert drv.writes()[-1][2] == 685 and "pending_mv" not in n.store.state()
    drv.rb_shift = -8                                # the reading 13 mV under the recorded value, 8 under the pending one
    drv.vreg = 680
    n.store.save_state(dict(n.store.state(), set_mv=685, pending_mv=680, heartbeat=drv.hb, hb_stamp=ago(0), rb_cal=0.0))
    m = fresh(drv, tmp_path)
    assert m.current_set() is not None and m.set_mv == 680               # the pending value explains the readback
    m.store.save_state(dict(m.store.state(), set_mv=670, pending_mv=665))
    drv.held = {7: "pool_miner.py"}
    assert not fresh(drv, tmp_path, floor=650).messages_allowed()        # may be below 670 mV: no message to a held chip
    m.store.save_state(dict(m.store.state(), set_mv=670, pending_mv=670))
    assert fresh(drv, tmp_path).messages_allowed()


def test_restore_refuses_a_readback_that_gives_no_usable_value(tmp_path):
    drv = FakeDriver()
    fresh(drv, tmp_path).apply(695, "pin")
    uv.Store(drv, str(tmp_path / "cfg")).clear_state()
    drv.vreg, drv.hb = 640, 900000                   # below anything this tool writes
    n = len(drv.sent)
    with pytest.raises(uv.Permanent) as e:
        fresh(drv, tmp_path, floor=650).restore()
    assert "no usable set value" in str(e.value) and len(drv.sent) == n


def test_write_needs_a_known_current_value(rig):
    drv, u = rig
    with pytest.raises(uv.Refused) as e:
        u.write_step(695)                            # nothing was read yet: the step size cannot be judged
    assert "not known" in str(e.value) and not drv.sent


def test_silence_latch_is_checked_right_before_the_write(rig):
    drv, u = rig
    u.apply(695, "pin")
    orig = u.sample

    def sample(what, newer_than=None):
        if what.startswith("before writing"):
            u.silent = "a failure after the health check"
        return orig(what, newer_than)
    u.sample = sample
    with pytest.raises(uv.Unhealthy):
        u.write_step(690)
    assert len(drv.writes()) == 1


def test_regulator_read_is_not_sent_to_a_held_chip(rig):
    drv, u = rig
    drv.held = {7: "pool_miner.py"}
    with pytest.raises(uv.Refused):
        u._read(uv.MSG_GET_VOLTAGE, uv.VCORE_ADDR)
    assert not drv.sent
    assert u._read(uv.MSG_GET_AICLK)[1] == 800 and len(drv.sent) == 1    # other read-only messages are


# -------------------------------------------------------------------- second review, remaining items: the supervisor
def smi_script(x, rc=0, fix=(), mv=717):
    """The fake reset command: logs, returns rc, and makes the chips in `fix` look freshly reset (reading mv)."""
    lines = [f'echo "$@" >> {x.uvdir}/resets.log']
    for c in fix:
        lines += [f"echo 3 > '{x.sysfile(c, 'tt_heartbeat')}'", f"echo {mv} > '{x.sysfile(c, 'device/hwmon/hwmon0/in0_input')}'"]
    script(x.tmp / "tool" / "tt-smi", "#!/bin/bash\n[ \"$1\" = --version ] && { echo 3.1.1; exit 0; }\n" + "\n".join(lines) + f"\nexit {rc}\n")


def again(x, n=1):
    for _ in range(n):
        x.s.uv_reacting.clear()                      # as if the retry interval had passed
        x.tick()


def test_supervisor_overvoltage_reset_must_be_verified_on_both_chips(sup, monkeypatch):
    x = sup()
    monkeypatch.setenv("PEARL_SYSFS", x.sys)
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("761\n")
    x.tick()                                         # the reset command returns 0 and the chips show no reset
    assert x.resets() == ["-r 0,1 --no_reinit"] and "not confirmed" in x.s.blocked[0] and any("reset not verified" in m for m in x.said)
    assert x.s.chips[1].uv and x.s.chips[0].uv                           # the 760 mV check stays armed
    for c in (0, 1):                                                     # the tool refuses both chips from now on
        assert "over-voltage reading 761 mV on chip 1" in uv.Store(uv.Driver(c, x.sys)).state()["overvolt_reset_failed"]
    assert uv.main(["restore", "0", "--json"]) == uv.RC_RESET_FAILED
    assert os.path.exists(x.s.stop_file(0)) and os.path.exists(x.s.stop_file(1)) and not x.running(0) and not x.running(1)
    x.s.write_status()
    b = json.load(open(x.L / "supervisor-status.json"))["blocked"]["0"]
    assert b["chips"] == [0, 1] and "not confirmed" in b["why"]
    x.tick(3)
    assert len(x.resets()) == 1                                          # not again within the retry interval
    again(x)
    assert len(x.resets()) == 2 and x.s.chips[1].uv                      # still above 760 mV: reset again
    smi_script(x, fix=(1,))                                              # only one chip of the board shows the reset
    again(x)
    assert len(x.resets()) == 3 and x.s.chips[1].uv and "not confirmed" in x.s.blocked[0]
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("761\n")
    smi_script(x, fix=(0, 1))
    again(x)
    assert len(x.resets()) == 4 and x.s.chips[1].uv is None and x.s.chips[0].uv is None and "verified" in x.s.blocked[0]
    assert uv.Store(uv.Driver(0, x.sys)).state() is None and uv.Store(uv.Driver(1, x.sys)).state() is None
    x.until(lambda: all(ch.state == "DISABLED" for ch in x.s.chips.values()), "both disabled")
    again(x, 3)
    assert len(x.resets()) == 4 and len(x.applied(1)) == 1 and not [c for c in x.calls() if c.startswith("restore")]


def test_supervisor_failed_reset_command_blocks_the_board(sup):
    x = sup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    smi_script(x, rc=1, fix=(0, 1))                                      # looks reset, but the command says it failed
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("761\n")
    x.tick()
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("761\n")
    assert "reset command rc 1" in x.s.blocked[0] and "not confirmed" in x.s.blocked[0] and x.s.chips[1].uv
    assert x.s.chips[1].uv_off == "over-voltage, reset not confirmed"
    x.until(lambda: all(ch.state == "DISABLED" and "by hand" in ch.note for ch in x.s.chips.values()), "both disabled")
    x.set_trips(1, 1)                                                    # what its readings show from here on is for a person
    x.tick()
    assert x.s.thermal and not x.s.uv_events and 0 in x.s.uv_given_up


def test_supervisor_blocked_board_is_never_started(sup):
    x = sup()
    x.s.blocked[0] = "over-voltage reading 800 mV on chip 1; board reset and verified; left stopped for a person"
    x.tick(3)
    assert all(ch.state == "DISABLED" and "left stopped for a person" in ch.note for ch in x.s.chips.values())
    assert x.calls() == [] and not (x.L / "chip0" / "applied.txt").exists()


def test_supervisor_resetting_is_per_board(sup, monkeypatch):
    x = sup(chips=(0, 1, 2, 3))
    x.s.resetting.add(0)                                                 # board 0,1 is in its reset command
    seen = []
    monkeypatch.setattr(x.s, "run_watched", lambda cmd, t: seen.append((set(x.s.resetting), t)) or (0, "", ""))
    assert x.s.reset_pair_now(2, "test") == 0
    assert seen == [({0, 2}, uv.RESET_CMD_S + uv.RESET_KILL_S + 20)] and x.s.resetting == {0}   # the second reset does not end the first
    x.set_temp(1, 99000)
    x.s.thermal_check()
    assert not x.s.thermal                                               # readings of the board in reset are not valid ...
    x.set_temp(2, 99000)
    x.s.thermal_check()
    assert x.s.thermal and "chip 2" in x.s.thermal                       # ... those of every other board are


def test_supervisor_and_tool_share_the_board_reset_lock(sup):
    x = sup()
    with uv.board_lock("0000012345678AB0", wait_s=0):                    # the tool is resetting board 0,1
        x.m.uvlib.RESET_LOCK_WAIT_S, keep = 0.3, x.m.uvlib.RESET_LOCK_WAIT_S
        try:
            assert x.s.reset_pair_now(0, "test") == 125 and not x.resets()
            assert x.s.reset_pair_now(2, "test") == 0 and x.resets() == ["-r 2,3 --no_reinit"]
        finally:
            x.m.uvlib.RESET_LOCK_WAIT_S = keep
    assert x.s.reset_pair_now(0, "test") == 0


def test_supervisor_budget_and_interrupted_tool(sup, monkeypatch):
    x = sup(chips=(0, 1))
    seen = []
    orig = x.s.run_watched
    monkeypatch.setattr(x.s, "run_watched", lambda cmd, t: seen.append(t) or orig(cmd, t))
    (x.uvdir / "apply.rc").write_text("130")                             # the tool was interrupted ...
    uv.Store(uv.Driver(0, x.sys)).save_state(dict(set_mv=695, overvolt_reset_failed="2026-12-15T00:00:00Z readback 1700 mV"))   # ... in its reaction
    x.tick(3)
    assert seen[0] == uv.TOOL_BUDGET_S > uv.REACTION_MAX_S
    assert 0 in x.s.blocked and all(ch.state == "DISABLED" for ch in x.s.chips.values()) and not (x.L / "chip0" / "applied.txt").exists()
    assert any("left its over-voltage marker" in m for m in x.said)


def test_supervisor_run_watched_takes_any_amount_of_output(sup):
    x = sup(chips=(1,))
    t0 = time.time()
    rc, out, err = x.s.run_watched([sys.executable, "-c", "import sys; sys.stdout.write('o' * 300000); sys.stderr.write('e' * 300000)"], 20)
    assert rc == 0 and len(out) == 300000 and len(err) == 300000 and time.time() - t0 < 10
    assert x.s.run_watched(["/nonexistent/command"], 5)[0] == -1
    t0 = time.time()
    assert x.s.run_watched(["sleep", "60"], 0.3)[0] != 0 and time.time() - t0 < 10   # past its time: interrupted, not waited for
    rc, out, _ = x.s.run_watched([sys.executable, "-c", "import os; print(os.getsid(0))"], 20)
    assert rc == 0 and int(out) != os.getsid(0)                          # a Ctrl-C at the supervisor's terminal does not reach it


def test_supervisor_transient_refusal_mines_at_defaults_and_tries_again(sup):
    x = sup(chips=(1,))
    (x.uvdir / "apply.rc").write_text(str(uv.RC_REFUSED))                # e.g. an unreadable process counted as a holder
    x.until(lambda: x.running(1), "chip 1 started")
    ch = x.s.chips[1]
    assert x.calls() == ["apply 1 --profile --json"] and x.applied(1) == [""] and not ch.uv_off and "fake failure" in ch.uv_skipped
    x.s.write_status()
    assert "fake failure" in json.load(open(x.L / "supervisor-status.json"))["chips"]["1"]["uv_skipped"]
    (x.uvdir / "apply.rc").unlink()
    open(x.s.stop_file(1), "a").close()
    x.until(lambda: len(x.applied(1)) == 2 and x.running(1), "chip 1 restarted")
    assert x.calls() == ["apply 1 --profile --json"] * 2 and x.applied(1)[-1].startswith("680 mV") and ch.uv_skipped == ""


def test_supervisor_permanent_refusal_switches_undervolting_off_for_the_chip(sup):
    x = sup(chips=(0, 1))
    (x.uvdir / "apply.rc").write_text(str(uv.RC_PERMANENT))
    x.until(lambda: x.running(0) and x.running(1), "both started at defaults")
    assert x.applied(1) == [""] and all("refused for good" in ch.uv_off and "fake failure" in ch.uv_off for ch in x.s.chips.values())
    assert x.s.chips[1].uv_skipped == ""                                 # not the "tried again" kind
    assert sorted(x.calls()) == ["apply 0 --profile --json", "apply 1 --profile --json"]
    x.s.write_status()
    (x.tmp / "screen").mkdir()
    (x.tmp / "screen" / "supervisor-status.json").write_text((x.L / "supervisor-status.json").read_text())
    r = subprocess.run([sys.executable, os.path.join(PY, "status.py"), str(x.tmp / "screen")], capture_output=True, text=True,
                       env=dict(os.environ, PEARL_ARCH="blackhole"))
    assert r.returncode == 0 and "under-volt off: refused for good" in r.stdout and "fake failure" in r.stdout
    open(x.s.stop_file(1), "a").close()
    x.until(lambda: len(x.applied(1)) == 2 and x.running(1), "chip 1 restarted")
    assert len(x.calls()) == 2 and x.applied(1)[-1] == ""                # not asked again in this run


@pytest.mark.parametrize("rc,extra,record", [(uv.RC_REFUSED, dict(state="unknown"), False), (uv.RC_REFUSED, {}, True), (uv.RC_PERMANENT, {}, True)])
def test_supervisor_refusal_on_a_chip_that_may_be_changed_restores_first(sup, rc, extra, record):
    x = sup(chips=(1,))
    (x.uvdir / "apply.rc").write_text(str(rc))
    (x.uvdir / "apply.json").write_text(json.dumps(extra))
    if record:
        uv.Store(uv.Driver(1, x.sys)).save_state(dict(set_mv=690, mode="pin", heartbeat=1))
    x.until(lambda: x.running(1), "chip 1 started")
    assert x.calls() == ["apply 1 --profile --json", "restore 1 --json"] and x.applied(1) == [""] and x.s.chips[1].uv_off


def test_supervisor_permanently_refused_restore_is_not_retried(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    (x.uvdir / "restore.rc").write_text(str(uv.RC_PERMANENT))            # e.g. the reset tool was replaced by an untested version
    open(x.s.stop_file(1), "a").close()
    x.until(lambda: x.s.chips[1].state == "DISABLED", "chip 1 disabled")
    ch = x.s.chips[1]
    assert "refused for good" in ch.note and "fake failure" in ch.note and "-r 0,1 --no_reinit" in ch.note and not ch.uv_restore_due
    n = len(x.calls())
    x.tick(5)
    assert len(x.calls()) == n and len(x.applied(1)) == 1


def test_supervisor_overvoltage_code_at_apply(sup):
    x = sup(chips=(1,))
    (x.uvdir / "apply.rc").write_text(str(uv.RC_OVERVOLT))               # the tool met an over-voltage reading and reset the board
    x.tick()
    ch = x.s.chips[1]
    assert "over-voltage reading during apply" in ch.uv_off and ch.state == "IDLE" and ch.uv is None and ch.t_next > time.time() + 30
    assert x.calls() == ["apply 1 --profile --json"] and not (x.L / "chip1" / "applied.txt").exists() and not x.s.blocked


def test_supervisor_gives_up_on_a_board_whose_event_reset_did_not_happen(sup):
    x = sup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.tick()
    x.s.resets[0] = time.time()                                          # a reset of this board already ran in the last hour
    x.set_trips(1, 1)
    x.until(lambda: 0 in x.s.uv_given_up, "no reset possible")
    assert not x.resets() and not x.s.uv_events
    x.tick()
    assert x.s.thermal                                                   # from here on the trip is a thermal halt, as at defaults
    x.stop()


def test_supervisor_poll_keeps_the_recorded_heartbeat_current(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    st = uv.Store(uv.Driver(1, x.sys))
    st.save_state(dict(set_mv=680, mode="pin", heartbeat=100, hb_stamp=ago(5000)))
    n = len(x.calls())
    x.sysfile(1, "tt_heartbeat").write_text("50100\n")
    x.tick()
    rec = st.state()
    assert rec["heartbeat"] == 50100 and uv.age_s(rec["hb_stamp"]) < 5 and "reset_seen" not in rec
    x.sysfile(1, "tt_heartbeat").write_text("50200\n")
    x.tick()
    assert st.state()["heartbeat"] == 50100                              # not on every poll
    x.sysfile(1, "tt_heartbeat").write_text("40\n")                      # the counter restarted: the chip was reset while it mined
    x.tick()
    assert st.state()["reset_seen"] and any("heartbeat counter restarted" in m for m in x.said)
    x.sysfile(1, "tt_heartbeat").write_text("90000\n")                   # later, far above the recorded value again
    x.tick(2)
    assert st.state()["reset_seen"] and st.state()["heartbeat"] == 50100 and len(x.calls()) == n   # telemetry only: no tool call
    x.stop()


def test_status_screen_names_the_chips_of_a_blocked_board(tmp_path):
    L = tmp_path / "logs"
    L.mkdir()
    (L / "supervisor-status.json").write_text(json.dumps(dict(t=time.time(), stop_all=False, thermal=None, halted=False, pool={}, chips={}, pair_recover={},
                                                               resets={}, undervolt="profile", blocked={"2": dict(chips=[2], why="reset not confirmed")})))
    r = subprocess.run([sys.executable, os.path.join(PY, "status.py"), str(L)], capture_output=True, text=True, env=dict(os.environ, PEARL_ARCH="blackhole"))
    assert r.returncode == 0, r.stderr
    assert "!! board 2: reset not confirmed" in r.stdout and "2,3" not in r.stdout


# ------------------------------------------------------------------------------------- survivors of the mutation pass
def test_exact_bounds_of_the_small_rules(tmp_path):
    assert [uv.in_default_window(dict(vcore_mv=v)) for v in (702, 703, 728, 729)] == [False, True, True, False]
    top = int(uv.HB_HZ * uv.CAL_RESET_S)
    assert [uv.fresh_reset(dict(heartbeat=h)) for h in (-1, 0, top - 1, top)] == [False, True, True, False]
    fresh(FakeDriver(), tmp_path, floor=700)
    with pytest.raises(uv.Permanent):
        fresh(FakeDriver(), tmp_path, floor=701)
    drv = FakeDriver()
    u = fresh(drv, tmp_path)
    drv.aiclk, drv.cur = uv.IDLE_MHZ, uv.IDLE_A      # exactly at the idle limits: idle
    u.idle()
    for k, v in (("aiclk", uv.IDLE_MHZ + 1), ("cur", uv.IDLE_A + 0.5)):
        d = FakeDriver()
        setattr(d, k, v)
        with pytest.raises(uv.Refused):
            fresh(d, tmp_path).idle()


def test_driver_attribute_errors_are_told_apart(tmp_path):
    sysd = fake_sysfs(tmp_path / "sys")
    with pytest.raises(uv.BoardGone) as e:
        uv.Driver(9, sysd).attr("tt_heartbeat")      # no such chip: gone, not "driver too old"
    assert not isinstance(e.value, uv.NoHeartbeat)
    os.unlink(tmp_path / "sys" / "tenstorrent!3" / "tt_heartbeat")
    with pytest.raises(uv.NoHeartbeat):
        uv.Driver(3, sysd).attr("tt_heartbeat")
    with pytest.raises(uv.Permanent) as e:
        uv.Driver(3, sysd).check_driver()
    assert "does not provide tt_heartbeat" in str(e.value)
    uv.Driver(2, sysd).check_driver()
    os.unlink(tmp_path / "sys" / "tenstorrent!2" / "tt_serial")          # another chip's serial unreadable: not this board's chip
    assert uv.Driver(1, sysd).pair() == [0, 1]
    drv = FakeDriver()

    def old_driver():
        raise uv.Permanent("the driver does not provide tt_heartbeat")
    drv.check_driver = old_driver
    with pytest.raises(uv.Permanent):
        fresh(drv, tmp_path).apply(695, "pin")       # checked before anything is sent
    assert not drv.sent


def test_holders_ignores_vanished_processes_and_reads_the_comm_name(tmp_path, monkeypatch):
    drv = uv.Driver(1, fake_sysfs(tmp_path / "sys"))
    drv.proc = fake_proc(tmp_path / "proc", {41: (["python3", "/opt/x/worker.py"], [drv.dev]), 42: (["python3", "x.py"], ["/dev/null", "/gone"])})
    (tmp_path / "proc" / "43").mkdir()               # a process that ended while it was looked at: no fd directory
    os.symlink("/nonexistent/x", tmp_path / "proc" / "42" / "fd" / "9")
    assert sorted(drv.holders()) == [41]
    (tmp_path / "proc" / "41" / "comm").write_text("tt_power_mon\n")     # the kernel's name for the process is on the list
    monkeypatch.setenv("PEARL_ALLOWED_HOLDERS", "tt_power_mon")
    assert drv.holders() == {}


def test_health_check_stands_before_the_clock_limit_and_force_messages(rig, tmp_path):
    drv, u = rig
    drv.curve_noise = 7
    with pytest.raises(uv.Unhealthy):
        u.apply(695, "force")
    assert not [x for x in drv.sent if x[0] not in uv.READ_MSGS]         # no host fmax, no FORCE_VDD after a failed check
    drv.curve_noise = 0
    fresh(drv, tmp_path).apply(695, "force")
    fresh(drv, tmp_path).restore()
    n = len(drv.sent)
    drv.curve_noise = 7
    with pytest.raises(uv.Unhealthy):
        fresh(drv, tmp_path).restore()               # at defaults: no write would have checked it
    assert not [x for x in drv.sent[n:] if x[0] not in uv.READ_MSGS]


def test_force_mode_checks_the_reading_after_force_vdd(tmp_path):
    drv = FakeDriver()
    drv.tel_hook = lambda d: setattr(d, "rb_shift", -20 if d.forced == 700 else 0)     # the voltage moves when FORCE_VDD is sent
    with pytest.raises(uv.Unhealthy) as e:
        fresh(drv, tmp_path).apply(690, "force")
    assert "after FORCE_VDD" in str(e.value) and not drv.writes()


def test_reset_verification_survives_unreadable_telemetry(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.write_as = 1714
    orig, n = drv.reset_board, [0]

    def reset():
        rc = orig()
        n[0] = 3                                     # the chip is off the bus for the first reads after the reset
        return rc

    def hook(d):
        if n[0]:
            n[0] -= 1
            d.tel_fail = n[0] > 0
    drv.reset_board, drv.tel_hook = reset, hook
    with pytest.raises(uv.Overvolt):
        u.write_step(690)
    assert drv.resets == 1 and u.store.state() is None


def test_calibration_is_refreshed_only_where_a_reset_is_shown(rig, tmp_path):
    drv, u = rig
    u.apply(680, "pin")
    cal0 = u.store.cal()
    drv.hb = 900000
    u.store.save_state(dict(u.store.state(), reset_seen="2026-12-15T00:00:00Z"))      # marked, but the chip still reads 680 mV
    n = fresh(drv, tmp_path)
    assert n.current_set() is None and n.store.cal() == cal0             # not a default reading: nothing to learn from it
    u2 = fresh(FakeDriver(), tmp_path / "b")
    drv2 = u2.drv
    u2.apply(680, "pin")
    drv2.reset_board()
    drv2.rb_shift, drv2.hb = 9, 900000 - 100           # reset shown by the counter (below the recorded one), reading 9 mV up
    u2.store.save_state(dict(u2.store.state(), heartbeat=900000, hb_stamp=ago(0)))
    n2 = fresh(drv2, tmp_path / "b")
    assert n2.current_set() is None and abs(n2.store.cal() - 9) <= 1
    u3 = fresh(FakeDriver(), tmp_path / "c")         # the same through restore
    drv3 = u3.drv
    u3.apply(680, "pin")
    drv3.reset_board()
    drv3.rb_shift, drv3.hb = 9, 900000 - 100
    u3.store.save_state(dict(u3.store.state(), heartbeat=900000, hb_stamp=ago(0)))
    w = len(drv3.writes())
    fresh(drv3, tmp_path / "c").restore()
    assert abs(u3.store.cal() - 9) <= 1 and len(drv3.writes()) == w and u3.store.state() is None


def test_calibrate_guards(tmp_path):
    drv = FakeDriver()
    u = fresh(drv, tmp_path)
    drv.hb = 50
    drv.held = {7: "pool_miner.py"}
    with pytest.raises(uv.Refused) as e:
        u.recalibrate()                              # a held chip is not idle at defaults
    assert "held by" in str(e.value) and not u.store.has_cal()
    drv.held = {}
    u.store.save_state(dict(overvolt_reset_failed="x", marker_stamp=ago(-3600)))   # a marker no reset is shown for
    with pytest.raises(uv.ResetFailed):
        u.recalibrate()
    u.store.save_state(dict(set_mv=690, heartbeat=5000, hb_stamp=ago(0)))   # a record from before the reset
    assert u.recalibrate()["calibrated"] and u.store.state() is None


def test_profile_takes_the_default_reading_before_its_first_row(tmp_path):
    drv = FakeDriver()
    st = uv.Store(drv, str(tmp_path / "cfg"))
    st.save_cal(0.0)
    drv.rb_shift = 6
    runner = FakeRunner(drv)
    orig, seen = runner.golden, []

    def golden(*a):
        seen.append(st.cal())
        return orig(*a)
    runner.golden = golden
    clock = iter(range(0, 10 ** 9, 30))
    uv.Profiler(fresh(drv, tmp_path), runner, str(tmp_path / "log"), clock=lambda: next(clock)).run()
    assert abs(seen[0] - 6) <= 1


@pytest.mark.parametrize("res,rc", [(dict(hang=False, stuck="", chosen_mv=680), 0), (dict(hang=False, stuck="", chosen_mv=None), uv.RC_NOT_CLEAN),
                                    (dict(hang=False, stuck="restore failed", chosen_mv=680), uv.RC_UNHEALTHY), (dict(hang=True, stuck="x", chosen_mv=None), uv.RC_HANG)])
def test_cli_profile_exit_codes(tmp_path, monkeypatch, capsys, res, rc):
    monkeypatch.setattr(uv, "Driver", FakeDriver)
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg"))
    made = []

    class Stub:
        def __init__(self, u, runner, logdir, **kw):
            made.append((logdir, kw))

        def run(self):
            return dict(res)
    monkeypatch.setattr(uv, "Profiler", Stub)
    assert uv.main(["profile", "1", "--json", "--logdir", str(tmp_path / "l"), "--quick"]) == rc
    assert json.loads(capsys.readouterr().out) == res and made[0][0] == str(tmp_path / "l") and made[0][1]["quick"] is True
    assert uv.main(["restore", "1", "--json"]) == 0 and len(made) == 1   # only the profile command starts a search


def test_supervisor_overvoltage_verified_at_once(sup):
    x = sup(chips=(1,))                              # the board's other chip is not in the chip list
    x.until(lambda: x.running(1), "chip 1 started")
    cal = [uv.Store(uv.Driver(c, x.sys)) for c in (0, 1)]
    for s in cal:
        s.save_cal(0.0)
    smi_script(x, fix=(0, 1), mv=724)                # after the reset both chips read 7 mV above their old default
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("900\n")
    x.tick()
    assert x.resets() == ["-r 0,1 --no_reinit"] and "verified" in x.s.blocked[0] and x.s.chips[1].uv is None
    assert os.path.exists(x.s.stop_file(1)) and not x.running(1)        # its miner was told to stop
    assert uv.Store(uv.Driver(1, x.sys)).state() is None
    assert [round(s.cal()) for s in cal] == [7, 7]                       # a verified reset refreshes both default readings
    y = sup(chips=(1,))
    y.until(lambda: y.running(1), "chip 1 started")
    y.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("900\n")
    y.tick()                                         # not verified, one chip in the list: blocked without an error
    assert "not confirmed" in y.s.blocked[0] and y.s.chips[1].uv


def test_supervisor_apply_that_reports_nothing_is_not_taken_as_applied(sup):
    x = sup(chips=(1,))
    (x.uvdir / "apply.out").write_text("garbage")
    x.until(lambda: x.running(1), "chip 1 started")
    assert x.calls() == ["apply 1 --profile --json", "restore 1 --json"] and x.applied(1) == [""] and x.s.chips[1].uv is None


def test_supervisor_restores_before_a_start_at_defaults(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    ch = x.s.chips[1]
    (x.uvdir / "restore.rc").write_text(str(uv.RC_REFUSED))             # its restore after the exit is refused for now
    open(x.s.stop_file(1), "a").close()
    x.until(lambda: ch.uv_restore_due, "restore refused")
    ch.uv_off, ch.uv_restore_due = "switched off for this chip", False   # and under-volting is off for it by now
    (x.uvdir / "restore.rc").write_text(str(uv.RC_UNHEALTHY))
    n = len(x.calls())
    x.tick()
    assert x.calls()[n:] == ["restore 1 --json"] and ch.state == "DISABLED" and len(x.applied(1)) == 1   # still lowered: not started
    z = sup(chips=(1,))
    z.until(lambda: z.running(1), "chip 1 started")
    zc = z.s.chips[1]
    open(z.s.stop_file(1), "a").close()
    (z.uvdir / "restore.rc").write_text(str(uv.RC_REFUSED))
    z.until(lambda: zc.uv_restore_due, "restore refused")
    zc.uv_off, zc.uv_restore_due = "switched off for this chip", False
    (z.uvdir / "restore.rc").unlink()
    z.until(lambda: z.running(1) and len(z.applied(1)) == 2, "restarted at defaults")
    assert z.calls()[-1] == "restore 1 --json" and z.applied(1)[-1] == "" and zc.uv is None


def test_supervisor_set_value_raised_to_the_floor_is_off(sup):
    x = sup(undervolt="690", chips=(1,))
    uv.Store(uv.Driver(1, x.sys)).record_voltage_event(dict(set_mv=690), 10)   # 690 + 10: nothing left below 700 mV
    x.until(lambda: x.running(1), "chip 1 started")
    assert x.calls() == [] and "firmware floor" in x.s.chips[1].uv_off and x.applied(1) == [""]


def test_supervisor_start_skips_a_chip_whose_identity_cannot_be_read(sup):
    x = sup(chips=(0, 1))
    os.unlink(x.sysfile(0, "tt_serial"))
    uv.Store(uv.Driver(1, x.sys)).save_state(dict(set_mv=680, mode="pin", heartbeat=1))
    x.s.uv_startup()
    assert x.calls() == ["restore 1 --json"]


def test_small_guards_a_second_mutation_pass_found_unprotected(tmp_path):
    drv = FakeDriver()
    drv.held, drv.cur = {7: "pool_miner.py"}, 180.0    # a loaded chip a miner holds, nothing on record
    for vreg, allowed in ((670, True), (665, False)):  # judged by its loaded readback against 670 mV set
        drv.vreg = vreg
        assert fresh(drv, tmp_path).messages_allowed() is allowed
    d2 = FakeDriver()
    d2.curve = lambda f: 500                         # two equal answers, but not a plausible voltage
    with pytest.raises(uv.Unhealthy):
        fresh(d2, tmp_path / "b").health()
    d3 = FakeDriver()
    u3 = fresh(d3, tmp_path / "c")
    assert not u3.store.has_cal() and not u3.at_defaults(d3.telemetry())   # no reading on file: nothing concluded

    d4 = FakeDriver()
    d4.curve = lambda f: 698 if f <= 820 else 702    # crosses the floor at 820 MHz: outside the plausible range
    with pytest.raises(uv.Permanent) as e:
        fresh(d4, tmp_path / "d").floor_mhz()
    assert "plausible range" in str(e.value)


def test_cli_unknown_state_is_named_in_the_json(tmp_path, monkeypatch, capsys):
    sysd = fake_sysfs(tmp_path / "sys")
    uv.Store(uv.Driver(1, sysd), str(tmp_path / "cfg" / "undervolt")).save_cal(-12.0)   # reads 12 mV above this chip's default
    rc, out = cli(monkeypatch, tmp_path, capsys, ["apply", "1", "--set", "695", "--json"], sysd)
    assert rc == uv.RC_REFUSED and json.loads([x for x in out.splitlines() if x.startswith("{")][0])["state"] == "unknown"


def test_supervisor_voltage_check_is_armed_only_while_our_miner_runs(sup):
    x = sup(chips=(1,))
    (x.uvdir / "apply.rc").write_text(str(uv.RC_UNHEALTHY))             # the apply failed halfway ...
    (x.uvdir / "restore.rc").write_text(str(uv.RC_UNHEALTHY))           # ... and so did the restore
    x.tick()
    assert x.s.chips[1].state == "DISABLED" and x.s.chips[1].uv          # shown as possibly lowered
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("806\n")   # another program at light load, firmware's own voltage
    x.tick(2)
    assert x.resets() == [] and not x.s.blocked                          # not mining under-volted: no reset under it
    y = sup(chips=(1,))
    y.until(lambda: y.running(1), "chip 1 started")
    y.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("70000\n")  # however absurd, while our miner runs
    y.tick()
    assert y.resets() == ["-r 0,1 --no_reinit"] and 0 in y.s.blocked


def test_supervisor_retest_counts_only_mining_at_defaults(sup):
    x = sup(chips=(1,))
    ch = x.s.chips[1]
    for state, uvset in (("IDLE", None), ("RUNNING", dict(set_mv=680))):
        ch.state, ch.uv = state, uvset
        ch.uv_retest = dict(done_s=0.0, need_s=60.0, uv=dict(set_mv=680), trips=[0, 1], evidence={}, temp_max_mc=0)
        x.s.t_retest = time.time() - 3
        x.s.uv_retest_tick()
        assert ch.uv_retest["done_s"] == 0.0                              # not mining, or not at defaults: no re-test time
    ch.uv = None
    x.s.t_retest = time.time() - 3
    x.s.uv_retest_tick()
    assert ch.uv_retest["done_s"] > 2


def test_supervisor_own_miner_is_not_a_foreign_holder(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    ch = x.s.chips[1]
    x.foreign = {1: {ch.proc.pid: "run_chip.sh 1"}}                     # the device holder is our own miner
    ch.t_foreign = 0
    x.tick()
    assert ch.uv_foreign == "" and not [m for m in x.said if "FOREIGN HOLDER" in m]
    x.foreign = {}
    x.stop()


def test_firmware_status_word_of_an_answer_is_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("PEARL_DEV_DIR", str(tmp_path))
    (tmp_path / "1").write_text("")
    status = [0]

    def ioctl(fd, req, buf):                         # the answer arrives at once, with the given status word
        if uv.struct.unpack(uv.Driver.FMT, bytes(buf))[1] == uv.Driver.POLL:
            buf[:] = uv.struct.pack(uv.Driver.FMT, 48, uv.Driver.POLL, 0, 0, status[0], 812, 0, 0, 0, 0, 0, 0)
    monkeypatch.setattr(uv.fcntl, "ioctl", ioctl)
    assert uv.Driver(1).msg(uv.MSG_GET_AICLK)[1] == 812
    status[0] = 0x2
    with pytest.raises(uv.Unhealthy) as e:
        uv.Driver(1).msg(uv.MSG_GET_AICLK)
    assert "firmware status" in str(e.value)


def test_third_pass_survivors(rig, tmp_path):
    assert uv.reset_seen_since(dict(heartbeat=800), 100) and not uv.reset_seen_since(dict(heartbeat=1000), 100)   # 100 s at 10 per second
    drv, u = rig
    u.apply(680, "pin")
    u.store.save_state(dict(u.store.state(), rb_cal=40.0))                # an offset outside the load line's tolerance is not used
    assert fresh(drv, tmp_path).current_set()["set_mv"] == 680
    drv.held = {7: "pool_miner.py"}
    n = len(drv.sent)
    with pytest.raises(uv.Refused):
        fresh(drv, tmp_path).restore()
    assert len(drv.sent) == n                                            # a held chip gets no message at all from restore
    drv.held = {}
    drv.tel_hook = lambda d: setattr(d, "aiclk", 900 if (uv.MSG_SET_ASIC_HOST_FMAX, 0, 1) in d.sent else 800)
    with pytest.raises(uv.Unhealthy) as e:
        fresh(drv, tmp_path).restore()               # the clock is not idle after the limit was removed: not the defaults
    assert "not the defaults" in str(e.value)


def test_supervisor_reset_verification_needs_the_default_reading_and_blocks_meanwhile(sup, monkeypatch):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    for c in (0, 1):
        uv.Store(uv.Driver(c, x.sys)).save_cal(0.0, dict(vcore_mv=717, cur_a=16.0))
    smi_script(x, fix=(0, 1), mv=740)                # the counters restart, but 23 mV above the chips' own default
    orig, during = x.s.reset_pair_now, []
    monkeypatch.setattr(x.s, "reset_pair_now", lambda pair, why: during.append(dict(x.s.blocked)) or orig(pair, why))
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("900\n")
    x.tick()
    assert during and 0 in during[0]                 # the board is blocked while its reset runs
    assert "not confirmed" in x.s.blocked[0] and x.s.chips[1].uv


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
@pytest.mark.parametrize("where,args", [("write", ["apply", "1", "--set", "695"]), ("force", ["apply", "1", "--set", "695", "--mode", "force"]),
                                        ("restore", ["restore", "1"])])
def test_cli_signal_between_a_write_and_its_sample_still_gets_the_check(tmp_path, monkeypatch, capsys, sig, where, args):
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(uv, "Driver", SignalDriver)
    monkeypatch.setattr(SignalDriver, "sig", sig, raising=False)
    monkeypatch.setattr(SignalDriver, "sig_in", where)
    monkeypatch.setattr(uv.Undervolt.__init__, "__defaults__", (None, uv.V_FLOOR, False, print, lambda s: None))
    assert uv.main(args + ["--json"]) == uv.RC_OVERVOLT and SignalDriver.last.resets == 1   # the reaction, not exit code 130
    assert SignalDriver.last.vreg == 700 and "Traceback" not in capsys.readouterr().err
    monkeypatch.setattr(SignalDriver, "high", False)                     # the message did no harm: checked, then interrupted
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg2"))
    assert uv.main(args + ["--json"]) == uv.RC_INTERRUPTED and SignalDriver.last.resets == 0


def test_signals_held_during_the_check_are_dropped_not_lost_for_good():
    old = signal.signal(signal.SIGINT, signal.default_int_handler)   # an earlier test may have left its own handler
    try:
        try:
            with uv.held_signals():
                os.kill(os.getpid(), signal.SIGINT)  # a second Ctrl-C while the check after a write runs
                time.sleep(0.05)
            time.sleep(0.05)
        except KeyboardInterrupt:
            pytest.fail("a SIGINT during the check was not dropped")
        with pytest.raises(KeyboardInterrupt):       # and the handler is back for the next one
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(1)
    finally:
        signal.signal(signal.SIGINT, old)


def test_a_hangup_is_held_like_an_interrupt_during_the_check():
    assert signal.SIGHUP in uv.held_signals.SIGS
    old = signal.signal(signal.SIGHUP, uv._on_signal)
    try:
        with uv.held_signals():
            os.kill(os.getpid(), signal.SIGHUP)       # the terminal closes while the check after a write runs
            time.sleep(0.05)
        with pytest.raises(uv.Interrupted):
            os.kill(os.getpid(), signal.SIGHUP)
            time.sleep(1)
    finally:
        signal.signal(signal.SIGHUP, old)


def test_search_compares_the_reading_with_760_while_it_mines(tmp_path):
    def high(d):
        if d.held and not d.resets:
            d.vreg = 790                               # a reading above 760 mV while the offline miner runs
    drv = FakeDriver()
    drv.tel_hook = high
    reset = drv.reset_board

    def reset_board():                                 # the reset ends the miner's load too
        drv.held, drv.cur, drv.aiclk = {}, 16.0, 800
        return reset()
    drv.reset_board = reset_board
    clock = iter(range(0, 10 ** 9, 30))
    with pytest.raises(uv.Overvolt):
        uv.Profiler(fresh(drv, tmp_path), FakeRunner(drv), str(tmp_path / "log"), quick=True, clock=lambda: next(clock)).run()
    assert drv.resets == 1 and os.path.exists(tmp_path / "log" / "v685" / "mine" / "STOP")


def test_search_stops_at_the_supervisors_temperature_limit(tmp_path):
    def hot(d):
        if d.held:
            d.temp = 84.0
    drv = FakeDriver()
    drv.tel_hook = hot
    drv.temp_max_c = lambda: 82.0                        # the driver's maximum is lower than 85 C: it counts
    clock = iter(range(0, 10 ** 9, 30))
    runner = FakeRunner(drv)
    p = uv.Profiler(fresh(drv, tmp_path), runner, str(tmp_path / "log"), quick=True, clock=lambda: next(clock)).run()
    assert p["chosen_mv"] is None and "above the limit of 82 C" in p["steps"][0]["why"] and runner.stopped_early
    assert drv.vreg == 700 and drv.pin is None


def test_interrupt_during_golden_mode_waits_for_it_then_restores(tmp_path):
    drv = FakeDriver()
    u = fresh(drv, tmp_path)
    u.apply(690, "pin")

    class Golden:
        n = 0

        def poll(self):
            self.n += 1
            if self.n > 3:
                drv.held = {}
                return 0
            drv.held = {98: "miner.py golden"}
            return None
    runner = FakeRunner(drv)
    runner.current = Golden()
    pr = uv.Profiler(u, runner, str(tmp_path / "log"), poll_s=0.01)
    pr.interrupted()
    assert runner.current.n > 3 and drv.vreg == 700 and drv.pin is None and u.store.state() is None


def test_reset_window_is_the_chips_own(tmp_path):
    assert uv.reset_window(None, 16.0) == uv.DEFAULT_ABS
    lo, hi = uv.reset_window(dict(rb_cal=0.0, default_mv=740, default_a=16.0), 16.0)
    assert (lo, hi) == (740 - uv.RESET_TOL, min(uv.DEFAULT_ABS[1], 740 + uv.RESET_TOL))
    assert uv.reset_window(dict(rb_cal=0.0, default_mv=717, default_a=16.0), 16.0) == (717 - uv.RESET_TOL, 717 + uv.RESET_TOL)
    assert uv.reset_window(dict(rb_cal=2.0), 16.0)[0] == pytest.approx(700 + 20.5 - 0.199 * 16 + 2 - uv.RESET_TOL)
    for cal, mv, cleared in ((None, 740, True), (dict(default_mv=717, default_a=16.0), 740, False), (dict(default_mv=738, default_a=16.0), 740, True)):
        drv = FakeDriver()                           # a chip that idles at 740 mV at defaults (curve above the floor)
        st = uv.Store(drv, str(tmp_path / f"c{mv}{cleared}{bool(cal)}"))
        if cal:
            uv.write_json(st.cal_path, dict(cal, rb_cal=0.0))
        st.save_state(dict(overvolt_reset_failed="x", marker_stamp=ago(600), marker_hb=900000))
        drv.hb, drv.rb_shift = 50, 740 - 717
        u = uv.Undervolt(drv, st, log=lambda m: None, sleep=lambda s: None)
        if cleared:
            u.check_marker()
            assert st.state() is None
        else:
            with pytest.raises(uv.ResetFailed):
                u.check_marker()


def test_overvoltage_event_disables_the_profile_until_profiled_again(rig, tmp_path):
    drv, u = rig
    u.store.save_profile(good_profile(drv))
    u.apply(695, "pin")
    drv.write_as = 1714
    with pytest.raises(uv.Overvolt):
        u.write_step(690)
    p = u.store.raw_profile()
    assert len(p["overvolt_events"]) == 1 and "over-voltage reading" in p["disabled"]
    with pytest.raises(uv.NoProfile) as e:
        u.store.profile()
    assert "over-voltage" in str(e.value)
    s = fresh(drv, tmp_path).status()
    assert s["overvolt_events"] == 1 and "over-voltage" in s["profile_note"]
    clock = iter(range(0, 10 ** 9, 30))
    uv.Profiler(fresh(drv, tmp_path), FakeRunner(drv), str(tmp_path / "log"), clock=lambda: next(clock)).run()
    p = u.store.raw_profile()
    assert not p.get("disabled") and len(p["overvolt_events"]) == 1 and u.store.profile()["chosen_mv"]


def test_supervisor_overvoltage_event_disables_the_chips_profile(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    smi_script(x, fix=(0, 1))
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("900\n")
    x.tick()
    assert "verified" in x.s.blocked[0]
    assert "over-voltage" in uv.Store(uv.Driver(1, x.sys)).raw_profile()["disabled"]
    assert not uv.Store(uv.Driver(0, x.sys)).raw_profile()                # the partner chip read nothing high


def test_reset_verification_survives_a_reset_command_that_returns_late(rig):
    drv, u = rig
    u.apply(695, "pin")
    drv.hb = 400000                                  # a chip that had been running for a long time
    orig = drv.reset_board

    def late():                                      # the chip restarted early in a command that took 70 s
        rc = orig()
        drv.hb = 700
        return rc
    drv.reset_board, drv.write_as = late, 1714
    with pytest.raises(uv.Overvolt):
        u.write_step(690)
    assert drv.resets == 1


def test_supervisor_verification_survives_a_reset_command_that_returns_late(sup):
    x = sup(chips=(1,))
    x.until(lambda: x.running(1), "chip 1 started")
    for c in (0, 1):
        x.sysfile(c, "tt_heartbeat").write_text("400000\n")
    smi_script(x, fix=(0, 1))
    script(x.tmp / "tool" / "tt-smi", (x.tmp / "tool" / "tt-smi").read_text().replace("echo 3 >", "echo 700 >"))
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("900\n")
    x.tick()
    assert "verified" in x.s.blocked[0] and "not confirmed" not in x.s.blocked[0]


def test_a_wall_clock_step_neither_clears_a_marker_nor_drops_a_record(rig, tmp_path, monkeypatch):
    drv, u = rig
    u.apply(690, "pin")
    rec = u.store.state()
    marked = uv.Store(FakeDriver(chip=0), u.store.dir)
    marked.drv.hb = 400000                           # ran through: no reset
    marked.save_state(dict(overvolt_reset_failed="x", marker_stamp=ago(10)))
    real = time.time
    monkeypatch.setattr(uv.time, "time", lambda: real() + 30 * 86400)   # the wall clock jumps a month ahead
    with pytest.raises(uv.ResetFailed):
        uv.Undervolt(marked.drv, marked, log=lambda m: None, sleep=lambda s: None).check_marker()
    assert fresh(drv, tmp_path).current_set()["set_mv"] == 690 and u.store.state()["heartbeat"] >= rec["heartbeat"]
    st = u.store.state()
    st["hb_stamp"] = dict(boot="another-boot", mono=0.0)   # a stamp of another boot gives no age: the rate rule is not used
    u.store.save_state(st)
    drv.hb += 5
    assert fresh(drv, tmp_path).current_set()["set_mv"] == 690
    assert uv.age_s(dict(boot="another-boot", mono=0.0)) is None and uv.age_s(ago(5)) == pytest.approx(5, abs=1)


def test_fresh_reset_lasts_ten_minutes():
    assert uv.CAL_RESET_S == 600
    assert uv.fresh_reset(dict(heartbeat=5999)) and not uv.fresh_reset(dict(heartbeat=6000))


@pytest.mark.parametrize("var,val", [("PEARL_UNDERVOLT_STEP_MV", "ten"), ("PEARL_UNDERVOLT_RETEST_MIN", "x5"), ("PEARL_UNDERVOLT_LIMIT_MARGIN_C", "")])
def test_supervisor_bad_policy_variable_is_a_message_not_a_traceback(tmp_path, var, val):
    r = subprocess.run([sys.executable, os.path.join(PY, "supervisor.py"), "--config", "none", "--logdir", str(tmp_path)],
                       env=dict(os.environ, **{var: val}), capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "invalid" in r.stderr and "Traceback" not in r.stderr


def test_a_marker_written_during_a_restore_survives_its_end(rig, tmp_path):
    drv, u = rig
    u.apply(690, "pin")
    orig = drv.msg

    def supervisor_marks(code, *w, timeout=3.0):    # the supervisor's poll marks the board while the tool restores
        if code == uv.MSG_FORCE_VDD and w == (0,):
            uv.Store(drv, u.store.dir).mark_overvolt("over-voltage reading 900 mV on chip 0", 1)
        return orig(code, *w, timeout=timeout)
    drv.msg = supervisor_marks
    fresh(drv, tmp_path).restore()
    assert u.store.state()["overvolt_reset_failed"].endswith("chip 0")


def test_survivors_of_the_third_review_pass(rig, tmp_path):
    assert not uv.reset_seen_since(dict(heartbeat=-1), 100, 50)         # a negative counter is no evidence
    drv, u = rig
    u.apply(695, "pin")
    cal = uv.read_json(u.store.cal_path)
    assert cal["default_a"] == drv.cur and abs(cal["default_mv"] - 717) <= 1   # the reading itself is kept, not only its offset
    orig, later = drv.msg, []

    def lagging(code, *w, timeout=3.0):              # the regulator reaches the bad value only after a moment
        if code == uv.MSG_SET_VOLTAGE:
            drv.sent.append((code,) + tuple(w))
            later.append(1714)
            raise KeyboardInterrupt
        return orig(code, *w, timeout=timeout)

    def settle(seconds):
        if later:
            drv.vreg = later.pop()
    drv.msg, u.sleep = lagging, settle
    try:                                             # the check after the interrupt waits for the reading to settle
        u.write_step(690)
        pytest.fail("no reaction")
    except uv.Overvolt:
        pass
    except KeyboardInterrupt:
        pytest.fail("interrupted before the settled reading was checked")
