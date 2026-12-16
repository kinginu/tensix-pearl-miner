"""Under-volting and GDDR parking together: the supervisor harness of test_undervolt.py with a fake miner that holds
its chip, parks after the open and wakes before the close (or on the hang exit), as miner/py/gddr.py does.

Every event goes into one timeline: the miner's open / park / wake / close, every call of the fake under-volt tool
with whether the chip was held at that moment, every board reset. No test reaches a device, tt-smi or the real
configuration directory (test_undervolt.py's isolation applies: fake sysfs, fake tool, fake tt-smi, PEARL_CONFIG_DIR).
"""

import builtins
import json
import os
import subprocess
import sys
import time

import pytest

from test_gddr import Clock, FakeIo   # these put miner/py on sys.path
from test_undervolt import PY, TOOL, Sup, again, script

import gddr  # noqa: E402
import undervolt as uv  # noqa: E402

RUN_CHIP = """#!/bin/bash
# run_chip.sh CHIP LOGDIR --stop-file F ...: holds its chip (HELD), parks, waits for the stop file, wakes, closes.
# LOGDIR/EXIT_RC: the hang exit right after the park (wake, exit without close).
c=$1; d=$2; T=$FAKE_TIMELINE
mkdir -p "$d"; echo "$PEARL_UNDERVOLT_APPLIED" >> "$d/applied.txt"
touch "$d/HELD"; echo "open $c" >> "$T"; echo "park $c" >> "$T"
if [ -e "$d/EXIT_RC" ]; then echo "wake $c" >> "$T"; rm -f "$d/HELD"; echo "exit $c" >> "$T"; exit "$(cat "$d/EXIT_RC")"; fi
while [ ! -e "$4" ]; do sleep 0.02; done
echo "stop-seen $c" >> "$T"
sleep "${FAKE_WAKE_S:-0}"
echo "wake $c" >> "$T"; rm -f "$d/HELD"; echo "close $c" >> "$T"
exit 0
"""

# the fake tool of test_undervolt.py, which first notes whether the chip's fake miner holds it
TOOL_HELD = TOOL.replace('cmd, chip = sys.argv[1], sys.argv[2]\n', 'cmd, chip = sys.argv[1], sys.argv[2]\n'
                         'held = os.path.exists(os.path.join(os.environ["FAKE_LOGS"], "chip" + chip, "HELD"))\n'
                         'open(os.environ["FAKE_TIMELINE"], "a").write(f"tool {cmd} {chip} {\'held\' if held else \'closed\'}\\n")\n')
assert TOOL_HELD != TOOL


class GSup(Sup):
    def __init__(self, tmp_path, monkeypatch, **kw):
        super().__init__(tmp_path, monkeypatch, **kw)
        self.timeline = self.tmp / "timeline.log"
        self.timeline.write_text("")
        monkeypatch.setenv("FAKE_TIMELINE", str(self.timeline))
        monkeypatch.setenv("FAKE_LOGS", str(self.L))
        monkeypatch.setenv("PEARL_SYSFS", self.sys)
        script(self.tmp / "root" / "miner" / "run_chip.sh", RUN_CHIP)
        script(self.tmp / "tool" / "undervolt", TOOL_HELD)
        self.reset_script(fix=())

    def reset_script(self, fix=(0, 1), rc=0, mv=717):
        """The fake reset command: into the timeline; the chips in `fix` look freshly reset (heartbeat, readback)."""
        lines = [f'echo "$@" >> {self.uvdir}/resets.log', f'echo "reset $2" >> {self.timeline}']
        for c in fix:
            lines += [f"echo 3 > '{self.sysfile(c, 'tt_heartbeat')}'", f"echo {mv} > '{self.sysfile(c, 'device/hwmon/hwmon0/in0_input')}'"]
        script(self.tmp / "tool" / "tt-smi", "#!/bin/bash\n[ \"$1\" = --version ] && { echo 3.1.1; exit 0; }\n" + "\n".join(lines) + f"\nexit {rc}\n")

    def events(self):
        return self.timeline.read_text().splitlines()

    def index(self, line, after=-1):
        ev = self.events()
        return next(i for i in range(after + 1, len(ev)) if ev[i] == line)

    def check_tool_never_ran_on_a_held_chip(self):
        """Every tool call saw the chip closed, and none falls between its miner's open and its close or exit."""
        held = set()
        for e in self.events():
            w = e.split()
            if w[0] == "open":
                held.add(w[1])
            elif w[0] in ("close", "exit"):
                held.discard(w[1])
            elif w[0] == "tool":
                assert w[3] == "closed" and w[2] not in held, f"tool call on a held chip: {e} in {self.events()}"


@pytest.fixture
def gsup(tmp_path, monkeypatch):
    made = []

    def make(**kw):
        made.append(GSup(tmp_path, monkeypatch, **kw))
        return made[-1]
    yield make
    for x in made:
        for ch in x.s.chips.values():
            if ch.proc and ch.proc.poll() is None:
                open(x.s.stop_file(ch.c), "a").close()
                ch.proc.wait(10)


def test_apply_and_restore_see_a_closed_chip_on_start_stop_restart_and_hang(gsup, monkeypatch):
    monkeypatch.setenv("FAKE_WAKE_S", "1")                               # the wake-up before the close takes a while
    x = gsup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    assert x.events().index("tool apply 1 closed") < x.events().index("open 1")
    open(x.s.stop_file(1), "a").close()                                  # miner restart
    x.until(lambda: len(x.applied(1)) == 2 and x.running(1), "chip 1 restarted")
    i = x.index("close 1")
    assert x.index("tool restore 1 closed", i) < x.index("tool apply 1 closed", i) < x.index("open 1", i)
    (x.L / "chip1" / "EXIT_RC").write_text("124")                        # the next start of chip 1 hangs
    open(x.s.stop_file(1), "a").close()
    x.until(lambda: x.resets(), "board reset after the hang")
    (x.L / "chip1" / "EXIT_RC").unlink()
    x.until(lambda: x.running(0) and x.running(1) and len(x.applied(1)) == 4, "both restarted after the reset")
    r = x.index("reset 0,1")
    ev = x.events()
    assert "exit 1" in ev[:r] and ev[:r][::-1].index("close 0") < ev[:r][::-1].index("open 0")   # both closed before the reset
    assert "tool restore 1 closed" not in ev[x.index("exit 1"):r]        # the hang leaves the restore to the board reset
    assert x.index("tool apply 1 closed", r) < x.index("open 1", r)
    x.stop()
    x.check_tool_never_ran_on_a_held_chip()
    assert x.events()[-1].split()[0] in ("close", "tool")


def test_trip_policy_reset_comes_after_both_miners_woke_and_closed(gsup, monkeypatch):
    monkeypatch.setenv("FAKE_WAKE_S", "1")                               # the wake-up before the close takes a while
    x = gsup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.reset_script(fix=(0, 1))
    x.set_trips(1, 1)
    x.until(lambda: x.resets() and x.running(0) and x.running(1), "board reset and restart for the re-test")
    r = x.index("reset 0,1")
    ev = x.events()
    for c in ("0", "1"):
        assert ev.index(f"wake {c}") < ev.index(f"close {c}") < r
    assert x.s.chips[1].uv is None and x.s.chips[1].uv_retest            # re-test at firmware defaults
    assert x.index("open 1", r) and "tool apply 1 closed" not in ev[r:]
    assert x.index("tool apply 0 closed", r) < x.index("open 0", r)
    x.stop()
    x.check_tool_never_ran_on_a_held_chip()


def test_overvoltage_reaction_leaves_both_features_in_a_defined_state(gsup):
    x = gsup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.reset_script(fix=(0, 1))
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("761\n")
    x.tick()
    assert x.resets() == ["-r 0,1 --no_reinit"] and "verified" in x.s.blocked[0]
    assert os.path.exists(x.s.stop_file(0)) and os.path.exists(x.s.stop_file(1))
    x.until(lambda: all(ch.state == "DISABLED" for ch in x.s.chips.values()), "both disabled")
    ev = x.events()
    for c in ("0", "1"):                                                 # each miner woke its instances before its close
        assert ev.index(f"wake {c}") < ev.index(f"close {c}")
    assert not [e for e in ev[ev.index("reset 0,1"):] if e.startswith("tool")]   # nothing sent to the blocked board
    for c in (0, 1):
        assert x.s.chips[c].uv is None and uv.Store(uv.Driver(c, x.sys)).state() is None
    assert "over-voltage" in uv.Store(uv.Driver(1, x.sys)).raw_profile()["disabled"]
    with pytest.raises(uv.NoProfile):
        uv.Store(uv.Driver(1, x.sys)).profile()                         # the tool's apply: rc 5, chip 1 mines at defaults
    assert uv.Store(uv.Driver(0, x.sys)).raw_profile() is None or not uv.Store(uv.Driver(0, x.sys)).raw_profile().get("disabled")
    x.check_tool_never_ran_on_a_held_chip()
    y = gsup()                                                           # the next start of the supervisor
    y.until(lambda: y.running(0) and y.running(1), "both started again")
    assert y.events()[:2] == ["tool apply 0 closed", "tool apply 1 closed"] or "tool restore" not in " ".join(y.events())
    assert "park 0" in y.events() and "park 1" in y.events()
    y.stop()
    y.check_tool_never_ran_on_a_held_chip()


@pytest.mark.parametrize("what", ["overvoltage", "temperature"])
def test_polls_keep_running_while_a_miner_wakes_its_gddr(gsup, monkeypatch, what):
    monkeypatch.setenv("FAKE_WAKE_S", "3")                               # a slow wake-up before the close
    x = gsup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.reset_script(fix=(0, 1))
    (x.L / "chip1" / "HOLD").write_text("")
    x.until(lambda: "stop-seen 1" in x.events(), "chip 1 waking its instances")
    if what == "overvoltage":
        x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("761\n")
        x.until(lambda: x.resets(), "the over-voltage reaction")
    else:
        x.set_temp(1, 86000)
        x.until(lambda: x.s.thermal, "the thermal halt")
    assert "close 1" not in x.events()                                   # reacted while the miner was still waking
    x.stop()


def test_gddr_code_opens_no_device_file(tmp_path, monkeypatch):
    """The holder check sees exactly the miner's own descriptor: plan, park, re-park and wake open no device file."""
    sysfs = tmp_path / "sysfs" / "tenstorrent!2"
    sysfs.mkdir(parents=True)
    (sysfs / "tt_card_type").write_text("p300c\n")
    (sysfs / "tt_fw_bundle_ver").write_text("19.15.0.0\n")
    monkeypatch.setenv("PEARL_SYSFS", str(tmp_path / "sysfs"))
    opened = []
    real_open, real_os_open = builtins.open, os.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1])
    monkeypatch.setattr(os, "open", lambda f, *a, **k: (opened.append(str(f)), real_os_open(f, *a, **k))[1])
    env = dict(TT_VISIBLE_DEVICES="2")
    plan = gddr.plan("blackhole", lambda m: None, env=env)
    clock = Clock()
    io = FakeIo(clock)
    p = gddr.Parker(io, plan, lambda m: None, clock=clock, sleep=clock.sleep)
    p.attach()
    io.foreign_power_message()
    for _ in range(4):
        clock.t += 1.1
        p.tick()
    assert p.state == "parked" and p.reparks == 1
    p.wake_all("close")
    assert opened and all(f.startswith(str(tmp_path / "sysfs")) for f in opened), opened


def test_holder_check_counts_a_miner_process_and_releases_it_at_exit(tmp_path, monkeypatch):
    """The tool's holder check on a real child process of this test holding a stand-in device file."""
    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "3").write_text("")
    monkeypatch.setenv("PEARL_DEV_DIR", str(dev))
    monkeypatch.setenv("PEARL_PROC_DIR", "/proc")
    sysfs = tmp_path / "sys" / "tenstorrent!3"
    sysfs.mkdir(parents=True)
    d = uv.Driver(3, str(tmp_path / "sys"))
    p = subprocess.Popen([sys.executable, "-c", f"import sys,time; f=open({str(dev / '3')!r}); print('open', flush=True); sys.stdin.read()"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "open"
        assert p.pid in d.holders()
    finally:
        p.stdin.close()
        p.wait(10)
    assert p.pid not in d.holders()


def test_status_screen_shows_undervolt_and_gddr_together(tmp_path):
    L = tmp_path / "logs"
    (L / "chip1").mkdir(parents=True)
    chips = {"1": dict(state="RUNNING", pid=5, restarts=1, last_rc=None, note="", held=False, pool="pool",
                       uv=dict(set_mv=685, mode="force", pin_mhz=969), uv_off="", uv_foreign="")}
    (L / "supervisor-status.json").write_text(json.dumps(dict(t=time.time(), stop_all=False, thermal=None, halted=False, pool={}, chips=chips,
                                                               pair_recover={}, resets={}, undervolt="profile")))
    (L / "chip1" / "heartbeat.json").write_text(json.dumps(dict(t=time.time(), chip=1, state="MINING", gddr=dict(
        banks="0-1", of=8, parked="2-7", state="parked", why="", reparks=2))))
    r = subprocess.run([sys.executable, os.path.join(PY, "status.py"), str(L)], capture_output=True, text=True, env=dict(os.environ, PEARL_ARCH="blackhole"))
    assert r.returncode == 0, r.stderr
    row = [x for x in r.stdout.splitlines() if x.split()[:2] == ["1", "RUNNING"]][0]
    assert " 685 " in row and " force " in row and "under-volt profile" in r.stdout
    assert "chip 1 GDDR: banks 0-1 of 8, parked 2-7, parked, re-parked 2x" in r.stdout
    hb = json.loads((L / "chip1" / "heartbeat.json").read_text())
    hb["t"] = time.time() - 300                                          # the miner died with its last heartbeat saying parked
    (L / "chip1" / "heartbeat.json").write_text(json.dumps(hb))
    r = subprocess.run([sys.executable, os.path.join(PY, "status.py"), str(L)], capture_output=True, text=True, env=dict(os.environ, PEARL_ARCH="blackhole"))
    assert "chip 1 GDDR (last heartbeat 300s ago, not current): banks 0-1 of 8, parked 2-7, parked" in r.stdout


def test_chip_notes_follow_a_reset_verified_after_an_unconfirmed_one(gsup):
    x = gsup()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("761\n")
    x.tick()                                                             # the fake reset shows no reset: not confirmed
    x.until(lambda: all(ch.state == "DISABLED" for ch in x.s.chips.values()), "both disabled")
    assert all("not confirmed" in ch.note for ch in x.s.chips.values())
    x.reset_script(fix=(0, 1))
    x.sysfile(1, "device/hwmon/hwmon0/in0_input").write_text("761\n")
    again(x)
    assert "verified" in x.s.blocked[0]
    for ch in x.s.chips.values():
        assert "not confirmed" not in ch.note and "reset and verified" in ch.note, ch.note
