"""The defaults of a plain ./mine.sh on Blackhole, tested without a device: the one-time under-volting question
(miner/py/startup.py consent), the per-chip choices at start (startup.py prepare) with a fake under-volt tool, the
dispatch type auto with its fallback (miner/py/dispatch.py, the miner, pearl-miner offline, run_chip.sh, the
supervisor), the summary block, the missing-patch notices, and that Wormhole does none of it.

Isolation as in test_undervolt.py: fake sysfs, fake tool, fake tt-smi, PEARL_CONFIG_DIR and PEARL_DISPATCH_CACHE in
tmp_path; scripts that open a chip are replaced by fakes, and the chip numbers used by bash paths have no device file.
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from test_undervolt import ROOT, PY, fake_sysfs, script, sup  # noqa: F401  (sup is a fixture)

import dispatch  # noqa: E402
import startup  # noqa: E402
import supervisor  # noqa: E402,F401  (imported now: its sysfs root is read at import, from the isolated environment)
import undervolt as uv  # noqa: E402

ADDR = "prl1pqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqen4g90"
# the notice is pinned: a change of its text must come with a new NOTICE_VERSION, so every user is asked again
NOTICE_PINS = {3: "1b570104c65f"}


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A Blackhole host of four P300c chips on fake sysfs, with its own configuration directory and dispatch cache."""
    sysfs = fake_sysfs(tmp_path / "sys")
    monkeypatch.setenv("PEARL_SYSFS", sysfs)
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("PEARL_DISPATCH_CACHE", str(tmp_path / "dispatch.json"))
    monkeypatch.setenv("PEARL_LOGDIR", str(tmp_path / "logs"))
    for v in ("PEARL_UNDERVOLT", "PEARL_ACCEPT_UNDERVOLT_RISK", "PEARL_UNDERVOLT_ASK", "PEARL_UNDERVOLT_WHY", "PEARL_UNDERVOLT_UNTESTED",
              "PB_DISPATCH_ETH", "PB_GDDR_PARK", "PB_DRAM_BANKS", "TT_METAL_HOME"):
        monkeypatch.delenv(v, raising=False)
    return tmp_path


def env(**kw):
    e = dict(os.environ)
    e.update(kw)
    return e


class Asker:
    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def __call__(self, prompt):
        self.asked.append(prompt)
        if self.answer is EOFError:
            raise EOFError
        return self.answer


def run_consent(e, tty=True, answer="yes", dry=False):
    a, said = Asker(answer), []
    r = startup.consent(e, tty=tty, ask=a, err=said.append, dry=dry)
    return r, a.asked, "\n".join(said)


# ------------------------------------------------------------------------------------------------ the question
def test_first_start_at_a_terminal_asks_once_and_records_yes(host):
    r, asked, said = run_consent(env())
    assert asked == [startup.QUESTION] and r["mode"] == "auto" and r["ack"]
    assert startup.NOTICE in said and "consent.json" in said
    rec = json.load(open(host / "cfg" / "undervolt" / "consent.json"))
    assert rec["decision"] == "accepted" and rec["notice_version"] == startup.NOTICE_VERSION and rec["tool_version"] == startup.version()
    assert rec["date"].endswith("Z") and rec["notice_sha256"] == startup.NOTICE_SHA256
    r, asked, _ = run_consent(env())                       # the next start: no question
    assert asked == [] and r["mode"] == "auto" and r["why"].startswith("accepted on")


@pytest.mark.parametrize("answer", ["", "y", "Y", "no", "yes please", "ja", EOFError])
def test_anything_but_the_full_word_yes_declines(host, answer):
    r, asked, _ = run_consent(env(), answer=answer)
    assert asked and r["mode"] == "off" and not r["ack"] and "declined" in r["why"]
    assert json.load(open(host / "cfg" / "undervolt" / "consent.json"))["decision"] == "declined"
    r, asked, _ = run_consent(env())                       # declined is kept too
    assert asked == [] and r["mode"] == "off" and "declined on" in r["why"] and "--undervolt-ask" in r["why"]


@pytest.mark.parametrize("answer", [" YES\n", "Yes"])
def test_yes_in_any_case_with_spaces_accepts(host, answer):
    assert run_consent(env(), answer=answer)[0]["mode"] == "auto"


def test_a_changed_notice_version_asks_again(host, monkeypatch):
    run_consent(env(), answer="yes")
    monkeypatch.setattr(startup, "NOTICE_VERSION", startup.NOTICE_VERSION + 1)
    r, asked, _ = run_consent(env(), answer="")
    assert asked and r["mode"] == "off"
    assert json.load(open(host / "cfg" / "undervolt" / "consent.json"))["notice_version"] == startup.NOTICE_VERSION


def test_a_changed_notice_text_asks_again_even_at_the_same_version(host):
    run_consent(env(), answer="yes")
    p = host / "cfg" / "undervolt" / "consent.json"
    rec = json.load(open(p))
    rec["notice_sha256"] = "0" * 64
    p.write_text(json.dumps(rec))
    r, asked, _ = run_consent(env(), answer="")
    assert asked and r["mode"] == "off"


def test_undervolt_ask_asks_again(host):
    run_consent(env(), answer="")
    r, asked, _ = run_consent(env(PEARL_UNDERVOLT_ASK="1"), answer="yes")
    assert asked and r["mode"] == "auto"


def test_an_unwritable_configuration_directory_never_blocks_the_start(host, monkeypatch):
    (host / "ro").write_text("a file, not a directory")
    monkeypatch.setenv("PEARL_CONFIG_DIR", str(host / "ro"))
    r, asked, said = run_consent(env(), answer="yes")
    assert asked and r["mode"] == "auto" and "could not be recorded" in said
    r, asked, said = run_consent(env(), answer="")
    assert r["mode"] == "off"


def test_no_terminal_means_off_with_one_line_and_nothing_recorded(host):
    r, asked, said = run_consent(env(), tty=False)
    assert asked == [] and r["mode"] == "off" and not (host / "cfg" / "undervolt" / "consent.json").exists()
    assert said.count("\n") == 0 and "--accept-undervolt-risk" in said and "PEARL_ACCEPT_UNDERVOLT_RISK=1" in said


def test_explicit_setting_without_acknowledgement(host):
    r, asked, said = run_consent(env(PEARL_UNDERVOLT="profile"), tty=False)
    assert asked == [] and r["mode"] == "off" and "PEARL_UNDERVOLT=profile needs the acknowledgement" in r["why"]
    r, asked, _ = run_consent(env(PEARL_UNDERVOLT="profile"), tty=True, answer="yes")   # at a terminal: the question
    assert asked and r["mode"] == "profile"
    r, asked, _ = run_consent(env(PEARL_UNDERVOLT="675"), tty=False)                    # then the record suffices
    assert asked == [] and r["mode"] == "675"


@pytest.mark.parametrize("value", ["auto", "profile", "680"])
def test_explicit_acknowledgement_enables_without_question_or_record(host, value):
    r, asked, _ = run_consent(env(PEARL_UNDERVOLT=value, PEARL_ACCEPT_UNDERVOLT_RISK="1"), tty=False)
    assert asked == [] and r["mode"] == value and r["ack"] and not (host / "cfg" / "undervolt" / "consent.json").exists()
    r, _, _ = run_consent(env(PEARL_ACCEPT_UNDERVOLT_RISK="1"), tty=False)
    assert r["mode"] == "auto"


def test_no_undervolt_disables_and_records_nothing(host):
    run_consent(env(), answer="yes")
    before = open(host / "cfg" / "undervolt" / "consent.json").read()
    r, asked, _ = run_consent(env(PEARL_UNDERVOLT="off", PEARL_ACCEPT_UNDERVOLT_RISK="1"), tty=True)
    assert asked == [] and r["mode"] == "off" and open(host / "cfg" / "undervolt" / "consent.json").read() == before


def test_dry_run_neither_asks_nor_records(host):
    r, asked, _ = run_consent(env(), dry=True)
    assert asked == [] and r["mode"] == "off" and not (host / "cfg" / "undervolt" / "consent.json").exists()


def test_untested_host_is_not_asked(tmp_path, host, monkeypatch):
    monkeypatch.setenv("PEARL_SYSFS", fake_sysfs(tmp_path / "sys2", card="p150a"))
    r, asked, _ = run_consent(env())
    assert asked == [] and r["mode"] == "off" and "PEARL_UNDERVOLT_UNTESTED=1" in r["why"]
    r, asked, _ = run_consent(env(PEARL_UNDERVOLT_UNTESTED="1"))
    assert asked and r["mode"] == "auto"


@pytest.mark.parametrize("bad", ["on", "660", "705", "yes"])
def test_invalid_setting_is_refused(host, bad):
    with pytest.raises(ValueError):
        startup.consent(env(PEARL_UNDERVOLT=bad), tty=False)


def test_consent_cli_prints_assignments_for_the_entry_script(host):
    """Without a terminal (the test's stdin): off, the notice on stderr, assignments a shell can evaluate on stdout."""
    r = subprocess.run(["bash", "-c", f'eval "export $({sys.executable} -I {PY}/startup.py consent </dev/null)"; '
                                      'echo "$PEARL_UNDERVOLT|${PEARL_ACCEPT_UNDERVOLT_RISK:-}|$PEARL_UNDERVOLT_WHY"'],
                       env=env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    mode, ack, why = r.stdout.strip().split("|")
    assert mode == "off" and ack == "" and "no terminal" in why and "under-volting off for this start" in r.stderr
    r = subprocess.run(["bash", "-c", f'eval "export $({sys.executable} -I {PY}/startup.py consent </dev/null)"; echo "$PEARL_UNDERVOLT|$PEARL_ACCEPT_UNDERVOLT_RISK"'],
                       env=env(PEARL_ACCEPT_UNDERVOLT_RISK="1"), capture_output=True, text=True)
    assert r.stdout.strip() == "auto|1"


def test_the_notice_states_the_facts_and_is_pinned():
    """The consent text must keep these facts; a softened text fails here, and any change needs a new version."""
    n = " ".join(startup.NOTICE.split())
    for fact in ("no range check", "set_voltage_handler in lib/tenstorrent/bh_arc/regulator.c", "2300 mV", "damage the chip",
                 "The risk is not zero, and it falls on your hardware", "The supervisor's reaction ran once on hardware, with a false 900 mV reading",
                 "by the tool during the start-up verification, by the supervisor during mining",
                 "started the board reset in the same second", "If the terminal closes during the verification",
                 "no voltage was raised", "The tool's own reaction to a real over-voltage reading has never occurred", "+3.2 % rate",
                 "162.5 W less board input", "two of them under-volted",
                 "Tested on P300c boards with firmware 19.15.0.0 only", "PEARL_UNDERVOLT_UNTESTED=1", "tt-smi -r A,B --no_reinit",
                 "+5.6 to +5.8 %", "+4.3 %", "+1.8 % for the machine", "not paired", "685 mV", "a few minutes longer per chip",
                 "760 mV", "board left the bus", "a board reset returns a chip to the firmware's defaults"):
        assert fact in n, fact
    assert startup.NOTICE_SHA256.startswith(NOTICE_PINS[startup.NOTICE_VERSION]), \
        f"the notice text changed: raise NOTICE_VERSION and pin {startup.NOTICE_SHA256[:12]} for it"
    assert hashlib.sha256(startup.NOTICE.encode()).hexdigest() == startup.NOTICE_SHA256
    res = " ".join(open(os.path.join(ROOT, "results", "undervolt", "blackhole.txt")).read().split())
    for fig in ("+5.7 %", "+5.6 %", "+5.8 %", "+4.3 %", "(+1.8 %)", "VOUT_MAX 2300 mV", "645 mV set", "fixed false value (900 mV)",
                "reset repeated (61 s", "Not exercised on hardware: the tool's own over-voltage reaction"):
        assert fig in res, fig                             # the figures quoted are the results file's
    gd = " ".join(open(os.path.join(ROOT, "results", "gddr", "blackhole.txt")).read().split())
    for fig in ("+3.2 % rate (chip 1 +8.3 %, chip 2 +4.8 %", "162.5 W less board input", "885.7", "1048.2"):
        assert fig in gd, fig


# ------------------------------------------------------------------------------------------------- per-chip choices
FAKE_TOOL = """#!/usr/bin/env python3
import json, os, sys
d = os.environ["FAKE_UV_DIR"]
open(os.path.join(d, "calls.log"), "a").write(" ".join(sys.argv[1:]) + "\\n")
cmd, chip = sys.argv[1], sys.argv[2]
def get(name, default):
    for n in (f"{cmd}{chip}.{name}", f"{cmd}.{name}"):
        try:
            return open(os.path.join(d, n)).read()
        except OSError:
            pass
    return default
rc = int(get("rc", "0"))
import time
t0 = time.time()
time.sleep(float(get("sleep", "0")))
open(os.path.join(d, "times.log"), "a").write(f"{cmd} {chip} {t0} {time.time()}\\n")
print("tool progress line", file=sys.stderr)
print(get("json", json.dumps(dict(chip=int(chip), chosen_mv=685, mode="force", quick=True, date="2026-12-16T00:00:00Z", workers=120))))
sys.exit(rc)
"""


@pytest.fixture
def prep(host, monkeypatch):
    d = host / "uv"
    d.mkdir()
    monkeypatch.setenv("FAKE_UV_DIR", str(d))
    monkeypatch.setenv("PEARL_UNDERVOLT_TOOL", script(host / "tool" / "undervolt", FAKE_TOOL))

    class P:
        dir = d

        def calls(self):
            p = d / "calls.log"
            return p.read_text().splitlines() if p.exists() else []

        def set(self, name, val):
            (d / name).write_text(val if isinstance(val, str) else json.dumps(val))

        def run(self, chips=(1,), dry=False, **e):
            said = []
            rec = startup.prepare(list(chips), str(host / "logs"), env(**e), dry=dry, say=said.append)
            return rec, said

        def store(self, chip):
            return uv.Store(uv.Driver(chip, str(host / "sys")))

        def sysfile(self, chip, name, val):
            (host / "sys" / f"tenstorrent!{chip}" / name).write_text(f"{val}\n")
    return P()


def profile_for(st, mv=685, **kw):
    drv = st.drv
    p = dict(version=1, serial=drv.serial(), asic_id=drv.asic_id(), card_type="p300c", fw_version="19.15.0.0", chosen_mv=mv, mode="force",
             pin_mhz=969, floor_mhz=949, date="2026-12-15T10:00:00Z", quick=True, workers=120)
    p.update(kw)
    st.save_profile(p)


def calibrated(st):
    st.save_cal(1.0, dict(vcore_mv=718, cur_a=16.0))


def uvline(rec, c=1):
    return rec["chips"][str(c)]["undervolt"]


def test_tested_chip_with_a_profile_uses_it_without_any_tool_call(prep):
    st = prep.store(1)
    profile_for(st)
    calibrated(st)
    rec, said = prep.run(PEARL_UNDERVOLT="auto")
    assert uvline(rec) == "685 mV, mode force (quick-verified profile of 2026-12-15T10:00:00Z, 120 workers)"
    assert prep.calls() == [] and rec["chips"]["1"]["uv_off"] == ""
    assert "chip 1: p300c, firmware 19.15.0.0 (tested)" in said and any(x.startswith("further tuning") and "docs/TUNING.md" in x for x in said)
    assert json.load(open(prep.dir.parent / "logs" / "startup.json"))["chips"]["1"]["block"][0] == "chip 1: p300c, firmware 19.15.0.0 (tested)"


def test_chip_without_a_profile_is_verified_at_685_force_before_mining(prep):
    calibrated(prep.store(1))
    rec, said = prep.run(PEARL_UNDERVOLT="auto")
    assert prep.calls() == ["status 1 --json", "profile 1 --quick --mode force --minutes 5 --json"]
    assert uvline(rec).startswith("685 mV, mode force (quick-verified profile") and rec["chips"]["1"]["uv_off"] == ""
    assert any("verifying chip(s) 1 at their quick point" in x and "expected wait about" in x for x in said)
    assert any(x.startswith("chip 1: verification done in") for x in said)
    assert (prep.dir.parent / "logs" / "startup-verify-chip1.log").read_text().strip() == "tool progress line"
    assert uv.V_QUICK == 685 and startup.QUICK_MINUTES == 5


def test_chip_whose_curve_is_above_the_floor_stays_at_defaults(prep):
    calibrated(prep.store(1))
    prep.set("status.json", dict(chip=1, on_floor=False, floor_note="chip 1: the firmware curve does not cross 700 mV"))
    rec, said = prep.run(PEARL_UNDERVOLT="auto")
    assert uvline(rec).startswith("at defaults: its firmware voltage curve lies above 700 mV at every clock from 800 MHz")
    assert rec["chips"]["1"]["uv_off"] and prep.calls() == ["status 1 --json"]          # read first: no verification announced
    assert not any("verifying" in x for x in said)
    (prep.dir / "status.json").unlink()                                                 # the tool's own refusal is classified the same way
    prep.set("profile.rc", str(uv.RC_PERMANENT))
    prep.set("profile.json", dict(error=True, rc=9, kind="NotOnFloor", reason="chip 1: the firmware curve does not cross 700 mV"))
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert uvline(rec).startswith("at defaults: its firmware voltage curve lies above 700 mV")


def test_failing_quick_verification_mines_at_defaults_and_is_not_retried(prep):
    calibrated(prep.store(1))
    prep.set("profile.rc", str(uv.RC_NOT_CLEAN))
    prep.set("profile.json", dict(chosen_mv=None, first_failure=dict(set_mv=685, why="not exact: shares 3/4")))
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert uvline(rec) == "at defaults: the verification at 685 mV was not clean (not exact: shares 3/4)" and rec["chips"]["1"]["uv_off"]
    profile_for(prep.store(1), mv=None, note="no operating point")   # what the tool leaves on file after such a run
    n = len(prep.calls())
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert len(prep.calls()) == n and uvline(rec).startswith("at defaults: the profile holds no operating point")


def test_a_failure_of_the_real_quick_search_gives_no_point():
    from test_undervolt import FakeDriver, FakeRunner, fresh
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        drv = FakeDriver()
        runner = FakeRunner(drv, fail_at=685, kind="check")
        clock = iter(range(0, 10 ** 9, 30))
        p = uv.Profiler(fresh(drv, __import__("pathlib").Path(t)), runner, t + "/log", quick=True, mode="force", clock=lambda: next(clock)).run()
        assert [s["set_mv"] for s in p["steps"]] == [685] and p["chosen_mv"] is None and drv.vreg == 700 and drv.forced == 0


def test_untested_board_is_not_undervolted_and_says_how_to_override(prep, tmp_path, monkeypatch):
    monkeypatch.setenv("PEARL_SYSFS", fake_sysfs(tmp_path / "sys3", card="p150a", fw="19.17.1.0"))
    rec, said = prep.run(PEARL_UNDERVOLT="auto")
    assert uvline(rec) == "at defaults: board p150a, firmware 19.17.1.0 is untested (PEARL_UNDERVOLT_UNTESTED=1 overrides at your own risk)"
    assert prep.calls() == [] and "chip 1: p150a, firmware 19.17.1.0 (untested)" in said
    rec, _ = prep.run(PEARL_UNDERVOLT="auto", PEARL_UNDERVOLT_UNTESTED="1")
    assert prep.calls() == ["calibrate 1 --json --board-untested", "status 1 --json --board-untested", "profile 1 --quick --mode force --minutes 5 --json --board-untested"]


def test_no_terminal_is_named_in_the_block(prep):
    r = startup.consent(env(), tty=False, err=lambda m: None)
    rec, said = prep.run(PEARL_UNDERVOLT=r["mode"], PEARL_UNDERVOLT_WHY=r["why"])
    assert uvline(rec).startswith("at defaults: not asked: no terminal") and prep.calls() == []


def test_no_default_reading_and_no_recent_reset_explains_what_to_do(prep):
    prep.sysfile(1, "tt_heartbeat", 10 ** 6)               # running for more than 10 minutes since the last reset
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert "no default reading of this chip is on file" in uvline(rec) and "tt-smi -r 0,1 --no_reinit" in uvline(rec)
    assert "start again within 10 minutes" in uvline(rec) and prep.calls() == []


def test_a_fresh_reset_lets_the_tool_take_the_reading(prep):
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")              # fake heartbeat 100: reset seconds ago; the reading is taken first
    assert prep.calls() == ["calibrate 1 --json", "status 1 --json", "profile 1 --quick --mode force --minutes 5 --json"]
    profile_for(prep.store(1))
    rec, _ = prep.run(chips=(1,), PEARL_UNDERVOLT="auto")  # a profile but no reading: calibrate first
    assert prep.calls()[-1] == "calibrate 1 --json" and uvline(rec).startswith("685 mV")
    prep.set("calibrate.rc", "9")
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert uvline(rec).startswith("at defaults: its default reading could not be taken")
    prep.sysfile(1, "tt_heartbeat", 10 ** 6)
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert "its profile cannot be applied" in uvline(rec)


def test_hang_during_verification_resets_the_board_and_skips_the_partner(prep):
    for c in (0, 1):
        calibrated(prep.store(c))
    prep.set("profile0.rc", str(uv.RC_HANG))
    rec, _ = prep.run(chips=(0, 1), PEARL_UNDERVOLT="auto")
    assert rec["chips"]["0"]["needs_reset"] and prep.calls() == ["status 0 --json", "status 1 --json", "profile 0 --quick --mode force --minutes 5 --json"]
    assert "needs a reset" in uvline(rec, 1)


def test_boards_are_verified_in_parallel_chips_of_one_board_one_after_the_other(prep):
    for c in range(4):
        calibrated(prep.store(c))
    prep.set("profile.sleep", "0.6")
    rec, said = prep.run(chips=(0, 1, 2, 3), PEARL_UNDERVOLT="auto")
    t = {}
    for line in (prep.dir / "times.log").read_text().splitlines():
        cmd, chip, a, b = line.split()
        if cmd == "profile":
            t[int(chip)] = (float(a), float(b))
    overlap = lambda x, y: t[x][0] < t[y][1] and t[y][0] < t[x][1]   # noqa: E731
    assert not overlap(0, 1) and not overlap(2, 3) and any(overlap(x, y) for x in (0, 1) for y in (2, 3))
    assert all(uvline(rec, c).startswith("685 mV") for c in range(4))
    assert any(f"expected wait about {2 * startup.QUICK_EST_MIN} minutes" in x for x in said)


def test_disabled_profile_is_not_enabled_again_and_says_how(prep):
    st = prep.store(1)
    profile_for(st, mv=685)
    calibrated(st)
    st.record_overvolt_event("over-voltage reading 900 mV on chip 1")
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert prep.calls() == [] and rec["chips"]["1"]["uv_off"] == "profile disabled"
    assert "auto does not enable it again" in uvline(rec) and "miner/undervolt profile 1 --quick --mode force (verifies 685 mV)" in uvline(rec)
    assert "miner/undervolt profile 1 --mode force --margin 15" in uvline(rec)


@pytest.mark.parametrize("stored,want", [(None, 685), (680, 685), (685, 685), (690, 690), (700, 685), (672, 685)])
def test_quick_point_is_685_or_the_chips_own_higher_point(stored, want):
    assert uv.quick_point(None if stored is None else dict(chosen_mv=stored)) == want


SLOW_TOOL = """#!/usr/bin/env python3
import json, os, signal, sys, time
d = os.environ["FAKE_UV_DIR"]
cmd, chip = sys.argv[1], sys.argv[2]
if cmd != "profile":
    print(json.dumps(dict(chip=int(chip)))); sys.exit(0)
def stop(signum, frame):
    open(os.path.join(d, "restored"), "a").write(f"{chip} {signal.Signals(signum).name}\\n"); sys.exit(130)
signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGHUP, stop)
open(os.path.join(d, "started"), "a").write(chip + "\\n")
time.sleep(60)
"""


def test_a_hangup_during_the_verification_stops_it_and_restores_and_starts_nothing(prep, host, monkeypatch):
    for c in (1, 2):
        calibrated(prep.store(c))
    monkeypatch.setenv("PEARL_UNDERVOLT_TOOL", script(host / "tool" / "slow", SLOW_TOOL))
    p = subprocess.Popen([sys.executable, os.path.join(PY, "startup.py"), "prepare", "--logdir", str(host / "logs"), "--chips", "1", "2"],
                         env=env(PEARL_UNDERVOLT="auto"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    end = time.time() + 20
    while not ((prep.dir / "started").exists() and len((prep.dir / "started").read_text().split()) == 2):
        assert time.time() < end and p.poll() is None, p.communicate()
        time.sleep(0.05)
    os.kill(p.pid, signal.SIGHUP)                        # only this process: the tools are told by it
    out, err = p.communicate(timeout=20)
    assert p.returncode == 130 and "nothing is started" in err
    assert sorted((prep.dir / "restored").read_text().split()) == ["1", "2", "SIGINT", "SIGINT"]
    assert not (host / "logs" / "startup.json").exists()


def test_unconfirmed_overvoltage_reset_blocks_the_board(prep):
    calibrated(prep.store(1))
    prep.set("profile.rc", str(uv.RC_RESET_FAILED))
    prep.set("profile.json", dict(error=True, rc=7))
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert "do not use the board" in rec["chips"]["1"]["blocked"]


def test_mode_profile_never_verifies(prep):
    calibrated(prep.store(1))
    rec, _ = prep.run(PEARL_UNDERVOLT="profile")
    assert prep.calls() == [] and uvline(rec).startswith("at defaults: no profile")


def test_held_chip_is_left_alone(prep, host):
    (host / "logs" / "chip1").mkdir(parents=True)
    (host / "logs" / "chip1" / "HOLD").touch()
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert uvline(rec) == "left alone: the chip is held (HOLD file)" and prep.calls() == []


def test_unusable_reset_command_keeps_auto_at_defaults(prep, host, monkeypatch, sup):
    monkeypatch.delenv("PEARL_UNDERVOLT_RESET_CMD")
    monkeypatch.setenv("PEARL_TT_SMI", script(host / "v" / "tt-smi", "#!/bin/bash\necho 6.6.0\n"))
    calibrated(prep.store(1))
    rec, _ = prep.run(PEARL_UNDERVOLT="auto")
    assert uvline(rec).startswith("at defaults: the board reset command is not usable") and prep.calls() == []
    with pytest.raises(ValueError):
        prep.run(PEARL_UNDERVOLT="profile")
    x = sup(undervolt="auto")
    monkeypatch.setenv("PEARL_TT_SMI", script(host / "v" / "tt-smi", "#!/bin/bash\necho 6.6.0\n"))
    x.s.uv_preflight()                                     # no exit: every chip mines at defaults
    assert all("refused for good" in ch.uv_off for ch in x.s.chips.values())


def test_dry_run_runs_nothing_and_writes_nothing(prep, host):
    calibrated(prep.store(1))
    rec, said = prep.run(dry=True, PEARL_UNDERVOLT="auto")
    assert prep.calls() == [] and "dry run" in uvline(rec) and not (host / "logs" / "startup.json").exists()


@pytest.mark.parametrize("patched", [False, True])
def test_missing_patch_notices_from_the_tree(prep, host, patched):
    tm = host / "tt-metal"
    fw = tm / "tt_metal" / "hw" / "firmware" / "src" / "tt-1xx"
    umd = tm / "tt_metal" / "third_party" / "umd" / "tt-umd" / "src" / "pcie"
    fw.mkdir(parents=True)
    umd.mkdir(parents=True)
    (fw / "brisc.cc").write_text("    *((volatile uint32_t*)RISCV_DEBUG_REG_DEST_CG_CTRL) = " + ("0xFFFFFF01;" if patched else "0;") + "\n")
    (umd / "power_state.hpp").write_text("inline constexpr uint16_t BUSY_POWER_FLAGS =\n    TT_POWER_FLAG_MRISC_PHY_WAKEUP | "
                                         + ("" if patched else "TT_POWER_FLAG_L2CPU_ENABLE | ") + "TT_POWER_FLAG_TENSIX_ENABLE;\n")
    rec, said = prep.run(TT_METAL_HOME=str(tm), PEARL_UNDERVOLT="off")
    notes = [x for x in said if x.startswith("notice:")]
    if patched:
        assert notes == []
    else:
        assert len(notes) == 2 and "+1.8 % at 110 workers and +1.9 % at 120" in notes[0] and "+0.4 %" in notes[1]
        assert all("patches/README.md" in x for x in notes)


@pytest.mark.parametrize("card,word", [("galaxy-blackhole", "Galaxy systems"), ("x400", "not a P100, P150 or P300 board"), ("p150a", "banks 0-1 in use")])
def test_gddr_line_follows_the_board_family(prep, tmp_path, monkeypatch, card, word):
    monkeypatch.setenv("PEARL_SYSFS", fake_sysfs(tmp_path / f"s-{card}", card=card))
    rec, _ = prep.run(PEARL_UNDERVOLT="off")
    assert word in rec["chips"]["1"]["gddr"]


def test_no_notice_when_the_tree_cannot_tell(prep, host):
    rec, said = prep.run(TT_METAL_HOME=str(host / "nothing-here"), PEARL_UNDERVOLT="off")
    assert [x for x in said if x.startswith("notice:")] == []


# --------------------------------------------------------------------------------------------------------- dispatch
def tt_metal(tmp_path, size=100):
    lib = tmp_path / "tt" / "build" / "lib"
    lib.mkdir(parents=True, exist_ok=True)
    (lib / "libtt_metal.so").write_bytes(b"x" * size)
    (tmp_path / "tt" / "tt_metal").mkdir(exist_ok=True)
    return str(tmp_path / "tt")


@pytest.mark.parametrize("value,want", [(None, "auto"), ("auto", "auto"), ("1", "eth"), ("0", "tensix")])
def test_dispatch_setting(value, want):
    assert dispatch.setting({} if value is None else {"PB_DISPATCH_ETH": value}) == want


@pytest.mark.parametrize("bad", ["2", "yes", "eth"])
def test_dispatch_setting_rejects_other_values(bad):
    with pytest.raises(ValueError):
        dispatch.setting({"PB_DISPATCH_ETH": bad})


def test_dispatch_cache_is_per_tt_metal_build(host):
    e = env(TT_METAL_HOME=tt_metal(host))
    assert dispatch.resolve(e)["eth"] and dispatch.resolve(e)["auto"] and dispatch.expect(e) == "unknown"
    dispatch.record("tensix", env=e)
    r = dispatch.resolve(e)
    assert not r["eth"] and not r["auto"] and "refused" in r["why"] and "patches/README.md" in r["why"] and dispatch.expect(e) == "tensix"
    assert "refused Ethernet dispatch" in startup.missing_patches(e)[0]
    tt_metal(host, size=200)                               # rebuilt (for example with the patch): asked again
    assert dispatch.resolve(e)["auto"] and dispatch.expect(e) == "unknown"
    dispatch.record("eth", env=e)
    assert dispatch.expect(e) == "eth" and dispatch.resolve(e)["auto"]          # a later refusal still falls back
    assert dispatch.resolve(env(TT_METAL_HOME=e["TT_METAL_HOME"], PB_DISPATCH_ETH="0"))["eth"] is False
    assert dispatch.resolve(env(TT_METAL_HOME=e["TT_METAL_HOME"], PB_DISPATCH_ETH="1"))["auto"] is False


def test_no_cache_without_a_known_build(host):
    e = env(TT_METAL_HOME=str(host / "none"))
    dispatch.record("tensix", env=e)
    assert not (host / "dispatch.json").exists() and dispatch.resolve(e)["auto"]


class FakeLib:
    """The device library as far as miner.Device sees it up to a refused open (plain functions take argtypes)."""

    def __init__(self, rc):
        self.rcs, self.opened = list(rc) if isinstance(rc, (list, tuple)) else [rc], []
        for f in ("pb_gen_a", "pb_gen_b", "pb_uniform_rows", "pb_pairs", "pb_enc_tiles", "pb_upload_b", "pb_submit", "pb_collect",
                  "pb_read_verify", "pb_close", "pb_selftest_bfp8", "pb_fill_verify", "pb_hit_page_bytes"):
            setattr(self, f, lambda *a: 0)

        def pb_open(*a):
            self.opened.append((os.environ.get("PB_DISPATCH_ETH"), os.environ.get("PB_DRAM_BANKS")))
            return self.rcs.pop(0) if len(self.rcs) > 1 else self.rcs[0]
        self.pb_open = pb_open


def device(monkeypatch, host, rc, **e):
    import miner
    import pbcommon as pc
    for k, v in dict(dict(PEARL_DISPATCH_CACHE=str(host / "dispatch.json"), TT_METAL_HOME=tt_metal(host), PB_GDDR_PARK="0"), **e).items():
        monkeypatch.setenv(k, v)
    lib = FakeLib(rc)
    monkeypatch.setattr(pc, "load_lib", lambda p: lib)
    monkeypatch.setattr(pc, "ARCH", "blackhole")
    monkeypatch.setattr(miner, "EVENTS", str(host / "events.log"))
    cfg = dict(m=256, P=4, D=6, PF=2, G=4, APT=32, RPS=5, KGT=16, MAXHITS=128, VSTRIDE=0, NOREL=0, LBH=3, PACE=0)
    try:
        miner.Device("fake.so", cfg)
    except SystemExit as ex:
        return ex.code, lib
    return None, lib                                       # opened


def test_miner_exits_for_a_fallback_only_on_the_recognised_refusal(monkeypatch, host):
    code, lib = device(monkeypatch, host, -14, PB_DISPATCH_ETH="1", PEARL_DISPATCH_AUTO="1")
    assert code == 7 and [o[0] for o in lib.opened] == ["1"] and not (host / "dispatch.json").exists()   # not kept before the reopen
    assert "patches/README.md" in open(host / "events.log").read()
    code, _ = device(monkeypatch, host, -9, PB_DISPATCH_ETH="1", PEARL_DISPATCH_AUTO="1")     # any other failure: no fallback
    assert code == 6 and not (host / "dispatch.json").exists()
    code, _ = device(monkeypatch, host, -14, PB_DISPATCH_ETH="1", PEARL_DISPATCH_AUTO="0")    # forced: a configuration error
    assert code == 6 and not (host / "dispatch.json").exists()


def test_the_refusal_is_kept_only_after_the_tensix_open_worked(monkeypatch, host):
    code, _ = device(monkeypatch, host, -9, PB_DISPATCH_ETH="0", PEARL_DISPATCH_AUTO="0", PEARL_DISPATCH_FALLBACK="1")
    assert code == 6 and not (host / "dispatch.json").exists()                                 # the Tensix open failed too
    assert device(monkeypatch, host, 0, PB_DISPATCH_ETH="0", PEARL_DISPATCH_AUTO="0", PEARL_DISPATCH_FALLBACK="1")[0] is None
    assert json.load(open(host / "dispatch.json"))["result"] == "tensix"


def test_gddr_falls_back_to_stock_placement_when_two_banks_are_too_small(monkeypatch, host):
    monkeypatch.delenv("PB_DRAM_BANKS", raising=False)
    code, lib = device(monkeypatch, host, [-13, 0], PB_DISPATCH_ETH="0", PB_GDDR_PARK="1")
    assert code is None and [o[1] for o in lib.opened] == ["2", None] and "GDDR parking off for this run" in open(host / "events.log").read()
    monkeypatch.setenv("PB_DRAM_BANKS", "2")                                                    # asked for: stays a configuration error
    code, lib = device(monkeypatch, host, [-13, 0], PB_DISPATCH_ETH="0", PB_GDDR_PARK="1")
    assert code == 6 and len(lib.opened) == 1


FAKE_PY = """#!/bin/bash
# stands in for the venv python: dispatch.py runs for real, the miner only records what it was started with
case "$1" in *dispatch.py) exec "$REAL_PY" "$@" ;; esac
echo "$PB_DISPATCH_ETH ${PEARL_DISPATCH_AUTO:-} $TT_METAL_CACHE ${PEARL_DISPATCH_FALLBACK:-}" >> "$FAKE_LOG"
n=$(wc -l < "$FAKE_LOG")
[ "$n" -le "${FAKE_REFUSE:-0}" ] && exit 7
exit 0
"""


def bash_env(host, **kw):
    log = host / "py.log"
    e = env(**dict(dict(PEARL_PY=script(host / "bin" / "python", FAKE_PY), REAL_PY=sys.executable, FAKE_LOG=str(log), TT_METAL_HOME=tt_metal(host),
                        PEARL_JIT_CACHE=str(host / "jit"), PEARL_ARCH="blackhole"), **kw))
    return e, log


@pytest.mark.parametrize("refuse,setting,want_rc,want", [
    (1, None, 0, ["1 1 -eth", "0 0 "]),        # auto: refused once, opened again with Tensix, then done
    (2, None, 7, ["1 1 -eth", "0 0 "]),        # the second open is not auto: its rc stands, no third try
    (1, "1", 7, ["1 0 -eth"]),                 # forced Ethernet: no second try
    (0, "0", 0, ["0 0 "]),
])
def test_offline_falls_back_once(host, refuse, setting, want_rc, want):
    e, log = bash_env(host, FAKE_REFUSE=str(refuse), **({"PB_DISPATCH_ETH": setting} if setting else {}))
    r = subprocess.run([os.path.join(ROOT, "miner", "pearl-miner"), "offline", "8", "--mode", "golden"], env=e, capture_output=True, text=True)
    assert r.returncode == want_rc, r.stderr
    rows = [x.split(" ") for x in log.read_text().splitlines()]
    got = [f"{f[0]} {f[1]} " + ("-eth" if f[2].endswith("-eth") else "") for f in rows]
    assert got == want
    assert [f[3] for f in rows] == ["", "1"][:len(rows)] if refuse and setting is None else all(f[3] == "" for f in rows)
    if refuse and setting is None:
        assert "opening chip 8 again with Tensix dispatch" in r.stderr and "patches/README.md" in r.stderr


def test_run_chip_resolves_dispatch_and_keeps_jit_caches_apart(host):
    e, log = bash_env(host)
    for setting, want in ((None, "1 1"), ("0", "0 0"), ("1", "1 0")):
        ee = dict(e, **({"PB_DISPATCH_ETH": setting} if setting else {}))
        r = subprocess.run([os.path.join(ROOT, "miner", "run_chip.sh"), "8", str(host / "chip8")], env=ee, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        line = log.read_text().splitlines()[-1].rstrip()
        assert line.startswith(want) and line.endswith("pool-chip8" + ("-eth" if want[0] == "1" else ""))
    r = subprocess.run([os.path.join(ROOT, "miner", "run_chip.sh"), "8", str(host / "chip8")], env=dict(e, PB_DISPATCH_ETH="yes"),
                       capture_output=True, text=True)
    assert r.returncode == 6 and "auto, 1 or 0" in r.stderr


def test_wormhole_dispatch_and_jit_cache_are_unchanged(host):
    e, log = bash_env(host, PEARL_ARCH="wormhole", PEARL_SYSFS=str(host / "nosys"))
    env_sh = os.path.join(ROOT, "miner", "env.sh")
    r = subprocess.run(["bash", "-c", f'. {env_sh}; need_tt_metal; resolve_dispatch; echo "$PB_DISPATCH_ETH|${{PEARL_DISPATCH_AUTO:-unset}}|$(jit_suffix)"'],
                       env=e, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "1|unset|"


# ----------------------------------------------------------------------------------------------------- supervisor
REFUSING_RUN_CHIP = """#!/bin/bash
# a miner that is refused Ethernet dispatch whenever the dispatch is auto (as stock tt-metal does)
mkdir -p "$2"; echo "${PB_DISPATCH_ETH:-unset}" >> "$2/dispatch.txt"
case "${PB_DISPATCH_ETH:-}" in ""|auto) exit 7 ;; esac
[ -n "${FAKE_ALWAYS_REFUSE:-}" ] && exit 7
echo "{\\"t\\": $(date +%s), \\"pid\\": $$, \\"layout\\": \\"11 x 10 = 110 workers (device grid 11 x 10), Tensix dispatch, NoC columns 1..7,10..13\\", \\"gddr\\": {\\"banks\\": \\"0-1\\", \\"of\\": 8, \\"parked\\": \\"2-7\\", \\"state\\": \\"parked\\", \\"why\\": \\"\\"}}" > "$2/heartbeat.json"
while [ ! -e "$4" ]; do sleep 0.05; done
exit 0
"""


def refusing(x, monkeypatch, always=False):
    script(x.tmp / "root" / "miner" / "run_chip.sh", REFUSING_RUN_CHIP)
    monkeypatch.delenv("PB_DISPATCH_ETH", raising=False)
    if always:
        monkeypatch.setenv("FAKE_ALWAYS_REFUSE", "1")
    else:
        monkeypatch.delenv("FAKE_ALWAYS_REFUSE", raising=False)


def dispatch_log(x, c):
    p = x.L / f"chip{c}" / "dispatch.txt"
    return p.read_text().split() if p.exists() else []


def test_supervisor_falls_back_to_tensix_once_for_the_run(sup, monkeypatch):
    x = sup(undervolt="off")
    refusing(x, monkeypatch)
    x.until(lambda: x.running(0) and x.running(1) and dispatch_log(x, 0)[-1:] == ["0"] and dispatch_log(x, 1)[-1:] == ["0"],
            "both started with Tensix dispatch")
    assert dispatch_log(x, 0) == ["unset", "0"] and dispatch_log(x, 1) in (["0"], ["unset", "0"])
    notes = [m for m in x.said if m.startswith("DISPATCH:")]
    assert len(notes) == 1 and "patches/README.md" in notes[0] and x.s.chips[0].restarts == 2 and not x.s.chips[0].fails
    x.until(lambda: x.s.chips[0].chosen, "summary after the open")
    b = x.s.chips[0].chosen
    assert b[1] == "  workers     11 Tensix columns x 10 rows = 110 workers"
    assert b[2].startswith("  dispatch    Tensix (auto: tt-metal refused Ethernet dispatch at this start") and "patches/README.md" in b[2]
    assert b[3] == "  GDDR        banks 0-1 of 8 in use, instances 2-7 parked" and b[4].startswith("  under-volt  at defaults")
    x.s.write_status()
    st = json.load(open(x.L / "supervisor-status.json"))
    assert st["chips"]["0"]["chosen"] == b and st["dispatch_fallback"]
    x.stop()


def test_supervisor_fallback_cannot_loop(sup, monkeypatch):
    x = sup(undervolt="off", chips=(1,))
    refusing(x, monkeypatch, always=True)
    x.until(lambda: x.s.chips[1].state == "DISABLED", "disabled after the Tensix open was refused too")
    assert dispatch_log(x, 1) == ["unset", "0"] and "configuration error" in x.s.chips[1].note


def test_supervisor_forced_ethernet_refusal_is_a_configuration_error(sup, monkeypatch):
    x = sup(undervolt="off", chips=(1,))
    refusing(x, monkeypatch, always=True)
    monkeypatch.setenv("PB_DISPATCH_ETH", "1")
    x.until(lambda: x.s.chips[1].state == "DISABLED", "disabled")
    assert dispatch_log(x, 1) == ["1"] and not x.s.dispatch_fallback


def test_supervisor_wormhole_exit_7_is_an_ordinary_failure(sup, monkeypatch, tmp_path):
    x = sup(undervolt="off", chips=(1,))
    monkeypatch.setattr(x.m, "ARCH", "wormhole")
    ch = x.s.chips[1]
    ch.state, ch.dispatch_auto, ch.t_start = "RUNNING", True, time.time()
    x.s.on_exit(ch, 7)
    assert not x.s.dispatch_fallback and ch.state == "IDLE" and len(ch.fails) == 1     # as before: counted, retried later
    x.s.start_rec_path = str(tmp_path / "rec.json")
    (tmp_path / "rec.json").write_text(json.dumps(dict(chips={"1": dict(uv_off="x")})))
    assert x.s._load_start_record() == {}


def test_supervisor_auto_applies_profiles_and_honours_the_start_record(sup):
    x = sup(undervolt="auto")
    x.s.start_rec = dict(chips={"0": dict(uv_off="its firmware voltage curve lies above the 700 mV floor", undervolt="at defaults: its firmware ..."),
                                "1": dict(uv_off="")}, notices=["n1"], tuning="docs/TUNING.md")
    x.s.start_choices()
    x.until(lambda: x.running(0) and x.running(1), "both started")
    assert x.calls() == ["apply 1 --profile --json"]          # chip 0 is left at defaults without any message
    assert "curve lies above" in x.s.chips[0].uv_off
    x.s.write_status()
    st = json.load(open(x.L / "supervisor-status.json"))
    assert st["undervolt"] == "auto" and st["notices"] == ["n1"] and st["tuning"] == "docs/TUNING.md"
    x.stop()


def test_supervisor_start_record_blocks_and_resets(sup):
    x = sup(undervolt="auto", chips=(0, 1, 2, 3))
    x.s.start_rec = dict(chips={"0": dict(blocked="over-voltage reading during the verification; do not use the board"),
                                "2": dict(needs_reset="device hang during the verification")})
    x.s.start_choices()
    x.until(lambda: x.running(2) and x.running(3), "board 2,3 reset and started")
    assert x.resets() == ["-r 2,3 --no_reinit"] and x.s.chips[0].state == "DISABLED" and x.s.chips[1].state == "DISABLED"
    assert "do not use the board" in x.s.chips[1].note
    x.stop()


def test_supervisor_reads_a_start_record_only_when_passed(sup, tmp_path):
    x = sup(undervolt="auto")
    p = tmp_path / "startup.json"
    p.write_text(json.dumps(dict(chips={"1": dict(uv_off="x")})))
    assert x.s._load_start_record() == {}
    x.s.start_rec_path = str(p)
    assert x.s._load_start_record()["chips"]["1"]["uv_off"] == "x"


def test_status_screen_shows_the_chosen_block(tmp_path):
    L = tmp_path / "logs"
    L.mkdir()
    block = startup.block(1, ("p300c", "19.15.0.0"), "12 Tensix columns x 10 rows = 120 workers", "Ethernet (auto: tt-metal accepted Ethernet dispatch)",
                          "banks 0-1 of 8 in use, instances 2-7 parked", "685 mV, mode force (profile of x)")
    (L / "chip1").mkdir()
    (L / "chip1" / "heartbeat.json").write_text(json.dumps(dict(t=time.time(), tel=dict(asic_c=60.0, tdp_w=120.0, aiclk=900))))   # no sysfs read
    (L / "supervisor-status.json").write_text(json.dumps(dict(t=time.time(), stop_all=False, thermal=None, chips={"1": dict(state="RUNNING", chosen=block)},
                                                             notices=["the tt-metal tree turns Dest clock gating off"], tuning="docs/TUNING.md")))
    r = subprocess.run([sys.executable, os.path.join(PY, "status.py"), str(L)], capture_output=True, text=True, env=env(PEARL_ARCH="blackhole"))
    assert r.returncode == 0, r.stderr
    assert "chosen at start:" in r.stdout and "  chip 1: p300c, firmware 19.15.0.0 (tested)" in r.stdout
    assert "notice: the tt-metal tree turns Dest clock gating off" in r.stdout and "further tuning: docs/TUNING.md" in r.stdout


# ------------------------------------------------------------------------------------------- entry scripts, Wormhole
def copy_tree(tmp_path):
    """The scripts in a scratch root, so marks and logs never land in the repository."""
    r = tmp_path / "root"
    for d in ("miner", "golden"):
        shutil.copytree(os.path.join(ROOT, d), r / d, ignore=shutil.ignore_patterns("__pycache__", "config.local.*", ".pytest_cache"))
    for f in ("mine.sh", "VERSION"):
        shutil.copy(os.path.join(ROOT, f), r / f)
    for a in ("blackhole", "wormhole"):
        (r / a / "build").mkdir(parents=True)
        (r / a / "build" / "libpbminer.so").write_bytes(b"")
    return r


def mine_env(host, arch="blackhole", **kw):
    e = env(PEARL_ARCH=arch, TT_METAL_HOME=tt_metal(host), PEARL_POOL_CONFIG=str(host / "pool.json"), **kw)
    (host / "pool.json").write_text('{"host": "pool.invalid", "port": 1, "worker": "w"}')
    return e


def test_mine_sh_dry_run_shows_the_defaults(host):
    r = subprocess.run([os.path.join(ROOT, "mine.sh"), ADDR, "--dry-run", "--skip-selfcheck"], env=mine_env(host), capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "== dispatch: Ethernet (auto: Ethernet first, Tensix dispatch if tt-metal refuses it)" in out
    assert "== under-volting: off (dry run: the first start at a terminal asks once)" in out
    assert "  GDDR        banks 0-1 in use, the other instances parked once the chip is open (default)" in out
    assert out.count("further tuning") == 1 and not (host / "cfg" / "undervolt" / "consent.json").exists()


@pytest.mark.parametrize("args,env_kw,word", [(["--no-dispatch-eth"], {}, "== dispatch: Tensix (PB_DISPATCH_ETH=0)"),
                                              (["--dispatch-eth"], {}, "== dispatch: Ethernet (PB_DISPATCH_ETH=1; a refusal is a configuration error)"),
                                              ([], {"PB_DISPATCH_ETH": "2"}, None)])
def test_mine_sh_dispatch_switches(host, args, env_kw, word):
    r = subprocess.run([os.path.join(ROOT, "mine.sh"), ADDR, "--dry-run", "--skip-selfcheck"] + args, env=mine_env(host, **env_kw),
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if word:
        assert r.returncode == 0 and word in r.stdout, r.stderr
    else:
        assert r.returncode == 2 and "auto, 1 or 0" in r.stderr


def test_mine_sh_self_check_mark_follows_the_dispatch(host, tmp_path):
    root = copy_tree(tmp_path)
    e = mine_env(host)
    (root / "logs").mkdir()
    (root / "logs" / "selfcheck-ok-blackhole-unknown").touch()          # a Tensix mark of this (unversioned) tree

    def check(**kw):
        r = subprocess.run([str(root / "mine.sh"), ADDR, "--dry-run"], env=dict(e, **kw), capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stderr
        return [x for x in r.stdout.splitlines() if "self-check" in x][0]
    assert "self-check on chip 0" in check()                           # auto and nothing known yet: the check runs
    dispatch.record("tensix", env=e)
    assert check() == "== self-check: passed earlier for revision unknown (tensix dispatch)"
    dispatch.record("eth", env=e)
    assert "self-check on chip 0" in check()                           # Ethernet dispatch has no mark yet
    (root / "logs" / "selfcheck-ok-blackhole-unknown-eth").touch()
    assert check() == "== self-check: passed earlier for revision unknown (eth dispatch)"
    assert check(PB_DISPATCH_ETH="0") == "== self-check: passed earlier for revision unknown (tensix dispatch)"


def test_mine_sh_explicit_undervolt_without_acknowledgement_runs_at_defaults(host):
    r = subprocess.run([os.path.join(ROOT, "mine.sh"), ADDR, "--dry-run", "--skip-selfcheck", "--undervolt"], env=mine_env(host),
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and "== under-volting: off (dry run" in r.stdout
    r = subprocess.run([os.path.join(ROOT, "mine.sh"), ADDR, "--dry-run", "--skip-selfcheck", "--undervolt", "--accept-undervolt-risk"],
                       env=mine_env(host), capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and "== under-volting: profile (EXPERIMENTAL" in r.stdout and "PEARL_UNDERVOLT=profile" in r.stdout


def wormhole_sysfs(tmp_path):
    for i in range(2):
        d = tmp_path / "wsys" / f"tenstorrent!{i}" / "device"
        d.mkdir(parents=True)
        (d / "uevent").write_text(f"PCI_SLOT_NAME=0000:0{i + 1}:00.0\n")
        (d / "device").write_text("0x401e\n")
        (tmp_path / "wsys" / f"tenstorrent!{i}" / "tt_card_type").write_text("n300\n")
    return str(tmp_path / "wsys")


def test_mine_sh_wormhole_is_unchanged(host, tmp_path):
    e = mine_env(host, arch="wormhole", PEARL_SYSFS=wormhole_sysfs(tmp_path))
    r = subprocess.run([os.path.join(ROOT, "mine.sh"), ADDR, "--dry-run", "--skip-selfcheck"], env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    assert "under-volt" not in r.stdout + r.stderr and "== dispatch" not in r.stdout and "further tuning" not in r.stdout
    assert "PB_DISPATCH_ETH=1" in r.stdout and not (host / "cfg").exists()
    r = subprocess.run([os.path.join(ROOT, "mine.sh"), ADDR, "--dry-run", "--accept-undervolt-risk", "--undervolt"], env=e, capture_output=True, text=True)
    assert r.returncode == 2 and "Blackhole option" in r.stderr
    r = subprocess.run([os.path.join(ROOT, "mine.sh"), ADDR, "--dry-run", "--no-dispatch-eth"], env=e, capture_output=True, text=True)
    assert r.returncode == 2 and "Blackhole option" in r.stderr


FAKE_TMUX = """#!/bin/bash
# records the session command instead of starting it
[ "$1" = has-session ] && exit 1
echo "$@" >> "$FAKE_TMUX_LOG"
"""


@pytest.mark.parametrize("arch", ["blackhole", "wormhole"])
def test_pearl_miner_start_asks_and_prepares_only_on_blackhole(host, tmp_path, arch):
    root = copy_tree(tmp_path)
    bindir = tmp_path / "fakebin"
    script(bindir / "tmux", FAKE_TMUX)
    e = mine_env(host, arch=arch, PATH=f"{bindir}:{os.environ['PATH']}", FAKE_TMUX_LOG=str(tmp_path / "tmux.log"), PEARL_PY=sys.executable,
                 PEARL_LOGDIR=str(tmp_path / "plogs"), PEARL_CHIPS="1",
                 PEARL_SYSFS=str(host / "sys") if arch == "blackhole" else wormhole_sysfs(tmp_path))
    r = subprocess.run([str(root / "miner" / "pearl-miner"), "start"], env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout + r.stderr
    cmd = (tmp_path / "tmux.log").read_text()
    if arch == "blackhole":
        assert "--start-record" in cmd and (tmp_path / "plogs" / "startup.json").exists()
        assert "chip 1: p300c, firmware 19.15.0.0 (tested)" in r.stdout and "under-volting off for this start" in r.stderr
        assert "PEARL_UNDERVOLT=off" in cmd
    else:
        assert "--start-record" not in cmd and not (tmp_path / "plogs" / "startup.json").exists()
        assert "chip 1:" not in r.stdout and "under-volt" not in r.stderr and "PEARL_UNDERVOLT=" not in cmd and "PEARL_UNDERVOLT_WHY" not in cmd


def test_supervisor_and_miners_never_ask():
    """Only the entry scripts run the question: no other module calls consent or reads the terminal."""
    for name in os.listdir(PY):
        if name.endswith(".py") and name != "startup.py":
            src = open(os.path.join(PY, name)).read()
            assert "consent(" not in src and "isatty" not in src and "input(" not in src, name
    for f in ("mine.sh", os.path.join("miner", "pearl-miner")):
        assert "startup.py\" consent" in open(os.path.join(ROOT, f)).read(), f
