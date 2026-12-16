"""No test may run the host's tt-smi: a recording stand-in is first on PATH for the test process and all its children.

A test that would execute a program named tt-smi by name (not one of its own fakes, which it calls by path) fails, and
so does one that writes a fake chip's file into the user's configuration directory.
"""

import os
import stat
import tempfile

import pytest

SHIM_DIR = tempfile.mkdtemp(prefix="pearl-tests-shim-")
SHIM_LOG = os.path.join(SHIM_DIR, "calls.log")
SHIM = os.path.join(SHIM_DIR, "tt-smi")
with open(SHIM, "w") as _f:
    _f.write(f'#!/bin/sh\necho "$@" >> "{SHIM_LOG}"\nexit 97\n')
os.chmod(SHIM, os.stat(SHIM).st_mode | stat.S_IXUSR)
os.environ["PATH"] = SHIM_DIR + os.pathsep + os.environ.get("PATH", "")
# Nor the user's own configuration directory: a test that forgets PEARL_CONFIG_DIR writes here instead.
REAL_CONFIG = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"), "tensix-pearl-miner")
os.environ["PEARL_CONFIG_DIR"] = os.path.join(SHIM_DIR, "config")
os.environ["XDG_CONFIG_HOME"] = os.path.join(SHIM_DIR, "xdg")
FAKE_SERIALS = ("0000012345678AB",)   # the serials of the fake drivers and fake sysfs


def leaked() -> list:
    out = []
    for d, _, files in os.walk(REAL_CONFIG):
        out += [os.path.join(d, f) for f in files if any(s in f for s in FAKE_SERIALS)]
    return sorted(out)


LEAKED_BEFORE = leaked()   # left by runs before this isolation existed; reported, not counted


def shim_calls() -> list:
    try:
        with open(SHIM_LOG) as f:
            return f.read().splitlines()
    except OSError:
        return []


@pytest.fixture(autouse=True)
def no_host_tt_smi():
    before = len(shim_calls())
    yield
    calls = shim_calls()[before:]
    assert not calls, f"this test ran tt-smi by name (it would have been the host's): {calls}"
    new = [f for f in leaked() if f not in LEAKED_BEFORE]
    assert not new, f"this test wrote into the user's configuration directory: {new}"
