"""Host-side tests that need no Tenstorrent device: imports, pool target encoding, nonce layout, supervisor CLI.

Run from the repository root: .venv/bin/python -m pytest -q miner/tests
"""

import importlib
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.dirname(HERE), "py")
sys.path.insert(0, PY)

MODULES = ["pbcommon", "miner", "workers", "summarize", "rlog", "bshare", "share_worker", "pool_client", "pool_miner",
           "supervisor"]


@pytest.mark.parametrize("name", MODULES)
def test_import(name, monkeypatch):
    if name == "summarize":
        pytest.skip("summarize.py is a script that reads a log directory at import")
    monkeypatch.setattr(sys, "argv", [name])
    importlib.import_module(name)


def test_observed_pool_target_round_trips():
    import pool_client as pc
    # Share target observed at pool difficulty 2^21: floor(0xFFFF * 2^208 / 2^21) = 0x7fff8 << 184.
    t = 0x7FFF8 << 184
    assert t == (0xFFFF << 208) // (1 << 21)
    nb = pc.target_to_nbits_floor(t)
    assert nb == 0x1A07FFF8
    assert pc.nbits_to_target(nb) == t


@pytest.mark.parametrize("t", [1, 0xFF, 0x800000, (1 << 255) + 12345, (1 << 256) - 1])
def test_nbits_floor_never_exceeds_target(t):
    import pool_client as pc
    nb = pc.target_to_nbits_floor(t)
    assert 0 < pc.nbits_to_target(nb) <= t


def test_job_parsing_rejects_bad_header():
    import pool_client as pc
    ok = dict(job_id="00000001_2097152", header="00" * 76, target=f"{0x7FFF8 << 184:064x}", height=1, cert_version=3)
    assert pc.Job(1, ok).nbits == 0x1A07FFF8
    with pytest.raises(ValueError):
        pc.Job(2, dict(ok, header="00" * 75))


def test_nonce_bytes_fit_signal_range():
    import pbcommon as pbc
    for c in (0, 1, 127, 128, (1 << 63) - 1):
        nb = pbc.nonce_bytes(c)
        assert nb.dtype == np.int8 and nb.min() >= -64 and nb.max() <= 63
        assert pbc.NONCE_COL + len(nb) <= pbc.K
    assert pbc.DPL == 4096 and pbc.NONCE_COL == pbc.DPL   # the nonce sits in the committed, never-accumulated tail


def test_supervisor_help_runs():
    r = subprocess.run([sys.executable, os.path.join(PY, "supervisor.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--allow-holder" in r.stdout


@pytest.mark.parametrize("arch,g,kernel", [("blackhole", 4, None), ("wormhole", 4, None), ("wormhole", 8, "0.2.0")])
def test_architecture_selection(arch, g, kernel):   # g: the A' transfer size for 32 panels, one chip
    """PEARL_ARCH picks the device directory and the device defaults (fresh interpreter per arch); the core count is
    not assumed (it comes from the opened device)."""
    code = ("import pbcommon as p, os; "
            "print(p.ARCH, p.NCORES_EXPECTED, p.default_g(32), os.path.relpath(p.KERNEL_DIR, p.ROOT), os.path.relpath(p.DEFAULT_LIB, p.ROOT))")
    env = dict(os.environ, PEARL_ARCH=arch)
    env.pop("PEARL_NCORES", None)
    env.pop("PB_DISPATCH_ETH", None)
    env.pop("PB_W6", None)
    env.pop("PB_KERNEL", None)
    if kernel:   # a release kernel on Wormhole: no W6, so A' transfers of 8 chunks
        env["PB_KERNEL"] = kernel
    r = subprocess.run([sys.executable, "-c", code], cwd=PY, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [arch, "None", str(g), f"{arch}/kernels", f"{arch}/build/libpbminer.so"]
    assert os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(HERE)), arch, "kernels"))


@pytest.mark.parametrize("ncores", [64, 90, 99, 110, 120, 130, 140])
def test_panel_arithmetic_any_grid(ncores):
    """n, B' size and the default share-bound rate follow the device's core count; nothing assumes 110."""
    import pbcommon as pbc
    n = pbc.n_for_panels(32, ncores)
    assert n == ncores * pbc.CT * 32 * 32 and n % 32 == 0 and (n // 32) % pbc.CT == 0
    assert pbc.b_tiles_bytes(n) == (pbc.DPL // 32) * (n // 32) * pbc.TILE_B
    if pbc.NOMINAL_TMACS_CORE:
        assert abs(pbc.nominal_tmacs(ncores) - pbc.NOMINAL_TMACS_CORE * ncores) < 1e-9


def test_pearl_ncores_must_match_the_device():
    code = "import pbcommon as p; print(p.check_ncores(110) is None, p.check_ncores(120) is None, 'PEARL_NCORES=110' in (p.check_ncores(120) or ''))"
    env = dict(os.environ, PEARL_ARCH="blackhole", PEARL_NCORES="110")
    r = subprocess.run([sys.executable, "-c", code], cwd=PY, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["True", "False", "True"]
    env.pop("PEARL_NCORES")
    r = subprocess.run([sys.executable, "-c", "import pbcommon as p; print(p.check_ncores(140))"], cwd=PY, env=env, capture_output=True, text=True)
    assert r.stdout.split() == ["None"]


def _fake_sysfs(tmp_path, card):
    for i, slot in enumerate(["0000:c1:00.0", "0000:01:00.0", "0000:41:00.0", "0000:42:00.0"]):
        d = tmp_path / f"tenstorrent!{i}" / "device"
        d.mkdir(parents=True)
        (d / "uevent").write_text(f"PCI_SLOT_NAME={slot}\n")
        (tmp_path / f"tenstorrent!{i}" / "tt_card_type").write_text(card + "\n")


def test_supervisor_board_devices(tmp_path):
    """Blackhole chips 2i and 2i+1 are one P300; a Wormhole unit is one board, boards in PCI address order."""
    _fake_sysfs(tmp_path, "n300")
    for arch, code, want in (("wormhole", "print(s.devs(), s.pair_devs(0), s.pair_devs(1), s.pair_devs(3))", "[1, 2, 3, 0] [1] [2] [0]"),
                             ("blackhole", "print(s.devs(), s.pair_devs(0), s.pair_devs(2), s.pair_devs(6))", "[1, 2, 3, 0] [0, 1] [2, 3] [6, 7]")):
        env = dict(os.environ, PEARL_ARCH=arch, PEARL_SYSFS=str(tmp_path))
        r = subprocess.run([sys.executable, "-c", "import supervisor as s; " + code], cwd=PY, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == want


@pytest.mark.parametrize("card,want", [("n300", "0 1 2 3|1 1x2 128 31,33|0 1x2 128 -"), ("n150", "0 1 2 3|1 - - -|0 - - -")])
def test_wormhole_unit_is_a_board(tmp_path, card, want):
    """env.sh on Wormhole: one unit per board; an n300 opens as a 1 x 2 mesh, PEARL_PSPLIT applies per board."""
    _fake_sysfs(tmp_path, card)
    env_sh = os.path.join(os.path.dirname(HERE), "env.sh")
    show = 'chip_env {0}; echo -n "$TT_VISIBLE_DEVICES ${{PEARL_MESH:--}} ${{PEARL_NCORES:--}} ${{PB_PSPLIT:--}}"'
    script = f'. {env_sh}; echo -n "$(all_chips | paste -sd" ")|"; ({show.format(1)}); echo -n "|"; ({show.format(0)})'
    env = dict(os.environ, PEARL_ARCH="wormhole", PEARL_SYSFS=str(tmp_path), PEARL_PSPLIT="1=31,33")
    r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == want


@pytest.mark.parametrize("env,panels,want", [
    ({}, 32, 4),                                              # default: W6 on, A' transfers of 4 chunks
    ({"PB_W6": "0"}, 32, 8),                                  # W6 off on purpose: the release size
    ({"PB_KERNEL": "0.2.0"}, 32, 8),                          # release kernel
    ({}, 3, 8),                                               # odd panel count: W6 off by default
    ({"PEARL_MESH": "1x2", "PB_PSPLIT": "31,33"}, 32, 8),     # odd share in a mesh: W6 off by default
    ({"PEARL_MESH": "1x2", "PB_PSPLIT": "30,34"}, 32, 4),
    ({"PB_W6": "no"}, 32, "error"),                           # the library refuses it too
    ({"PB_W6": "00"}, 32, "error"),
])
def test_wormhole_transfer_size_follows_w6(env, panels, want):
    code = f"import pbcommon as p\ntry:\n    print(p.default_g({panels}))\nexcept ValueError:\n    print('error')"
    e = dict(os.environ, PEARL_ARCH="wormhole", **env)
    for v in ("PB_W6", "PB_KERNEL", "PEARL_MESH", "PB_PSPLIT"):
        if v not in env:
            e.pop(v, None)
    r = subprocess.run([sys.executable, "-c", code], cwd=PY, env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == str(want)


@pytest.mark.parametrize("split,extra,warned", [
    ("0=31,33", {}, True),                       # odd share with the default W6: one warning naming the fix
    ("0=30,34", {}, False),                      # even shares: W6 stays on, no warning
    ("0=31,33", {"PB_W6": "0"}, False),          # W6 switched off on purpose
    ("0=31,33", {"PB_KERNEL": "0.2.0"}, False),  # release kernel: no W6 to lose
])
def test_odd_psplit_share_warns_once(tmp_path, split, extra, warned):
    _fake_sysfs(tmp_path, "n300")
    env_sh = os.path.join(os.path.dirname(HERE), "env.sh")
    env = dict(os.environ, PEARL_ARCH="wormhole", PEARL_SYSFS=str(tmp_path), PEARL_PSPLIT=split, **extra)
    for v in ("PB_W6", "PB_KERNEL", "PEARL_N300_CHIP"):
        if v not in extra:
            env.pop(v, None)
    r = subprocess.run(["bash", "-c", f". {env_sh}; chip_env 0; echo -n $PB_PSPLIT"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == split.split("=")[1]
    lines = [x for x in r.stderr.splitlines() if "PB_W6" in x]
    assert len(lines) == (1 if warned else 0)
    if warned:
        assert "0=30,34" in lines[0]


@pytest.mark.parametrize("arch,chip_env,user,want", [
    ("wormhole", True, None, "None"),        # env.sh's 128 for an n300 mesh is not an expectation (56-core runs still work)
    ("wormhole", True, "120", "None"),       # chip_env replaces a user value on Wormhole, as in v0.2.0
    ("wormhole", False, "56", "56"),         # set by the user for a direct miner.py run: checked
    ("wormhole", False, "0", "None"),        # 0 means unset (wormhole/tools/clock_vs_grid.sh)
    ("blackhole", True, "120", "120"),       # Blackhole: a user value survives chip_env and is checked
    ("blackhole", True, None, "None"),
])
def test_pearl_ncores_expectation_only_when_set_by_the_user(tmp_path, arch, chip_env, user, want):
    _fake_sysfs(tmp_path, "n300" if arch == "wormhole" else "p300c")
    env_sh = os.path.join(os.path.dirname(HERE), "env.sh")
    py = f"cd {PY} && {sys.executable} -c 'import pbcommon as p; print(p.NCORES_EXPECTED)'"
    script = f". {env_sh}; " + ("chip_env 0; " if chip_env else "") + py
    env = dict(os.environ, PEARL_ARCH=arch, PEARL_SYSFS=str(tmp_path))
    env.pop("PEARL_NCORES", None)
    env.pop("PEARL_NCORES_SRC", None)
    if user is not None:
        env["PEARL_NCORES"] = user
    r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == want


@pytest.mark.parametrize("v,ok", [("", 0.0), ("0", 0.0), ("5000", 5000.0), ("2.5", 2.5), ("5s", None), ("-1", None), ("1e3", None),
                                  ("inf", None), (".5", None), ("5.", None), (" 5", None)])
def test_ramp_ms_grammar(v, ok):
    import pbcommon as pbc
    if ok is None:
        with pytest.raises(ValueError):
            pbc.parse_ramp_ms(v)
    else:
        assert pbc.parse_ramp_ms(v) == ok


def test_config_exit_code_is_shared():
    import pbcommon as pbc
    import supervisor
    assert pbc.EXIT_CONFIG == supervisor.EXIT_CONFIG and pbc.EXIT_CONFIG not in (0, 1, 3, 5, 99, 124)


@pytest.mark.parametrize("ramp,arch,good", [("5000", "blackhole", True), ("5s", "blackhole", False), ("-3", "blackhole", False),
                                            ("100", "wormhole", False)])
def test_mine_sh_checks_ramp_ms(tmp_path, ramp, arch, good):
    """mine.sh --dry-run validates --ramp-ms (same grammar as Python) and rejects it on Wormhole."""
    _fake_sysfs(tmp_path, "p300c" if arch == "blackhole" else "n300")
    root = os.path.dirname(os.path.dirname(HERE))
    env = dict(os.environ, PEARL_ARCH=arch, PEARL_SYSFS=str(tmp_path), TT_METAL_HOME=str(tmp_path), PEARL_LOGDIR=str(tmp_path / "logs"),
               PEARL_POOL_CONFIG=str(tmp_path / "cfg.json"))
    (tmp_path / "tt_metal").mkdir()
    (tmp_path / "cfg.json").write_text('{"host": "pool.invalid", "port": 1, "worker": "w"}')
    r = subprocess.run([os.path.join(root, "mine.sh"), "prl1plhatu8dj4x0p23ujlzjjczfkhjygn2cx2yg20e7zpsuw8yykzg5qg6z0xw", "--dry-run",
                        "--skip-selfcheck", "--ramp-ms", ramp], env=env, capture_output=True, text=True)
    if good:
        assert r.returncode == 0, r.stderr
    else:
        assert r.returncode == 2 and "ramp-ms" in r.stderr
