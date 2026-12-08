"""tensix_policy.py: H100/B200 parameter sets reproduce golden_v4 exactly; the Tensix replay pieces match
tensix_replay.py.

Run: nice -n 10 python -m pytest -q test_tensix_policy.py
"""
import glob
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calibrate_tensix as ct  # noqa: E402
import tensix_policy as tp  # noqa: E402
import tensix_replay as tx  # noqa: E402
from tensix_policy import g  # noqa: E402

VECS = sorted(glob.glob(os.path.join(HERE, "..", "v4", "vecs_small", "*.npz"))) + \
    sorted(glob.glob(os.path.join(HERE, "..", "v4", "vecs_small", "probes", "*.npz")))
PARAMS = {"H100": tp.H100, "B200": tp.B200}


def compare(device, ints_a, sa, ints_b, sb, noise, k, ref_a, ref_b, ref_pol):
    p = PARAMS[device]
    a = tp.prepare_side(p, ints_a, sa, noise["e_a"], noise["f_a"], k)
    b = tp.prepare_side(p, ints_b, sb, noise["e_b"], noise["f_b"], k)
    for mine, ref in ((a, ref_a), (b, ref_b)):
        assert np.array_equal(mine["a_prime"], ref["a_prime"])
        assert np.array_equal(mine["inside"], ref["inside"])
        assert (mine["alpha"], mine["beta"], mine["l2"]) == (ref["alpha"], ref["beta"], ref["l2"])
    pol = tp.policy(p, a, b, k)
    assert pol["checks"] == ref_pol["checks"]
    assert pol["report"] == ref_pol["report"]
    assert pol["passed"] == ref_pol["passed"]
    assert np.array_equal(np.asarray(pol["acc"], np.int64), np.asarray(ref_pol["acc"], np.int64))
    return pol


@pytest.mark.parametrize("path", VECS, ids=lambda p: os.path.basename(p))
def test_saved_vectors_reproduce_golden(path):
    pm = pytest.importorskip("pearl_mining")
    d = dict(np.load(path, allow_pickle=True))
    pp = pm.PlainProofV4.from_base64(str(d["proof_b64"]))
    res = g.run_npz(d, pp)
    if "policy" not in res:
        pytest.skip(f"golden rejects before the policy: {res['msg']}")
    ra, rb = list(pp.values_a.row_indices), list(pp.values_b.row_indices)
    compare(str(d["device"]), d["A"][ra], d["scales_a"][ra], d["B"][rb], d["scales_b"][rb], res["noise"],
            res["k"], res["a"], res["b"], res["policy"])


@pytest.mark.parametrize("device", ["H100", "B200"])
@pytest.mark.parametrize("fam", ct.FAMILIES)
def test_families_reproduce_golden(device, fam):
    k = 1024
    for seed, (h, w) in ((0, (16, 16)), (1, (4, 64))):
        rng = np.random.default_rng([seed, 7])
        A, SA = ct.family(fam, rng, h, k)
        B, SB = ct.family(fam, rng, w, k)
        noise = g.sample_noise(dict(noise_key_a=rng.bytes(32), noise_key_b=rng.bytes(32)), k, range(h), range(w))
        try:
            ra = g.prepare_side(device, A, SA, noise["e_a"], noise["f_a"], k)
            rb = g.prepare_side(device, B, SB, noise["e_b"], noise["f_b"], k)
            ref = g.policy(device, ra, rb, k)
        except g.Reject as e:
            with pytest.raises(g.Reject, match=str(e)):
                pa = tp.prepare_side(PARAMS[device], A, SA, noise["e_a"], noise["f_a"], k)
                pb = tp.prepare_side(PARAMS[device], B, SB, noise["e_b"], noise["f_b"], k)
                tp.policy(PARAMS[device], pa, pb, k)
            continue
        compare(device, A, SA, B, SB, noise, k, ra, rb, ref)


def test_tensix_full_replay_matches_tensix_replay():
    rng = np.random.default_rng(3)
    for fam in ("tri", "anchor8", "lanespike", "zero"):
        A, SA = ct.family(fam, rng, 4, 256)
        B, SB = ct.family(fam, rng, 16, 256)
        noise = g.sample_noise(dict(noise_key_a=rng.bytes(32), noise_key_b=rng.bytes(32)), 256, range(4), range(16))
        p = tp.tensix(0, "0.105")
        a = tp.prepare_side(p, A, SA, noise["e_a"], noise["f_a"], 256)
        b = tp.prepare_side(p, B, SB, noise["e_b"], noise["f_b"], 256)
        rep = tp.tensix_replay_full(a["a_prime"], b["a_prime"], chunk=64)
        assert np.array_equal(rep["acc"], tx.matmul_tensix_tile(a["a_prime"], b["a_prime"]).astype(np.int64))
        # per-step counters against the scalar step_diagnostics
        rounded = dst = lane = 0
        for i in range(4):
            for j in range(16):
                acc = 0
                for s0 in range(0, 256, 16):
                    d = tx.step_diagnostics(acc, a["a_prime"][i, s0:s0 + 16], b["a_prime"][j, s0:s0 + 16])
                    rounded += any(d["lane_term_lost"]) or d["dst_term_lost"]
                    dst += d["dst_term_lost"]
                    lane += sum(d["lane_term_lost"])
                    for u, pr in enumerate(d["products"]):
                        assert pr["vanished"] == bool(rep["vanished"][i, j, s0 + u])
                        assert pr["lost"] == bool(rep["lost"][i, j, s0 + u])
                    acc = d["result"]
                    # lane alignment exponent of the census anchor variant
                    for ln in range(2):
                        mx = d["lanes"][ln]["max_exp_sum"]
                        assert rep["anchor"][i, j, (s0 + 8 * ln) // 8] == (tp.NONE if mx is None else mx)
        c = rep["cnt"]
        assert (c["step_rounded"], c["dst_rounded"], c["lane_rounded"]) == (rounded, dst, lane)


def test_tensix_noise_atom_is_two_steps_from_zero():
    rng = np.random.default_rng(5)
    noise = g.sample_noise(dict(noise_key_a=rng.bytes(32), noise_key_b=rng.bytes(32)), 64, range(3), range(3))
    n = tp.noise_product(tp.tensix(0, "0.105"), noise["e_a"], noise["f_a"])
    for i in range(3):
        for u in range(64):
            assert n[i, u] == tx.matmul_tensix(noise["e_a"][i], noise["f_a"][u])


def test_derived_constants_match_upstream_devices():
    assert tp.derived_constants(0)["liveness_code_shift"] == 384  # H100 (public_params.rs)
    assert tp.derived_constants(-1)["liveness_code_shift"] == 256  # B200
    assert tp.derived_constants(0)["sigma_encoding_offset"] == 14
    assert tp.derived_constants(-1)["sigma_encoding_offset"] == 13
    assert tp.derived_constants(-1)["coverage_base_encoding"] == 269
    # B200's g_small = 0.1 keeps every small-noise strip code inside the AIR's 0x2c..0x33 classes or uncapped
    assert min(tp.small_rms_codes("0.1", -1)) >= 0x2C
