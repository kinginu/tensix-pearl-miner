"""Golden model vs the official pearl_mining binding (Rust reference)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pearl_mining as pm  # noqa: E402

import official_bridge as ob  # noqa: E402
import pearl_golden as g  # noqa: E402

JACKPOT_FAIL = "Jackpot condition not satisfied"

# (name, m, n, cfg)
PARAM_SETS = [
    ("mainnet", 256, 256, g.MiningConfig(k=4096, r=128, rows=g.MAINNET_ROWS, cols=g.MAINNET_COLS)),
    ("small", 128, 64, g.MiningConfig(k=2048, r=128, rows=(0, 8, 64, 72), cols=(0, 1, 8, 9, 32, 33, 40, 41))),
    # r=256 exercises the rank penalty; k=4160 leaves a 64-column tail outside every chunk
    ("r256_tail", 64, 64, g.MiningConfig(k=4160, r=256, rows=(0, 1), cols=tuple(range(16)))),
    # 3-level row pattern, strided columns, 24 chunks so the jackpot words wrap unevenly
    ("strided", 64, 64, g.MiningConfig(k=3072, r=128, rows=(0, 1, 4, 5, 32, 33, 36, 37), cols=(0, 2, 16, 18))),
]
SEEDS = [11, 22, 33]
IDS = [p[0] for p in PARAM_SETS]


def make_header(seed: int, nbits: int = 0x1D2FFFFF) -> dict:
    rng = np.random.default_rng(seed + 1000)
    return dict(
        version=int(rng.integers(0, 2**31)),
        prev_block=rng.bytes(32),
        merkle_root=rng.bytes(32),
        timestamp=int(rng.integers(0, 2**32)),
        nbits=nbits,
    )


_cache: dict = {}


def golden(pset, seed: int, salted: bool = True) -> g.GoldenResult:
    key = (pset[0], seed, salted)
    if key not in _cache:
        _, m, n, cfg = pset
        g.check_consensus_params(cfg, m, n)
        rng = np.random.default_rng(seed)
        A = g.random_signal(rng, (m, cfg.k))
        B = g.random_signal(rng, (cfg.k, n))
        _cache[key] = g.run(g.header_bytes(**make_header(seed)), cfg, A, B, salted=salted)
    return _cache[key]


def pick_tiles(res: g.GoldenResult, seed: int):
    tr, tc = len(res.tile_rows), len(res.tile_cols)
    ints = res.hash_ints()
    imin = np.unravel_index(np.argmin(ints), ints.shape)
    rng = np.random.default_rng(seed)
    tiles = {(0, 0), (tr - 1, tc - 1), (int(imin[0]), int(imin[1]))}
    tiles |= {(int(rng.integers(tr)), int(rng.integers(tc))) for _ in range(2)}
    return sorted(tiles)


# ---------------------------------------------------------------------------
# Pure golden checks (pinned vectors from upstream seed.rs tests)
# ---------------------------------------------------------------------------


def test_seed_pinned_vectors():
    jk = bytes([0x11] * 32)
    ha, hb = bytes([0xAA] * 32), bytes([0xBB] * 32)
    _, _, b, a = g.noise_seeds(jk, ha, hb, 192, 320, salted=False)
    assert b.hex() == "add6f7ea5feebf89c8a77e2ebfa0d82442e7dbb0046dbd48971861d12fcb0177"
    assert a.hex() == "483b07b6f73105030b9482255f37723f3fed69ae916724ee8291848b8c28794b"
    _, _, b, a = g.noise_seeds(jk, ha, hb, 192, 320, salted=True)
    assert b.hex() == "60ed9b73c5a9599b200b6cd563e7f0d5d9a67d2402d85fd4ef966c580080d0e5"
    assert a.hex() == "301784168005ec833ab0aa60006f7fe7faaa95307d8c1fc6819b2ffdd717eccf"


@pytest.mark.parametrize("pset", PARAM_SETS, ids=IDS)
def test_tile_from_strips_matches_full_run(pset):
    res = golden(pset, SEEDS[0])
    for ti, tj in pick_tiles(res, 0):
        t = g.tile_from_strips(
            res.header, res.cfg, res.m, res.n, res.hash_a, res.hash_b, res.tile_rows[ti], res.tile_cols[tj],
            res.A[res.tile_rows[ti]], res.B.T[res.tile_cols[tj]],
        )
        assert t["xors"] == [int(x) for x in res.tile_xor[ti, tj]]
        assert t["hash"] == res.hashes[ti][tj]


def test_npz_roundtrip(tmp_path):
    res = golden(PARAM_SETS[1], SEEDS[0])
    path = str(tmp_path / "vec.npz")
    g.save_npz(res, path)
    back = g.load_npz(path)
    assert back.hashes == res.hashes and back.a_seed == res.a_seed and back.cfg == res.cfg
    assert np.array_equal(back.jackpot, res.jackpot) and np.array_equal(back.C_final, res.C_final)


# ---------------------------------------------------------------------------
# Serialization, commitment roots
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("pset", PARAM_SETS, ids=IDS)
def test_header_config_roots_match_official(pset, seed):
    res = golden(pset, seed)
    assert bytes(ob.official_header(**make_header(seed)).to_bytes()) == res.header
    assert bytes(ob.official_config(res.cfg).to_bytes()) == res.cfg.to_bytes()
    assert ob.merkle_root(res.A, res.job_key) == res.hash_a
    assert ob.merkle_root(np.ascontiguousarray(res.B.T), res.job_key) == res.hash_b


# ---------------------------------------------------------------------------
# Jackpot hash through the official plain-proof verifier
# ---------------------------------------------------------------------------


def _bracket_check(verify, oh, pp, h_int: int, factor: int):
    hi, lo = g.nbits_bracketing(h_int, factor)
    ok_hi, msg_hi = verify(oh, pp, nbits_override=hi)
    ok_lo, msg_lo = verify(oh, pp, nbits_override=lo)
    assert ok_hi, msg_hi
    assert not ok_lo and JACKPOT_FAIL in msg_lo, msg_lo


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("pset", PARAM_SETS, ids=IDS)
def test_jackpot_hash_brackets_official_verifier_v3(pset, seed):
    """The official V3 verifier accepts at the tightest nbits >= our hash and rejects just below it."""
    res = golden(pset, seed)
    oh = ob.official_header(**make_header(seed))
    for ti, tj in pick_tiles(res, seed):
        pp = ob.plain_proof_for_tile(res, ti, tj)
        _bracket_check(pm.verify_plain_proof_v3, oh, pp, int.from_bytes(res.hashes[ti][tj], "little"),
                       g.penalized_factor(res.cfg))


@pytest.mark.parametrize("pset", PARAM_SETS, ids=IDS)
def test_legacy_v2_derivation_brackets(pset):
    res = golden(pset, SEEDS[0], salted=False)
    oh = ob.official_header(**make_header(SEEDS[0]))
    ti, tj = pick_tiles(res, 5)[-1]
    pp = ob.plain_proof_for_tile(res, ti, tj)
    _bracket_check(pm.verify_plain_proof_v2, oh, pp, int.from_bytes(res.hashes[ti][tj], "little"),
                   g.penalized_factor(res.cfg))


@pytest.mark.parametrize("pset", PARAM_SETS, ids=IDS)
def test_golden_hit_passes_official_verifier(pset):
    """Tiles our model flags as hits at a given nbits are exactly the ones the official verifier accepts."""
    res = golden(pset, SEEDS[1])
    ints = sorted(int(x) for x in res.hash_ints().ravel())
    nbits = g.nbits_bracketing(ints[len(ints) // 8], g.penalized_factor(res.cfg))[0]
    hits = res.hits(nbits)
    assert 0 < len(hits) < len(ints)
    oh = ob.official_header(**make_header(SEEDS[1]))
    rng = np.random.default_rng(7)
    misses = [(i, j) for i in range(len(res.tile_rows)) for j in range(len(res.tile_cols)) if (i, j) not in hits]
    for ti, tj in hits[:3] + [misses[int(rng.integers(len(misses)))] for _ in range(3)]:
        ok, msg = pm.verify_plain_proof_v3(oh, ob.plain_proof_for_tile(res, ti, tj), nbits_override=nbits)
        assert ok == ((ti, tj) in hits), msg


# ---------------------------------------------------------------------------
# Exact 32-byte hash_jackpot from the official ZK prover's public data
# ---------------------------------------------------------------------------

PUB_HASH_A, PUB_HASH_B, PUB_JACKPOT = slice(52, 84), slice(84, 116), slice(116, 148)


@pytest.mark.parametrize("pset", PARAM_SETS, ids=IDS)
def test_jackpot_hash_exact_via_zk_public_data(pset):
    res = golden(pset, SEEDS[2])
    oh = ob.official_header(**make_header(SEEDS[2]))
    ti, tj = pick_tiles(res, 9)[1]
    pub = bytes(pm.generate_proof_v3(oh, ob.plain_proof_for_tile(res, ti, tj)).public_data)
    assert pub[:52] == res.cfg.to_bytes()
    assert pub[PUB_HASH_A] == res.hash_a and pub[PUB_HASH_B] == res.hash_b
    assert pub[PUB_JACKPOT] == res.hashes[ti][tj]


# ---------------------------------------------------------------------------
# Official CPU miner output reproduced by the golden model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pset", PARAM_SETS[:2], ids=IDS[:2])
def test_official_mine_tile_reproduced(pset):
    _, m, n, cfg = pset
    # Per-tile hit probability ~1/64 so the miner has to scan before it hits
    p_hit_bound = (1 << 256) // 64
    nbits = g.nbits_bracketing(p_hit_bound, g.penalized_factor(cfg))[0]
    hdr = make_header(99, nbits=nbits)
    oh = ob.official_header(**hdr)
    proof = pm.mine(m, n, cfg.k, oh, ob.official_config(cfg), cert_version=pm.CERT_VERSION_ZK_V3)
    ok, msg = pm.verify_plain_proof_v3(oh, proof)
    assert ok, msg

    ri, a_rows, ci, bt_rows = ob.open_strips(proof)
    assert set(int(x) for x in a_rows.ravel()) <= set(range(-64, 65))
    t = g.tile_from_strips(g.header_bytes(**hdr), cfg, m, n, bytes(proof.a.root), bytes(proof.bt.root),
                           ri, ci, a_rows, bt_rows)
    h = int.from_bytes(t["hash"], "little")
    assert h <= g.hit_bound(nbits, cfg)
    _bracket_check(pm.verify_plain_proof_v3, oh, proof, h, g.penalized_factor(cfg))
    pub = bytes(pm.generate_proof_v3(oh, proof).public_data)
    assert pub[PUB_JACKPOT] == t["hash"]


# ---------------------------------------------------------------------------
# Degenerate operands: A = 0 / B = 0, optional nonce, end to end incl. ZK
# ---------------------------------------------------------------------------

NOISE_MAX = 63  # max |A_L[a] - A_L[b]| with A_L in [-32, 31]
NONCE = np.array([5, -7, 64, -64, 1, 2, 3, 4], dtype=np.int8)
# (name, k, nonce column offset in row 0 or None)
DEGENERATE = [("zero", 4096, None), ("nonce_chunk0", 4096, 0), ("nonce_tail", 4160, 4096)]


@pytest.mark.parametrize("name,k,nonce_col", DEGENERATE, ids=[d[0] for d in DEGENERATE])
def test_degenerate_operands_end_to_end(name, k, nonce_col):
    m = n = 256
    cfg = g.MiningConfig(k=k, r=128, rows=g.MAINNET_ROWS, cols=g.MAINNET_COLS)
    g.check_consensus_params(cfg, m, n)
    # Header nbits gives ~1/8 hits per tile so the ZK verifier (header nbits only) can accept one
    nbits = g.nbits_bracketing((1 << 256) // 8, g.penalized_factor(cfg))[0]
    hdr = make_header(7, nbits=nbits)
    oh = ob.official_header(**hdr)
    A = np.zeros((m, k), np.int8)
    B = np.zeros((k, n), np.int8)
    if nonce_col is not None:
        A[0, nonce_col : nonce_col + len(NONCE)] = NONCE
    res = g.run(g.header_bytes(**hdr), cfg, A, B)

    # Operand ranges: noise only, unless the nonce sits inside the accumulated columns
    dpl = cfg.dot_product_length
    a_max = NOISE_MAX + (int(np.abs(NONCE.astype(int)).max()) if nonce_col is not None and nonce_col < dpl else 0)
    assert np.abs(res.E_A).max() <= NOISE_MAX and np.abs(res.E_B).max() <= NOISE_MAX
    assert np.abs(res.A_noised[:, :dpl]).max() <= a_max and np.abs(res.B_noised).max() <= NOISE_MAX
    if a_max == NOISE_MAX:
        assert res.acc_max_abs <= NOISE_MAX**2 * dpl < 1 << 24

    hits = res.hits()
    assert hits
    ti, tj = hits[0]
    pp = ob.plain_proof_for_tile(res, ti, tj)
    h = int.from_bytes(res.hashes[ti][tj], "little")
    # Pool-mode check as pearl-gateway runs it (dispatcher + nbits_override = share bits)
    hi, lo = g.nbits_bracketing(h, g.penalized_factor(cfg))
    ok, msg = pm.verify_plain_proof_for_cert_version(3, oh, pp, nbits_override=hi)
    assert ok, msg
    ok, msg = pm.verify_plain_proof_for_cert_version(3, oh, pp, nbits_override=lo)
    assert not ok and JACKPOT_FAIL in msg
    # Block path: ZK prove, exact hash, then the ZK verifier the node calls
    zk = pm.generate_proof_v3(oh, pp)
    pub = bytes(zk.public_data)
    assert pub[PUB_HASH_A] == res.hash_a and pub[PUB_JACKPOT] == res.hashes[ti][tj]
    ok, msg = pm.verify_proof_v3(oh, zk)
    assert ok, msg


# ---------------------------------------------------------------------------
# Tile shapes for a 32x32 (four 16x16 faces) device tile
# ---------------------------------------------------------------------------

SHAPES = [
    ("16x16", tuple(range(16)), tuple(range(16)), True),
    ("8x32", tuple(range(8)), tuple(range(32)), True),
    ("4x64", tuple(range(4)), tuple(range(64)), True),
    ("2x128", (0, 1), tuple(range(128)), True),
    ("16x8", tuple(range(16)), tuple(range(8)), True),
    ("8x8", tuple(range(8)), tuple(range(8)), True),
    ("ref_2x64", g.MAINNET_ROWS, g.MAINNET_COLS, True),
    ("32x32", tuple(range(32)), tuple(range(32)), False),  # h*w = 1024 > 256
    ("2x8", (0, 1), tuple(range(8)), False),  # h*w = 16 < 32
    ("1x64", (0,), tuple(range(64)), False),  # h odd
]


@pytest.mark.parametrize("name,rows,cols,legal", SHAPES, ids=[s[0] for s in SHAPES])
def test_tile_shapes_official_verifier(name, rows, cols, legal):
    m = n = 256
    cfg = g.MiningConfig(k=4096, r=128, rows=rows, cols=cols)
    hdr = make_header(3)
    oh = ob.official_header(**hdr)
    rng = np.random.default_rng(3)
    res = g.run(g.header_bytes(**hdr), cfg, g.random_signal(rng, (m, cfg.k)), g.random_signal(rng, (cfg.k, n)))
    assert len(res.tile_rows) * cfg.h == m and len(res.tile_cols) * cfg.w == n  # exact partition
    for ti, tj in [(0, 0), (len(res.tile_rows) - 1, len(res.tile_cols) - 1)]:
        pp = ob.plain_proof_for_tile(res, ti, tj)
        h = int.from_bytes(res.hashes[ti][tj], "little")
        if legal:
            _bracket_check(pm.verify_plain_proof_v3, oh, pp, h, g.penalized_factor(cfg))
        else:
            ok, msg = pm.verify_plain_proof_v3(oh, pp, nbits_override=0x207FFFFF)
            assert not ok and "Inner hash" in msg, msg
