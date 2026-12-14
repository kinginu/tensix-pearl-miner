#!/usr/bin/env python3
"""Host generator vs the golden model (no device): E_A / E_B values, tile layouts, bfp8 round trip, speed."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pbcommon as pc  # noqa: E402

pg = pc.pg
NC = int(os.environ.get("PEARL_NCORES") or 110)   # any core count works here (no device); default: the 11 x 10 grid
lib = pc.load_lib(sys.argv[1] if len(sys.argv) > 1 else os.path.join(pc.ROOT, "common", "build_gen", "libpbgen.so"))


def check_small():
    m, P = 64, 1
    n = pc.n_for_panels(P, NC)
    hdr = pc.synthetic_header(7, 0, 0x66666666)
    job = pc.Job(hdr, m, n)
    ctr = 12345
    hash_a, a_seed = job.nonce_seeds(ctr)
    # golden: full run is too slow at n 10560 for B_RT in python? no: 42k blake3 calls, fine
    A = job.committed_a(ctr)
    jk = pg.job_key(hdr, pc.CFG)
    assert pg.matrix_hash(A, jk) == hash_a
    assert pg.matrix_hash(np.zeros((n, pc.K), np.int8), jk) == job.hash_b
    _, _, b_seed, a_seed2 = pg.noise_seeds(jk, hash_a, job.hash_b, m, n, True)
    assert b_seed == job.b_seed and a_seed2 == a_seed
    E_A = pg.apply_perm(pg.uniform_rows(pg.SEED_LABEL_A, a_seed, range(m), pc.R), pg.permutation_pairs(pg.SEED_LABEL_A, a_seed, pc.K, pc.R))
    E_B = pg.apply_perm(pg.uniform_rows(pg.SEED_LABEL_B, b_seed, range(n), pc.R), pg.permutation_pairs(pg.SEED_LABEL_B, b_seed, pc.K, pc.R)).T
    at = np.zeros(pc.a_tiles_bytes(m), np.uint8)
    ai8 = np.zeros((m, pc.DPL), np.int8)
    assert lib.pb_gen_a(a_seed, m, pc.DPL, pc.R, pc.APT, pc.RPS, pc.ptr(at), pc.ptr(ai8), 4) == 0
    assert np.array_equal(ai8, E_A[:, :pc.DPL]), "E_A mismatch"
    bt = np.zeros(pc.b_tiles_bytes(n), np.uint8)
    bi8 = np.zeros((pc.DPL, n), np.int8)
    assert lib.pb_gen_b(b_seed, n, pc.DPL, pc.R, pc.CT, pc.KGT, pc.ptr(bt), pc.ptr(bi8), 4) == 0
    assert np.array_equal(bi8, E_B[:pc.DPL]), "E_B mismatch"
    # A tile layout: page mt*RPS + kt/APT
    Kt = pc.DPL // 32
    a_pages = at.reshape(m // 32, pc.RPS, pc.APT * pc.TILE_B)[:, :Kt // pc.APT].reshape(-1)
    dec = pc.decode_tiles(a_pages, m, pc.DPL)
    assert np.array_equal(dec, E_A[:, :pc.DPL].astype(np.int64)), "A tiles decode mismatch"
    # B layout: page (g, kg) holds (k, c) tiles of group g
    Nt, G = n // 32, n // 32 // pc.CT
    t = bt.reshape(G, Kt // pc.KGT, pc.KGT, pc.CT, pc.TILE_B).transpose(1, 2, 0, 3, 4).reshape(Kt, Nt, pc.TILE_B)
    dec = pc.decode_tiles(t.reshape(-1), pc.DPL, n)
    assert np.array_equal(dec, E_B[:pc.DPL].astype(np.int64)), "B tiles decode mismatch"
    print(f"small m {m} n {n}: seeds, E_A, E_B, A/B tile layouts and bfp8 decode equal to golden")


def speed():
    for m in (16384, 32768):
        at = np.zeros(pc.a_tiles_bytes(m), np.uint8)
        for nth in (1, 2, 4, 8):
            t0 = time.time()
            lib.pb_gen_a(b"\x01" * 32, m, pc.DPL, pc.R, pc.APT, pc.RPS, pc.ptr(at), None, nth)
            print(f"gen_a m {m} threads {nth}: {1e3 * (time.time() - t0):.1f} ms")
    for P in (32,):
        n = pc.n_for_panels(P, NC)
        bt = np.zeros(pc.b_tiles_bytes(n), np.uint8)
        for nth in (4, 8, 12):
            t0 = time.time()
            lib.pb_gen_b(b"\x02" * 32, n, pc.DPL, pc.R, pc.CT, pc.KGT, pc.ptr(bt), None, nth)
            print(f"gen_b n {n} threads {nth}: {1e3 * (time.time() - t0):.0f} ms")


if __name__ == "__main__":
    check_small()
    if "--speed" in sys.argv:
        speed()
