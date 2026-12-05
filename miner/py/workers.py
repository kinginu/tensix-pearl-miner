"""Side processes of the miner.

verifier: every share the device reports becomes a V3 PlainProof (official Merkle code) and is checked with the
pool-share call of pearl-gateway, verify_plain_proof_for_cert_version(3, header, proof, nbits_override=share_bits);
the device's hash is compared with the golden model's tile_from_strips; controls (wrong nonce, perturbed header) must
be rejected.
checker: for sampled hash rows of check nonces, an independent reference (golden noise functions, float32 chunk GEMM,
python blake3) recomputes every tile hash; the device hit list in those rows must equal the reference set.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np


def _setup_paths():
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)


def verifier_main(q, out_path: str, share_nbits: int, control_every: int):
    _setup_paths()
    import pearl_mining as pm
    import pbcommon as pc
    pg = pc.pg
    jobs = {}
    out = open(out_path, "a", buffering=1)
    nhit = 0
    cpu0 = time.process_time()
    while True:
        msg = q.get()
        if msg[0] == "stop":
            out.write(json.dumps(dict(kind="verifier_cpu_s", cpu=time.process_time() - cpu0)) + "\n")
            break
        if msg[0] == "job":
            _, j, header, m, n = msg
            t0 = time.time()
            jk = pg.job_key(header, pc.CFG)
            jobs.clear()
            jobs[j] = dict(header=header, m=m, n=n, jk=jk, bt_tree=pm.MerkleTree(bytes(n * pc.K), jk),
                           oh=pm.IncompleteBlockHeader.from_bytes(header))
            out.write(json.dumps(dict(kind="job_tree", job=j, s=time.time() - t0)) + "\n")
            continue
        _, j, ctr, hr, hc, dev_hash, t_found = msg
        J = jobs[j]
        m, n = J["m"], J["n"]
        t0 = time.time()
        rows = list(range(16 * hr, 16 * hr + 16))
        cols = list(range(16 * hc, 16 * hc + 16))

        def proof_for(header_jk, counter):
            A = np.zeros((m, pc.K), np.int8)
            A[0, pc.NONCE_COL:pc.NONCE_COL + pc.NONCE_LEN] = pc.nonce_bytes(counter)
            ta = pm.MerkleTree(A.tobytes(), header_jk)
            la = pm.MerkleTree.compute_leaf_indices_from_rows(rows, (m, pc.K))
            lb = pm.MerkleTree.compute_leaf_indices_from_rows(cols, (n, pc.K))
            return pm.PlainProof(m=m, n=n, k=pc.K, noise_rank=pc.R,
                                 a_merkle_proof=pm.MatrixMerkleProof(proof=ta.get_multileaf_proof(la), row_indices=rows),
                                 bt_merkle_proof=pm.MatrixMerkleProof(proof=J["bt_tree"].get_multileaf_proof(lb), row_indices=cols),
                                 moe=None), A

        proof, A = proof_for(J["jk"], ctr)
        t1 = time.time()
        ok, why = pm.verify_plain_proof_for_cert_version(3, J["oh"], proof, nbits_override=share_nbits)
        t2 = time.time()
        g = pg.tile_from_strips(J["header"], pc.CFG, m, n, pg.matrix_hash(A, J["jk"]), bytes(proof.bt.root),
                                rows, cols, A[rows], np.zeros((16, pc.K), np.int8))
        rec = dict(kind="share", job=j, nonce=ctr, hr=hr, hc=hc, ok=bool(ok), why=str(why), dev_hash=dev_hash.hex(),
                   golden_hash_equal=g["hash"] == dev_hash, hash_le_bound=int.from_bytes(g["hash"], "little") <= pg.hit_bound(share_nbits, pc.CFG),
                   build_ms=1e3 * (t1 - t0), verify_ms=1e3 * (t2 - t1), latency_s=time.time() - t_found)
        if control_every and nhit % control_every == 0:
            p2, _ = proof_for(J["jk"], ctr + 1)            # same tile, A committed with the next nonce
            rec["ctrl_wrong_nonce_ok"] = bool(pm.verify_plain_proof_for_cert_version(3, J["oh"], p2, nbits_override=share_nbits)[0])
            h2 = bytearray(J["header"])
            h2[68] ^= 1                                     # timestamp + 1
            rec["ctrl_header_ok"] = bool(pm.verify_plain_proof_for_cert_version(3, pm.IncompleteBlockHeader.from_bytes(bytes(h2)), proof, nbits_override=share_nbits)[0])
        out.write(json.dumps(rec) + "\n")
        nhit += 1


def checker_main(q, out_path: str, threads: int):
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    _setup_paths()
    import pbcommon as pc
    from blake3 import blake3
    pg = pc.pg
    out = open(out_path, "a", buffering=1)
    EB = None
    cpu0 = time.process_time()
    while True:
        msg = q.get()
        if msg[0] == "stop":
            out.write(json.dumps(dict(kind="checker_cpu_s", cpu=time.process_time() - cpu0)) + "\n")
            break
        if msg[0] == "job":
            _, j, b_seed, n = msg
            t0 = time.time()
            EB = None
            brt = pg.uniform_rows(pg.SEED_LABEL_B, b_seed, range(n), pc.R)
            pairs = pg.permutation_pairs(pg.SEED_LABEL_B, b_seed, pc.DPL, pc.R)
            EB = np.empty((pc.DPL, n), np.float32)
            for c0 in range(0, pc.DPL, 256):
                EB[c0:c0 + 256] = (brt[:, pairs[c0:c0 + 256, 0]].astype(np.int16) - brt[:, pairs[c0:c0 + 256, 1]]).T
            del brt
            out.write(json.dumps(dict(kind="checker_job", job=j, s=time.time() - t0)) + "\n")
            continue
        _, j, ctr, a_seed, hash_rows, loose_bound, dev_hits = msg
        t0 = time.time()
        rows = np.concatenate([np.arange(16 * h, 16 * h + 16) for h in hash_rows])
        al = pg.uniform_rows(pg.SEED_LABEL_A, a_seed, rows, pc.R)
        pa = pg.permutation_pairs(pg.SEED_LABEL_A, a_seed, pc.DPL, pc.R)
        EA = pg.apply_perm(al, pa).astype(np.float32)
        n = EB.shape[1]
        C = np.zeros((len(rows), n), np.int64)
        jp = np.zeros((len(hash_rows), n // 16, 16), np.uint32)
        amax = 0
        for c in range(pc.DPL // pc.R):
            C += (EA[:, 128 * c:128 * (c + 1)] @ EB[128 * c:128 * (c + 1)]).astype(np.int64)   # float32 exact per chunk
            amax = max(amax, int(np.abs(C).max()))
            u = C.astype(np.int32).view(np.uint32).reshape(len(hash_rows), 16, n // 16, 16)
            x = np.bitwise_xor.reduce(np.bitwise_xor.reduce(u, axis=3), axis=1)
            t = c % 16
            jp[:, :, t] = ((jp[:, :, t] << np.uint32(13)) | (jp[:, :, t] >> np.uint32(19))) ^ x
        ref = {}
        for i, hrow in enumerate(hash_rows):
            for hcol in range(n // 16):
                d = blake3(jp[i, hcol].astype("<u4").tobytes(), key=a_seed).digest()
                if int.from_bytes(d, "little") <= loose_bound:
                    ref[(int(hrow), hcol)] = d
        hs = set(int(h) for h in hash_rows)
        dev = {(hr, hc): hb for hr, hc, hb in dev_hits if hr in hs}
        rec = dict(kind="check", job=j, nonce=ctr, hash_rows=[int(h) for h in hash_rows], tiles=len(hash_rows) * (n // 16),
                   ref_hits=len(ref), dev_hits=len(dev), sets_equal=set(ref) == set(dev),
                   hashes_equal=all(ref[k] == dev[k] for k in ref if k in dev), missing=len(set(ref) - set(dev)),
                   extra=len(set(dev) - set(ref)), max_abs_acc=amax, bias_ok=amax < (1 << 22), s=time.time() - t0)
        out.write(json.dumps(rec) + "\n")
