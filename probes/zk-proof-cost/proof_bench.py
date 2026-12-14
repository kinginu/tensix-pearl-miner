"""ZK proof cost for our share shape: what pearl-gateway's proof worker would spend per pool share.

Builds a V3 PlainProof for one 16 x 16 tile at m 16384, n 337920, k 4160, r 128 (A = zeros + nonce, B = zeros,
as the miner commits), then times generate_proof_v3 + verify_proof_v3. The header nbits is very easy so the tile
counts as a hit; proving cost does not depend on the target. Run under /usr/bin/time -v for peak RSS.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "miner", "py"))
import pbcommon as pc  # noqa: E402
import pearl_mining as pm  # noqa: E402

pg = pc.pg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=16384)
    ap.add_argument("--panels", type=int, default=32)
    ap.add_argument("--cores", type=int, default=110, help="worker cores of the chip whose share shape is measured")
    ap.add_argument("--proofs", type=int, default=3)
    ap.add_argument("--nbits", type=lambda s: int(s, 0), default=0x2100FFFF)
    a = ap.parse_args()
    m, n = a.m, pc.n_for_panels(a.panels, a.cores)
    header = pc.synthetic_header(4242, 0, 1796256000, a.nbits)
    oh = pm.IncompleteBlockHeader.from_bytes(header)
    t0 = time.time()
    jk = pg.job_key(header, pc.CFG)
    bt = pm.MerkleTree(bytes(n * pc.K), jk)
    t_tree = time.time() - t0
    out = dict(m=m, n=n, k=pc.K, r=pc.R, tree_s=t_tree, threads=os.environ.get("RAYON_NUM_THREADS", "all"), runs=[])
    for i in range(a.proofs):
        ctr = 1000 + i
        A = np.zeros((m, pc.K), np.int8)
        A[0, pc.NONCE_COL:pc.NONCE_COL + pc.NONCE_LEN] = pc.nonce_bytes(ctr)
        hr, hc = 37 + i, 1234 + 7 * i
        rows, cols = list(range(16 * hr, 16 * hr + 16)), list(range(16 * hc, 16 * hc + 16))
        ta = pm.MerkleTree(A.tobytes(), jk)
        la = pm.MerkleTree.compute_leaf_indices_from_rows(rows, (m, pc.K))
        lb = pm.MerkleTree.compute_leaf_indices_from_rows(cols, (n, pc.K))
        proof = pm.PlainProof(m=m, n=n, k=pc.K, noise_rank=pc.R,
                              a_merkle_proof=pm.MatrixMerkleProof(proof=ta.get_multileaf_proof(la), row_indices=rows),
                              bt_merkle_proof=pm.MatrixMerkleProof(proof=bt.get_multileaf_proof(lb), row_indices=cols),
                              moe=None)
        ok_plain, why = pm.verify_plain_proof_for_cert_version(3, oh, proof)
        c0, w0 = time.process_time(), time.time()
        zk = pm.generate_proof_for_cert_version(3, oh, proof)
        w1, c1 = time.time(), time.process_time()
        ok_zk, msg = pm.verify_proof_for_cert_version(3, oh, zk)
        w2 = time.time()
        out["runs"].append(dict(plain_ok=bool(ok_plain), plain_why=str(why), prove_s=w1 - w0, prove_cpu_s=c1 - c0,
                                cores=(c1 - c0) / max(w1 - w0, 1e-9), zk_verify_s=w2 - w1, zk_ok=bool(ok_zk),
                                plain_b64_len=len(proof.to_base64()),
                                cert_bytes=len(bytes(zk.public_data)) + len(bytes(zk.proof_data))))
        print(json.dumps(out["runs"][-1]), flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
