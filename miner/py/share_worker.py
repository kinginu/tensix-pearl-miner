"""Share process of one chip miner: device hit -> official PlainProof -> local checks -> pool client.

Per hit: the PlainProof is built with the official Merkle code, checked with
verify_plain_proof_for_cert_version(3, header, proof, nbits_override=pool share nbits), and the device hash is compared
with the golden tile hash. Only a proof that passes both goes to the pool client, which verifies it again before
sending. A failing proof is reported to the pool client as invalid, which halts mining.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class LocalConn:
    """Blocking JSON-lines client of the pool client's Unix socket, reconnecting on demand."""

    def __init__(self, path: str, timeout: float = 20.0):
        self.path, self.timeout, self.s, self.f = path, timeout, None, None

    def call(self, obj: dict) -> dict:
        for attempt in range(2):
            try:
                if self.s is None:
                    self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    self.s.settimeout(self.timeout)
                    self.s.connect(self.path)
                    self.f = self.s.makefile("rb")
                self.s.sendall(json.dumps(obj).encode() + b"\n")
                line = self.f.readline()
                if not line:
                    raise ConnectionError("pool client closed the socket")
                return json.loads(line)
            except (OSError, ConnectionError, ValueError) as e:
                self.close()
                if attempt:
                    return dict(ok=False, why=f"local socket: {e!r}")
        return dict(ok=False, why="unreachable")

    def close(self):
        try:
            if self.s:
                self.s.close()
        finally:
            self.s, self.f = None, None


def share_main(q, logdir: str, sock_path: str, chip: str, control_every: int):
    sys.path.insert(0, HERE)
    import pearl_mining as pm
    import pbcommon as pc
    from rlog import DailyLog
    pg = pc.pg
    out = DailyLog(logdir, "shares")
    conn = LocalConn(sock_path)
    jobs = {}
    nhit = 0
    cpu0 = time.process_time()
    while True:
        msg = q.get()
        if msg[0] == "stop":
            out.rec(dict(kind="share_worker_cpu_s", cpu=time.process_time() - cpu0))
            out.sync()
            break
        if msg[0] == "job":
            _, j, header, m, n = msg
            t0 = time.time()
            jk = pg.job_key(header, pc.CFG)
            jobs.clear()
            jobs[j] = dict(header=header, m=m, n=n, jk=jk, bt_tree=pm.MerkleTree(bytes(n * pc.K), jk),
                           oh=pm.IncompleteBlockHeader.from_bytes(header))
            out.rec(dict(kind="job_tree", job=j, s=round(time.time() - t0, 3)))
            continue
        _, j, ctr, hr, hc, dev_hash, t_found, nbits = msg
        J = jobs.get(j)
        if J is None:
            out.rec(dict(kind="hit_for_old_job", job=j, nonce=ctr))
            continue
        m, n = J["m"], J["n"]
        t0 = time.time()
        rows = list(range(16 * hr, 16 * hr + 16))
        cols = list(range(16 * hc, 16 * hc + 16))

        def proof_for(counter):
            A = np.zeros((m, pc.K), np.int8)
            A[0, pc.NONCE_COL:pc.NONCE_COL + pc.NONCE_LEN] = pc.nonce_bytes(counter)
            ta = pm.MerkleTree(A.tobytes(), J["jk"])
            la = pm.MerkleTree.compute_leaf_indices_from_rows(rows, (m, pc.K))
            lb = pm.MerkleTree.compute_leaf_indices_from_rows(cols, (n, pc.K))
            return pm.PlainProof(m=m, n=n, k=pc.K, noise_rank=pc.R,
                                 a_merkle_proof=pm.MatrixMerkleProof(proof=ta.get_multileaf_proof(la), row_indices=rows),
                                 bt_merkle_proof=pm.MatrixMerkleProof(proof=J["bt_tree"].get_multileaf_proof(lb), row_indices=cols),
                                 moe=None), A

        proof, A = proof_for(ctr)
        t1 = time.time()
        ok, why = pm.verify_plain_proof_for_cert_version(3, J["oh"], proof, nbits_override=nbits)
        t2 = time.time()
        g = pg.tile_from_strips(J["header"], pc.CFG, m, n, pg.matrix_hash(A, J["jk"]), bytes(proof.bt.root),
                                rows, cols, A[rows], np.zeros((16, pc.K), np.int8))
        golden_eq = g["hash"] == dev_hash
        rec = dict(kind="share", job=j, nonce=ctr, hr=hr, hc=hc, nbits=f"{nbits:08x}", ok=bool(ok), why=str(why),
                   golden_hash_equal=golden_eq, dev_hash=dev_hash.hex(), build_ms=round(1e3 * (t1 - t0), 1),
                   verify_ms=round(1e3 * (t2 - t1), 2))
        if control_every and nhit % control_every == 0:
            p2, _ = proof_for(ctr + 1)
            rec["ctrl_wrong_nonce_ok"] = bool(pm.verify_plain_proof_for_cert_version(3, J["oh"], p2, nbits_override=nbits)[0])
        nhit += 1
        b64 = proof.to_base64()
        common = dict(chip=chip, header=J["header"].hex(), nonce=ctr, hr=hr, hc=hc, nbits=nbits)
        if not ok or not golden_eq or rec.get("ctrl_wrong_nonce_ok"):
            resp = conn.call(dict(op="invalid", why=f"verify {ok} {why}; golden_equal {golden_eq}; ctrl {rec.get('ctrl_wrong_nonce_ok')}",
                                  **common))
            rec["action"], rec["resp"] = "REPORTED_INVALID", resp
        else:
            resp = conn.call(dict(op="submit", plain_proof=b64, **common))
            rec["action"], rec["resp"] = "submitted" if resp.get("ok") else "not_submitted", resp
        rec["latency_s"] = round(time.time() - t_found, 3)
        rec["b64_len"] = len(b64)
        out.rec(rec)
    conn.close()
