"""Glue between the golden model and the official `pearl_mining` binding (tests only)."""

from __future__ import annotations

import base64

import numpy as np
import pearl_mining as pm

import pearl_golden as g


def official_header(version: int, prev_block: bytes, merkle_root: bytes, timestamp: int, nbits: int):
    return pm.IncompleteBlockHeader(
        version=version, prev_block=prev_block, merkle_root=merkle_root, timestamp=timestamp, nbits=nbits
    )


def official_config(cfg: g.MiningConfig):
    return pm.MiningConfiguration(
        common_dim=cfg.k,
        rank=cfg.r,
        mma_type=pm.MMAType.Int7xInt7ToInt32,
        rows_pattern=pm.PeriodicPattern.from_list(list(cfg.rows)),
        cols_pattern=pm.PeriodicPattern.from_list(list(cfg.cols)),
        moe=None,
    )


def matrix_proof(mat_rowmajor: np.ndarray, key: bytes, rows) -> "pm.MatrixMerkleProof":
    data = pm.pad_to_chunk_boundary(np.ascontiguousarray(mat_rowmajor, dtype=np.int8).tobytes())
    tree = pm.MerkleTree(bytes(data), key)
    leaves = pm.MerkleTree.compute_leaf_indices_from_rows([int(x) for x in rows], mat_rowmajor.shape)
    return pm.MatrixMerkleProof(proof=tree.get_multileaf_proof(leaves), row_indices=[int(x) for x in rows])


def merkle_root(mat_rowmajor: np.ndarray, key: bytes) -> bytes:
    data = pm.pad_to_chunk_boundary(np.ascontiguousarray(mat_rowmajor, dtype=np.int8).tobytes())
    return bytes(pm.MerkleTree(bytes(data), key).root)


def plain_proof_for_tile(res: g.GoldenResult, ti: int, tj: int) -> "pm.PlainProof":
    """PlainProof opening golden tile (ti, tj), built with the official Merkle code."""
    return pm.PlainProof(
        m=res.m,
        n=res.n,
        k=res.cfg.k,
        noise_rank=res.cfg.r,
        a_merkle_proof=matrix_proof(res.A, res.job_key, res.tile_rows[ti]),
        bt_merkle_proof=matrix_proof(np.ascontiguousarray(res.B.T), res.job_key, res.tile_cols[tj]),
        moe=None,
    )


class _Bincode:
    """Reader for the bincode-1 (fixed-width LE) encoding behind PlainProof.to_base64."""

    def __init__(self, data: bytes):
        self.d, self.o = data, 0

    def u64(self) -> int:
        v = int.from_bytes(self.d[self.o : self.o + 8], "little")
        self.o += 8
        return v

    def raw(self, n: int) -> bytes:
        v = self.d[self.o : self.o + n]
        self.o += n
        return v

    def matrix_proof(self) -> dict:
        leaves = [self.raw(self.u64()) for _ in range(self.u64())]
        leaf_idx = [self.u64() for _ in range(self.u64())]
        total, root = self.u64(), self.raw(32)
        siblings = [self.raw(32) for _ in range(self.u64())]
        rows = [self.u64() for _ in range(self.u64())]
        return dict(leaves=dict(zip(leaf_idx, leaves)), total=total, root=root, siblings=siblings, rows=rows)


def parse_plain_proof(proof: "pm.PlainProof") -> dict:
    r = _Bincode(base64.b64decode(proof.to_base64()))
    out = dict(m=r.u64(), n=r.u64(), k=r.u64(), r=r.u64())
    out["a"], out["bt"] = r.matrix_proof(), r.matrix_proof()
    assert r.raw(1) == b"\x00" and r.o == len(r.d), "expected a dense proof with no trailing bytes"
    return out


def open_strips(proof: "pm.PlainProof"):
    """(row_idx, a_rows, col_idx, bt_rows) as revealed by a PlainProof; strips are k bytes."""
    p = parse_plain_proof(proof)
    k = p["k"]

    def strips(mp):
        out = []
        for i in mp["rows"]:
            buf = b""
            start = i * k
            while len(buf) < k:
                leaf, pos = divmod(start + len(buf), 1024)
                buf += mp["leaves"][leaf][pos : pos + k - len(buf)]
            out.append(np.frombuffer(buf, dtype=np.int8))
        return mp["rows"], np.array(out, dtype=np.int8)

    ri, a = strips(p["a"])
    ci, bt = strips(p["bt"])
    assert p["a"]["root"] == bytes(proof.a.root) and p["bt"]["root"] == bytes(proof.bt.root)
    return ri, a, ci, bt
