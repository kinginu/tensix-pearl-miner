"""B' shared across the chip miners through tmpfs: all chips mine the same pool header, so their B' is identical.

The first chip to take the per-header lock generates E_B -> B' straight into /dev/shm/pearl-bprime-<n>-<key>.bin;
the others map that file and upload from it. The generating chip removes files older than 3 minutes (one
header is about 1.5 GB of RAM in tmpfs).
"""

from __future__ import annotations

import fcntl
import glob
import os
import time

import numpy as np

SHM = "/dev/shm"


def cleanup(max_age_s: float = 180):
    for f in glob.glob(os.path.join(SHM, "pearl-bprime-*")):
        try:
            if time.time() - os.path.getmtime(f) > max_age_s:
                os.unlink(f)
        except OSError:
            pass


def get_bprime(lib, pc, job, n: int, nbytes: int, threads: int):
    """Returns (array holding B' for this job, generated_here)."""
    path = os.path.join(SHM, f"pearl-bprime-{n}-{job.job_key.hex()[:32]}.bin")
    with open(path + ".lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            if os.path.exists(path) and os.path.getsize(path) == nbytes:
                return np.memmap(path, np.uint8, "r", shape=(nbytes,)), False
            cleanup()
            tmp = f"{path}.tmp{os.getpid()}"
            buf = np.memmap(tmp, np.uint8, "w+", shape=(nbytes,))
            lib.pb_gen_b(job.b_seed, n, pc.DPL, pc.R, pc.CT, pc.KGT, pc.ptr(buf), None, threads)
            buf.flush()
            os.replace(tmp, path)
            return np.memmap(path, np.uint8, "r", shape=(nbytes,)), True
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
