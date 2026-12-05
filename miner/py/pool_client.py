#!/usr/bin/env python3
"""One Stratum connection to a Pearl plain-proof pool, shared by the local chip miners over a Unix socket.

Pool side ("object" dialect, see docs/PROTOCOL.md): authorize {wallet, worker, agent} without subscribe; jobs arrive as
mining.notify {job_id, header (76 B hex), target (256-bit big-endian hex), height, cert_version}; a share is
mining.submit {wallet, worker, job_id, plain_proof = base64(bincode(PlainProof))} for the latest job only.

Miner side (JSON lines on the Unix socket): {"op": "job"} -> current job or paused/halted; {"op": "submit", ...} ->
the proof is checked with the official verifier at the job's share target before it is sent; failures never go out.
{"op": "job_wait", "seq": S, "timeout": T} answers as soon as the job is no longer S (or after T s), so miners see a
notify within milliseconds. With --prev-max-age N > 0, a share for one of the N jobs before the current one is still
sent (with that job's id) if it has the same prev_block and was superseded at most --prev-grace-s ago; off by default.
Halts (no reconnect, HALT file) on a cert_version other than 3, a locally invalid share, 3 consecutive pool rejects
that are not stale, a reject rate above --max-reject-frac, or an authorization error.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import signal
import socket
import ssl
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rlog import DailyLog, write_atomic  # noqa: E402

import pearl_mining as pm  # noqa: E402

REQUIRED_CERT_VERSION = 3
STALE_CODES = {21}
STALE_WORDS = ("stale", "job not found", "unknown job", "old job", "expired", "outdated")


def target_to_nbits_floor(t: int) -> int:
    """Largest compact nbits whose target is <= t (consensus decoding: mantissa * 256^(exp - 3))."""
    assert 0 < t < 1 << 256
    size = (t.bit_length() + 7) // 8
    mant = t >> (8 * (size - 3)) if size > 3 else t << (8 * (3 - size))
    if mant & 0x800000:
        mant >>= 8
        size += 1
    nb = (size << 24) | mant
    assert nbits_to_target(nb) <= t
    return nb


def nbits_to_target(nb: int) -> int:
    e, mant = nb >> 24, nb & 0x7FFFFF
    return mant >> (8 * (3 - e)) if e <= 3 else mant << (8 * (e - 3))


class Job:
    def __init__(self, seq: int, p: dict):
        self.seq = seq
        self.job_id = p["job_id"]
        if not isinstance(self.job_id, str) or not 0 < len(self.job_id) <= 128:
            raise ValueError("bad job_id")
        self.header = bytes.fromhex(p["header"])
        if len(self.header) != 76:
            raise ValueError(f"header is {len(self.header)} bytes, expected 76")
        th = p["target"][2:] if p["target"].startswith("0x") else p["target"]
        if not 0 < len(th) <= 64:
            raise ValueError("bad target")
        self.target = int(th, 16)
        if not 0 < self.target < 1 << 256:
            raise ValueError("target out of range")
        self.nbits = target_to_nbits_floor(self.target)
        self.height = p.get("height")
        self.cert_version = p.get("cert_version")
        self.t_recv = time.time()

    def to_dict(self):
        return dict(seq=self.seq, job_id=self.job_id, header=self.header.hex(), target=f"{self.target:064x}", nbits=self.nbits,
                    height=self.height, cert_version=self.cert_version, t_recv=self.t_recv)


class PoolClient:
    def __init__(self, a):
        self.a = a
        self.cfg = json.load(open(a.config))
        p = self.cfg
        self.host, self.port, self.tls = p["host"], int(p["port"]), bool(p.get("tls", True))
        self.wallet, self.worker, self.agent = p["wallet"], p.get("worker", "rig1"), p.get("agent", "tensix-pearl-miner/1.0")
        self.proof_field = p.get("proof_field", "plain_proof")
        self.jsonrpc = bool(p.get("jsonrpc", False))
        os.makedirs(a.logdir, exist_ok=True)
        self.wire = DailyLog(a.logdir, "wire", "log")
        self.ev = DailyLog(a.logdir, "pool-events")
        self.halt_file = os.path.join(a.logdir, "HALT")
        self.state = "DISCONNECTED"
        self.halt_reason = None
        self.job: Job | None = None
        self.prev_job: Job | None = None
        self.job_seq = 0
        self.next_id = 2
        self.pending: dict[int, dict] = {}
        self.writer = None
        self.seen: dict[bytes, set] = {}
        self.cnt = dict(submitted=0, accepted=0, rejected=0, rejected_stale=0, rejected_dup=0, local_stale=0, local_invalid=0,
                        local_dup=0, local_below_target=0, ack_timeout=0, jobs=0, connects=0, prev_submitted=0, prev_accepted=0,
                        prev_stale=0, prev_skipped_cap=0)
        self.per_chip: dict[str, dict] = {}
        self.consec_rej = 0
        self.consec_timeout = 0
        self.last_err = deque(maxlen=8)
        self.t_last_notify = 0.0
        self.t_start = time.time()
        self.backoff = 1.0
        self.stop = asyncio.Event()
        self.reconnect = asyncio.Event()
        self.job_changed = asyncio.Event()
        self.recent: deque = deque(maxlen=8)   # (Job, t_superseded or None), newest last
        self.prev_sent: deque = deque()        # send times of previous-job shares, for the hourly cap

    # ----- bookkeeping
    def event(self, kind: str, **kw):
        kw["kind"] = kind
        self.ev.rec(kw)
        print(time.strftime("%H:%M:%S", time.gmtime()), kind, json.dumps(kw)[:400], flush=True)

    def chip_cnt(self, chip, key):
        c = self.per_chip.setdefault(str(chip), dict(submitted=0, accepted=0, rejected=0, stale=0, local_invalid=0))
        c[key] = c.get(key, 0) + 1

    def pulse(self):
        """Wakes every job_wait long-poll (new job, halt, disconnect)."""
        ev, self.job_changed = self.job_changed, asyncio.Event()
        ev.set()

    def halt(self, why: str):
        if self.state == "HALTED":
            return
        self.state, self.halt_reason = "HALTED", why
        self.pulse()
        self.event("HALT", why=why)
        with open(self.halt_file, "a") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + why + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.ev.sync()
        self.wire.sync()
        if self.writer:
            self.writer.close()

    def status(self):
        return dict(t=time.time(), state=self.state, halt_reason=self.halt_reason, pool=f"{self.host}:{self.port}", tls=self.tls,
                    worker=self.worker, job=self.job.to_dict() if self.job else None, counts=self.cnt, per_chip=self.per_chip,
                    last_errors=list(self.last_err), uptime_s=time.time() - self.t_start, notify_age_s=time.time() - self.t_last_notify
                    if self.t_last_notify else None, pending=len(self.pending))

    def log_wire(self, direction: str, line: str):
        if len(line) > 4000:
            try:
                o = json.loads(line)
                pr = o.get("params", {})
                if isinstance(pr, dict) and self.proof_field in pr:
                    b = pr[self.proof_field]
                    pr[self.proof_field] = f"<base64 len={len(b)} sha256={hashlib.sha256(b.encode()).hexdigest()[:16]}>"
                line = json.dumps(o, separators=(",", ":"))
            except Exception:
                line = line[:4000] + f"...<{len(line)} chars>"
        self.wire.line(f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())}.{int(time.time() * 1000) % 1000:03d}Z {direction} {line}")

    async def send(self, obj: dict):
        if self.jsonrpc:
            obj = {"jsonrpc": "2.0", **obj}
        line = json.dumps(obj, separators=(",", ":"))
        self.log_wire(">", line)
        self.writer.write(line.encode() + b"\n")
        await self.writer.drain()

    # ----- pool connection
    async def run_pool(self):
        while not self.stop.is_set() and self.state != "HALTED":
            self.state = "CONNECTING"
            try:
                await self.session()
            except (OSError, asyncio.TimeoutError, ConnectionError, ssl.SSLError) as e:
                self.last_err.append(f"{time.strftime('%H:%M:%S', time.gmtime())} connect/session: {e!r}")
                self.event("disconnect", err=repr(e))
            except Exception as e:  # noqa: BLE001
                self.last_err.append(f"{time.strftime('%H:%M:%S', time.gmtime())} session: {e!r}")
                self.event("disconnect", err=repr(e))
            self.writer = None
            self.job, self.prev_job = None, None
            self.recent.clear()
            self.pulse()
            for pid, p in list(self.pending.items()):
                self.event("share_unacked_on_disconnect", id=pid, chip=p["chip"], job_id=p["job_id"])
            self.pending.clear()
            if self.state == "HALTED" or self.stop.is_set():
                break
            self.state = "BACKOFF"
            self.event("backoff", s=self.backoff)
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=self.backoff)
            except asyncio.TimeoutError:
                pass
            self.backoff = min(60.0, self.backoff * 2)

    async def session(self):
        ctx = ssl.create_default_context() if self.tls else None
        self.cnt["connects"] += 1
        self.event("connect", host=self.host, port=self.port, tls=self.tls)
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port, ssl=ctx, server_hostname=self.host if self.tls else None, limit=1 << 22), 20)
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        self.writer = writer
        self.state = "AUTHORIZING"
        self.reconnect.clear()
        await self.send({"id": 1, "method": "mining.authorize", "params": {"wallet": self.wallet, "worker": self.worker, "agent": self.agent}})
        t_auth = time.time()
        watchdog = asyncio.create_task(self.session_watchdog(t_auth))
        try:
            while True:
                line = await reader.readline()
                if not line:
                    raise ConnectionError("pool closed the connection")
                s = line.decode(errors="replace").strip()
                if not s:
                    continue
                self.log_wire("<", s)
                try:
                    msg = json.loads(s)
                except json.JSONDecodeError:
                    self.last_err.append(f"non-JSON line from pool: {s[:120]}")
                    continue
                await self.on_message(msg)
                if self.state == "HALTED":
                    return
        finally:
            watchdog.cancel()
            writer.close()

    async def session_watchdog(self, t_auth: float):
        """Reconnect if authorization or job flow stalls, and expire unanswered submits."""
        while True:
            await asyncio.sleep(2)
            now = time.time()
            if self.state == "AUTHORIZING" and now - t_auth > 60:
                self.event("auth_timeout")
                self.writer.close()
                return
            if self.state == "READY" and self.t_last_notify and now - self.t_last_notify > self.a.notify_timeout:
                self.event("notify_timeout", age=now - self.t_last_notify)
                self.writer.close()
                return
            for pid, p in list(self.pending.items()):
                if now - p["t"] > 30:
                    del self.pending[pid]
                    self.cnt["ack_timeout"] += 1
                    self.consec_timeout += 1
                    self.event("ack_timeout", id=pid, chip=p["chip"], job_id=p["job_id"])
            if self.consec_timeout >= 3:
                self.consec_timeout = 0
                self.event("reconnect_after_ack_timeouts")
                self.writer.close()
                return

    async def on_message(self, msg: dict):
        if msg.get("method") == "mining.notify":
            self.on_notify(msg.get("params"))
            return
        if msg.get("method"):
            self.event("unknown_notification", method=msg.get("method"))
            return
        mid = msg.get("id")
        if mid == 1 and self.state == "AUTHORIZING":
            if msg.get("result") is True and not msg.get("error"):
                self.state = "READY"
                self.backoff = 1.0
                self.pulse()
                self.event("authorized", result=msg.get("result"), extra={k: v for k, v in msg.items() if k not in ("id", "result", "error")})
            else:
                err = msg.get("error")
                code = err.get("code") if isinstance(err, dict) else (err[0] if isinstance(err, list) and err else None)
                self.event("authorize_failed", error=err)
                if code in (24, 25, 27):
                    self.halt(f"authorization refused: {err}")
                else:
                    raise ConnectionError(f"authorize failed: {err}")
            return
        p = self.pending.pop(mid, None)
        if p is None:
            self.event("unmatched_reply", msg=json.dumps(msg)[:300])
            return
        self.consec_timeout = 0
        lat = time.time() - p["t"]
        chip = p["chip"]
        if msg.get("result") is True and not msg.get("error"):
            self.cnt["accepted"] += 1
            self.chip_cnt(chip, "accepted")
            self.consec_rej = 0
            if p.get("prev_age"):
                self.cnt["prev_accepted"] += 1
            self.event("share_accepted", id=mid, chip=chip, job_id=p["job_id"], latency_s=round(lat, 3), nonce=p.get("nonce"),
                       prev_age=p.get("prev_age"), raw=json.dumps(msg)[:200] if p.get("prev_age") else None)
            return
        err = msg.get("error")
        code = err.get("code") if isinstance(err, dict) else (err[0] if isinstance(err, list) and err else None)
        text = json.dumps(err).lower()
        if code in STALE_CODES or any(w in text for w in STALE_WORDS):
            self.cnt["rejected_stale"] += 1
            if p.get("prev_age"):
                self.cnt["prev_stale"] += 1
            self.chip_cnt(chip, "stale")
            self.event("share_stale", id=mid, chip=chip, job_id=p["job_id"], error=err, age_s=round(time.time() - p["t_job"], 2),
                       prev_age=p.get("prev_age"))
            return
        if code == 22 or "duplicate" in text:
            self.cnt["rejected_dup"] += 1
        self.cnt["rejected"] += 1
        self.chip_cnt(chip, "rejected")
        self.consec_rej += 1
        self.last_err.append(f"{time.strftime('%H:%M:%S', time.gmtime())} reject chip {chip}: {err}")
        self.event("share_rejected", id=mid, chip=chip, job_id=p["job_id"], error=err, nonce=p.get("nonce"), consec=self.consec_rej)
        tot = self.cnt["accepted"] + self.cnt["rejected"]
        if self.consec_rej >= 3:
            self.halt(f"{self.consec_rej} consecutive pool rejects, last: {err}")
        elif tot >= 50 and self.cnt["rejected"] / tot > self.a.max_reject_frac:
            self.halt(f"reject rate {self.cnt['rejected']}/{tot} above {self.a.max_reject_frac}")

    def on_notify(self, params):
        if not isinstance(params, dict):
            self.event("bad_notify", why="params not an object")
            return
        try:
            j = Job(self.job_seq + 1, params)
        except (KeyError, ValueError, TypeError) as e:
            self.event("bad_notify", why=repr(e), params=json.dumps(params)[:300])
            return
        if j.cert_version != REQUIRED_CERT_VERSION:
            self.halt(f"pool job cert_version {j.cert_version!r} != {REQUIRED_CERT_VERSION}: the V3 int7 proof may no longer "
                      "be valid (FP8/V4 fork?); mining stopped")
            return
        self.job_seq += 1
        self.cnt["jobs"] += 1
        self.t_last_notify = time.time()
        old = self.job
        self.prev_job, self.job = old, j
        same = old is not None and old.header == j.header
        if not same:
            keep = {r.header for r, _ in self.recent} if self.a.prev_max_age > 0 else set()
            self.seen = {k: v for k, v in self.seen.items() if k == j.header or k in keep}
        if self.recent:
            r, _ = self.recent[-1]
            self.recent[-1] = (r, j.t_recv)
        self.recent.append((j, None))
        self.pulse()
        self.event("job", seq=j.seq, job_id=j.job_id, height=j.height, nbits=f"{j.nbits:08x}", target=f"{j.target:064x}",
                   same_header=same, prev_block=j.header[4:36][::-1].hex(), ntime=int.from_bytes(j.header[68:72], "little"),
                   interval_s=round(j.t_recv - old.t_recv, 2) if old else None)

    # ----- share path
    def superseded_at(self, j: Job) -> float:
        for r, t in self.recent:
            if r is j:
                return t or time.time()
        return time.time()

    def policy(self):
        """--policy-file (JSON: prev_max_age, prev_grace_s, prev_max_per_hour) overrides the options; re-read every 5 s."""
        if self.a.policy_file and time.time() - getattr(self, "_pol_t", 0) > 5:
            self._pol_t = time.time()
            try:
                p = json.load(open(self.a.policy_file))
                for k in ("prev_max_age", "prev_grace_s", "prev_max_per_hour"):
                    if k in p and getattr(self.a, k) != p[k]:
                        self.event("policy", key=k, old=getattr(self.a, k), new=p[k])
                        setattr(self.a, k, type(getattr(self.a, k))(p[k]))
            except (OSError, ValueError) as e:
                if os.path.exists(self.a.policy_file):
                    self.event("policy_error", err=repr(e))

    def prev_job_for(self, header: bytes):
        """((Job, age), why) if a share for this header may still be sent under the --prev-* policy, else (None, why)."""
        self.policy()
        if self.a.prev_max_age <= 0:
            return None, "previous jobs off"
        jobs = list(self.recent)
        for age, (r, t_sup) in enumerate(reversed(jobs)):
            if r.header != header:
                continue
            if age == 0 or age > self.a.prev_max_age:
                return None, f"age {age}"
            cur = self.job
            if r.header[4:36] != cur.header[4:36] or r.height != cur.height:
                return None, "previous block height"
            if self.a.prev_grace_s > 0 and t_sup is not None and time.time() - t_sup > self.a.prev_grace_s:
                return None, f"superseded {time.time() - t_sup:.1f} s ago"
            while self.prev_sent and self.prev_sent[0] < time.time() - 3600:
                self.prev_sent.popleft()
            if len(self.prev_sent) >= self.a.prev_max_per_hour:
                self.cnt["prev_skipped_cap"] += 1
                return None, "hourly cap"
            return (r, age), "ok"
        return None, "unknown header"

    async def submit(self, req: dict) -> dict:
        chip = req.get("chip")
        if self.state != "READY" or self.job is None:
            self.cnt["local_stale"] += 1
            return dict(ok=False, why=f"not ready ({self.state})")
        header = bytes.fromhex(req["header"])
        j = self.job
        prev_age = 0
        if header != j.header:
            pj, why = self.prev_job_for(header)
            if pj is None:
                self.cnt["local_stale"] += 1
                self.chip_cnt(chip, "stale")
                return dict(ok=False, why=f"stale header ({why})")
            j, prev_age = pj
        b64 = req["plain_proof"]
        digest = hashlib.sha256(b64.encode()).digest()
        seen = self.seen.setdefault(header, set())
        if digest in seen:
            self.cnt["local_dup"] += 1
            return dict(ok=False, why="duplicate proof")
        t0 = time.time()
        try:
            proof = pm.PlainProof.from_base64(b64)
            ok, why = pm.verify_plain_proof_for_cert_version(REQUIRED_CERT_VERSION, pm.IncompleteBlockHeader.from_bytes(header), proof,
                                                             nbits_override=j.nbits)
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"exception {e!r}"
        vms = 1e3 * (time.time() - t0)
        if not ok:
            if req.get("nbits") is not None and int(req["nbits"]) != j.nbits:
                self.cnt["local_below_target"] += 1
                self.event("share_below_new_target", chip=chip, why=str(why), share_nbits=req.get("nbits"), job_nbits=j.nbits)
                return dict(ok=False, why="share target changed")
            self.cnt["local_invalid"] += 1
            self.chip_cnt(chip, "local_invalid")
            self.halt(f"locally INVALID share from chip {chip} (nonce {req.get('nonce')}, tile {req.get('hr')},{req.get('hc')}): {why}")
            return dict(ok=False, why=f"local verify failed: {why}")
        seen.add(digest)
        mid = self.next_id
        self.next_id += 1
        self.pending[mid] = dict(chip=chip, job_id=j.job_id, t=time.time(), t_job=j.t_recv, nonce=req.get("nonce"), prev_age=prev_age)
        if prev_age:
            self.prev_sent.append(time.time())
            self.cnt["prev_submitted"] += 1
            self.event("share_submitted_prev", id=mid, chip=chip, job_id=j.job_id, current_job_id=self.job.job_id, prev_age=prev_age,
                       superseded_s=round(time.time() - self.superseded_at(j), 3), height=j.height, current_height=self.job.height)
        await self.send({"id": mid, "method": "mining.submit", "params": {"wallet": self.wallet, "worker": self.worker, "job_id": j.job_id,
                                                                          self.proof_field: b64}})
        self.cnt["submitted"] += 1
        self.chip_cnt(chip, "submitted")
        self.event("share_submitted", id=mid, chip=chip, job_id=j.job_id, nonce=req.get("nonce"), hr=req.get("hr"), hc=req.get("hc"),
                   verify_ms=round(vms, 1), b64_len=len(b64))
        return dict(ok=True, id=mid, job_id=j.job_id)

    # ----- local server
    async def handle_local(self, reader, writer):
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    req = json.loads(line)
                    op = req.get("op")
                    if op in ("job", "job_wait"):
                        if op == "job_wait" and self.state == "READY" and self.job is not None and self.job.seq == req.get("seq"):
                            try:
                                await asyncio.wait_for(self.job_changed.wait(), timeout=min(5.0, float(req.get("timeout", 1.0))))
                            except asyncio.TimeoutError:
                                pass
                        if self.state == "HALTED":
                            resp = dict(ok=False, halted=True, why=self.halt_reason)
                        elif self.state == "READY" and self.job is not None:
                            resp = dict(ok=True, job=self.job.to_dict())
                        else:
                            resp = dict(ok=False, why=f"paused ({self.state})")
                    elif op == "submit":
                        resp = await self.submit(req)
                    elif op == "invalid":
                        self.cnt["local_invalid"] += 1
                        self.chip_cnt(req.get("chip"), "local_invalid")
                        self.halt(f"chip {req.get('chip')} reported a locally INVALID share (nonce {req.get('nonce')}, tile "
                                  f"{req.get('hr')},{req.get('hc')}): {req.get('why')}")
                        resp = dict(ok=True, halted=True)
                    elif op == "status":
                        resp = dict(ok=True, status=self.status())
                    else:
                        resp = dict(ok=False, why="unknown op")
                except Exception as e:  # noqa: BLE001
                    resp = dict(ok=False, why=f"error {e!r}")
                writer.write(json.dumps(resp).encode() + b"\n")
                await writer.drain()
        finally:
            writer.close()

    async def status_loop(self):
        path = os.path.join(self.a.logdir, "pool-status.json")
        while True:
            write_atomic(path, self.status())
            await asyncio.sleep(2)

    async def main(self):
        if os.path.exists(self.halt_file):
            print(f"HALT file present ({self.halt_file}); remove it after diagnosis to run", flush=True)
            return 3
        loop = asyncio.get_running_loop()
        for s in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(s, self.stop.set)
        if os.path.exists(self.a.socket):
            os.unlink(self.a.socket)
        srv = await asyncio.start_unix_server(self.handle_local, self.a.socket, limit=1 << 24)
        os.chmod(self.a.socket, 0o600)
        self.event("start", pool=f"{self.host}:{self.port}", tls=self.tls, worker=self.worker, socket=self.a.socket)
        st = asyncio.create_task(self.status_loop())
        pool = asyncio.create_task(self.run_pool())
        await asyncio.wait([pool, asyncio.create_task(self.stop.wait())], return_when=asyncio.FIRST_COMPLETED)
        if self.writer:
            self.writer.close()
        pool.cancel()
        srv.close()
        st.cancel()
        write_atomic(os.path.join(self.a.logdir, "pool-status.json"), self.status())
        self.event("exit", state=self.state, counts=self.cnt)
        self.ev.sync()
        self.wire.sync()
        if os.path.exists(self.a.socket):
            os.unlink(self.a.socket)
        return 3 if self.state == "HALTED" else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON: host, port, tls, wallet, worker, agent, proof_field, jsonrpc")
    ap.add_argument("--logdir", default=os.environ.get("PEARL_LOGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs", "pool")))
    ap.add_argument("--socket", default=None, help="default: LOGDIR/pool.sock")
    ap.add_argument("--notify-timeout", type=float, default=300, help="reconnect if no job arrives for this long")
    ap.add_argument("--max-reject-frac", type=float, default=0.03)
    ap.add_argument("--prev-max-age", type=int, default=0, help="send shares for up to N jobs before the current one (same prev_block)")
    ap.add_argument("--prev-grace-s", type=float, default=0, help="... only if that job was superseded at most this long ago (0: no limit)")
    ap.add_argument("--prev-max-per-hour", type=int, default=1000000, help="cap on previous-job shares per hour")
    ap.add_argument("--policy-file", default="", help="JSON overriding the --prev-* values, re-read while running")
    a = ap.parse_args()
    a.socket = a.socket or os.path.join(a.logdir, "pool.sock")
    sys.exit(asyncio.run(PoolClient(a).main()))


if __name__ == "__main__":
    main()
