#!/usr/bin/env python3
"""Pool miner for one chip (Blackhole or Wormhole): jobs from the local pool client, the offline miner's device path, shares back via share_worker.

Per job (a new 76-byte header from the pool): job key, B commitment, E_B -> B' upload, then the offline miner's two-slot nonce
pipeline. The poller long-polls the pool client and starts B' for a new header as soon as it is notified. The job is
checked again right before each pass is queued, so at most the running pass and one queued pass drain after a notify;
their hits are dropped by the pool client as stale (or sent under its --prev-* policy). With --keep-same-height-s G,
a refresh at the same block height is followed only G s later. With --double-b the next B' is uploaded while the old
passes drain. A share-target change on the same header only changes the device bound of the next passes.
Exit codes: 0 stop file or --minutes reached, 3 the pool client halted, 5 the device refused a pass (counted as a
failure), 6 a configuration error (the chip is disabled, see pbcommon.EXIT_CONFIG), 7 Blackhole with dispatch auto:
tt-metal refused Ethernet dispatch (the supervisor starts the chip again with Tensix dispatch), 124 a device hang
(reset the pair first).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import resource
import secrets
import signal
import sys
import threading
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if "PEARL_NONCE_SALT" not in os.environ:
    os.environ["PEARL_NONCE_SALT"] = secrets.token_hex(4)   # set before pbcommon is imported (and inherited by workers)
import miner as core  # noqa: E402
import pbcommon as pc  # noqa: E402
import bshare  # noqa: E402
import share_worker  # noqa: E402
import workers  # noqa: E402
from rlog import DailyLog, write_atomic  # noqa: E402

pg = pc.pg
STOP = threading.Event()


class JobPoller(threading.Thread):
    """Long-polls the pool client for job changes; starts B' preparation for every new header (shared-B' mode)."""

    def __init__(self, sock: str, prep_factory=None):
        super().__init__(daemon=True)
        self.conn = share_worker.LocalConn(sock, timeout=10)
        self.prep_factory = prep_factory
        self.lock = threading.Lock()
        self.state = dict(ok=False, why="no reply yet")
        self.preps = {}            # header -> Prep started at notify
        self.first_seen = {}       # header -> local time the poller first saw it

    def run(self):
        seq = None
        while True:
            r = self.conn.call(dict(op="job_wait", seq=seq, timeout=1.0))
            job = r.get("job") if r.get("ok") else None
            if job is not None:
                seq = job["seq"]
                h = bytes.fromhex(job["header"])
                with self.lock:
                    if h not in self.first_seen:
                        self.first_seen[h] = time.time()
                        if len(self.first_seen) > 16:
                            self.first_seen.pop(next(iter(self.first_seen)))
                        if self.prep_factory is not None and h not in self.preps:
                            p = self.prep_factory(h)
                            p.start()
                            self.preps[h] = p
                            while len(self.preps) > 3:
                                self.preps.pop(next(iter(self.preps)))
            else:
                seq = None
                time.sleep(0.05)
            with self.lock:
                self.state = r

    def get(self) -> dict:
        with self.lock:
            return self.state

    def prep_ready(self, header: bytes) -> bool:
        with self.lock:
            p = self.preps.get(header)
        return p is not None and not p.is_alive()

    def take_prep(self, header: bytes):
        with self.lock:
            return self.preps.pop(header, None)

    def seen_at(self, header: bytes) -> float:
        with self.lock:
            return self.first_seen.get(header, time.time())


class Prep(threading.Thread):
    """Job key, B commitment and B' for a header; runs while the old job's passes drain. B' comes from bshare (one
    chip generates it into tmpfs, the others map it) or, with --no-share-b, from this chip's staging buffer, which
    is free once a job has started because pb_upload_b is blocking."""

    def __init__(self, dev, args, header: bytes, bbuf):
        super().__init__(daemon=True)
        self.dev, self.args, self.header, self.bbuf = dev, args, header, bbuf
        self.job, self.js, self.src = None, None, None

    def run(self):
        t0 = time.time()
        self.job = pc.Job(self.header, self.args.m, self.dev.n)
        t1 = time.time()
        if self.args.share_b:
            self.src, here = bshare.get_bprime(self.dev.lib, pc, self.job, self.dev.n, pc.b_tiles_bytes(self.dev.n), self.args.b_threads)
        else:
            self.dev.lib.pb_gen_b(self.job.b_seed, self.dev.n, pc.DPL, pc.R, pc.CT, pc.KGT, pc.ptr(self.bbuf), None, self.args.b_threads)
            self.src, here = self.bbuf, True
        self.js = dict(job_hashes_s=round(t1 - t0, 3), get_b_s=round(time.time() - t1, 3), b_generated_here=here)


def early_upload(dev, args, poller, header: bytes, bcur: int):
    """--double-b: B' of the next header (already generated) into the idle B' buffer on CQ1 while the last passes of
    the old job run."""
    t0 = time.time()
    p = poller.take_prep(header)
    p.join()
    t1 = time.time()
    rc = dev.lib.pb_upload_b_async(1 - bcur, pc.ptr(p.src))
    if rc:
        raise RuntimeError(f"pb_upload_b_async rc {rc}")
    p.src = None
    return dict(header=header, prep=p, buf=1 - bcur, js=dict(**p.js, prefetched=True, early=True, prep_wait_s=round(t1 - t0, 3),
                                                              upload_b_s=round(time.time() - t1, 3)))


def make_job(dev, args, header: bytes, bbuf, prep: Prep | None):
    t0 = time.time()
    if prep is not None:
        prep.join()   # it may write the staging buffer
    pre = prep is not None and prep.header == header
    if not pre:
        prep = Prep(dev, args, header, bbuf)
        prep.run()
    t1 = time.time()
    dev.lib.pb_upload_b(pc.ptr(prep.src))
    prep.src = None
    return prep.job, dict(**prep.js, prefetched=pre, prep_wait_s=round(t1 - t0, 3), upload_b_s=round(time.time() - t1, 3))


def run_pool(dev, args, logdir):
    pol = dict(t=0.0, keep=args.keep_same_height_s)

    def keep_s():
        """--keep-same-height-s, or keep_same_height_s from --policy-file (re-read every 5 s)."""
        if args.policy_file and time.time() - pol["t"] > 5:
            pol["t"] = time.time()
            try:
                pol["keep"] = float(json.load(open(args.policy_file)).get("keep_same_height_s", args.keep_same_height_s))
            except (OSError, ValueError):
                pol["keep"] = args.keep_same_height_s
        return pol["keep"]

    chip = pc.CHIP_TAG
    macs_tile = pc.HW * pc.DPL
    tiles_pass = (args.m // 16) * (dev.n // 16)
    loose_bound = min((1 << 256) - 1, int(args.loose_p * (1 << 256)))
    out = DailyLog(logdir, "mine")
    hb_path = os.path.join(logdir, "heartbeat.json")
    ctx = mp.get_context("spawn")
    vq, cq = ctx.Queue(), ctx.Queue()
    vp = ctx.Process(target=share_worker.share_main, args=(vq, logdir, args.socket, chip, args.control_every))
    cp = ctx.Process(target=workers.checker_main, args=(cq, os.path.join(logdir, "checks.jsonl"), args.check_threads)) if args.check_every else None
    vp.start()
    core.CHILDREN.append((vp, vq))
    if cp:
        cp.start()
        core.CHILDREN.append((cp, cq))
    out.rec(dict(kind="config", chip=chip, m=args.m, n=dev.n, k=pc.K, dpl=pc.DPL, r=pc.R, panels=args.panels, ncores=dev.ncores,
                 nonce_len=pc.NONCE_LEN, nonce_salt=os.environ["PEARL_NONCE_SALT"], check_every=args.check_every,
                 tiles_pass=tiles_pass, aiclk_mhz=dev.mhz, a_threads=args.a_threads, b_threads=args.b_threads,
                 version=pc.VERSION, switches=dev.switches, layout=dev.layout, onerect_fallback=dev.onerect_fallback,
                 ramp_ms=dev.ramp_ms, undervolt=pc.UNDERVOLT))
    bbuf = None if args.share_b else np.zeros(pc.b_tiles_bytes(dev.n), np.uint8)
    bshare.cleanup()
    gen = core.Gen(dev, args.m, args.a_threads)
    rng = np.random.default_rng()
    t0 = time.time()
    dev.submit(0, gen.bufs[0], bytes(32), 0)
    dev.collect(0, 600)
    dev.submit(1, gen.bufs[1], bytes(32), 0)
    dev.collect(1, 600)
    out.rec(dict(kind="warmup", s=round(time.time() - t0, 2)))
    poller = JobPoller(args.socket, (lambda h: Prep(dev, args, h, bbuf)) if args.share_b else None)
    poller.start()
    ru0, wall0 = resource.getrusage(resource.RUSAGE_SELF), time.time()
    t_end = wall0 + 60 * args.minutes if args.minutes > 0 else float("inf")
    jidx, ctr_global, rc = 0, 0, 0
    prep = None
    bcur, early = 0, None   # --double-b: B' buffer in use, and the next job's early upload
    tot = dict(passes=0, tiles_valid=0, tiles_all=0, shares=0, stale_passes=0, check_passes=0, jobs=0, setup_s=0.0, paused_s=0.0)
    recent = deque()   # (t, tiles_valid) for a 10-minute rate
    t_hb = t_tel = 0.0
    tel = tels = None   # firmware telemetry, only where the device library offers it (Wormhole: every chip of the process)
    state = "starting"

    def heartbeat(force=False):
        nonlocal t_hb, t_tel, tel, tels
        now = time.time()
        if not force and now - t_hb < 2:
            return
        t_hb = now
        if dev.has_tel and now - t_tel >= 10:
            tels, t_tel = dev.telemetry() or None, now
            tel = tels[0] if tels else None
            if tels:
                out.rec(dict(kind="tel", t=round(now, 1), chips=tels))
        while recent and recent[0][0] < now - 600:
            recent.popleft()
        win = (now - recent[0][0]) if recent else 0
        r10 = sum(x for _, x in recent) * macs_tile / win / 1e12 if win > 30 else None
        wall = now - wall0
        write_atomic(hb_path, dict(t=now, pid=os.getpid(), chip=chip, state=state, ncores=dev.ncores, job=jidx, passes=tot["passes"], shares=tot["shares"],
                                   tiles_valid=tot["tiles_valid"], wall_s=wall, eff_tmacs=tot["tiles_valid"] * macs_tile / max(wall, 1e-9) / 1e12,
                                   tmacs_10min=r10, stale_passes=tot["stale_passes"], setup_s=tot["setup_s"], paused_s=tot["paused_s"], tel=tel, tels=tels, gddr=dev.gddr.summary(),
                                   **({"layout": dev.layout} if pc.ARCH == "blackhole" else {})))

    def should_stop():
        return STOP.is_set() or time.time() >= t_end or (args.stop_file and os.path.exists(args.stop_file))

    while not should_stop():
        st = poller.get()
        if st.get("halted"):
            core.log_event(f"pool client halted: {st.get('why')}; draining and closing")
            rc = 3
            break
        if not st.get("ok"):
            state = f"paused: {st.get('why')}"
            heartbeat()
            time.sleep(0.5)
            tot["paused_s"] += 0.5
            continue
        pj = st["job"]
        header = bytes.fromhex(pj["header"])
        nbits = int(pj["nbits"])
        tj0 = time.time()
        state = "setup"
        if early is not None and early["header"] == header:
            dev.lib.pb_set_b(early["buf"])
            bcur, job, js = early["buf"], early["prep"].job, early["js"]
        else:
            if prep is None or prep.header != header:
                prep = poller.take_prep(header) or prep
            job, js = make_job(dev, args, header, bbuf, prep)
            bcur = 0
        early, prep = None, None
        vq.put(("job", jidx, header, args.m, dev.n))
        checker_job = [False]

        def check_nonce(ctr):
            """True if this nonce is a check nonce; sends the job to the checker first (its E_B setup is costly)."""
            if not (args.check_every and ctr % args.check_every == 0):
                return False
            if not checker_job[0]:
                cq.put(("job", jidx, job.b_seed, dev.n))
                checker_job[0] = True
            return True
        bound = pg.hit_bound(nbits, pc.CFG)
        info = {}
        for s in range(2):
            gen.start(job, ctr_global + s, s)
            info[s] = gen.join()
            info[s]["ctr"] = ctr_global + s
            info[s]["check"] = check_nonce(ctr_global + s)
            info[s]["nbits"], info[s]["bound"] = nbits, bound
            dev.submit(s, gen.bufs[s], info[s]["a_seed"], loose_bound if info[s]["check"] else bound)
        setup_s = time.time() - tj0
        tot["setup_s"] += setup_s
        tot["jobs"] += 1
        out.rec(dict(kind="job", job=jidx, pool_seq=pj["seq"], job_id=pj["job_id"], height=pj.get("height"), nbits=f"{nbits:08x}",
                     notify_to_start_s=round(time.time() - pj["t_recv"], 3), setup_s=round(setup_s, 3), **js))
        state = "mining"
        i, last, switched, job_passes, job_shares = 0, 1, False, 0, 0
        t_switch = None
        sw = dict(t_new=None)

        def check_switch():
            """Sets switched/t_switch when this job should end; follows share-target changes on the same header."""
            nonlocal switched, t_switch, nbits, bound, prep
            cur = poller.get()
            new_h = bytes.fromhex(cur["job"]["header"]) if cur.get("ok") else None
            if should_stop() or cur.get("halted") or new_h is None:
                switched, t_switch = True, time.time()
                return
            if new_h != header:
                if sw["t_new"] is None:
                    sw["t_new"] = poller.seen_at(new_h)
                same_height = new_h[4:36] == header[4:36] and cur["job"].get("height") == pj.get("height")
                if not same_height or time.time() - sw["t_new"] >= keep_s():
                    switched, t_switch = True, time.time()
                    if not args.share_b:
                        prep = Prep(dev, args, new_h, bbuf)
                        prep.start()
                return
            if int(cur["job"]["nbits"]) != nbits:
                nbits = int(cur["job"]["nbits"])
                bound = pg.hit_bound(nbits, pc.CFG)
                out.rec(dict(kind="share_target_change", job=jidx, nbits=f"{nbits:08x}"))

        def maybe_early():
            nonlocal early
            if not (args.double_b and switched and early is None and not should_stop()):
                return
            cur = poller.get()
            new_h = bytes.fromhex(cur["job"]["header"]) if cur.get("ok") else None
            if new_h is not None and new_h != header and poller.prep_ready(new_h):   # never wait here: the drain goes on
                early = early_upload(dev, args, poller, new_h, bcur)

        while True:
            slot = i % 2
            nxt = i + 2
            if not switched:
                check_switch()
                maybe_early()
            submit_next = not switched
            if submit_next:
                gen.start(job, ctr_global + nxt, nxt % 2)
            wait_us, (recs, overflow, total), prof = dev.collect(slot, args.pass_timeout)
            t_done = time.time()
            if switched and i != last:
                maybe_early()   # B' may have become ready while this stale pass ran; the last one still runs
            me = info[slot]
            valid = not switched or t_done <= t_switch
            tot["passes"] += 1
            job_passes += 1
            tot["tiles_all"] += tiles_pass
            if valid:
                tot["tiles_valid"] += tiles_pass
                recent.append((t_done, tiles_pass))
            else:
                tot["stale_passes"] += 1
            shares = [(hr, hc, hb) for hr, hc, hb in recs if int.from_bytes(hb, "little") <= me["bound"]]
            if valid:
                for hr, hc, hb in shares:
                    vq.put(("hit", jidx, me["ctr"], hr, hc, hb, t_done, me["nbits"]))
                tot["shares"] += len(shares)
                job_shares += len(shares)
            if me["check"]:
                tot["check_passes"] += 1
                hrows = sorted(rng.choice(args.m // 16, size=args.check_rows, replace=False).tolist())
                cq.put(("check", jidx, me["ctr"], me["a_seed"], hrows, loose_bound, recs))
            if overflow or (args.pass_log_every and tot["passes"] % args.pass_log_every == 0) or shares:
                out.rec(dict(kind="pass", job=jidx, nonce=me["ctr"], valid=valid, check=me["check"], dev_us=round(prof["dev_us"]),
                             wait_us=round(wait_us), gen_ms=round(me["gen_ms"], 1), dev_hits=total, overflow=overflow, shares=len(shares)))
            heartbeat()
            if submit_next:
                g = gen.join()
                if not switched:
                    check_switch()   # re-check right before queuing: a pass queued now would run ~2 passes from now
                    maybe_early()
                submit_next = not switched
            if submit_next:
                g["ctr"] = ctr_global + nxt
                g["check"] = check_nonce(g["ctr"])
                g["nbits"], g["bound"] = nbits, bound
                dev.submit(nxt % 2, gen.bufs[nxt % 2], g["a_seed"], loose_bound if g["check"] else bound)
                info[nxt % 2] = g
                last = nxt
            if i == last:
                break
            i += 1
        out.rec(dict(kind="job_end", job=jidx, passes=job_passes, shares=job_shares, s=round(time.time() - tj0, 2),
                     drain_s=round(time.time() - t_switch, 3) if t_switch else None,
                     detect_s=round(t_switch - sw["t_new"], 3) if t_switch and sw["t_new"] else None))
        ctr_global += last + 1
        jidx += 1
    if prep is not None:
        prep.join()
    state = "closing"
    heartbeat(force=True)
    wall = time.time() - wall0
    ru = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (ru.ru_utime - ru0.ru_utime) + (ru.ru_stime - ru0.ru_stime)
    summ = dict(kind="summary", wall0=wall0, wall_s=wall, chip=chip, rc=rc, **tot, macs_valid=tot["tiles_valid"] * macs_tile,
                eff_tmacs_valid=tot["tiles_valid"] * macs_tile / wall / 1e12, eff_tmacs_all=tot["tiles_all"] * macs_tile / wall / 1e12,
                miner_cpu_s=cpu, miner_cores=cpu / wall)
    out.rec(summ)
    out.sync()
    print(json.dumps(summ), flush=True)
    vq.put(("stop",))
    if cp:
        cq.put(("stop",))
    vp.join(60)
    if cp:
        cp.join(30)
        if cp.is_alive():
            cp.terminate()   # host-only process with a backlog of checks; it holds no device
            cq.cancel_join_thread()   # its unread queue must not block the interpreter's exit
    if vp.is_alive():
        vp.terminate()
        vq.cancel_join_thread()
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=16384)
    ap.add_argument("--panels", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=0, help="0: run until the stop file or SIGINT")
    ap.add_argument("--socket", default=os.path.join(os.environ.get("PEARL_LOGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs", "pool")), "pool.sock"))
    ap.add_argument("--check-every", type=int, default=0, help="every Nth nonce runs a completeness check (0: off)")
    ap.add_argument("--check-rows", type=int, default=4)
    ap.add_argument("--check-threads", type=int, default=1)
    ap.add_argument("--loose-p", type=float, default=2.0 ** -12)
    ap.add_argument("--control-every", type=int, default=20, help="every Nth share also checks a wrong-nonce control proof")
    ap.add_argument("--pass-log-every", type=int, default=40)
    ap.add_argument("--a-threads", type=int, default=2)
    ap.add_argument("--b-threads", type=int, default=12)
    ap.add_argument("--pass-timeout", type=float, default=30)
    ap.add_argument("--keep-same-height-s", type=float, default=0,
                    help="follow a same-height refresh only this long after it arrives (pair with the pool client's --prev-* policy)")
    ap.add_argument("--policy-file", default="", help="JSON with keep_same_height_s, re-read while running")
    ap.add_argument("--double-b", action="store_true", help="two B' buffers: upload the next job's B' while the old passes drain")
    ap.add_argument("--no-share-b", dest="share_b", action="store_false", help="generate B' per chip instead of via /dev/shm")
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--lib", default=pc.DEFAULT_LIB)
    ap.add_argument("--dispatch-eth", action="store_true",
                    help="dispatch on Ethernet cores (sets PB_DISPATCH_ETH=1; on Wormhole that is already the default of the scripts)")
    ap.add_argument("--ramp-ms", default=None, help="Blackhole: staged start for this many ms (sets PB_RAMP_MS; experimental)")
    args = ap.parse_args()
    if args.dispatch_eth:   # asked for: a refusal is a configuration error
        os.environ["PB_DISPATCH_ETH"], os.environ["PEARL_DISPATCH_AUTO"] = "1", "0"
    if args.ramp_ms is not None:
        os.environ["PB_RAMP_MS"] = args.ramp_ms   # checked by Device before the device is opened
    os.makedirs(args.logdir, exist_ok=True)
    core.EVENTS = os.path.join(args.logdir, "events.log")
    pace = min(64, (args.m // 64) * 2 // (128 // pc.KGT))
    cfg = dict(m=args.m, P=args.panels, D=6, PF=2, G=4, APT=pc.APT, RPS=pc.RPS, KGT=pc.KGT, MAXHITS=128, VSTRIDE=0, NOREL=0, LBH=3, PACE=pace)
    cfg.update(pc.DEV_DEFAULTS)
    cfg["G"], cfg["G_auto"] = core.default_g(args.panels), True
    t0 = time.time()
    if args.double_b:
        assert args.share_b, "--double-b needs the shared B' (bshare)"
        os.environ["PB_BBUF2"] = "1"
    dev = core.Device(args.lib, cfg)
    dev.lib.pb_upload_b_async.argtypes = [ctypes.c_int, ctypes.c_void_p]
    dev.lib.pb_set_b.argtypes = [ctypes.c_int]
    if args.double_b and dev.lib.pb_num_b() != 2:
        dev.lib.pb_close()
        core.config_exit("--double-b: the library did not create two B' buffers")
    core.log_event(f"device open: chip {pc.CHIP_TAG}, {dev.ncores} cores, aiclk {dev.mhz:.0f} MHz, n {dev.n}, {time.time() - t0:.1f} s; {dev.layout}"
                   + (f"; staged start over {dev.ramp_ms:.0f} ms" if dev.ramp_ms > 0 else "")
                   + (f"; under-volt {pc.UNDERVOLT}" if pc.UNDERVOLT else ""))
    rc = run_pool(dev, args, args.logdir)
    t0 = time.time()
    dev.lib.pb_close()
    core.log_event(f"closed in {time.time() - t0:.1f} s, rc {rc}")
    return rc


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *a: core.hang_exit("SIGTERM received"))
    signal.signal(signal.SIGINT, lambda *a: STOP.set())
    sys.exit(main())
