#!/usr/bin/env python3
"""Offline miner driver: continuous Pearl V3 mining on one chip (Blackhole or Wormhole, PEARL_ARCH) with synthetic headers, offline share checks.

Per job (header): job key, B commitment (B = 0), b_seed, E_B -> B' (all panels) uploaded once. Per nonce: hash_a of
the committed A (zeros + nonce in row 0, columns 4096..4159), a_seed, E_A -> A' generated in C++ while the previous
pass runs, uploaded on CQ1, then one device pass over all panels. Hits at the share bound go to the verifier process.

modes:
  mine    continuous run (--minutes, --job-seconds); every --check-every-th nonce runs with a loose bound and the
          checker recomputes sampled hash rows (the shares are filtered from that list).
  golden  small run, every hash tile's jackpot and hash vs pearl_golden.run, hit list vs golden (2 nonces, both slots).
  timing  back-to-back passes of one job, device and host time per pass (optionally --norel).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import resource
import signal
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pbcommon as pc  # noqa: E402
import workers  # noqa: E402
import gddr  # noqa: E402
import dispatch  # noqa: E402

pg = pc.pg
U32 = ctypes.c_uint32


def u256_words(x: int) -> list[int]:
    return [(x >> (32 * i)) & 0xFFFFFFFF for i in range(8)]


class Device:
    def __init__(self, lib_path: str, cfg: dict):
        self.lib = pc.load_lib(lib_path)
        L = self.lib
        P = ctypes.c_void_p
        L.pb_open.argtypes = [P, ctypes.c_char_p, P]
        L.pb_upload_b.argtypes = [P]
        L.pb_submit.argtypes = [ctypes.c_int, P, P, P]
        L.pb_collect.argtypes = [ctypes.c_int, P, P, ctypes.c_double, P]
        L.pb_read_verify.argtypes = [P]
        L.pb_fill_verify.argtypes = [U32]
        L.pb_selftest_bfp8.argtypes = [U32]
        L.pb_hit_page_bytes.restype = U32
        for f in ("pb_open", "pb_upload_b", "pb_submit", "pb_collect", "pb_read_verify", "pb_close", "pb_selftest_bfp8", "pb_fill_verify"):
            getattr(L, f).restype = ctypes.c_int
        self.cfg = cfg
        # PB_RAMP_MS: staged start (ramp_step); parsed and checked before the device is opened
        try:
            self.ramp_ms = pc.parse_ramp_ms(os.environ.get("PB_RAMP_MS"))
        except ValueError as e:
            config_exit(str(e))
        if self.ramp_ms > 0 and not hasattr(L, "pb_set_ramp"):
            config_exit(f"PB_RAMP_MS / --ramp-ms: the {pc.ARCH} device library has no staged start")
        try:   # GDDR bank subset (miner/py/gddr.py): decided before the open, PB_DRAM_BANKS for the library
            gddr_plan = gddr.plan(pc.ARCH, log_event)
        except ValueError as e:
            config_exit(str(e))
        arr = np.array([cfg[k] for k in ("m", "P", "D", "PF", "G", "APT", "RPS", "KGT", "MAXHITS", "VSTRIDE", "NOREL", "LBH", "PACE")], np.uint32)
        info = np.zeros(8, np.uint32)
        auto = pc.ARCH == "blackhole" and os.environ.get("PEARL_DISPATCH_AUTO") == "1" and os.environ.get("PB_DISPATCH_ETH") == "1"
        rc = L.pb_open(pc.ptr(arr), pc.KERNEL_DIR.encode(), pc.ptr(info))
        if rc == -14 and auto:   # the recognised refusal, before the mesh existed: the next open starts in a fresh process
            log_event(f"DISPATCH: tt-metal refused Ethernet dispatch (dispatch auto); this chip is opened again with Tensix dispatch. "
                      f"Ethernet dispatch ({dispatch.ETH_GAIN}) needs the tt-metal patch in {dispatch.PATCH_DOC}")
            stop_children()
            sys.exit(pc.EXIT_DISPATCH_REFUSED)
        if rc == -13 and gddr_plan.auto_banks:   # the default subset is too small for these buffers: stock placement, once
            log_event(f"GDDR parking off for this run: the buffers do not fit {gddr_plan.banks} DRAM banks; stock placement on all banks")
            os.environ.pop("PB_DRAM_BANKS", None)
            gddr_plan = gddr.Plan(None, False, f"the buffers do not fit {gddr_plan.banks} banks")
            rc = L.pb_open(pc.ptr(arr), pc.KERNEL_DIR.encode(), pc.ptr(info))
        if rc == 0 and auto:
            dispatch.record("eth")
        # the refusal is kept for this build only once the Tensix open that followed it worked
        if rc == 0 and os.environ.get("PEARL_DISPATCH_FALLBACK") == "1" and os.environ.get("PB_DISPATCH_ETH") == "0":
            dispatch.record("tensix", "tt-metal refused Ethernet dispatch")
        if rc:   # pb_open closes the device itself on every error return
            config_exit(f"pb_open failed {rc}: {pc.PB_OPEN_ERRORS.get(rc, 'see the message above')}")
        self.ncores, self.nx, self.ny, self.n, self.mhz, self.dram_mb = int(info[0]), int(info[1]), int(info[2]), int(info[3]), info[4] / 1000, int(info[5])
        self.nchips = max(1, int(info[6]))   # the Wormhole library can drive a mesh of chips in one process
        self.ncores_chip = self.ncores
        self.ncores = self.ncores_chip * self.nchips   # hit and profile pages are concatenated chip by chip
        self.layout = f"{self.nx} x {self.ny} workers" + (f" x {self.nchips} chips" if self.nchips > 1 else "")
        if hasattr(L, "pb_layout"):   # grid, dispatch and multicast layout as chosen by the library
            buf = ctypes.create_string_buffer(512)
            L.pb_layout.argtypes = [ctypes.c_char_p, U32]
            L.pb_layout(buf, 512)
            self.layout = buf.value.decode()
        err = pc.check_ncores(self.ncores, self.layout)
        if not err and self.n != pc.n_for_panels(cfg["P"], self.ncores):
            err = f"n {self.n} is not {self.ncores} cores x {pc.CT * 32} x {cfg['P']} panels"
        if err:
            L.pb_close()
            config_exit(f"device opened and closed again: {err}")
        if self.ramp_ms > 0:
            L.pb_set_ramp.argtypes = [U32]
            L.pb_set_ramp.restype = ctypes.c_int
        self.ramp_t0 = None
        self.ramp_used = [0, 0]   # row step of the pass in each slot
        # one grid row's work per pass in wall-clock cycles: a first estimate of ~33 cycles per tile-matmul, then measured
        self.ramp_row = 33.0 * (cfg["m"] // 32) * 128 * pc.CT * cfg["P"]
        self.ramp_log = []
        self.ramp_clamped = False
        self.inflight, self.t_idle = 0, None   # passes queued, and when the device last ran out of them
        self.has_tel = hasattr(L, "pb_tel")         # firmware telemetry through the library (Wormhole only)
        if self.has_tel:
            L.pb_tel.argtypes = [P]
        self.hp = L.pb_hit_page_bytes()
        self.switches = ""   # kernel switches in effect (see blackhole/README.md, wormhole/README.md)
        if hasattr(L, "pb_switches"):
            buf = ctypes.create_string_buffer(256)
            L.pb_switches.argtypes = [ctypes.c_char_p, U32]
            L.pb_switches(buf, 256)
            self.switches = buf.value.decode()
        # Wormhole: the A' transfer size picked for this run must match the library's PB_W6 decision
        if pc.ARCH == "wormhole" and cfg.get("G_auto") and ("PB_W6=1" in self.switches.split()) != (cfg["G"] == 4):
            L.pb_close()
            config_exit(f"device opened and closed again: switches {self.switches} do not match A' transfers of {cfg['G']} chunks")
        # PB_ONERECT=1 requested but the self-check chose one rectangle per run (blackhole/dev.cpp): the reason, else ""
        self.onerect_fallback = self.layout.split("merged rectangle not used: ", 1)[1].rstrip(")") if "merged rectangle not used: " in self.layout else ""
        if self.onerect_fallback:
            log_event(f"WARNING: one multicast rectangle per run of columns instead of one per row: {self.onerect_fallback}")
        self.hits = [np.zeros(2 * self.ncores * self.hp // 4, np.uint32) for _ in range(2)]
        self.prof = [np.zeros(2 * self.ncores * 16, np.uint32) for _ in range(2)]
        # GDDR parking: from here on every pb_close wakes the parked instances first
        self.gddr = gddr.attach_device(self, gddr_plan, log_event)
        if self.gddr.describe():
            self.layout += "; " + self.gddr.describe()

    TEL_KEYS = ("aiclk", "vcore_mv", "tdp_w", "tdc_a", "asic_c", "board_c", "fan", "throttle_c")

    def telemetry(self):
        """Firmware telemetry of every chip of this process (also the Wormhole R chip), one dict per chip; [] if unavailable."""
        if not self.has_tel:
            return []
        out = np.zeros(8 * 8)
        n = self.lib.pb_tel(pc.ptr(out))
        return [dict(zip(self.TEL_KEYS, out[8 * i: 8 * i + 8].tolist())) for i in range(n)]

    def ramp_step(self) -> int:
        """Row start step s (cycles) of the next pass: row y starts y s late, so about T / s rows (T: one row's work)
        run at once; s = T (1 - f) / (f NY) at the elapsed fraction f of PB_RAMP_MS (blackhole/README.md)."""
        if self.ramp_ms <= 0 or self.ny < 2:
            return 0
        now = time.time()
        if self.ramp_t0 is None or (self.inflight == 0 and self.t_idle is not None and now - self.t_idle > 2):
            self.ramp_t0 = now
        f = (now - self.ramp_t0) * 1e3 / self.ramp_ms
        if f >= 1:
            return 0
        f = max(f, 1e-6)
        s = min(self.ramp_row, self.ramp_row * (1 - f) / (f * self.ny))
        # the pass must stay below RAMP_CLOCK_LIMIT wall-clock cycles, or its profile (32-bit differences) is ambiguous
        smax = (RAMP_CLOCK_LIMIT - self.ramp_row) / (self.ny - 1)
        if smax <= 0:
            self.ramp_off(f"one row's work ({self.ramp_row:.0f} cycles) leaves no room for a stagger in a 32-bit pass time")
            return 0
        if s > smax:
            if not self.ramp_clamped:
                log_event(f"staged start: row step {s:.0f} cycles clamped to {smax:.0f} (32-bit pass time)")
                self.ramp_clamped = True
            s = smax
        return int(s)

    def ramp_off(self, why: str):
        log_event(f"staged start disabled: {why}")
        self.ramp_ms = 0
        self.lib.pb_set_ramp(0)

    def submit(self, slot, a_tiles, key: bytes, bound: int) -> float:
        if self.ramp_ms > 0:
            s = self.ramp_step()
            self.ramp_used[slot] = s
            self.lib.pb_set_ramp(s)
            if s or (self.ramp_log and self.ramp_log[-1][1]):
                self.ramp_log.append((round(time.time() - self.ramp_t0, 3), s))
        par = np.zeros(16, np.uint32)
        par[:8] = np.frombuffer(key, "<u4")
        par[8:] = u256_words(bound)
        t = np.zeros(2)
        rc = self.lib.pb_submit(slot, pc.ptr(a_tiles), pc.ptr(par), pc.ptr(t))
        self.inflight += 1
        if rc:   # refused before anything was dispatched (e.g. the CB region check): close cleanly
            # exit code 5, not 3: the supervisor reads 3 as a pool halt and would restart without counting a failure
            log_event(f"pb_submit rc {rc}: closing the device")
            self.lib.pb_close()
            stop_children()
            sys.exit(5)
        return float(t[0])

    def collect(self, slot, timeout_s):
        t = np.zeros(2)
        rc = self.lib.pb_collect(slot, pc.ptr(self.hits[slot]), pc.ptr(self.prof[slot]), timeout_s, pc.ptr(t))
        if rc:
            hang_exit(f"pass on slot {slot} did not finish within {timeout_s} s")
        self.inflight -= 1
        if self.inflight == 0:
            self.t_idle = time.time()
        self.gddr.tick()
        prof = self.parse_prof(slot)
        if self.ramp_used[slot] and self.ramp_ms > 0:
            # measured row work: the pass less the stagger of its last row; not positive means a wrapped clock
            row = prof["dev_us"] * self.mhz - (self.ny - 1) * self.ramp_used[slot]
            if row <= 0:
                self.ramp_off(f"pass time {prof['dev_us'] * self.mhz:.0f} cycles is shorter than its stagger (wrapped clock)")
            else:
                self.ramp_row = row
        return float(t[0]), self.parse_hits(slot), prof

    def parse_hits(self, slot):
        h = self.hits[slot].reshape(2 * self.ncores, self.hp // 4)
        recs, overflow, total = [], 0, 0
        for p in range(2 * self.ncores):
            cnt = int(h[p, 0])
            total += cnt
            overflow += cnt > self.cfg["MAXHITS"]
            for i in range(min(cnt, self.cfg["MAXHITS"])):
                w = h[p, 1 + 10 * i: 11 + 10 * i]
                recs.append((int(w[0]), int(w[1]), w[2:10].astype("<u4").tobytes()))
        return recs, overflow, total

    def parse_prof(self, slot):
        # wall clocks of different chips are unrelated: per-chip figures, then the slowest chip
        per = [self._prof1(self.prof[slot].reshape(self.nchips, -1)[c]) for c in range(self.nchips)]
        out = max(per, key=lambda d: d["dev_us"])
        return dict(out, comps=sum(d["comps"] for d in per), dev_us_chips=[round(d["dev_us"], 1) for d in per])

    def _prof1(self, prof):
        pv = prof.reshape(self.ncores_chip, 2, 16).astype(np.int64)
        st = np.minimum(pv[:, 0, 0], pv[:, 1, 0])
        base = int(st.min())
        rel = lambda a: (a - base) & 0xFFFFFFFF   # noqa: E731
        end = int(max(rel(pv[:, 0, 4]).max(), rel(pv[:, 1, 1]).max()))
        return dict(dev_us=end / self.mhz, first_panel_us=float(rel(pv[:, 0, 1]).max()) / self.mhz,
                    panel_inflight_us=float(pv[:, 0, 9].mean()) / self.mhz, comps=int(pv[:, 0, 6].sum() + pv[:, 1, 3].sum()),
                    start_spread_us=float(rel(st).max()) / self.mhz, abs_start=base, abs_end=(base + end) & 0xFFFFFFFF)


EVENTS = None


CHILDREN = []   # (process, queue) of the side processes (verifier, checker), stopped on an early exit


def stop_children():
    """Stop the side processes the way a normal end does: a stop message, a bounded join, then terminate."""
    for p, q in CHILDREN:
        if p.is_alive():
            q.put(("stop",))
    for p, q in CHILDREN:
        p.join(30)
        if p.is_alive():
            p.terminate()   # host-only processes; they hold no device
            q.cancel_join_thread()   # an unread queue must not block the interpreter's exit


def log_event(msg: str):
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + msg
    print(line, flush=True)
    if EVENTS:
        with open(EVENTS, "a") as f:
            f.write(line + "\n")


def default_g(panels: int) -> int:
    try:
        return pc.default_g(panels)
    except ValueError as e:
        config_exit(str(e))


def config_exit(why: str):
    """A configuration error: the device is closed or was never opened; exit code EXIT_CONFIG disables the chip."""
    log_event(f"CONFIG ERROR: {why}")
    stop_children()
    sys.exit(pc.EXIT_CONFIG)


RAMP_CLOCK_LIMIT = 1 << 31   # wall-clock cycles


def hang_exit(why: str):
    log_event(f"HANG: {why}; exiting without close, reset the pair before the next open")
    gddr.on_exit("hang exit")
    os._exit(124)


class Gen:
    """A' generation for one nonce in a background thread (hash_a in python blake3, E_A + bfp8 in C++)."""

    def __init__(self, dev: Device, m: int, threads: int):
        self.dev, self.m, self.threads = dev, m, threads
        self.bufs = [np.zeros(pc.a_tiles_bytes(m), np.uint8) for _ in range(2)]
        self.th = None
        self.res = None

    def _run(self, job: pc.Job, ctr: int, slot: int):
        t0 = time.time()
        hash_a, a_seed = job.nonce_seeds(ctr)
        t1 = time.time()
        self.dev.lib.pb_gen_a(a_seed, self.m, pc.DPL, pc.R, pc.APT, pc.RPS, pc.ptr(self.bufs[slot]), None, self.threads)
        self.res = dict(a_seed=a_seed, hash_a=hash_a, seeds_ms=1e3 * (t1 - t0), gen_ms=1e3 * (time.time() - t1))

    def start(self, job, ctr, slot):
        self.th = threading.Thread(target=self._run, args=(job, ctr, slot))
        self.th.start()

    def join(self):
        self.th.join()
        return self.res


def make_job(dev: Device, args, jidx: int, bbuf, keep_i8=False):
    t0 = time.time()
    header = pc.synthetic_header(args.run_seed, jidx, int(time.time()))
    job = pc.Job(header, args.m, dev.n)
    t1 = time.time()
    bi8 = np.zeros((pc.DPL, dev.n), np.int8) if keep_i8 else None
    dev.lib.pb_gen_b(job.b_seed, dev.n, pc.DPL, pc.R, pc.CT, pc.KGT, pc.ptr(bbuf), pc.ptr(bi8) if keep_i8 else None, args.b_threads)
    t2 = time.time()
    dev.lib.pb_upload_b(pc.ptr(bbuf))
    t3 = time.time()
    return job, bi8, dict(job_hashes_s=t1 - t0, gen_b_s=t2 - t1, upload_b_s=t3 - t2)


def run_golden(dev: Device, args, out):
    """Every hash tile vs pearl_golden.run, --nonces nonces (both slots), loose bound so the hit lists are non-trivial."""
    bbuf = np.zeros(pc.b_tiles_bytes(dev.n), np.uint8)
    job, _, js = make_job(dev, args, 0, bbuf)
    gen = Gen(dev, args.m, args.a_threads)
    Mt, Nt = args.m // 32, dev.n // 32
    jv = np.zeros(Mt * Nt * 128, np.uint32)
    nbits = pc.pg.nbits_bracketing(int(args.loose_frac * (1 << 256)), pg.difficulty_factor(pc.CFG))[0]
    bound = pg.hit_bound(nbits, pc.CFG)
    ok_all = True
    for i, ctr in enumerate(range(args.nonce0, args.nonce0 + args.nonces)):
        slot = i % 2
        dev.lib.pb_fill_verify(0xDEADBEEF)
        gen.start(job, ctr, slot)
        g = gen.join()
        dev.submit(slot, gen.bufs[slot], g["a_seed"], bound)
        _, (recs, overflow, total), prof = dev.collect(slot, 120)
        dev.lib.pb_read_verify(pc.ptr(jv))
        t0 = time.time()
        res = pg.run(job.header, pc.CFG, job.committed_a(ctr), np.zeros((pc.K, dev.n), np.int8), keep_c=False)
        assert res.a_seed == g["a_seed"] and res.b_seed == job.b_seed
        w = jv.reshape(Mt, Nt, 4, 32)
        hr = 2 * np.arange(Mt)[:, None, None] + (np.arange(4) // 2)[None, None, :]
        hc = 2 * np.arange(Nt)[None, :, None] + (np.arange(4) % 2)[None, None, :]
        hr, hc = np.broadcast_to(hr, (Mt, Nt, 4)), np.broadcast_to(hc, (Mt, Nt, 4))
        gh = np.array([[np.frombuffer(h, "<u4") for h in row] for row in res.hashes], np.uint32)
        jp_bad = int(np.any(w[..., :16] != res.jackpot[hr, hc], axis=-1).sum())
        h_bad = int(np.any(w[..., 16:24] != gh[hr, hc], axis=-1).sum())
        coord_bad = int(((w[..., 25] != hr) | (w[..., 26] != hc)).sum())
        gold_hits = sorted(res.hits(nbits))
        dev_hits = sorted((a, b) for a, b, _ in recs)
        hash_rec_bad = sum(1 for a, b, hb in recs if hb != res.hashes[a][b])
        ok = jp_bad == 0 and h_bad == 0 and coord_bad == 0 and gold_hits == dev_hits and hash_rec_bad == 0 and overflow == 0
        ok_all &= ok
        rec = dict(kind="golden", nonce=ctr, slot=slot, m=args.m, n=dev.n, tiles=int(Mt * Nt * 4), jackpot_bad=jp_bad, hash_bad=h_bad,
                   coord_bad=coord_bad, hits_dev=len(dev_hits), hits_golden=len(gold_hits), hit_list_equal=gold_hits == dev_hits,
                   hit_hash_bad=hash_rec_bad, overflow=overflow, acc_max=res.acc_max_abs, dev_us=prof["dev_us"], golden_s=time.time() - t0, ok=ok)
        out.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
    return ok_all


def run_timing(dev: Device, args, out):
    bbuf = np.zeros(pc.b_tiles_bytes(dev.n), np.uint8)
    job, _, js = make_job(dev, args, 0, bbuf)
    print("job setup", js, flush=True)
    gen = Gen(dev, args.m, args.a_threads)
    for s in range(2):
        gen.start(job, s, s)
        gen.join()
    macs = args.m * dev.n * pc.DPL
    t_prev = prev_end = None
    dev.submit(0, gen.bufs[0], gen.res["a_seed"], 0)
    dev.submit(1, gen.bufs[1], gen.res["a_seed"], 0)
    t_run0, npass, i, t_tel = time.time(), args.passes, -1, 0.0
    while i + 1 < npass:
        i += 1
        slot = i % 2
        wait, _, prof = dev.collect(slot, 120)
        now = time.time()
        if args.seconds and now - t_run0 > args.seconds and npass > i + 2:
            npass = i + 2   # --seconds: stop submitting, drain the pass still queued
        t_sub = time.time()
        if i + 2 < npass:
            dev.submit(slot, None if args.noupload else gen.bufs[slot], gen.res["a_seed"], 0)
        t_sub = time.time() - t_sub
        gap = ((prof["abs_start"] - prev_end) & 0xFFFFFFFF) / dev.mhz if prev_end is not None else None
        prev_end = prof["abs_end"]
        rec = dict(kind="timing", i=i, t=now, norel=args.norel, m=args.m, n=dev.n, dev_us=prof["dev_us"], dev_TMACs=macs / prof["dev_us"] / 1e6,
                   first_panel_us=prof["first_panel_us"], panel_inflight_us=prof["panel_inflight_us"], start_spread_us=prof["start_spread_us"],
                   host_interval_us=(now - t_prev) * 1e6 if t_prev else None, dev_gap_us=gap, submit_ms=1e3 * t_sub, wait_us=wait,
                   host_TMACs=macs / (now - t_prev) / 1e12 if t_prev else None)
        if dev.has_tel and now - t_tel >= 1.0:   # firmware telemetry about once a second (between passes, main thread)
            rec["tel"], t_tel = dev.telemetry(), now
        t_prev = now
        out.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        if i == npass - 1:
            np.save(os.path.join(args.logdir, f"{args.tag}_prof.npy"), dev.prof[slot])   # raw profile pages of the last pass


def run_mine(dev: Device, args, out, logdir):
    t_tel = 0.0
    macs_pass = args.m * dev.n * pc.DPL
    tiles_pass = (args.m // 16) * (dev.n // 16)
    share_nbits = pc.share_nbits(1.0 / args.share_interval, args.nominal_tmacs * 1e12)
    share_bound = pg.hit_bound(share_nbits, pc.CFG)
    loose_bound = min((1 << 256) - 1, int(args.loose_p * (1 << 256)))
    ctx = mp.get_context("spawn")
    vq, cq = ctx.Queue(), ctx.Queue()
    vp = ctx.Process(target=workers.verifier_main, args=(vq, os.path.join(logdir, "shares.jsonl"), share_nbits, args.control_every))
    cp = ctx.Process(target=workers.checker_main, args=(cq, os.path.join(logdir, "checks.jsonl"), args.check_threads)) if args.check_every else None
    vp.start()
    CHILDREN.append((vp, vq))
    if cp:
        cp.start()
        CHILDREN.append((cp, cq))
    out.write(json.dumps(dict(kind="config", m=args.m, n=dev.n, k=pc.K, dpl=pc.DPL, r=pc.R, panels=args.panels, ncores=dev.ncores,
                              share_nbits=hex(share_nbits), share_bound=hex(share_bound), p_share_tile=(share_bound + 1) / 2 ** 256,
                              loose_bound=hex(loose_bound), check_every=args.check_every, job_seconds=args.job_seconds,
                              minutes=args.minutes, macs_pass=macs_pass, tiles_pass=tiles_pass, aiclk_mhz=dev.mhz,
                              a_threads=args.a_threads, b_threads=args.b_threads, version=pc.VERSION, switches=dev.switches,
                              layout=dev.layout, onerect_fallback=dev.onerect_fallback, nominal_tmacs=args.nominal_tmacs,
                              ramp_ms=dev.ramp_ms)) + "\n")
    bbuf = np.zeros(pc.b_tiles_bytes(dev.n), np.uint8)
    gen = Gen(dev, args.m, args.a_threads)
    rng = np.random.default_rng(args.run_seed)
    # warm-up (kernel compile, first launch) outside the measured window: zeros, bound 0
    t0 = time.time()
    dev.submit(0, gen.bufs[0], bytes(32), 0)
    dev.collect(0, 600)
    dev.submit(1, gen.bufs[1], bytes(32), 0)
    dev.collect(1, 600)
    out.write(json.dumps(dict(kind="warmup", s=time.time() - t0)) + "\n")
    ru0, wall0 = resource.getrusage(resource.RUSAGE_SELF), time.time()
    t_end = wall0 + 60 * args.minutes
    jidx, ctr_global = 0, 0
    tot = dict(passes=0, tiles_valid=0, tiles_all=0, shares=0, stale_passes=0, check_passes=0)
    while time.time() < t_end:
        tj0 = time.time()
        job, _, js = make_job(dev, args, jidx, bbuf)
        vq.put(("job", jidx, job.header, args.m, dev.n))
        if cp:
            cq.put(("job", jidx, job.b_seed, dev.n))
        t_job_end = min(tj0 + args.job_seconds, t_end)
        info = {}
        # pipeline start: nonce 0 generated and submitted, nonce 1 generated and submitted behind it
        for s in range(2):
            gen.start(job, ctr_global + s, s)
            info[s] = gen.join()
            info[s]["ctr"] = ctr_global + s
            info[s]["check"] = bool(args.check_every) and (ctr_global + s) % args.check_every == 0
            info[s]["up_us"] = dev.submit(s, gen.bufs[s], info[s]["a_seed"], loose_bound if info[s]["check"] else share_bound)
            info[s]["t_submit"] = time.time()
        t_first = time.time()
        out.write(json.dumps(dict(kind="job", job=jidx, header=job.header.hex(), t=tj0 - wall0, setup_s=t_first - tj0, **js)) + "\n")
        i = 0
        last = 1   # index of the last nonce submitted
        t_prev = None
        while True:
            slot = i % 2
            nxt = i + 2
            if args.stop_file and os.path.exists(args.stop_file) and t_end > time.time():
                log_event(f"stop file {args.stop_file} seen: draining and closing")
                t_end = t_job_end = time.time()
            submit_next = time.time() < t_job_end
            if submit_next:
                gen.start(job, ctr_global + nxt, nxt % 2)
            wait_us, (recs, overflow, total), prof = dev.collect(slot, args.pass_timeout)
            t_done = time.time()
            me = info[slot]
            valid = t_done <= t_job_end   # passes finishing after the job switch count only in the "all" rate
            if not valid:
                tot["stale_passes"] += 1
            tot["passes"] += 1
            tot["tiles_all"] += tiles_pass
            tot["tiles_valid"] += tiles_pass if valid else 0
            shares = [(hr, hc, hb) for hr, hc, hb in recs if int.from_bytes(hb, "little") <= share_bound]
            for hr, hc, hb in shares:
                vq.put(("hit", jidx, me["ctr"], hr, hc, hb, t_done))
            tot["shares"] += len(shares)
            if me["check"]:
                tot["check_passes"] += 1
                hrows = sorted(rng.choice(args.m // 16, size=args.check_rows, replace=False).tolist())
                cq.put(("check", jidx, me["ctr"], me["a_seed"], hrows, loose_bound, recs))
            rec = dict(kind="pass", job=jidx, nonce=me["ctr"], slot=slot, check=me["check"], t=t_done - wall0, valid=valid,
                       dev_us=prof["dev_us"], first_panel_us=prof["first_panel_us"], panel_inflight_us=prof["panel_inflight_us"],
                       interval_us=(t_done - t_prev) * 1e6 if t_prev else None, wait_us=wait_us, up_us=me["up_us"], seeds_ms=me["seeds_ms"],
                       gen_ms=me["gen_ms"], dev_hits=total, overflow=overflow, shares=len(shares), comps=prof["comps"])
            out.write(json.dumps(rec) + "\n")
            t_prev = t_done
            if dev.has_tel and t_done - t_tel >= 1.0:   # firmware telemetry about once a second (Wormhole: also the R chip)
                tel, t_tel = dev.telemetry(), t_done
                out.write(json.dumps(dict(kind="tel", t=round(t_done, 2), chips=tel)) + "\n")
                hot = [c["asic_c"] for c in tel if c["asic_c"] > args.max_temp_c]
                if hot and t_end > time.time():
                    log_event(f"ASIC at {max(hot):.1f} C (limit {args.max_temp_c} C): draining and closing")
                    t_end = t_job_end = time.time()
            if submit_next:
                g = gen.join()
                g["ctr"] = ctr_global + nxt
                g["check"] = bool(args.check_every) and g["ctr"] % args.check_every == 0
                g["up_us"] = dev.submit(nxt % 2, gen.bufs[nxt % 2], g["a_seed"], loose_bound if g["check"] else share_bound)
                g["t_submit"] = time.time()
                info[nxt % 2] = g
                last = nxt
            if i == last:
                break
            i += 1
        ctr_global += last + 1
        jidx += 1
    wall = time.time() - wall0
    ru = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (ru.ru_utime - ru0.ru_utime) + (ru.ru_stime - ru0.ru_stime)
    summ = dict(kind="summary", wall0=wall0, wall_s=wall, chip_tag=pc.CHIP_TAG, jobs=jidx, **tot, macs_valid=tot["tiles_valid"] * pc.HW * pc.DPL,
                eff_hs_valid=tot["tiles_valid"] * pc.HW * pc.DPL / wall, eff_hs_all=tot["tiles_all"] * pc.HW * pc.DPL / wall,
                expected_shares=tot["tiles_all"] * (share_bound + 1) / 2 ** 256, miner_cpu_s=cpu, miner_cores=cpu / wall)
    if dev.ramp_log:   # staged start: (seconds since the first submit, row step in cycles) per pass
        out.write(json.dumps(dict(kind="ramp", ramp_ms=dev.ramp_ms, steps=dev.ramp_log)) + "\n")
    out.write(json.dumps(summ) + "\n")
    print(json.dumps(summ), flush=True)
    vq.put(("stop",))
    if cp:
        cq.put(("stop",))
    vp.join()
    if cp:
        cp.join()


def main():
    global EVENTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", action="version", version=f"tensix-pearl-miner {pc.VERSION}")
    ap.add_argument("--mode", choices=["mine", "golden", "timing", "selftest"], default="mine")
    ap.add_argument("--m", type=int, default=16384)
    ap.add_argument("--panels", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--job-seconds", type=float, default=190)
    ap.add_argument("--share-interval", type=float, default=3.0, help="target seconds per share at --nominal-tmacs")
    ap.add_argument("--nominal-tmacs", type=float, default=None, help="expected T MAC/s of the unit for the share bound (default: from the core count)")
    ap.add_argument("--nominal-tmacs-core", type=float, default=None, help="the same per worker core, times the device's core count")
    ap.add_argument("--check-every", type=int, default=0)
    ap.add_argument("--check-rows", type=int, default=4, help="hash rows (16 rows each) recomputed per check nonce")
    ap.add_argument("--check-threads", type=int, default=4)
    ap.add_argument("--loose-p", type=float, default=2.0 ** -12, help="device bound of check nonces as P(hit) per tile")
    ap.add_argument("--loose-frac", type=float, default=0.03, help="golden mode bound as a fraction of 2^256")
    ap.add_argument("--control-every", type=int, default=10)
    ap.add_argument("--maxhits", type=int, default=128)
    ap.add_argument("--vstride", type=int, default=0)
    ap.add_argument("--norel", action="store_true")
    ap.add_argument("--pace", type=int, default=-1, help="state pages between the B' pages of one panel load (0: back to back, -1: auto)")
    ap.add_argument("--noupload", action="store_true", help="timing: relaunch without rewriting A'")
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=0, help="timing: run for this long instead of --passes")
    ap.add_argument("--ring", type=int, default=6, help="A' ring depth in transfers")
    ap.add_argument("--g", type=int, default=None, help="chunks per A' transfer (default: the architecture's, 4 with PB_W6 on Wormhole)")
    ap.add_argument("--pf", type=int, default=2, help="A' transfers the row leader fetches ahead (pf + 1 < ring)")
    ap.add_argument("--lbh", type=int, default=3, help="row leaders: the NCRISC hashes faces 0 .. lbh - 1, the BRISC the rest")
    ap.add_argument("--nonce0", type=int, default=1000)
    ap.add_argument("--nonces", type=int, default=3, help="golden: nonces (passes) to check")
    ap.add_argument("--a-threads", type=int, default=2)
    ap.add_argument("--b-threads", type=int, default=8)
    ap.add_argument("--run-seed", type=int, default=1)
    ap.add_argument("--pass-timeout", type=float, default=30)
    ap.add_argument("--max-temp-c", type=float, default=85, help="mine: drain and close if a chip's firmware ASIC temperature exceeds this")
    ap.add_argument("--stop-file", default="", help="mine: drain and close cleanly once this file exists")
    ap.add_argument("--logdir", default=os.path.join(pc.ROOT, "logs", "offline"))
    ap.add_argument("--tag", default="run")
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
    EVENTS = os.path.join(args.logdir, "events.log")
    if args.mode == "selftest":
        lib = pc.load_lib(args.lib)
        lib.pb_selftest_bfp8.argtypes = [U32]
        r = [lib.pb_selftest_bfp8(s) for s in range(1, 9)]
        print(f"bfp8 encoder vs tt-metal pack_as_bfp8_tiles: {r} (0 = identical)")
        return 0 if not any(r) else 1
    if args.pace < 0:
        args.pace = min(64, (args.m // 64) * 2 // (128 // pc.KGT))
    cfg = dict(m=args.m, P=args.panels, D=args.ring, PF=args.pf, G=args.g if args.g is not None else default_g(args.panels), G_auto=args.g is None, APT=pc.APT, RPS=pc.RPS, KGT=pc.KGT, MAXHITS=args.maxhits,
               VSTRIDE=args.vstride, NOREL=int(args.norel), LBH=args.lbh, PACE=args.pace)
    if args.mode == "golden":
        cfg["VSTRIDE"] = 1
    t0 = time.time()
    dev = Device(args.lib, cfg)
    print(f"tensix-pearl-miner {pc.VERSION}, {pc.ARCH}" + (f", kernel switches {dev.switches}" if dev.switches else ""), flush=True)
    print(f"device: {dev.ncores} cores ({dev.nx} x {dev.ny}), aiclk {dev.mhz:.0f} MHz, DRAM {dev.dram_mb} MB, n {dev.n}, open {time.time() - t0:.1f} s", flush=True)
    print(f"layout: {dev.layout}" + (f"; staged start over {dev.ramp_ms:.0f} ms" if dev.ramp_ms > 0 else ""), flush=True)
    if args.nominal_tmacs is None:
        args.nominal_tmacs = args.nominal_tmacs_core * dev.ncores if args.nominal_tmacs_core else pc.nominal_tmacs(dev.ncores)
    out = open(os.path.join(args.logdir, f"{args.tag}.jsonl"), "a", buffering=1)
    out.write(json.dumps(dict(kind="start", mode=args.mode, version=pc.VERSION, switches=dev.switches, layout=dev.layout,
                              onerect_fallback=dev.onerect_fallback, ncores=dev.ncores,
                              ramp_ms=dev.ramp_ms, undervolt=pc.UNDERVOLT, argv=sys.argv, t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))) + "\n")
    rc = 0
    if args.mode == "golden":
        rc = 0 if run_golden(dev, args, out) else 1
    elif args.mode == "timing":
        run_timing(dev, args, out)
    else:
        run_mine(dev, args, out, args.logdir)
    if dev.ramp_log:
        print(f"staged start, row step per pass (s since the first submit, cycles): {dev.ramp_log}", flush=True)
    t0 = time.time()
    dev.lib.pb_close()
    print(f"closed in {time.time() - t0:.1f} s", flush=True)
    return rc


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *a: hang_exit("SIGTERM received"))
    sys.exit(main())
