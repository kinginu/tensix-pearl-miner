"""Pearl V4 jackpot policy (checks 1-4) generalised to device parameters, with a Tensix census.

Reuses v4/golden_v4.py (an independent port of jackpot_policy.rs / unpredictability.rs /
quantization.rs at fp8-scheme 43a6e5f5) by import: every device-keyed golden helper (lam, dead_count,
coverage_stats, derive_row_scales) reads LG2_DELTA / STRIP_G / WINDOW_FRAC_BITS, so a parameter set
is registered there under its own name. The matmul model (noise atom E@F and tile replay) and the
census window are chosen per parameter set; the Tensix model is pip/tensix_replay.py.

Census (check 3) windows:
  h100_128     upstream H100: Z per 128-product window incl. the local accumulator, W = 13
  cell         upstream B200: Z = M (products and every FP32 partial), W = 25
  lane         Tensix: Z = largest product magnitude in the 8-product lane, grid e(Z) - W
  lane_anchor  Tensix: the lane's alignment exponent M_L (max exponent sum) instead of e(Z)
  step         Tensix: Z = largest product magnitude over the 16-product step
All share the M branch e(M) - 18, M = max(|product|, |FP32 accumulator after each step/group|).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v4"))
sys.path.insert(0, HERE)
import golden_v4 as g  # noqa: E402
import tensix_replay as tx  # noqa: E402

NONE = g.NONE
M_WINDOW_BITS = 18
GRID_BIAS = 157


@dataclass(frozen=True)
class Params:
    name: str
    model: str  # "H100" | "B200" | "TENSIX": noise atom and tile replay
    lg2_delta: int
    g: tuple | None  # (g, g_small) decimal strings; None = no strip rewrite
    W: int
    window: str  # see module docstring
    strip_offset: int = 9  # DOWNSCALING_OFFSET: safe exponent e(s) - offset
    census_variants: tuple = field(default=())  # extra (window, W) pairs counted alongside

    @property
    def delta(self):
        return 2.0 ** self.lg2_delta

    def register(self):
        g.LG2_DELTA[self.name] = self.lg2_delta
        g.WINDOW_FRAC_BITS[self.name] = self.W
        g.STRIP_G[self.name] = self.g if self.g is not None else ("0.105", "0.105")
        return self.name


H100 = Params("H100", "H100", 0, ("0.105", "0.105"), 13, "h100_128")
B200 = Params("B200", "B200", -1, ("0.08", "0.1"), 25, "cell")
TENSIX_VARIANTS = (("lane_anchor", 10), ("step", 10), ("lane", 10), ("lane", 11), ("lane", 12), ("lane", 13))


def tensix(lg2_delta, gs, W=10, window="lane", strip_offset=9):
    gtxt = "none" if gs is None else gs
    name = f"T_d{lg2_delta:+d}_g{gtxt}_W{W}_{window}_o{strip_offset}"
    gp = None if gs is None else (gs, gs)
    return Params(name, "TENSIX", lg2_delta, gp, W, window, strip_offset, TENSIX_VARIANTS)


# ---------------------------------------------------------------- matmul models

def tensix_matmul_chunked(a, b, cols=2048):
    """Tensix C = a @ b^T in FP32 bits, chunked over b's rows to bound the temporaries."""
    out = [tx.matmul_tensix_tile(a, b[c0:c0 + cols]).astype(np.int64) for c0 in range(0, b.shape[0], cols)]
    return np.concatenate(out, 1)


def noise_product(p: Params, e, f):
    """N = E @ F^T on the device's rank-32 atom (Tensix: two 16-product steps from +0)."""
    if p.model == "TENSIX":
        return tensix_matmul_chunked(e, f)
    return g.noise_matmul(p.model, e, f)


# ---------------------------------------------------------------- quantization

def mixed_values(p: Params, ints, scales, norms, noise):
    """alpha*X + beta*N as f32 bits (fp32_fma), plus per-row scales; depends on delta and N only."""
    name = p.register()
    rows, k = ints.shape
    alphas, betas, l2s, linfs, srms, mixed = [], [], [], [], [], []
    for i in range(rows):
        l2 = g.bf16_max(norms[i][0], g.NORM_FLOOR_BF16)
        linf = g.bf16_max(norms[i][1], g.NORM_FLOOR_BF16)
        alpha, beta = g.derive_row_scales(name, l2, linf)
        af, bf = g.bf16_to_f32bits(alpha), g.bf16_to_f32bits(beta)
        sc = np.repeat(scales[i], g.BLOCK).astype(object)
        mixed.append(g.as_u(g._v_mixed(af, bf, sc, ints[i].astype(object), noise[i].astype(object)), np.int64))
        alphas.append(alpha), betas.append(beta), l2s.append(l2), linfs.append(linf)
        srms.append(g.f32_mul(af, g.bf16_to_f32bits(l2)))
    mixed = np.stack(mixed)
    quant = g.as_u(g._v_e4m3_from_f32(mixed.astype(object)), np.int64)
    return dict(mixed=mixed, quant=quant, alpha=alphas, beta=betas, l2=l2s, linf=linfs, scaled_rms=srms)


def strip_rewrite(p: Params, mx):
    """quantization.rs downscale with the parameter set's g and safe-exponent offset."""
    quant, mixed, srms = mx["quant"], mx["mixed"], mx["scaled_rms"]
    rows, k = quant.shape
    if p.g is None:
        return quant.astype(np.uint8), np.zeros_like(quant, bool)
    g_big, g_small = (g.f32_of_decimal(x) for x in p.g)
    out = quant.copy()
    inside_all = np.zeros_like(quant, bool)
    coin_idx = np.arange(k) - np.arange(k) % 4
    for i in range(rows):
        x = srms[i]
        if not (g.f32_value(x) >= 4):
            raise g.Reject("downscaling requires finite scaled_rms >= 4")
        safe_exp = ((x >> 23) & 0xFF) - 127 - p.strip_offset + 7
        gg = g_big if g.f32_value(x) >= 8 else g_small
        gs_magn = g.e4m3_from_f32(g.f32_mul(gg, x))
        in_strip = (quant[i] & 0x7F) < gs_magn
        coin = ((mixed[i, coin_idx] >> 8) & 0x7F) < 112
        inside = in_strip & coin
        rewritten = (quant[i] & 0x80) | (safe_exp << 3) | (quant[i] & 7) | 1
        out[i] = np.where(inside, rewritten, quant[i])
        inside_all[i] = inside
    return out.astype(np.uint8), inside_all


def prepare_side(p: Params, ints, scales, e, f, k, noise=None, mx=None):
    """Clean BF16 strip, norms and the noised operand X' for one side."""
    clean = g.open_prequant(ints, scales)
    norms = g.exact_norms(ints, scales, k)
    if mx is None:
        if noise is None:
            noise = noise_product(p, e, f)
        mx = mixed_values(p, ints, scales, norms, noise)
    a_prime, inside = strip_rewrite(p, mx)
    return dict(mx, a_prime=a_prime, inside=inside, clean=clean, norms=norms)


# ---------------------------------------------------------------- census (check 3)

def grid(z, m, W):
    zq = np.where(z == NONE, NONE, z - W)
    mq = np.where(m == NONE, NONE, m - M_WINDOW_BITS)
    q = np.maximum(zq, mq)
    out = np.where(q == NONE, 0, q + GRID_BIAS)
    assert ((out > 0) | (q == NONE)).all()
    return out


def tensix_replay_full(ap, bp, chunk=1024):
    """Tensix tile replay with per-step and per-product diagnostics.
    Returns acc bits, M binade, lane binades (Z, anchor), and counters."""
    h, k = ap.shape
    w = bp.shape[0]
    fa_all, fb_all = tx._fields(bp), tx._fields(ap)  # SrcA = B rows, SrcB = A rows
    acc = np.zeros((h, w), np.uint32)
    part_max = np.full((h, w), NONE, np.int64)
    prod_max = np.full((h, w), NONE, np.int64)
    z_lane = np.empty((h, w, k // 8), np.int64)
    anchor = np.empty((h, w, k // 8), np.int64)
    lost = np.zeros((h, w, k), bool)
    vanished = np.zeros((h, w, k), bool)
    exact = np.zeros((h, w), np.int64)  # exact sum in units 2^-18
    cnt = dict(steps=0, step_rounded=0, lane_rounded=0, dst_rounded=0, lane_terms=0)
    _, ma, qa = g.e4m3_fields(ap)
    _, mb, qb = g.e4m3_fields(bp)
    sa = (ap.astype(np.int64) >> 7) & 1
    sb = (bp.astype(np.int64) >> 7) & 1
    for c0 in range(0, k, chunk):
        sl = slice(c0, min(c0 + chunk, k))
        pb = g.product_binades(ap[:, None, sl], bp[None, :, sl])
        prod_max = np.maximum(prod_max, pb.max(-1))
        z_lane[..., c0 // 8:sl.stop // 8] = pb.reshape(h, w, -1, 8).max(-1)
        d = tx.tile_diagnostics(ap[:, sl], bp[:, sl])
        mes = d["max_exp_sum"]
        anchor[..., c0 // 8:sl.stop // 8] = np.where(mes == -999, NONE, mes)
        lost[..., sl] = d["lost"]
        vanished[..., sl] = d["vanished"]
        pm_ = (ma[:, None, sl] * mb[None, :, sl]) << (qa[:, None, sl] + qb[None, :, sl] - 2)
        exact += np.where((sa[:, None, sl] ^ sb[None, :, sl]) != 0, -pm_, pm_).sum(-1)
        fa = tuple(f_[None, :, sl] for f_ in fa_all)
        fb = tuple(f_[:, None, sl] for f_ in fb_all)
        x, s = tx._lanes_v(fa, fb)
        for gi in range(x.shape[-1] // 2):
            x0, s0, x1, s1 = x[..., 2 * gi], s[..., 2 * gi], x[..., 2 * gi + 1], s[..., 2 * gi + 1]
            d32 = acc.astype(np.int64)
            de = (d32 >> 23) & 0xFF
            common = np.maximum(np.maximum(x0, x1), de)
            mask = lambda n: (np.left_shift(np.int64(1), np.minimum(n, 31)) - 1)
            l0 = ((s0 << 13) & mask(common - x0)) != 0
            l1 = ((s1 << 13) & mask(common - x1)) != 0
            dman = np.where(de == 0, 0, 0x800000 | (d32 & 0x7FFFFF))
            dl = (dman & mask(common - de)) != 0
            cnt["steps"] += l0.size
            cnt["step_rounded"] += int((l0 | l1 | dl).sum())
            cnt["lane_rounded"] += int(l0.sum() + l1.sum())
            cnt["lane_terms"] += 2 * l0.size
            cnt["dst_rounded"] += int(dl.sum())
            # the aligned 3-term sum (23 fractional bits) loses bits when normalised to a 24-bit significand
            tot = tx._shift_round_v(s0 << 13, np.minimum(common - x0, 31)) + \
                tx._shift_round_v(s1 << 13, np.minimum(common - x1, 31))
            dt = tx._shift_round_v(dman, np.minimum(common - de, 31))
            mag = np.abs(tot + np.where(((d32 >> 31) & 1) & (de != 0), -dt, dt))
            top = np.frexp(np.maximum(mag, 1).astype(np.float64))[1].astype(np.int64) - 1
            cnt["result_rounded"] = cnt.get("result_rounded", 0) + int(((mag & mask(np.maximum(top - 23, 0))) != 0).sum())
            acc = tx._pair_v(x0, s0, x1, s1, acc)
            part_max = np.maximum(part_max, g.f32_binade(acc))
    acc = acc.astype(np.int64)
    exact_bits = np.array([[g.to_f32(int(v < 0), abs(int(v)), -18) if v else 0 for v in row] for row in exact],
                          np.int64)
    cnt["cells"] = h * w
    cnt["cell_mismatch"] = int((acc != exact_bits).sum())
    return dict(acc=acc, m=np.maximum(prod_max, part_max), z_lane=z_lane, anchor=anchor, lost=lost,
                vanished=vanished, cnt=cnt)


def count_skips(la, lb, grids, win, k, want_mask=False):
    """grids: (h, w, windows) E_GRID; returns the skip count (and optionally the (h, w, k) mask)."""
    h = la.shape[0]
    total = 0
    mask = np.zeros((h, lb.shape[0], k), bool) if want_mask else None
    for i in range(h):
        s = la[i][None, :] + lb
        eg = np.repeat(grids[i], win, axis=-1)[:, :k]
        sk = (eg != 0) & (s < 128 * eg + g.SKIP_C)
        total += int(sk.sum())
        if want_mask:
            mask[i] = sk
    return total, mask


def tensix_grids(rep, window, W):
    m = rep["m"][..., None]
    if window == "lane":
        return grid(rep["z_lane"], m, W), 8
    if window == "lane_anchor":
        return grid(rep["anchor"], m, W), 8
    if window == "step":
        z = rep["z_lane"]
        zs = np.maximum(z[..., 0::2], z[..., 1::2])
        return grid(zs, m, W), 16
    raise ValueError(window)


def census(p: Params, a_side, b_side, k, diag=False):
    name = p.register()
    ap, bp = a_side["a_prime"], b_side["a_prime"]
    la = g.lam(name, np.array(a_side["alpha"])[:, None], a_side["clean"], np.array(a_side["l2"])[:, None])
    lb = g.lam(name, np.array(b_side["alpha"])[:, None], b_side["clean"], np.array(b_side["l2"])[:, None])
    info = {}
    if p.model == "H100":
        acc, z, m_cell = g.matmul_h100(ap, bp, policy=True)
        grids, win = grid(z, m_cell[..., None], p.W), 128
    elif p.model == "B200":
        partials, _ = g.matmul_b200(ap, bp)
        acc = partials[-1]
        h, w = ap.shape[0], bp.shape[0]
        pb = np.full((h, w), NONE, np.int64)
        for c0 in range(0, k, g.GROUP):
            pb = np.maximum(pb, g.product_binades(ap[:, None, c0:c0 + g.GROUP], bp[None, :, c0:c0 + g.GROUP]).max(-1))
        mb = np.maximum(pb, g.f32_binade(partials).max(0))
        grids, win = grid(mb, mb, p.W)[..., None], k
    else:
        rep = tensix_replay_full(ap, bp)
        acc = rep["acc"]
        grids, win = tensix_grids(rep, p.window, p.W)
        info["replay"] = rep
    skippable, mask = count_skips(la, lb, grids, win, k, want_mask=diag and p.model == "TENSIX")
    info.update(skip_mask=mask)
    if diag and p.model == "TENSIX":
        info["variants"] = {f"{wd}_W{W}": count_skips(la, lb, *tensix_grids(rep, wd, W), k)[0]
                            for wd, W in p.census_variants}
    return acc, skippable, info


# ---------------------------------------------------------------- policy (checks 1-4)

def policy(p: Params, a_side, b_side, k, diag=False):
    """golden_v4.policy with the parameter set; check 4 is skipped (reported None) without a strip."""
    name = p.register()
    h, w = a_side["clean"].shape[0], b_side["clean"].shape[0]
    checks = []
    for label, side in (("liveness (A)", a_side), ("liveness (B)", b_side)):
        dead = g.dead_count(name, side["clean"], side["l2"])
        limit = 0.015625 * side["clean"].size
        checks.append((label, dead <= limit, f"dead={dead} limit={g.fmt_f64(limit)}"))
    sig = lambda side: [p.delta * float(g.bf16_value(a)) * float(g.bf16_value(l))
                        for a, l in zip(side["alpha"], side["l2"])]
    sigma_a, sigma_b = sig(a_side), sig(b_side)
    for label, sg, rmin in (("noise floor (A)", sigma_a, 4.0), ("noise floor (B)", sigma_b, 8.0)):
        floor = p.delta * rmin
        failing = sum(s < floor for s in sg)
        checks.append((label, failing == 0, f"min_sigma={min(sg):.6f} floor={floor:.6f} failing_rows={failing}"))
    acc, skippable, cinfo = census(p, a_side, b_side, k, diag=diag)
    cap = g.budget(k, h, w)
    checks.append(("unpredictable summands", skippable <= cap, f"skippable={skippable} budget={cap}"))
    cov, cov_min = {}, None
    if p.g is not None:
        for label, side in (("noise coverage (A)", a_side), ("noise coverage (B)", b_side)):
            failing, minp, thr, prods = g.coverage_stats(name, side["clean"], side["alpha"], side["l2"], k)
            cov[label] = prods
            checks.append((label, failing == 0, f"min_product={minp} threshold={thr} failing_rows={failing}"))
            vals = [x / float(k << 32) for x in prods if x is not None]
            if None in prods:
                vals.append(0.0)
            cov_min = min(vals + ([cov_min] if cov_min is not None else []))
    first = next((n for n, ok, _ in checks if not ok), "passed")
    report = f"jackpot policy rejected ({first})" + "".join(
        f"\n  {n}: {'pass' if ok else 'fail'} {d}" for n, ok, d in checks)
    passed = all(ok for _, ok, _ in checks[:5])
    if passed and p.g is not None:
        for label in ("noise coverage (A)", "noise coverage (B)"):
            if any(x is None for x in cov[label]):
                raise g.Reject("noise coverage requires signal RMS in [4, 256)")
        passed = all(ok for _, ok, _ in checks[5:])
    return dict(passed=passed, first_fail=first, report=report, checks=checks, acc=acc, skippable=skippable,
                budget=cap, sigma_a=sigma_a, sigma_b=sigma_b, census=cinfo, cov_min=cov_min)


# ---------------------------------------------------------------- derived device constants

def derived_constants(lg2_delta):
    """public_params.rs constants that follow from lg2_delta, and check 4's AIR slot layout."""
    base = 2 * (127 + 7) + 2 + lg2_delta  # noise_coverage_row_parameters base encoding
    return dict(liveness_code_shift=(3 + lg2_delta) * 128, sigma_encoding_offset=14 + lg2_delta,
                coverage_base_encoding=base, small_noise_slot_exists=(lg2_delta < 0),
                small_noise_slot_is_hardcoded_269=(base == 269))


def small_rms_codes(g_small, lg2_delta):
    """E4M3 strip codes g_small*s for s in [4, 8) (the only rows with noise RMS < 4 when delta < 1)."""
    gs = g.f32_of_decimal(g_small)
    codes = set()
    for m in range(128):
        s = g.rational_to(g.to_f32, g.Fraction(4) + g.Fraction(4 * m, 128))
        codes.add(g.e4m3_from_f32(g.f32_mul(gs, s)))
    return sorted(codes)
