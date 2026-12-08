//! Bit-exact CPU replay of the Tensix matrix unit for Pearl V4 FP8 (E4M3) operands: MVMUL, fidelity phase 0
//! (LoFi), BF16-style SrcA/SrcB, FP32 Dst, stochastic rounding off. Literal port of LaneSumOfProducts /
//! LanePairResult in tt-isa-documentation MatrixUnitArithmetic.md (Blackhole); same functions as tensix_replay.py.
//!
//! Operand roles: cell (i, j) of C = A . B^T (A: h x k, B: w x k) is MVMUL output (i, j), so row i of A is
//! SrcB and row j of B is SrcA. For E4M3 operands the roles are interchangeable (tested exhaustively).
//!
//! Build and test: `rustc --edition 2021 --test tensix_replay.rs -o tensix_replay_test && ./tensix_replay_test`

#![allow(dead_code)]

/// An E4M3 NaN byte (0x7F or 0xFF); Pearl's quantiser saturates at 0x7E / 0xFE, so these are rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RejectedOperand(pub u8);

/// Exact BF16 bit pattern of an E4M3 byte; subnormals are normalised, +-0 keep their sign bit.
pub fn e4m3_to_bf16(byte: u8) -> Result<u16, RejectedOperand> {
    if byte & 0x7F == 0x7F {
        return Err(RejectedOperand(byte));
    }
    let (s, e, m) = ((byte >> 7) as u16, ((byte >> 3) & 0xF) as u16, (byte & 7) as u16);
    if e != 0 {
        return Ok((s << 15) | ((e + 120) << 7) | (m << 4));
    }
    if m == 0 {
        return Ok(s << 15);
    }
    let p = 15 - m.leading_zeros() as u16; // floor(log2 m)
    Ok((s << 15) | ((118 + p) << 7) | ((m - (1 << p)) << (7 - p)))
}

/// A Src datum: Sign(1), Exp(8), Man(10); zero exactly when Exp == 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Operand {
    pub sign: u32,
    pub exp: u32,
    pub man: u32,
}

impl Operand {
    pub const ZERO: Operand = Operand { sign: 0, exp: 0, man: 0 };
    pub fn zero(&self) -> bool {
        self.exp == 0
    }
}

pub fn bf16_operand(bf16: u16) -> Operand {
    let x = bf16 as u32;
    Operand { sign: x >> 15, exp: (x >> 7) & 0xFF, man: (x & 0x7F) << 3 }
}

pub fn e4m3_operand(byte: u8) -> Result<Operand, RejectedOperand> {
    Ok(bf16_operand(e4m3_to_bf16(byte)?))
}

/// Phase 0: implicit 1, mantissa bits 9..6.
pub fn srca_multiplier_bits(a: Operand) -> u32 {
    0x10 | (a.man >> 6)
}

/// Phase 0: implicit 1, mantissa bits 9..4.
pub fn srcb_multiplier_bits(b: Operand) -> u32 {
    0x40 | (b.man >> 4)
}

/// One lane of 8 products: (Exp, Sum), Sum with 10 fractional bits scaled by 2**(Exp - 127).
pub fn lane_sum_of_products(a: &[Operand], b: &[Operand]) -> (i64, i64) {
    let mut exp_sum = [0i64; 8];
    let mut max_exp_sum = 0i64;
    for i in 0..8 {
        exp_sum[i] = if a[i].zero() || b[i].zero() { 0 } else { (a[i].exp + b[i].exp) as i64 };
        max_exp_sum = max_exp_sum.max(exp_sum[i]);
    }
    let mut sum = 0i64;
    for i in 0..8 {
        let product: i64 = if a[i].zero() || b[i].zero() {
            0
        } else {
            (srca_multiplier_bits(a[i]) * srcb_multiplier_bits(b[i])) as i64
        };
        let shift = max_exp_sum - exp_sum[i];
        let aligned = if shift >= 16 { 0 } else { (((product << 1) >> shift) + 1) >> 1 };
        if a[i].sign != b[i].sign {
            sum -= aligned;
        } else {
            sum += aligned;
        }
    }
    let exp = (max_exp_sum - 127) & 0x3FF;
    if exp == 0 || exp >= 512 {
        return (0, 0);
    }
    (exp, sum)
}

/// x / 2**n rounded to nearest, ties towards positive infinity.
pub fn shift_round(x: i64, n: i64) -> i64 {
    if n == 0 {
        x
    } else if n >= 63 {
        0
    } else {
        (x + (1i64 << (n - 1))) >> n
    }
}

/// Combine two lane sums with the FP32 Dst datum; returns the new FP32 bit pattern.
pub fn lane_pair_result(r0: (i64, i64), r1: (i64, i64), dst_bits: u32) -> u32 {
    let d_sign = (dst_bits >> 31) as i64;
    let d_exp = ((dst_bits >> 23) & 0xFF) as i64;
    let d_man = (dst_bits & 0x7F_FFFF) as i64;
    let dst_zero = d_exp == 0;
    let dst_sign = if dst_zero { 0 } else { d_sign };
    let dst_man = if dst_zero { 0 } else { 0x80_0000 | d_man };

    let exp = r0.0.max(r1.0).max(d_exp);
    let mut acc = shift_round(r0.1 << 13, (exp - r0.0).min(31));
    acc += shift_round(r1.1 << 13, (exp - r1.0).min(31));
    let dst_term = shift_round(dst_man, (exp - d_exp).min(31));
    acc += if dst_sign != 0 { -dst_term } else { dst_term };

    let sign: u32 = (acc < 0) as u32;
    let mag = acc.unsigned_abs();
    if exp == 0 || mag == 0 {
        return 0;
    }
    let top = 63 - mag.leading_zeros() as i64;
    let mut result_exp = exp + top - 23;
    let normalized = mag << (28 - top);
    let mut rounded = (normalized >> 5) + ((normalized >> 4) & 1);
    if rounded >> 24 != 0 {
        rounded >>= 1;
        result_exp += 1;
    }
    let man = (rounded & 0x7F_FFFF) as u32;
    if result_exp <= 0 {
        0
    } else if result_exp >= 255 {
        (sign << 31) | (255 << 23)
    } else {
        (sign << 31) | ((result_exp as u32) << 23) | man
    }
}

/// One MVMUL output datum from 16 SrcA and 16 SrcB operands (products 0-7 in lane r0, 8-15 in r1).
pub fn mvmul_step_src(acc_bits: u32, srca: &[Operand; 16], srcb: &[Operand; 16]) -> u32 {
    let r0 = lane_sum_of_products(&srca[..8], &srcb[..8]);
    let r1 = lane_sum_of_products(&srca[8..], &srcb[8..]);
    lane_pair_result(r0, r1, acc_bits)
}

fn operands(x: &[u8]) -> Result<[Operand; 16], RejectedOperand> {
    let mut out = [Operand::ZERO; 16];
    for (o, &b) in out.iter_mut().zip(x) {
        *o = e4m3_operand(b)?;
    }
    Ok(out)
}

/// One step on E4M3 bytes: a16 (row of A) on SrcB, b16 (row of B) on SrcA.
pub fn mvmul_step(acc_bits: u32, a16: &[u8], b16: &[u8]) -> Result<u32, RejectedOperand> {
    assert!(a16.len() == 16 && b16.len() == 16);
    Ok(mvmul_step_src(acc_bits, &operands(b16)?, &operands(a16)?))
}

/// FP32 bits of one output cell: acc = +0, then one step per 16 products in order. k must be a multiple of 32.
pub fn matmul_tensix(a: &[u8], b: &[u8]) -> Result<u32, RejectedOperand> {
    assert!(a.len() == b.len() && a.len() % 32 == 0, "k must be a multiple of 32");
    let mut acc = 0u32;
    for g in (0..a.len()).step_by(16) {
        acc = mvmul_step(acc, &a[g..g + 16], &b[g..g + 16])?;
    }
    Ok(acc)
}

/// Per-product diagnostics of one step. `shift` is None for a zero product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProductDiag {
    pub shift: Option<i64>,
    pub product: i64,
    pub aligned: i64,
    pub lost: bool,
    pub vanished: bool,
}

/// Per-lane diagnostics: largest unbiased exponent sum (Ea + Eb) of a non-zero product, lane Exp and Sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneDiag {
    pub max_exp_sum: Option<i64>,
    pub exp: i64,
    pub sum: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepDiag {
    pub lanes: [LaneDiag; 2],
    pub products: [ProductDiag; 16],
    pub common_exp: i64,
    pub lane_term_lost: [bool; 2],
    pub dst_term_lost: bool,
    pub result: u32,
}

pub fn step_diagnostics(acc_bits: u32, a16: &[u8], b16: &[u8]) -> Result<StepDiag, RejectedOperand> {
    let srca = operands(b16)?;
    let srcb = operands(a16)?;
    let mut products = [ProductDiag { shift: None, product: 0, aligned: 0, lost: false, vanished: false }; 16];
    let mut lanes = [LaneDiag { max_exp_sum: None, exp: 0, sum: 0 }; 2];
    for lane in 0..2 {
        let (a, b) = (&srca[8 * lane..8 * lane + 8], &srcb[8 * lane..8 * lane + 8]);
        let es: Vec<Option<i64>> =
            (0..8).map(|i| if a[i].zero() || b[i].zero() { None } else { Some((a[i].exp + b[i].exp) as i64) }).collect();
        let mx = es.iter().flatten().max().copied();
        for i in 0..8 {
            if let (Some(e), Some(m)) = (es[i], mx) {
                let p = (srca_multiplier_bits(a[i]) * srcb_multiplier_bits(b[i])) as i64;
                let s = m - e;
                let al = if s >= 16 { 0 } else { (((p << 1) >> s) + 1) >> 1 };
                let exact = s < 16 && (al << s) == p;
                products[8 * lane + i] = ProductDiag { shift: Some(s), product: p, aligned: al, lost: !exact, vanished: al == 0 };
            }
        }
        let (exp, sum) = lane_sum_of_products(a, b);
        lanes[lane] = LaneDiag { max_exp_sum: mx.map(|m| m - 254), exp, sum };
    }
    let d_exp = ((acc_bits >> 23) & 0xFF) as i64;
    let common = lanes[0].exp.max(lanes[1].exp).max(d_exp);
    let low_bits = |x: i64, n: i64| x & ((1i64 << n.min(31)) - 1) != 0;
    let dst_man = if d_exp == 0 { 0 } else { 0x80_0000 | (acc_bits & 0x7F_FFFF) as i64 };
    Ok(StepDiag {
        lanes,
        products,
        common_exp: common,
        lane_term_lost: [low_bits(lanes[0].sum << 13, common - lanes[0].exp), low_bits(lanes[1].sum << 13, common - lanes[1].exp)],
        dst_term_lost: low_bits(dst_man, common - d_exp),
        result: mvmul_step_src(acc_bits, &srca, &srcb),
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Shared pseudo-random streams and digest (mirrors gen_vectors.py)
// ---------------------------------------------------------------------------------------------------------------

pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

pub fn byte_uniform(x: u64) -> u8 {
    let b = (x & 0xFF) as u8;
    if b & 0x7F == 0x7F { b ^ 1 } else { b }
}

pub fn byte_realistic(x: u64) -> u8 {
    let e = if x % 100 < 8 { 4 } else { 9 + (x >> 8) % 6 };
    ((((x >> 19) & 1) << 7) | (e << 3) | ((x >> 16) & 7)) as u8
}

pub fn byte_sparse(x: u64) -> u8 {
    if x % 4 == 0 {
        if (x >> 2) & 1 == 1 { 0x80 } else { 0x00 }
    } else {
        byte_uniform(x >> 8)
    }
}

pub fn random_step(rng: &mut SplitMix64) -> (u32, [u8; 16], [u8; 16]) {
    let r = rng.next();
    let r2 = rng.next();
    let acc = match r % 4 {
        0 | 1 => ((r2 & 0x807F_FFFF) | ((110 + ((r2 >> 23) & 0xFF) % 41) << 23)) as u32,
        2 => {
            let x = (r2 & 0xFFFF_FFFF) as u32;
            if x == 0 { 1 } else { x }
        }
        _ => ((r2 & 0x807F_FFFF) | ((1 + ((r2 >> 23) & 0xFF) % 254) << 23)) as u32,
    };
    let gen: fn(u64) -> u8 = match (r >> 8) % 3 {
        0 => byte_realistic,
        1 => byte_uniform,
        _ => byte_sparse,
    };
    let mut a = [0u8; 16];
    let mut b = [0u8; 16];
    for x in a.iter_mut().chain(b.iter_mut()) {
        *x = gen(rng.next());
    }
    (acc, a, b)
}

pub fn fnv1a64(words: impl IntoIterator<Item = u32>) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for w in words {
        for byte in w.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x100_0000_01B3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    const VECTORS: &str = include_str!("vectors/model_vectors.txt");
    const SENTINEL_REJECTED: u32 = 0xFFFF_FFFF;

    fn hex_bytes(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }
    fn hex32(s: &str) -> u32 {
        u32::from_str_radix(s, 16).unwrap()
    }
    fn hex64(s: &str) -> u64 {
        u64::from_str_radix(s, 16).unwrap()
    }
    fn records(kind: &str) -> Vec<Vec<&'static str>> {
        VECTORS.lines().map(|l| l.split(' ').collect::<Vec<_>>()).filter(|f| f[0] == kind).collect()
    }

    fn single_product_outputs() -> Vec<u32> {
        let mut out = Vec::with_capacity(65536);
        for a in 0..256u32 {
            for b in 0..256u32 {
                let mut av = [0u8; 32];
                let mut bv = [0u8; 32];
                av[0] = a as u8;
                bv[0] = b as u8;
                out.push(matmul_tensix(&av, &bv).unwrap_or(SENTINEL_REJECTED));
            }
        }
        out
    }

    #[test]
    fn e4m3_conversion() {
        assert_eq!(e4m3_to_bf16(0x7E), Ok(0x43E0));
        assert_eq!(e4m3_to_bf16(0xFE), Ok(0xC3E0));
        assert_eq!(e4m3_to_bf16(0x01), Ok(0x3B00));
        assert_eq!(e4m3_to_bf16(0x07), Ok(0x3C60));
        assert_eq!(e4m3_to_bf16(0x80), Ok(0x8000));
        assert_eq!(e4m3_to_bf16(0x7F), Err(RejectedOperand(0x7F)));
        assert_eq!(e4m3_to_bf16(0xFF), Err(RejectedOperand(0xFF)));
        // Every non-NaN byte converts to a BF16 value with the same f64 value.
        for b in 0..=255u8 {
            if b & 0x7F == 0x7F {
                continue;
            }
            let (e, m) = (((b >> 3) & 0xF) as i32, (b & 7) as f64);
            let mag = if e == 0 { m * 2f64.powi(-9) } else { (8.0 + m) / 8.0 * 2f64.powi(e - 7) };
            let v = if b >> 7 == 1 { -mag } else { mag };
            let bf = f32::from_bits((e4m3_to_bf16(b).unwrap() as u32) << 16) as f64;
            assert_eq!(bf, v, "byte {b:#04x}");
        }
    }

    #[test]
    fn single_products_digest_and_explicit() {
        let outs = single_product_outputs();
        let d = &records("single_digest")[0];
        assert_eq!(outs.len(), d[1].parse::<usize>().unwrap());
        assert_eq!(fnv1a64(outs.iter().copied()), hex64(d[2]));
        let explicit = records("single");
        assert_eq!(explicit.len(), 32);
        for f in explicit {
            let (a, b) = (hex_bytes(f[1])[0] as usize, hex_bytes(f[2])[0] as usize);
            assert_eq!(outs[a * 256 + b], hex32(f[3]));
        }
    }

    #[test]
    fn single_products_exact() {
        let outs = single_product_outputs();
        for a in 0..256usize {
            for b in 0..256usize {
                let o = outs[a * 256 + b];
                if a & 0x7F == 0x7F || b & 0x7F == 0x7F {
                    assert_eq!(o, SENTINEL_REJECTED);
                    continue;
                }
                let va = f32::from_bits((e4m3_to_bf16(a as u8).unwrap() as u32) << 16) as f64;
                let vb = f32::from_bits((e4m3_to_bf16(b as u8).unwrap() as u32) << 16) as f64;
                assert_eq!(f32::from_bits(o) as f64, va * vb);
                if va * vb == 0.0 {
                    assert_eq!(o, 0);
                }
            }
        }
    }

    #[test]
    fn srca_srcb_symmetry_exhaustive() {
        // 0x7F / 0xFF enter here as their literal E4M3 value 480.
        let lit = |x: u8| if x & 0x7F == 0x7F { Operand { sign: (x >> 7) as u32, exp: 135, man: 0x70 << 3 } } else { e4m3_operand(x).unwrap() };
        let mut n = 0;
        for x in 0..=255u8 {
            for y in 0..=255u8 {
                let (ox, oy) = (lit(x), lit(y));
                assert_eq!(srca_multiplier_bits(ox) * srcb_multiplier_bits(oy), srca_multiplier_bits(oy) * srcb_multiplier_bits(ox));
                let mut a = [Operand::ZERO; 16];
                let mut b = [Operand::ZERO; 16];
                a[0] = ox;
                b[0] = oy;
                assert_eq!(mvmul_step_src(0, &a, &b), mvmul_step_src(0, &b, &a));
                n += 1;
            }
        }
        assert_eq!(n, 65536);
    }

    #[test]
    fn steps_and_cells_from_vectors() {
        let mut n = 0;
        for kind in ["step", "cell"] {
            for f in records(kind) {
                let (acc, a, b, want) = (hex32(f[2]), hex_bytes(f[3]), hex_bytes(f[4]), hex32(f[5]));
                let got = if kind == "step" { mvmul_step(acc, &a, &b).unwrap() } else { matmul_tensix(&a, &b).unwrap() };
                assert_eq!(got, want, "{}", f[1]);
                if kind == "step" {
                    assert_eq!(step_diagnostics(acc, &a, &b).unwrap().result, want);
                }
                n += 1;
            }
        }
        assert!(n >= 100, "{n} vectors");
    }

    #[test]
    fn random_steps_digest() {
        let f = &records("steps_digest")[0];
        let mut rng = SplitMix64(hex64(f[1]));
        let count: usize = f[2].parse().unwrap();
        assert!(count >= 100_000);
        let outs: Vec<u32> = (0..count)
            .map(|_| {
                let (acc, a, b) = random_step(&mut rng);
                let r = mvmul_step(acc, &a, &b).unwrap();
                assert_eq!(r, mvmul_step(acc, &b, &a).unwrap());
                r
            })
            .collect();
        assert_eq!(fnv1a64(outs), hex64(f[3]));
    }

    #[test]
    fn tile_digest() {
        let f = &records("tile_digest")[0];
        let (h, w, k): (usize, usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap());
        let gen = |seed: u64, n: usize| {
            let mut rng = SplitMix64(seed);
            (0..n).map(|_| byte_realistic(rng.next())).collect::<Vec<u8>>()
        };
        let a = gen(hex64(f[4]), h * k);
        let b = gen(hex64(f[5]), w * k);
        let mut outs = Vec::with_capacity(h * w);
        for i in 0..h {
            for j in 0..w {
                outs.push(matmul_tensix(&a[i * k..(i + 1) * k], &b[j * k..(j + 1) * k]).unwrap());
            }
        }
        assert_eq!(fnv1a64(outs), hex64(f[6]));
    }

    #[test]
    fn rejected_bytes() {
        let mut a = [0x38u8; 32];
        let b = [0x38u8; 32];
        assert!(matmul_tensix(&a, &b).is_ok());
        a[17] = 0xFF;
        assert_eq!(matmul_tensix(&a, &b), Err(RejectedOperand(0xFF)));
    }

    #[test]
    fn diagnostics_lane_shift_and_loss() {
        // 32 * 1 and 1.125 * 1.125 in lane r0: shift 5, product 1296 rounds (tie) to 41 and loses bits.
        let mut a = [0u8; 16];
        let mut b = [0u8; 16];
        a[0] = 0x60;
        b[0] = 0x38;
        a[1] = 0x39;
        b[1] = 0x39;
        let d = step_diagnostics(0, &a, &b).unwrap();
        assert_eq!(d.lanes[0].max_exp_sum, Some(5));
        assert_eq!(d.lanes[1].max_exp_sum, None);
        assert_eq!(d.products[1], ProductDiag { shift: Some(5), product: 1296, aligned: 41, lost: true, vanished: false });
        assert_eq!(d.lanes[0].sum, 1065);
        assert_eq!(f32::from_bits(d.result), 33.28125);
    }
}
