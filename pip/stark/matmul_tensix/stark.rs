//! SKELETON: proves the Tensix (`MatMul_TENSIX`) FP8 E4M3 accumulation, two `MVMUL` steps per row.
//!
//! Normative model: `pip-9999.md`, section `MatMul_TENSIX`. Design and constraint numbering:
//! `DESIGN.md` (MT1..MT16). Everything here mirrors `matmul_b200_stark::stark`.
//!
//! # Decode and products
//!
//! A nonzero E4M3 code decodes to `(-1)^s * q * 2^(E-3)` with `q in [8, 15]`, `E in [-9, 8]`
//! (subnormals normalised). A live product is `P * 2^(T-10)` with `P = 16*qa*qb in [1024, 3600]`
//! and `T = Ea + Eb in [-18, 16]`; the AIR stores `T + 19 in [1, 35]` with sentinel 0.
//!
//! # One row, two steps
//!
//! Per lane: `A_j = round_half_away(P_j / 2^s_j)` with `s_j = anchor - (T_j + 19)`, 0 from 13,
//! served whole by TENSIXALIGN; `S_L = sum of signed A_j`. Per step: `X = max(X_a, X_b, de)`,
//! `Y_L = floor((2*S_L*2^13 + P_L) / 2*P_L)` (ties toward +inf), `W = floor((2D + P_d) / 2*P_d)`
//! on the magnitude (ties away), `V = Y_a + Y_b +/- W`, then floor-normalise `|V|` to 24 bits,
//! round half away on the magnitude, carry into the exponent: `R = X + width - 24 + carry`.
//!
//! # Status
//!
//! Arithmetic constraints MT1..MT16 are implemented; lookup-borne facts are declared in
//! `super::ctl`. The LUT tables themselves, the batch/driver integration and the policy
//! device constants are `STUB:` items (DESIGN.md, Remaining work).

use core::borrow::Borrow;
use std::marker::PhantomData;

use plonky2::field::extension::{Extendable, FieldExtension};
use plonky2::field::packed::PackedField;
use plonky2::hash::hash_types::RichField;
use plonky2::iop::ext_target::ExtensionTarget;
use plonky2::plonk::circuit_builder::CircuitBuilder;
use starky::constraint_consumer::{ConstraintConsumer, RecursiveConstraintConsumer};
use starky::evaluation_frame::{StarkEvaluationFrame, StarkFrame};
use starky::stark::Stark;

use super::columns::{
    GROUP_WIDTH, LANE_WIDTH, LANES_PER_ROW, MATMUL_TENSIX_COL_MAP, MatmulTensixColumnsView, NUM_LANE_ATT_LINKS,
    NUM_MATMUL_PUBLIC_INPUTS, NUM_MATMUL_TENSIX_COLUMNS, STEPS_PER_ROW, StepView, TermView, lane_of,
};
use crate::v4::circuit::matmul_b200_stark::stark::{MatmulScheduleView, eval_matmul_schedule_constraints};
use crate::v4::circuit::trace_padding::trace_padded_height;
use crate::v4::circuit::unpredictability::skip;
use crate::v4::circuit::utils::evaluator::Evaluator;
use crate::v4::circuit::utils::native_evaluator::NativeEvaluator;
use crate::v4::circuit::utils::symbolic_evaluator::SymbolicEvaluator;

/// `PRODUCT_EXPONENTS = Ea + Eb + 19`, so live products span `[1, 35]` and 0 is the sentinel.
pub(crate) const PRODUCT_EXPONENT_BIAS: i64 = 19;
/// `X_L = T + 127 = PRODUCT_EXPONENT + 108` for a live lane.
pub(crate) const LANE_EXPONENT_OFFSET: u64 = 108;
/// A lane shift of 13 or more rounds every product to zero (`P < 2^12`).
pub(crate) const VANISH_SHIFT: u64 = 13;
/// Lane sums enter the three-term add as `S_L * 2^13` (10 to 23 fractional bits).
pub(crate) const LANE_TERM_LIFT: u32 = 13;
/// TENSIXSHIFT cap: `|S_L * 2^13| < 2^28` and `D < 2^24`, so shifts from 29 round to 0.
pub(crate) const SHIFT_CAP: u64 = 29;
/// Offset of the term value limbs: `Y + 2^28 in [0, 2^29)`.
pub(crate) const TERM_VALUE_OFFSET: i64 = 1 << 28;
/// Census binade bias, shared with H100/B200: `binade = floor(log2 |x|) + 139`.
pub(crate) const BINADE_BIAS: u64 = 139;
/// A nonzero step output with FP32 exponent field `R` has binade `R - 127 + 139 = R + 12`.
pub(crate) const OUTPUT_BINADE_OFFSET: u64 = 12;
/// Exact lane-anchor census: `E_GRID_L = max(M_L - 10 + 157, E_CELL)` with `M_L = anchor - 19`.
pub(crate) const LANE_ANCHOR_GRID_OFFSET: u64 = 157 - 10 - PRODUCT_EXPONENT_BIAS as u64;
/// Largest finite FP32 exponent field; MT11 range-guards step outputs against it.
pub(crate) const MAX_OUT_EXPONENT: u64 = 254;
const SIG24_MIN: u64 = 1 << 23;
const SIG24_LIMIT: u64 = 1 << 24;
const OUT_WIDTH: u64 = 24;

// ==================================================================================================
// Program and native model (ported from `tensix_replay.rs`, written in the AIR's terms)
// ==================================================================================================

/// The Tensix AIR for one FP8 matmul `out[r, c] = sum_t A[r, t] * B[c, t]`.
#[derive(Clone, Debug)]
pub struct MatmulStarkTensix<F: RichField + Extendable<D>, const D: usize> {
    pub h: usize,
    pub w: usize,
    /// Inner dimension; a multiple of [`GROUP_WIDTH`] (two steps).
    pub k: usize,
    _phantom: PhantomData<F>,
}

impl<F: RichField + Extendable<D>, const D: usize> MatmulStarkTensix<F, D> {
    pub fn new(h: usize, w: usize, k: usize) -> Self {
        Self {
            h,
            w,
            k,
            _phantom: PhantomData,
        }
    }

    /// `k/32` rows per cell, as on B200 (two steps per row).
    pub fn rows_per_cell(&self) -> usize {
        self.k / GROUP_WIDTH
    }

    pub fn live_rows(&self) -> usize {
        self.h * self.w * self.rows_per_cell()
    }

    pub fn num_rows(&self) -> usize {
        trace_padded_height(self.live_rows())
    }

    pub fn public_inputs(&self) -> [F; NUM_MATMUL_PUBLIC_INPUTS] {
        [
            F::from_canonical_usize(self.rows_per_cell()),
            F::from_canonical_usize(self.w),
            F::from_canonical_usize(self.h * self.w),
            F::from_canonical_usize(self.h * self.k),
        ]
    }
}

/// E4M3 byte to `(sign, q, E)`, or `None` for `0x00`/`0x80`. `0x7F`/`0xFF` decode literally;
/// they never reach the AIR because the saturating QCAST never emits them.
pub(crate) fn decode_e4m3(code: u8) -> Option<(bool, u64, i64)> {
    let sign = code >> 7 == 1;
    let e = ((code >> 3) & 0xF) as i64;
    let m = (code & 7) as u64;
    match (e, m) {
        (0, 0) => None,
        (0, _) => {
            let p = 63 - m.leading_zeros() as i64;
            Some((sign, m << (3 - p), p - 9))
        }
        _ => Some((sign, 8 + m, e - 7)),
    }
}

fn bit_length(x: u64) -> u64 {
    (64 - x.leading_zeros()) as u64
}

/// One exact product in the AIR frame; also the TENSIXALIGN row function's decode.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TensixProduct {
    /// `16 * qa * qb`, 0 for a zero product.
    pub(crate) p: u64,
    pub(crate) sign: bool,
    /// `Ea + Eb + 19 in [1, 35]`, 0 for a zero product.
    pub(crate) exponent: u64,
    /// `floor(log2 |product|) + 139 in [121, 156]`, 0 for a zero product.
    pub(crate) binade: u64,
}

impl TensixProduct {
    pub(crate) fn new(code_a: u8, code_b: u8) -> Self {
        match (decode_e4m3(code_a), decode_e4m3(code_b)) {
            (Some((sa, qa, ea)), Some((sb, qb, eb))) => {
                let qq = qa * qb;
                let t = ea + eb;
                Self {
                    p: 16 * qq,
                    sign: sa != sb,
                    exponent: (t + PRODUCT_EXPONENT_BIAS) as u64,
                    // |product| = qq * 2^(T-6), and qq has 7 or 8 bits.
                    binade: (t + bit_length(qq) as i64 - 7 + BINADE_BIAS as i64) as u64,
                }
            }
            _ => Self::default(),
        }
    }

    /// Signed `A_j` at lane shift `shift`: magnitude rounded half up, zero from shift 13.
    pub(crate) fn aligned(&self, shift: u64) -> i64 {
        let mag = match shift {
            0 => self.p,
            s if s >= VANISH_SHIFT => 0,
            s => (self.p + (1 << (s - 1))) >> s,
        } as i64;
        if self.sign { -mag } else { mag }
    }
}

/// TENSIXALIGN row: key `(code_a, code_b, shift)`, values
/// `(A, PRODUCT_EXPONENT, code_a, code_b, BINADE)`. Shifts span `[0, 35]` (36 slots).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn tensix_align_row(code_a: u8, code_b: u8, shift: u64) -> (i64, u64, u64, u64, u64) {
    let product = TensixProduct::new(code_a, code_b);
    (
        product.aligned(shift),
        product.exponent,
        code_a as u64,
        code_b as u64,
        product.binade,
    )
}

/// Number of TENSIXALIGN slots (one per shift).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const TENSIX_ALIGN_SLOTS: u64 = 36;

/// TENSIXSHIFT row: key `d in [0, 255]`, value `2^min(d, 29)`.
pub(crate) fn tensix_shift_power(d: u64) -> u64 {
    1 << d.min(SHIFT_CAP)
}

/// One lane of 8 products after alignment.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LaneWitness {
    pub(crate) anchor: u64,
    pub(crate) live: bool,
    /// The PIP's `X_L`: `anchor + 108`, or 0 when no product is live.
    pub(crate) exponent: u64,
    pub(crate) sum: i64,
    pub(crate) aligned: [i64; LANE_WIDTH],
}

pub(crate) fn lane_witness(products: &[TensixProduct]) -> LaneWitness {
    debug_assert_eq!(products.len(), LANE_WIDTH);
    let anchor = products.iter().map(|p| p.exponent).max().unwrap_or(0);
    let live = anchor != 0;
    let mut aligned = [0i64; LANE_WIDTH];
    for (a, p) in aligned.iter_mut().zip(products) {
        if p.exponent != 0 {
            *a = p.aligned(anchor - p.exponent);
        }
    }
    LaneWitness {
        anchor,
        live,
        exponent: if live { anchor + LANE_EXPONENT_OFFSET } else { 0 },
        sum: aligned.iter().sum(),
        aligned,
    }
}

/// An FP32 value as `(sign, exponent field, 24-bit significand)`; +0 is all zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fp32Triple {
    pub(crate) sign: bool,
    pub(crate) exponent: u64,
    pub(crate) significand: u64,
}

impl Fp32Triple {
    pub(crate) const ZERO: Self = Self {
        sign: false,
        exponent: 0,
        significand: 0,
    };

    pub(crate) fn is_zero(&self) -> bool {
        self.significand == 0
    }

    pub(crate) fn to_bits(self) -> u32 {
        if self.is_zero() {
            return 0;
        }
        (((self.sign as u64) << 31) | (self.exponent << 23) | (self.significand - SIG24_MIN)) as u32
    }

    /// The PIP's Dst decode: exponent field 0 (subnormal or -0) counts as zero.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn from_bits(bits: u32) -> Self {
        let exponent = ((bits >> 23) & 0xFF) as u64;
        if exponent == 0 {
            return Self::ZERO;
        }
        Self {
            sign: bits >> 31 == 1,
            exponent,
            significand: SIG24_MIN | (bits & 0x7F_FFFF) as u64,
        }
    }
}

/// `Y = floor((2x + P) / 2P)` with `P = 2^min(shift, 29)`, and `r' = 2x + P - 2P*Y`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TermWitness {
    pub(crate) power: u64,
    pub(crate) value: i64,
    pub(crate) remainder: u64,
}

pub(crate) fn round_term(x: i64, shift: u64) -> TermWitness {
    let power = tensix_shift_power(shift) as i64;
    let numerator = 2 * x + power;
    TermWitness {
        power: power as u64,
        value: numerator.div_euclid(2 * power),
        remainder: numerator.rem_euclid(2 * power) as u64,
    }
}

/// Every witness value of one step.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StepWitness {
    pub(crate) common_exponent: u64,
    pub(crate) lane_terms: [TermWitness; 2],
    pub(crate) acc_term: TermWitness,
    pub(crate) sum: i64,
    pub(crate) width: u64,
    pub(crate) truncation_power: u64,
    pub(crate) lifting_power: u64,
    pub(crate) normalized: u64,
    pub(crate) normalized_remainder: u64,
    pub(crate) round_up: bool,
    pub(crate) round_slack: u64,
    pub(crate) round_carry: bool,
    /// `R` before the PIP's flush/overflow tests (never triggered inside a cell).
    pub(crate) unbounded_exponent: i64,
    pub(crate) out: Fp32Triple,
}

/// The PIP's `STEP` after the lanes, in the AIR's terms.
pub(crate) fn step_witness(acc: Fp32Triple, lane_a: &LaneWitness, lane_b: &LaneWitness) -> StepWitness {
    let de = acc.exponent;
    let x = lane_a.exponent.max(lane_b.exponent).max(de);
    let lane_terms = [lane_a, lane_b].map(|l| round_term(l.sum << LANE_TERM_LIFT, x - l.exponent));
    let acc_term = round_term(acc.significand as i64, x - de);
    let w = if acc.sign { -acc_term.value } else { acc_term.value };
    let sum = lane_terms[0].value + lane_terms[1].value + w;
    let mut s = StepWitness {
        common_exponent: x,
        lane_terms,
        acc_term,
        sum,
        truncation_power: 1,
        lifting_power: 1,
        ..Default::default()
    };
    if sum == 0 {
        return s;
    }
    let mag = sum.unsigned_abs();
    let width = bit_length(mag);
    let truncation_power = 1u64 << width.saturating_sub(OUT_WIDTH);
    let lifting_power = 1u64 << OUT_WIDTH.saturating_sub(width);
    let normalized = mag * lifting_power / truncation_power;
    let normalized_remainder = mag * lifting_power - normalized * truncation_power;
    let round_up = 2 * normalized_remainder >= truncation_power;
    let round_slack = if round_up {
        2 * normalized_remainder - truncation_power
    } else {
        truncation_power - 1 - 2 * normalized_remainder
    };
    let rounded = normalized + round_up as u64;
    let round_carry = rounded == SIG24_LIMIT;
    let unbounded_exponent = x as i64 + width as i64 - OUT_WIDTH as i64 + round_carry as i64;
    s.width = width;
    s.truncation_power = truncation_power;
    s.lifting_power = lifting_power;
    s.normalized = normalized;
    s.normalized_remainder = normalized_remainder;
    s.round_up = round_up;
    s.round_slack = round_slack;
    s.round_carry = round_carry;
    s.unbounded_exponent = unbounded_exponent;
    s.out = Fp32Triple {
        sign: sum < 0,
        exponent: unbounded_exponent.clamp(0, MAX_OUT_EXPONENT as i64) as u64,
        significand: rounded - round_carry as u64 * SIG24_MIN,
    };
    s
}

/// The PIP's `STEP` on bit patterns, including its flush/overflow tests (native reference).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn step_bits(acc_bits: u32, a16: &[u8], b16: &[u8]) -> u32 {
    let products: Vec<TensixProduct> = a16.iter().zip(b16).map(|(&a, &b)| TensixProduct::new(a, b)).collect();
    let lanes = [lane_witness(&products[..LANE_WIDTH]), lane_witness(&products[LANE_WIDTH..])];
    let s = step_witness(Fp32Triple::from_bits(acc_bits), &lanes[0], &lanes[1]);
    if s.sum == 0 || s.unbounded_exponent <= 0 {
        0
    } else if s.unbounded_exponent >= 255 {
        ((s.sum < 0) as u32) << 31 | 0x7F80_0000
    } else {
        s.out.to_bits()
    }
}

/// The PIP's `CELL` (native reference).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn cell_bits(a: &[u8], b: &[u8]) -> u32 {
    assert!(a.len() == b.len() && a.len().is_multiple_of(GROUP_WIDTH));
    (0..a.len())
        .step_by(16)
        .fold(0u32, |acc, g| step_bits(acc, &a[g..g + 16], &b[g..g + 16]))
}

fn fill_term<F: RichField>(view: &mut TermView<F>, t: &TermWitness) {
    let value = (t.value + TERM_VALUE_OFFSET) as u64;
    debug_assert!(value < 1 << 29, "term value out of its limb range");
    let bound = 2 * t.power - 1 - t.remainder;
    view.shift_power = F::from_canonical_u64(t.power);
    view.value_lo = F::from_canonical_u64(value & 0xFFFF);
    view.value_hi = F::from_canonical_u64(value >> 16);
    view.remainder_lo = F::from_canonical_u64(t.remainder & 0xFFFF);
    view.remainder_hi = F::from_canonical_u64(t.remainder >> 16);
    view.remainder_bound_lo = F::from_canonical_u64(bound & 0xFFFF);
    view.remainder_bound_hi = F::from_canonical_u64(bound >> 16);
}

fn fill_step<F: RichField>(view: &mut StepView<F>, s: &StepWitness) {
    fill_term(&mut view.acc_term, &s.acc_term);
    view.common_exponent = F::from_canonical_u64(s.common_exponent);
    view.sum_sign = F::from_bool(s.sum < 0);
    view.sum_abs = F::from_canonical_u64(s.sum.unsigned_abs());
    view.sum_is_zero = F::from_bool(s.sum == 0);
    view.sum_width = F::from_canonical_u64(s.width);
    view.truncation_power = F::from_canonical_u64(s.truncation_power);
    view.lifting_power = F::from_canonical_u64(s.lifting_power);
    view.normalized_lo = F::from_canonical_u64(s.normalized & 0xFFFF);
    view.normalized_hi = F::from_canonical_u64(s.normalized >> 16);
    view.normalized_remainder = F::from_canonical_u64(s.normalized_remainder);
    view.round_up = F::from_bool(s.round_up);
    view.round_slack = F::from_canonical_u64(s.round_slack);
    view.round_carry = F::from_bool(s.round_carry);
    if !s.round_carry {
        view.carry_slack_inverse = F::from_canonical_u64(SIG24_LIMIT - s.normalized - s.round_up as u64).inverse();
    }
    view.out_sign = F::from_bool(s.out.sign);
    view.out_exponent = F::from_canonical_u64(s.out.exponent);
    view.out_significand = F::from_canonical_u64(s.out.significand);
}

fn signed<F: RichField>(v: i64) -> F {
    if v < 0 {
        -F::from_canonical_u64(v.unsigned_abs())
    } else {
        F::from_canonical_u64(v as u64)
    }
}

/// Fills the arithmetic columns of one row from its 32 code pairs and incoming accumulator;
/// returns the row's output accumulator, the lane anchors and the max binade.
fn fill_row_arithmetic<F: RichField>(
    row: &mut MatmulTensixColumnsView<F>,
    codes_a: &[u8],
    codes_b: &[u8],
    acc_in: Fp32Triple,
) -> (Fp32Triple, [u64; LANES_PER_ROW], u64) {
    let mut products = [TensixProduct::default(); GROUP_WIDTH];
    let mut row_binade = 0u64;
    for i in 0..GROUP_WIDTH {
        products[i] = TensixProduct::new(codes_a[i], codes_b[i]);
        row.operand_codes_a[i] = F::from_canonical_u8(codes_a[i]);
        row.operand_codes_b[i] = F::from_canonical_u8(codes_b[i]);
        row.product_exponents[i] = F::from_canonical_u64(products[i].exponent);
        row.product_binades[i] = F::from_canonical_u64(products[i].binade);
        row_binade = row_binade.max(products[i].binade);
    }
    let lanes: [LaneWitness; LANES_PER_ROW] =
        core::array::from_fn(|l| lane_witness(&products[l * LANE_WIDTH..(l + 1) * LANE_WIDTH]));
    for (l, lane) in lanes.iter().enumerate() {
        let view = &mut row.lanes[l];
        view.anchor = F::from_canonical_u64(lane.anchor);
        view.live = F::from_bool(lane.live);
        let factor = |j: usize| F::from_canonical_u64(lane.anchor) - row.product_exponents[l * LANE_WIDTH + j];
        let mut link = factor(0) * factor(1) * factor(2);
        view.attainment[0] = link;
        for n in 1..NUM_LANE_ATT_LINKS {
            link *= factor(2 * n + 1) * factor(2 * n + 2);
            view.attainment[n] = link;
        }
        for j in 0..LANE_WIDTH {
            row.aligned_products[l * LANE_WIDTH + j] = signed(lane.aligned[j]);
        }
    }
    row.acc_in_sign = F::from_bool(acc_in.sign);
    row.acc_in_exponent = F::from_canonical_u64(acc_in.exponent);
    row.acc_in_significand = F::from_canonical_u64(acc_in.significand);
    let mut acc = acc_in;
    for s in 0..STEPS_PER_ROW {
        let step = step_witness(acc, &lanes[2 * s], &lanes[2 * s + 1]);
        debug_assert!(
            step.sum == 0 || (1..=MAX_OUT_EXPONENT as i64).contains(&step.unbounded_exponent),
            "flush/overflow is unreachable inside a cell"
        );
        fill_term(&mut row.lane_terms[2 * s], &step.lane_terms[0]);
        fill_term(&mut row.lane_terms[2 * s + 1], &step.lane_terms[1]);
        fill_step(&mut row.steps[s], &step);
        if !step.out.is_zero() {
            row_binade = row_binade.max(step.out.exponent + OUTPUT_BINADE_OFFSET);
        }
        acc = step.out;
    }
    (acc, lanes.map(|l| l.anchor), row_binade)
}

impl<F: RichField + Extendable<D>, const D: usize> MatmulStarkTensix<F, D> {
    /// Trace and public inputs: `a_codes` row-major `h x k`, `b_codes` row-major `w x k`, the
    /// lambdas aligned with them (InputQuant's summand scores).
    pub fn generate_trace(
        &self,
        a_codes: &[u8],
        b_codes: &[u8],
        a_lambdas: &[u64],
        b_lambdas: &[u64],
    ) -> (Vec<[F; NUM_MATMUL_TENSIX_COLUMNS]>, [F; NUM_MATMUL_PUBLIC_INPUTS]) {
        let (h, w, k) = (self.h, self.w, self.k);
        assert_eq!(a_codes.len(), h * k);
        assert_eq!(b_codes.len(), w * k);
        assert_eq!(a_lambdas.len(), h * k);
        assert_eq!(b_lambdas.len(), w * k);
        assert_eq!(k % GROUP_WIDTH, 0, "k must be a multiple of 32");
        let rows_per_cell = self.rows_per_cell();
        let live = self.live_rows();
        let map = MATMUL_TENSIX_COL_MAP;
        let mut rows = vec![[F::ZERO; NUM_MATMUL_TENSIX_COLUMNS]; self.num_rows()];

        use plonky2_maybe_rayon::{IndexedParallelIterator, MaybeParChunksMut, ParallelIterator};
        rows[..live]
            .par_chunks_mut(rows_per_cell)
            .enumerate()
            .for_each(|(cell, chunk)| {
                let (r, c) = (cell / w, cell % w);
                let mut acc = Fp32Triple::ZERO;
                let mut e_cell = 0u64;
                let mut lane_anchors = vec![[0u64; LANES_PER_ROW]; rows_per_cell];
                for (j, slot) in chunk.iter_mut().enumerate() {
                    let base_a = r * k + j * GROUP_WIDTH;
                    let base_b = c * k + j * GROUP_WIDTH;
                    let mut row = MatmulTensixColumnsView::<F>::default();
                    let (out, lanes, row_binade) = fill_row_arithmetic(
                        &mut row,
                        &a_codes[base_a..base_a + GROUP_WIDTH],
                        &b_codes[base_b..base_b + GROUP_WIDTH],
                        acc,
                    );
                    lane_anchors[j] = lanes;
                    e_cell = e_cell.max(row_binade);
                    for i in 0..GROUP_WIDTH {
                        row.lambda_a[i] = F::from_canonical_u64(a_lambdas[base_a + i]);
                        row.lambda_b[i] = F::from_canonical_u64(b_lambdas[base_b + i]);
                    }
                    if j == rows_per_cell - 1 {
                        let bits = out.to_bits() as u64;
                        row.cell_result_f32_lo = F::from_canonical_u64(bits & 0xFFFF);
                        row.cell_result_f32_hi = F::from_canonical_u64(bits >> 16);
                    }
                    let s = MatmulScheduleView::<F>::at(cell * rows_per_cell + j, rows_per_cell, w, h * w);
                    write_schedule(&mut row, &s);
                    acc = out;
                    *slot = row.into();
                }
                // Census post-pass: E_CELL needs the whole cell; an empty lane (anchor 0) uses E_CELL.
                let mut cell_skips = 0u64;
                for (j, row) in chunk.iter_mut().enumerate() {
                    row[map.e_cell] = F::from_canonical_u64(e_cell);
                    row[map.cell_nonzero] = F::from_bool(e_cell != 0);
                    let grids: [u64; LANES_PER_ROW] = core::array::from_fn(|l| match (e_cell, lane_anchors[j][l]) {
                        (0, _) => 0,
                        (_, 0) => e_cell,
                        (_, anchor) => (anchor + LANE_ANCHOR_GRID_OFFSET).max(e_cell),
                    });
                    for (l, &g) in grids.iter().enumerate() {
                        row[map.lanes[l].grid] = F::from_canonical_u64(g);
                    }
                    for i in 0..GROUP_WIDTH {
                        let skipped = skip(
                            a_lambdas[r * k + j * GROUP_WIDTH + i],
                            b_lambdas[c * k + j * GROUP_WIDTH + i],
                            grids[lane_of(i)],
                        );
                        row[map.skip_flag[i]] = F::from_bool(skipped);
                        cell_skips += skipped as u64;
                    }
                    row[map.cell_skips] = F::from_canonical_u64(cell_skips);
                }
            });

        // Phantom cells: single-row, zero products, +0 accumulator.
        let zero_codes = [0u8; GROUP_WIDTH];
        rows[live..].par_chunks_mut(1).enumerate().for_each(|(t, chunk)| {
            let mut row = MatmulTensixColumnsView::<F>::default();
            fill_row_arithmetic(&mut row, &zero_codes, &zero_codes, Fp32Triple::ZERO);
            let s = MatmulScheduleView::<F>::at(live + t, rows_per_cell, w, h * w);
            write_schedule(&mut row, &s);
            chunk[0] = row.into();
        });

        (rows, self.public_inputs())
    }
}

fn write_schedule<F: RichField>(row: &mut MatmulTensixColumnsView<F>, s: &MatmulScheduleView<F>) {
    row.is_cell_final = s.is_cell_final;
    row.is_padding = s.is_padding;
    row.cell_step = s.cell_step;
    row.cell_step_inv = s.cell_step_inv;
    row.out_row = s.out_row;
    row.out_col = s.out_col;
    row.padding_onset_inv = s.padding_onset_inv;
    row.operand_index_base_a = s.operand_index_base_a;
    row.operand_index_base_b = s.operand_index_base_b;
    row.col_carry = s.col_carry;
    row.col_carry_inv = s.col_carry_inv;
}

fn schedule_view<V: Copy>(v: &MatmulTensixColumnsView<V>) -> MatmulScheduleView<V> {
    MatmulScheduleView {
        is_cell_final: v.is_cell_final,
        is_padding: v.is_padding,
        cell_step: v.cell_step,
        cell_step_inv: v.cell_step_inv,
        out_row: v.out_row,
        out_col: v.out_col,
        padding_onset_inv: v.padding_onset_inv,
        operand_index_base_a: v.operand_index_base_a,
        operand_index_base_b: v.operand_index_base_b,
        col_carry: v.col_carry,
        col_carry_inv: v.col_carry_inv,
    }
}

// ==================================================================================================
// Constraints
// ==================================================================================================

/// `1 - 2*bit`.
fn double_complement<V: Copy, S: Copy, E: Evaluator<V, S>>(eval: &mut E, one: V, bit: V) -> V {
    let twice = eval.add(bit, bit);
    eval.sub(one, twice)
}

fn limbs<V: Copy, S: Copy, E: Evaluator<V, S>>(eval: &mut E, lo: V, hi: V) -> V {
    let shift = eval.u64(1 << 16);
    eval.mad(hi, shift, lo)
}

/// `Y` of a term (affine in its limbs).
fn term_value<V: Copy, S: Copy, E: Evaluator<V, S>>(eval: &mut E, t: &TermView<V>) -> V {
    let raw = limbs(eval, t.value_lo, t.value_hi);
    let offset = eval.u64(TERM_VALUE_OFFSET as u64);
    eval.sub(raw, offset)
}

/// MT4/MT5 identity: `2x + P = 2P*Y + r'` and `r' + bound + 1 = 2P` (degrees 2 and 1).
fn eval_term<V: Copy, S: Copy, E: Evaluator<V, S>>(eval: &mut E, t: &TermView<V>, x: V) {
    let one = eval.i32(1);
    let y = term_value(eval, t);
    let r = limbs(eval, t.remainder_lo, t.remainder_hi);
    let bound = limbs(eval, t.remainder_bound_lo, t.remainder_bound_hi);
    let two_p = eval.add(t.shift_power, t.shift_power);
    let two_x = eval.add(x, x);
    let lhs = eval.add(two_x, t.shift_power);
    let rhs = eval.mad(two_p, y, r);
    eval.constraint_eq(lhs, rhs);
    let sum = eval.add(r, bound);
    let sum = eval.add(sum, one);
    eval.constraint_eq(sum, two_p);
}

/// `X_L = anchor + 108 * live` (affine).
fn lane_exponent<V: Copy, S: Copy, E: Evaluator<V, S>>(eval: &mut E, v: &MatmulTensixColumnsView<V>, l: usize) -> V {
    let offset = eval.u64(LANE_EXPONENT_OFFSET);
    eval.mad(v.lanes[l].live, offset, v.lanes[l].anchor)
}

/// Every arithmetic constraint of the Tensix AIR. Lookup-borne facts are in `super::ctl`.
pub(crate) fn eval_matmul_tensix_constraints<V, S, E>(
    vars: &StarkFrame<V, S, NUM_MATMUL_TENSIX_COLUMNS, NUM_MATMUL_PUBLIC_INPUTS>,
    eval: &mut E,
) where
    V: Copy + Default,
    S: Copy + Default,
    E: Evaluator<V, S>,
{
    let lv: &[V; NUM_MATMUL_TENSIX_COLUMNS] = vars.get_local_values().try_into().unwrap();
    let lv: &MatmulTensixColumnsView<V> = lv.borrow();
    let nv: &[V; NUM_MATMUL_TENSIX_COLUMNS] = vars.get_next_values().try_into().unwrap();
    let nv: &MatmulTensixColumnsView<V> = nv.borrow();

    // ---- MT0 — the shared schedule (MS1..MS14), unchanged from B200: 32 products per row. ----
    eval_matmul_schedule_constraints(
        &schedule_view(lv),
        &schedule_view(nv),
        vars.get_public_inputs().try_into().unwrap(),
        eval,
    );

    let one = eval.i32(1);
    let two = eval.i32(2);
    let not_final = eval.sub(one, lv.is_cell_final);
    let c2_23 = eval.u64(SIG24_MIN);
    let c2_24 = eval.u64(SIG24_LIMIT);
    let lift13 = eval.u64(1 << LANE_TERM_LIFT);

    // ---- MT1 — products (TENSIXALIGN x32 in ctl.rs). Padding rows read no operands: their
    // exponents are pinned to the zero sentinel, which selects A = 0 rows. ----
    for i in 0..GROUP_WIDTH {
        let c = eval.mul(lv.is_padding, lv.product_exponents[i]);
        eval.constraint(c);
    }

    for l in 0..LANES_PER_ROW {
        let lane = &lv.lanes[l];
        // ---- MT2 — liveness: live is a bit and anchor != 0 forces it; RC16(anchor - live)
        // in ctl.rs forbids live = 1 with anchor = 0. ----
        eval.constraint_bool(lane.live);
        let not_live = eval.sub(one, lane.live);
        let c = eval.mul(not_live, lane.anchor);
        eval.constraint(c);

        // ---- MT3 — anchor attainment: prod_j (anchor - E_j) = 0 (links of <= 3 factors). The
        // ">=" side is TENSIXALIGN's key domain (no negative shift slots). ----
        let factor = |eval: &mut E, j: usize| eval.sub(lane.anchor, lv.product_exponents[l * LANE_WIDTH + j]);
        let f0 = factor(eval, 0);
        let f1 = factor(eval, 1);
        let f2 = factor(eval, 2);
        let f01 = eval.mul(f0, f1);
        let c = eval.msub(f01, f2, lane.attainment[0]);
        eval.constraint(c);
        for n in 1..NUM_LANE_ATT_LINKS {
            let fa = factor(eval, 2 * n + 1);
            let fb = factor(eval, 2 * n + 2);
            let fab = eval.mul(fa, fb);
            let c = eval.msub(lane.attainment[n - 1], fab, lane.attainment[n]);
            eval.constraint(c);
        }
        let f_last = factor(eval, LANE_WIDTH - 1);
        let c = eval.mul(lane.attainment[NUM_LANE_ATT_LINKS - 1], f_last);
        eval.constraint(c);

        // ---- MT4 — lane term: x = S_L * 2^13, P = 2^min(X - X_L, 29) (TENSIXSHIFT). ----
        let lane_sum = eval.sum(&lv.aligned_products[l * LANE_WIDTH..(l + 1) * LANE_WIDTH]);
        let x = eval.mul(lane_sum, lift13);
        eval_term(eval, &lv.lane_terms[l], x);
    }

    for s in 0..STEPS_PER_ROW {
        let st = &lv.steps[s];
        let (ds, de, d) = if s == 0 {
            (lv.acc_in_sign, lv.acc_in_exponent, lv.acc_in_significand)
        } else {
            let prev = &lv.steps[0];
            (prev.out_sign, prev.out_exponent, prev.out_significand)
        };
        let x = st.common_exponent;
        let z = st.sum_is_zero;
        let not_z = eval.sub(one, z);

        // ---- MT5 — accumulator term W = round_half_up(D / 2^(X - de)) (TENSIXSHIFT). ----
        eval_term(eval, &st.acc_term, d);

        // ---- MT6 — X attains one of X_a, X_b, de (">=" from the TENSIXSHIFT key domains). ----
        let xa = lane_exponent(eval, lv, 2 * s);
        let xb = lane_exponent(eval, lv, 2 * s + 1);
        let ga = eval.sub(x, xa);
        let gb = eval.sub(x, xb);
        let gd = eval.sub(x, de);
        let gab = eval.mul(ga, gb);
        let c = eval.mul(gab, gd);
        eval.constraint(c);

        // ---- MT7 — V = Y_a + Y_b + (1 - 2ds) W; |V|, sign, zero flag. ----
        let ya = term_value(eval, &lv.lane_terms[2 * s]);
        let yb = term_value(eval, &lv.lane_terms[2 * s + 1]);
        let w = term_value(eval, &st.acc_term);
        let ds_factor = double_complement(eval, one, ds);
        let w_signed = eval.mul(ds_factor, w);
        let v = eval.add(ya, yb);
        let v = eval.add(v, w_signed);
        let sign_factor = double_complement(eval, one, st.sum_sign);
        let recovered = eval.mul(sign_factor, v);
        eval.constraint_eq(st.sum_abs, recovered);
        eval.constraint_bool(st.sum_sign);
        eval.constraint_bool(z);
        let c = eval.mul(z, st.sum_abs);
        eval.constraint(c);
        let c = eval.mul(z, st.sum_sign);
        eval.constraint(c);

        // ---- MT8 — floor normalisation |V| * lift = q * trunc + rem (WIDTH32, limb RCs). ----
        let q = limbs(eval, st.normalized_lo, st.normalized_hi);
        let lifted = eval.mul(st.sum_abs, st.lifting_power);
        let truncated = eval.mad(q, st.truncation_power, st.normalized_remainder);
        eval.constraint_eq_if(not_z, lifted, truncated);

        // ---- MT9 — round half away on the magnitude: round_up = [2 rem >= trunc]. ----
        eval.constraint_bool(st.round_up);
        let c = eval.mul(z, st.round_up);
        eval.constraint(c);
        let twice_rem = eval.mul(two, st.normalized_remainder);
        let rem_gap = eval.sub(twice_rem, st.truncation_power);
        // slack = (2ru - 1)(2rem - trunc) + ru - 1: `2rem - trunc` if up, else `trunc - 1 - 2rem`.
        let up_sign = double_complement(eval, one, st.round_up);
        let gap = eval.mul(up_sign, rem_gap);
        let slack = eval.sub(st.round_up, gap);
        let slack = eval.sub(slack, one);
        eval.constraint_eq_if(not_z, st.round_slack, slack);

        // ---- MT10 — carry: round_carry = [q + round_up = 2^24]. ----
        eval.constraint_bool(st.round_carry);
        let c = eval.mul(z, st.round_carry);
        eval.constraint(c);
        let rounded = eval.add(q, st.round_up);
        let carry_gap = eval.sub(c2_24, rounded);
        let c = eval.mul(st.round_carry, carry_gap);
        eval.constraint(c);
        let not_carry = eval.sub(one, st.round_carry);
        let witnessed = eval.mul(carry_gap, st.carry_slack_inverse);
        let witnessed = eval.sub(witnessed, one);
        let c = eval.mul(not_carry, witnessed);
        eval.constraint(c);

        // ---- MT11 — output mux; the zero path is +0. ----
        let twenty_four = eval.i32(24);
        let exp = eval.add(x, st.sum_width);
        let exp = eval.sub(exp, twenty_four);
        let exp = eval.add(exp, st.round_carry);
        eval.constraint_eq_if(not_z, st.out_exponent, exp);
        let carry_sig = eval.mul(st.round_carry, c2_23);
        let sig = eval.sub(rounded, carry_sig);
        eval.constraint_eq_if(not_z, st.out_significand, sig);
        eval.constraint_eq_if(not_z, st.out_sign, st.sum_sign);
        for value in [st.out_exponent, st.out_significand, st.out_sign] {
            let c = eval.mul(z, value);
            eval.constraint(c);
        }
    }

    // ---- MT12 — accumulator chaining: step 1 reads step 0 in-row (above); the next row's
    // step 0 reads this row's step 1 unless this row is cell-final. ----
    let last = &lv.steps[STEPS_PER_ROW - 1];
    for (next, out) in [
        (nv.acc_in_sign, last.out_sign),
        (nv.acc_in_exponent, last.out_exponent),
        (nv.acc_in_significand, last.out_significand),
    ] {
        let kept = eval.mul(not_final, out);
        eval.constraint_eq(next, kept);
    }
    for first in [lv.acc_in_sign, lv.acc_in_exponent, lv.acc_in_significand] {
        eval.constraint_first_row(first);
    }

    // ---- MT13 — FP32 encode of the cell result at cell-final rows. ----
    let word = limbs(eval, lv.cell_result_f32_lo, lv.cell_result_f32_hi);
    let c2_31 = eval.u64(1 << 31);
    let sign_term = eval.mul(last.out_sign, c2_31);
    let exp_term = eval.mul(last.out_exponent, c2_23);
    let not_z_last = eval.sub(one, last.sum_is_zero);
    let implicit = eval.mul(not_z_last, c2_23);
    let encode = eval.sub(word, sign_term);
    let encode = eval.sub(encode, exp_term);
    let encode = eval.sub(encode, last.out_significand);
    let encode = eval.add(encode, implicit);
    let c = eval.mul(lv.is_cell_final, encode);
    eval.constraint(c);

    // ---- MT14 — census anchors (exact lane anchor): E_CELL constant over the cell; the
    // zero flag pins E_CELL and every lane grid. Bounds are lookups in ctl.rs. ----
    let e_cell_step = eval.sub(nv.e_cell, lv.e_cell);
    let c = eval.mul(not_final, e_cell_step);
    eval.constraint(c);
    let nz = lv.cell_nonzero;
    eval.constraint_bool(nz);
    let not_nz = eval.sub(one, nz);
    let c = eval.mul(not_nz, lv.e_cell);
    eval.constraint(c);
    for l in 0..LANES_PER_ROW {
        let c = eval.mul(not_nz, lv.lanes[l].grid);
        eval.constraint(c);
    }

    // ---- MT15 — skip flags: boolean, 0 on padding and zero cells; non-skip certificates
    // against the lane's grid are lookups in ctl.rs. ----
    for i in 0..GROUP_WIDTH {
        eval.constraint_bool(lv.skip_flag[i]);
        let c = eval.mul(lv.is_padding, lv.skip_flag[i]);
        eval.constraint(c);
        let c = eval.mul(not_nz, lv.skip_flag[i]);
        eval.constraint(c);
    }

    // ---- MT16 — in-cell skip count (as B200 MB16). ----
    let flags_sum = eval.sum(&lv.skip_flag);
    let anchor = eval.sub(lv.cell_skips, flags_sum);
    eval.constraint_first_row(anchor);
    let flags_sum_next = eval.sum(&nv.skip_flag);
    let reset_diff = eval.sub(nv.cell_skips, flags_sum_next);
    let c = eval.mul(lv.is_cell_final, reset_diff);
    eval.constraint(c);
    let kept = eval.add(lv.cell_skips, flags_sum_next);
    let step_diff = eval.sub(nv.cell_skips, kept);
    let c = eval.mul(not_final, step_diff);
    eval.constraint(c);
}

// ==================================================================================================
// Stark impl
// ==================================================================================================

impl<F: RichField + Extendable<D>, const D: usize> Stark<F, D> for MatmulStarkTensix<F, D> {
    type EvaluationFrame<FE, P, const D2: usize>
        = StarkFrame<P, P::Scalar, NUM_MATMUL_TENSIX_COLUMNS, NUM_MATMUL_PUBLIC_INPUTS>
    where
        FE: FieldExtension<D2, BaseField = F>,
        P: PackedField<Scalar = FE>;

    type EvaluationFrameTarget =
        StarkFrame<ExtensionTarget<D>, ExtensionTarget<D>, NUM_MATMUL_TENSIX_COLUMNS, NUM_MATMUL_PUBLIC_INPUTS>;

    fn eval_packed_generic<FE, P, const D2: usize>(
        &self,
        vars: &Self::EvaluationFrame<FE, P, D2>,
        yield_constr: &mut ConstraintConsumer<P>,
    ) where
        FE: FieldExtension<D2, BaseField = F>,
        P: PackedField<Scalar = FE>,
    {
        let mut evaluator = NativeEvaluator::new(yield_constr);
        eval_matmul_tensix_constraints(vars, &mut evaluator);
    }

    fn eval_ext_circuit(
        &self,
        builder: &mut CircuitBuilder<F, D>,
        vars: &Self::EvaluationFrameTarget,
        yield_constr: &mut RecursiveConstraintConsumer<F, D>,
    ) {
        let mut evaluator = SymbolicEvaluator::new(builder, yield_constr);
        eval_matmul_tensix_constraints(vars, &mut evaluator);
    }

    fn constraint_degree(&self) -> usize {
        3
    }

    // STUB: party to the operand-code, cell-result and LUT channels once `circuit::ctl` has a
    // TENSIX arm (DESIGN.md, Remaining work).
    fn requires_ctls(&self) -> bool {
        true
    }
}
