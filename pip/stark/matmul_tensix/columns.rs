//! Trace columns for one Tensix row: two `MVMUL` steps of 16 products each (32 products).
//!
//! A row holds four 8-product lanes. Lanes 0 and 1 form step 0, lanes 2 and 3 form step 1.
//! Each lane rounds its products to 10 fractional bits below the lane anchor (TENSIXALIGN),
//! and each step aligns its two lane sums and the incoming FP32 accumulator to the common
//! exponent `X`, rounds each of the three terms, sums them and rounds once to FP32.
//! Step 1 reads step 0's output in the same row; step 0 reads the previous row's step 1
//! output through the `acc_in_*` copies (reset to +0 at cell starts).
//!
//! Exponent conventions: `PRODUCT_EXPONENTS = Ea + Eb + 19 in [1, 35]` (0 for a zero
//! product), lane anchor in the same frame, `X_L = anchor + 108 * live` (the PIP's lane
//! exponent, 0 for a lane without a live product), and every step exponent (`X`, `de`,
//! `out_exponent`) is an FP32 exponent field.
//!
//! The constraint labels (MT1..MT16) refer to `DESIGN.md` and `super::stark`.

use crate::v4::circuit::columns_view::columns_view;

/// Products per row: two 16-product steps, so rows, schedule and operand keys match B200.
pub const GROUP_WIDTH: usize = 32;
/// Products per `MVMUL` step.
pub const STEP_WIDTH: usize = 16;
/// Steps per row.
pub const STEPS_PER_ROW: usize = 2;
/// Products per lane.
pub const LANE_WIDTH: usize = 8;
/// Lanes per row (two per step).
pub const LANES_PER_ROW: usize = 4;
/// Attainment chain links per lane: factors 3 + 2 + 2, the eighth closes the chain (MT3).
pub const NUM_LANE_ATT_LINKS: usize = 3;

/// Per-lane anchor, liveness and census grid.
#[repr(C)]
#[derive(Clone, Copy, Eq, PartialEq, Debug, Default)]
pub struct LaneView<T: Copy> {
    /// Largest `PRODUCT_EXPONENTS` over the lane, 0 if no product is live. The TENSIXALIGN
    /// key domain gives `>=`, the MT3 chain gives attainment.
    pub anchor: T,
    /// 1 iff the lane has a live product (MT2); selects `X_L = anchor + 108`.
    pub live: T,
    /// Running products of `anchor - PRODUCT_EXPONENTS_i` (MT3).
    pub attainment: [T; NUM_LANE_ATT_LINKS],
    /// Census grid `E_GRID_L = max(M_L - 10, e(M) - 18) + 157` of this lane (MT14); lower-bounded only.
    pub grid: T,
}

/// One rounded alignment `Y = floor((2x + P) / 2P)`, `P = 2^min(n, 29)` (MT4/MT5).
/// `Y = VALUE_LO + 2^16 * VALUE_HI - 2^28`; `r' = 2x + P - 2P*Y` and `2P - 1 - r'` as limbs.
#[repr(C)]
#[derive(Clone, Copy, Eq, PartialEq, Debug, Default)]
pub struct TermView<T: Copy> {
    /// `2^min(n, 29)` from TENSIXSHIFT; its `[0, 255]` key domain proves `n >= 0`.
    pub shift_power: T,
    pub value_lo: T,
    /// High 13-bit limb of `Y + 2^28`.
    pub value_hi: T,
    pub remainder_lo: T,
    /// High 14-bit limb of `r'`.
    pub remainder_hi: T,
    pub remainder_bound_lo: T,
    /// High 14-bit limb of `2P - 1 - r'`.
    pub remainder_bound_hi: T,
}

/// The three-term add, final rounding and output of one step.
#[repr(C)]
#[derive(Clone, Copy, Eq, PartialEq, Debug, Default)]
pub struct StepView<T: Copy> {
    /// The accumulator term `W = round_half_up(D / 2^(X - de))` (MT5).
    pub acc_term: TermView<T>,
    /// `X = max(X_a, X_b, de)` (MT6).
    pub common_exponent: T,
    /// Sign, magnitude and zero flag of `V = Y_a + Y_b + (1 - 2 ds) W` (MT7).
    pub sum_sign: T,
    pub sum_abs: T,
    pub sum_is_zero: T,
    /// Bit width of `|V|`; WIDTH32 binds the two powers below (MT8).
    pub sum_width: T,
    pub truncation_power: T,
    pub lifting_power: T,
    /// 16 + 8-bit limbs of `q = floor(|V| * lift / trunc)`, in `[2^23, 2^24)` on nonzero rows.
    pub normalized_lo: T,
    pub normalized_hi: T,
    /// `|V| * lift - q * trunc`, in `[0, trunc)`.
    pub normalized_remainder: T,
    /// `[2 * remainder >= trunc]`: round half away from zero on the magnitude (MT9).
    pub round_up: T,
    /// Comparison slack proving `round_up` (MT9).
    pub round_slack: T,
    /// `[q + round_up = 2^24]` (MT10).
    pub round_carry: T,
    /// Inverse of `2^24 - q - round_up` when `round_carry = 0` (MT10).
    pub carry_slack_inverse: T,
    /// FP32 output triple; +0 is `(0, 0, 0)` (MT11).
    pub out_sign: T,
    pub out_exponent: T,
    pub out_significand: T,
}

/// View of one MatmulTensixStark trace row.
#[repr(C)]
#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub struct MatmulTensixColumnsView<T: Copy> {
    // ---- Schedule (shared MS1..MS14, same layout and semantics as B200). ----
    pub is_cell_final: T,
    pub is_padding: T,
    pub cell_step: T,
    pub cell_step_inv: T,
    pub out_row: T,
    pub out_col: T,
    pub padding_onset_inv: T,
    pub operand_index_base_a: T,
    pub operand_index_base_b: T,
    pub col_carry: T,
    pub col_carry_inv: T,

    // ---- Products (MT1). ----
    /// A-operand code, from InputQuant through the pair-packed operand channel.
    pub operand_codes_a: [T; GROUP_WIDTH],
    pub operand_codes_b: [T; GROUP_WIDTH],
    /// Signed `A_j = +/-round_half_away(P_j / 2^s_j)` (0 from `s_j >= 13`), from TENSIXALIGN.
    pub aligned_products: [T; GROUP_WIDTH],
    /// `Ea + Eb + 19 in [1, 35]`, sentinel 0 for a zero product, from TENSIXALIGN.
    pub product_exponents: [T; GROUP_WIDTH],
    /// `floor(log2 |product|) + 139` (0 for zero), from TENSIXALIGN; census input.
    pub product_binades: [T; GROUP_WIDTH],

    // ---- Lanes (MT2..MT4). ----
    pub lanes: [LaneView<T>; LANES_PER_ROW],
    /// The lane terms `Y_L = round(S_L * 2^13 / 2^(X - X_L))`, ties toward +inf (MT4).
    pub lane_terms: [TermView<T>; LANES_PER_ROW],

    // ---- Steps (MT5..MT12). ----
    /// Step 0's incoming FP32 accumulator: the previous row's step 1 output, +0 at cell start.
    pub acc_in_sign: T,
    pub acc_in_exponent: T,
    pub acc_in_significand: T,
    pub steps: [StepView<T>; STEPS_PER_ROW],

    // ---- Cell result (MT13). ----
    pub cell_result_f32_lo: T,
    pub cell_result_f32_hi: T,

    // ---- Census (MT14..MT16): Hopper constants, exact lane anchor (DESIGN.md). ----
    /// `e(M) + 139`, constant over the cell, lower-bounded by every product and step output.
    pub e_cell: T,
    pub cell_nonzero: T,
    pub lambda_a: [T; GROUP_WIDTH],
    pub lambda_b: [T; GROUP_WIDTH],
    pub skip_flag: [T; GROUP_WIDTH],
    pub cell_skips: T,
}

/// Total number of committed MatmulTensixStark columns.
pub const NUM_MATMUL_TENSIX_COLUMNS: usize = size_of::<MatmulTensixColumnsView<u8>>();

// 11 schedule + 5x32 product + 4x6 lane + 4x7 lane term + 3 acc_in + 2x24 step
// + 2 result + 2 cell census + 3x32 per-product census + 1 skip count.
const _: () = assert!(size_of::<LaneView<u8>>() == 6);
const _: () = assert!(size_of::<TermView<u8>>() == 7);
const _: () = assert!(size_of::<StepView<u8>>() == 24);
const _: () = assert!(NUM_MATMUL_TENSIX_COLUMNS == 375);

columns_view!(MatmulTensixColumnsView, NUM_MATMUL_TENSIX_COLUMNS, MATMUL_TENSIX_COL_MAP);

/// No verifier-known columns, as for B200.
pub const NUM_MATMUL_TENSIX_KNOWN_COLUMNS: usize = 0;

/// Public inputs are shared with B200 (`[ROWS_PER_CELL, W, H*W, H*K]`, `ROWS_PER_CELL = k/32`).
pub use crate::v4::circuit::matmul_b200_stark::columns::{
    HK_PUBLIC_INPUT, HW_PUBLIC_INPUT, NUM_MATMUL_PUBLIC_INPUTS, ROWS_PER_CELL_PUBLIC_INPUT, W_PUBLIC_INPUT,
};

/// Global lane index (0..4) of product `i` of a row.
pub const fn lane_of(i: usize) -> usize {
    i / LANE_WIDTH
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn col_map_is_the_identity_layout() {
        let as_array: [usize; NUM_MATMUL_TENSIX_COLUMNS] = MATMUL_TENSIX_COL_MAP.into();
        for (i, &c) in as_array.iter().enumerate() {
            assert_eq!(c, i);
        }
        assert_eq!(MATMUL_TENSIX_COL_MAP.is_cell_final, 0);
        assert_eq!(MATMUL_TENSIX_COL_MAP.col_carry_inv, 10);
        assert_eq!(MATMUL_TENSIX_COL_MAP.cell_skips, NUM_MATMUL_TENSIX_COLUMNS - 1);
    }
}
