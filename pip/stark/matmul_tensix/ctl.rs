//! Lookup and cross-table channels for the Tensix matmul AIR.
//!
//! The operand-code and cell-result halves are B200's with this AIR's column map (32 products
//! per row, same keys and multiplicities). The LUT inventory uses [`TensixLut`] because the two
//! new tables do not exist in `luts::LutTable` yet.
//! STUB: once `LutTable::{TensixAlign, TensixShift}` exist, replace [`TensixLutLookup`] by
//! `LutLookup` and register this inventory in `circuit::ctl::lut_inventories` (DESIGN.md).

use plonky2::field::types::Field;
use starky::cross_table_lookup::TableWithColumns;
use starky::lookup::{Column, Filter};

use super::columns::{
    GROUP_WIDTH, LANE_WIDTH, LANES_PER_ROW, MATMUL_TENSIX_COL_MAP, STEPS_PER_ROW, TermView, W_PUBLIC_INPUT, lane_of,
};
use super::stark::{LANE_ANCHOR_GRID_OFFSET, LANE_EXPONENT_OFFSET, MAX_OUT_EXPONENT, OUTPUT_BINADE_OFFSET};
use crate::v4::circuit::ctl::Table;
use crate::v4::circuit::luts::LutTable;
use crate::v4::circuit::unpredictability::SKIP_THRESHOLD_OFFSET;

/// The LUT a Tensix lookup targets: an existing committed table or one of the two new ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensixLut {
    Shared(LutTable),
    /// New: key `code_a + 2^8 code_b + 2^16 s`, `s in [0, 35]` (36 slots of 2^16), values
    /// `(A, PRODUCT_EXPONENT, code_a, code_b, BINADE)`; row function `stark::tensix_align_row`.
    TensixAlign,
    /// New: key `d in [0, 255]`, value `2^min(d, 29)`; row function `stark::tensix_shift_power`.
    TensixShift,
}

/// Mirror of `luts::ctl::LutLookup` over [`TensixLut`].
#[derive(Clone, Debug)]
pub struct TensixLutLookup<F: Field> {
    pub table: TensixLut,
    pub keys: Vec<Column<F>>,
    pub values: Vec<Column<F>>,
    pub filter: Filter<F>,
}

impl<F: Field> TensixLutLookup<F> {
    fn rc16(key: Column<F>) -> Self {
        Self::rc16_filtered(key, Filter::default())
    }

    fn rc16_filtered(key: Column<F>, filter: Filter<F>) -> Self {
        Self {
            table: TensixLut::Shared(LutTable::Range16),
            keys: vec![key],
            values: vec![],
            filter,
        }
    }
}

/// Looking side of the operand-code channel: as B200 (16 pair instances per side, key
/// `BASE + CELL_STEP*32 + 2i`, filter `1 - IS_PADDING`).
pub fn ctl_operand_codes_looking_matmul_tensix<F: Field>() -> Vec<TableWithColumns<F>> {
    let m = &MATMUL_TENSIX_COL_MAP;
    let byte_shift = F::from_canonical_u64(1 << 8);
    let group_f = F::from_canonical_usize(GROUP_WIDTH);
    let not_padding = || Column::linear_combination_with_constant([(m.is_padding, -F::ONE)], F::ONE);
    [
        (m.operand_index_base_a, &m.operand_codes_a, &m.lambda_a),
        (m.operand_index_base_b, &m.operand_codes_b, &m.lambda_b),
    ]
    .into_iter()
    .flat_map(|(base, codes, lambdas)| {
        (0..GROUP_WIDTH / 2).map(move |i| {
            TableWithColumns::new(
                Table::Matmul.into(),
                vec![
                    Column::linear_combination_with_constant(
                        [(base, F::ONE), (m.cell_step, group_f)],
                        F::from_canonical_usize(2 * i),
                    ),
                    Column::linear_combination([(codes[2 * i], F::ONE), (codes[2 * i + 1], byte_shift)]),
                    Column::single(lambdas[2 * i]),
                    Column::single(lambdas[2 * i + 1]),
                ],
                Filter::from_column(not_padding()),
            )
        })
    })
    .collect()
}

/// Looked side of the cell-result channel: as B200.
pub fn ctl_cell_results_looked_matmul_tensix<F: Field>() -> TableWithColumns<F> {
    let m = &MATMUL_TENSIX_COL_MAP;
    TableWithColumns::new(
        Table::Matmul.into(),
        vec![
            Column::single_times_public_input_plus_single(m.out_row, W_PUBLIC_INPUT, m.out_col),
            Column::single(m.cell_result_f32_lo),
            Column::single(m.cell_result_f32_hi),
            Column::single(m.cell_skips),
        ],
        Filter::new(
            vec![(
                Column::single(m.is_cell_final),
                Column::linear_combination_with_constant([(m.is_padding, -F::ONE)], F::ONE),
            )],
            vec![],
        ),
    )
}

/// The term limbs (MT4/MT5): `Y + 2^28 < 2^29`, `r' < 2^30`, `2P - 1 - r' < 2^30`. High limbs are
/// scaled into RC16 (13 and 14 bits), as B200 does for its 10-bit carry limbs.
fn term_range_checks<F: Field>(t: &TermView<usize>, out: &mut Vec<TensixLutLookup<F>>) {
    let scale = |bits: u64| F::from_canonical_u64(1 << (16 - bits));
    out.push(TensixLutLookup::rc16(Column::single(t.value_lo)));
    out.push(TensixLutLookup::rc16(Column::linear_combination([(t.value_hi, scale(13))])));
    out.push(TensixLutLookup::rc16(Column::single(t.remainder_lo)));
    out.push(TensixLutLookup::rc16(Column::linear_combination([(
        t.remainder_hi,
        scale(14),
    )])));
    out.push(TensixLutLookup::rc16(Column::single(t.remainder_bound_lo)));
    out.push(TensixLutLookup::rc16(Column::linear_combination([(
        t.remainder_bound_hi,
        scale(14),
    )])));
}

/// The per-row LUT inventory: TENSIXALIGN x32, TENSIXSHIFT x6, WIDTH32 x2, BYTES2 x16 and
/// RC16 x98 (154 instances). Program-independent.
pub fn matmul_tensix_lut_lookups<F: Field>() -> Vec<TensixLutLookup<F>> {
    let m = &MATMUL_TENSIX_COL_MAP;
    let one = F::ONE;
    let neg = -F::ONE;
    let mut lookups = Vec::new();

    // ---- MT1: TENSIXALIGN x32 — key domain s >= 0 is the "anchor >= E_j" half of MT3. ----
    let byte_shift = F::from_canonical_u64(1 << 8);
    let slot_shift = F::from_canonical_u64(1 << 16);
    for i in 0..GROUP_WIDTH {
        let lane = &m.lanes[lane_of(i)];
        lookups.push(TensixLutLookup {
            table: TensixLut::TensixAlign,
            keys: vec![Column::linear_combination([
                (m.operand_codes_a[i], one),
                (m.operand_codes_b[i], byte_shift),
                (lane.anchor, slot_shift),
                (m.product_exponents[i], -slot_shift),
            ])],
            values: Column::singles([
                m.aligned_products[i],
                m.product_exponents[i],
                m.operand_codes_a[i],
                m.operand_codes_b[i],
                m.product_binades[i],
            ])
            .collect(),
            filter: Filter::default(),
        });
    }

    // ---- MT2: live = 1 needs anchor >= 1. ----
    for lane in &m.lanes {
        lookups.push(TensixLutLookup::rc16(Column::linear_combination([
            (lane.anchor, one),
            (lane.live, neg),
        ])));
    }

    // ---- MT4/MT5: TENSIXSHIFT x6, keys X - X_L and X - de; the [0, 255] domain gives X >= each. ----
    let lane_offset = -F::from_canonical_u64(LANE_EXPONENT_OFFSET);
    for l in 0..LANES_PER_ROW {
        let step = &m.steps[l / 2];
        lookups.push(TensixLutLookup {
            table: TensixLut::TensixShift,
            keys: vec![Column::linear_combination([
                (step.common_exponent, one),
                (m.lanes[l].anchor, neg),
                (m.lanes[l].live, lane_offset),
            ])],
            values: vec![Column::single(m.lane_terms[l].shift_power)],
            filter: Filter::default(),
        });
    }
    for s in 0..STEPS_PER_ROW {
        let de = if s == 0 { m.acc_in_exponent } else { m.steps[0].out_exponent };
        lookups.push(TensixLutLookup {
            table: TensixLut::TensixShift,
            keys: vec![Column::linear_combination([(m.steps[s].common_exponent, one), (de, neg)])],
            values: vec![Column::single(m.steps[s].acc_term.shift_power)],
            filter: Filter::default(),
        });
    }
    for t in m.lane_terms.iter().chain(m.steps.iter().map(|s| &s.acc_term)) {
        term_range_checks(t, &mut lookups);
    }

    // ---- MT8/MT9/MT11: width, normalised limbs, remainder, slack, exponent guard. ----
    for st in &m.steps {
        let nonzero = Filter::from_column(Column::linear_combination_with_constant([(st.sum_is_zero, neg)], one));
        lookups.push(TensixLutLookup {
            table: TensixLut::Shared(LutTable::Width32),
            keys: vec![Column::single(st.sum_width)],
            values: Column::singles([st.truncation_power, st.lifting_power]).collect(),
            filter: nonzero.clone(),
        });
        lookups.push(TensixLutLookup::rc16(Column::single(st.normalized_lo)));
        lookups.push(TensixLutLookup::rc16(Column::single(st.normalized_hi)));
        lookups.push(TensixLutLookup::rc16_filtered(
            Column::linear_combination_with_constant(
                [(st.normalized_hi, F::from_canonical_u64(1 << 9))],
                -F::from_canonical_u64(128 << 9),
            ),
            nonzero.clone(),
        ));
        lookups.push(TensixLutLookup::rc16(Column::single(st.normalized_remainder)));
        lookups.push(TensixLutLookup::rc16_filtered(
            Column::linear_combination_with_constant([(st.truncation_power, one), (st.normalized_remainder, neg)], neg),
            nonzero.clone(),
        ));
        lookups.push(TensixLutLookup::rc16_filtered(
            Column::single(st.round_slack),
            nonzero.clone(),
        ));
        lookups.push(TensixLutLookup::rc16(Column::linear_combination_with_constant(
            [(st.out_exponent, neg)],
            F::from_canonical_u64(MAX_OUT_EXPONENT),
        )));
    }

    // ---- MT13: FP32 limbs. ----
    lookups.push(TensixLutLookup::rc16(Column::single(m.cell_result_f32_lo)));
    lookups.push(TensixLutLookup::rc16(Column::single(m.cell_result_f32_hi)));

    // ---- MT14 (exact lane anchor): E_CELL >= product and step-output binades (BYTES2 on product
    // pairs); each lane grid >= E_CELL and >= anchor + 128 when live, i.e. q >= M_L - 10. ----
    for i in 0..GROUP_WIDTH / 2 {
        lookups.push(TensixLutLookup {
            table: TensixLut::Shared(LutTable::Bytes2),
            keys: vec![
                Column::linear_combination([(m.e_cell, one), (m.product_binades[2 * i], neg)]),
                Column::linear_combination([(m.e_cell, one), (m.product_binades[2 * i + 1], neg)]),
            ],
            values: vec![],
            filter: Filter::default(),
        });
    }
    let anchor_offset = -F::from_canonical_u64(LANE_ANCHOR_GRID_OFFSET);
    for lane in &m.lanes {
        lookups.push(TensixLutLookup::rc16(Column::linear_combination([
            (lane.grid, one),
            (m.e_cell, neg),
        ])));
        lookups.push(TensixLutLookup::rc16(Column::linear_combination([
            (lane.grid, one),
            (lane.anchor, neg),
            (lane.live, anchor_offset),
        ])));
    }
    for st in &m.steps {
        lookups.push(TensixLutLookup::rc16_filtered(
            Column::linear_combination_with_constant(
                [(m.e_cell, one), (st.out_exponent, neg)],
                -F::from_canonical_u64(OUTPUT_BINADE_OFFSET),
            ),
            Filter::from_column(Column::linear_combination_with_constant([(st.sum_is_zero, neg)], one)),
        ));
    }

    // ---- MT15: non-skip certificates against the product's lane grid. ----
    let offset = -F::from_canonical_u64(SKIP_THRESHOLD_OFFSET);
    let neg128 = -F::from_canonical_u64(128);
    for i in 0..GROUP_WIDTH {
        lookups.push(TensixLutLookup::rc16_filtered(
            Column::linear_combination_with_constant(
                [(m.lambda_a[i], one), (m.lambda_b[i], one), (m.lanes[lane_of(i)].grid, neg128)],
                offset,
            ),
            Filter::new(
                vec![(
                    Column::single(m.cell_nonzero),
                    Column::linear_combination_with_constant([(m.skip_flag[i], neg)], one),
                )],
                vec![],
            ),
        ));
    }
    debug_assert_eq!(LANE_WIDTH * LANES_PER_ROW, GROUP_WIDTH);
    lookups
}

#[cfg(test)]
mod tests {
    use plonky2::field::goldilocks_field::GoldilocksField;

    use super::*;

    type F = GoldilocksField;

    #[test]
    fn lut_inventory_matches_documented_counts() {
        let lookups = matmul_tensix_lut_lookups::<F>();
        let count = |t: TensixLut| lookups.iter().filter(|l| l.table == t).count();
        assert_eq!(count(TensixLut::TensixAlign), 32);
        assert_eq!(count(TensixLut::TensixShift), 6);
        assert_eq!(count(TensixLut::Shared(LutTable::Width32)), 2);
        assert_eq!(count(TensixLut::Shared(LutTable::Bytes2)), 16);
        assert_eq!(count(TensixLut::Shared(LutTable::Range16)), 98);
        assert_eq!(lookups.len(), 154);
    }

    #[test]
    fn ctl_halves_are_well_formed() {
        assert_eq!(ctl_operand_codes_looking_matmul_tensix::<F>().len(), GROUP_WIDTH);
        ctl_cell_results_looked_matmul_tensix::<F>();
    }
}
