//! Witness-vs-replay, constraint, lookup and census tests for the Tensix skeleton.
//!
//! `TENSIX_MODEL_VECTORS` may point at `pip/vectors/model_vectors.txt`; without it the tests use
//! the inline vectors of the PIP's Test Vectors section.

use std::collections::BTreeMap;

use core::borrow::Borrow;
use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::field::polynomial::PolynomialValues;
use plonky2::field::types::{Field, PrimeField64};
use plonky2::plonk::config::PoseidonGoldilocksConfig;
use starky::constraint_consumer::ConstraintConsumer;
use starky::evaluation_frame::{StarkEvaluationFrame, StarkFrame};
use starky::stark::Stark;
use starky::stark_testing::{test_stark_circuit_constraints, test_stark_low_degree};

use super::columns::*;
use super::ctl::{TensixLut, matmul_tensix_lut_lookups};
use super::stark::*;
use crate::v4::circuit::luts::LutTable;
use crate::v4::circuit::unpredictability::{magnitude_exponent, skip};
use crate::v4::circuit::utils::evaluator::Evaluator;

const D: usize = 2;
type F = GoldilocksField;
type C = PoseidonGoldilocksConfig;
type S = MatmulStarkTensix<F, D>;
type Row = [F; NUM_MATMUL_TENSIX_COLUMNS];

// ==================================================================================================
// Reference: literal port of `tensix_replay.rs` (hardware-bit form), independent of `stark.rs`.
// ==================================================================================================

mod reference {
    #[derive(Clone, Copy)]
    pub struct Operand {
        pub sign: u32,
        pub exp: u32,
        pub man: u32,
    }

    pub fn e4m3_operand(byte: u8) -> Operand {
        assert!(byte & 0x7F != 0x7F, "rejected operand");
        let (s, e, m) = ((byte >> 7) as u32, ((byte >> 3) & 0xF) as u32, (byte & 7) as u32);
        let bf16 = if e != 0 {
            (s << 15) | ((e + 120) << 7) | (m << 4)
        } else if m == 0 {
            s << 15
        } else {
            let p = 31 - m.leading_zeros();
            (s << 15) | ((118 + p) << 7) | ((m - (1 << p)) << (7 - p))
        };
        Operand {
            sign: bf16 >> 15,
            exp: (bf16 >> 7) & 0xFF,
            man: (bf16 & 0x7F) << 3,
        }
    }

    fn lane_sum_of_products(a: &[Operand], b: &[Operand]) -> (i64, i64) {
        let zero = |o: &Operand| o.exp == 0;
        let mut exp_sum = [0i64; 8];
        let mut max_exp_sum = 0i64;
        for i in 0..8 {
            exp_sum[i] = if zero(&a[i]) || zero(&b[i]) {
                0
            } else {
                (a[i].exp + b[i].exp) as i64
            };
            max_exp_sum = max_exp_sum.max(exp_sum[i]);
        }
        let mut sum = 0i64;
        for i in 0..8 {
            let product = if zero(&a[i]) || zero(&b[i]) {
                0
            } else {
                ((0x10 | (a[i].man >> 6)) * (0x40 | (b[i].man >> 4))) as i64
            };
            let shift = max_exp_sum - exp_sum[i];
            let aligned = if shift >= 16 {
                0
            } else {
                (((product << 1) >> shift) + 1) >> 1
            };
            sum += if a[i].sign != b[i].sign { -aligned } else { aligned };
        }
        let exp = (max_exp_sum - 127) & 0x3FF;
        if exp == 0 || exp >= 512 { (0, 0) } else { (exp, sum) }
    }

    fn shift_round(x: i64, n: i64) -> i64 {
        if n == 0 { x } else { (x + (1i64 << (n - 1))) >> n }
    }

    fn lane_pair_result(r0: (i64, i64), r1: (i64, i64), dst_bits: u32) -> u32 {
        let d_exp = ((dst_bits >> 23) & 0xFF) as i64;
        let dst_zero = d_exp == 0;
        let dst_sign = if dst_zero { 0 } else { (dst_bits >> 31) as i64 };
        let dst_man = if dst_zero {
            0
        } else {
            0x80_0000 | (dst_bits & 0x7F_FFFF) as i64
        };
        let exp = r0.0.max(r1.0).max(d_exp);
        let mut acc = shift_round(r0.1 << 13, (exp - r0.0).min(31));
        acc += shift_round(r1.1 << 13, (exp - r1.0).min(31));
        let dst_term = shift_round(dst_man, (exp - d_exp).min(31));
        acc += if dst_sign != 0 { -dst_term } else { dst_term };
        let sign = (acc < 0) as u32;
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
        if result_exp <= 0 {
            0
        } else if result_exp >= 255 {
            (sign << 31) | (255 << 23)
        } else {
            (sign << 31) | ((result_exp as u32) << 23) | (rounded & 0x7F_FFFF) as u32
        }
    }

    pub fn step(acc: u32, a16: &[u8], b16: &[u8]) -> u32 {
        let srca: Vec<Operand> = b16.iter().map(|&x| e4m3_operand(x)).collect();
        let srcb: Vec<Operand> = a16.iter().map(|&x| e4m3_operand(x)).collect();
        let r0 = lane_sum_of_products(&srca[..8], &srcb[..8]);
        let r1 = lane_sum_of_products(&srca[8..], &srcb[8..]);
        lane_pair_result(r0, r1, acc)
    }

    /// Accumulator after every step of one cell.
    pub fn cell_partials(a: &[u8], b: &[u8]) -> Vec<u32> {
        let mut acc = 0;
        (0..a.len())
            .step_by(16)
            .map(|g| {
                acc = step(acc, &a[g..g + 16], &b[g..g + 16]);
                acc
            })
            .collect()
    }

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
        if x.is_multiple_of(4) {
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
        let generator: fn(u64) -> u8 = match (r >> 8) % 3 {
            0 => byte_realistic,
            1 => byte_uniform,
            _ => byte_sparse,
        };
        let mut a = [0u8; 16];
        let mut b = [0u8; 16];
        for x in a.iter_mut().chain(b.iter_mut()) {
            *x = generator(rng.next());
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
}

use reference::SplitMix64;

// ==================================================================================================
// Fixtures
// ==================================================================================================

fn to_u64(x: F) -> u64 {
    x.to_canonical_u64()
}

fn test_lambdas(len: usize, seed: u64) -> Vec<u64> {
    (0..len).map(|i| 12_928 + (i as u64).wrapping_mul(seed) % 41_280).collect()
}

fn codes(len: usize, seed: u64, generator: fn(u64) -> u8) -> Vec<u8> {
    let mut rng = SplitMix64(seed);
    (0..len).map(|_| generator(rng.next())).collect()
}

/// `(program, a, b)` fixtures: padded and unpadded geometries, all three byte families.
fn fixtures() -> Vec<(S, Vec<u8>, Vec<u8>)> {
    let mut out = Vec::new();
    for (h, w, k, seed, generator) in [
        (3usize, 5usize, 128usize, 1u64, reference::byte_realistic as fn(u64) -> u8),
        (2, 2, 1024, 2, reference::byte_uniform),
        (4, 4, 64, 3, reference::byte_sparse),
        (1, 1, 4096, 4, reference::byte_realistic),
    ] {
        out.push((
            S::new(h, w, k),
            codes(h * k, seed, generator),
            codes(w * k, seed ^ 0xABCD, generator),
        ));
    }
    out
}

fn trace_for(program: &S, a: &[u8], b: &[u8]) -> (Vec<Row>, [F; NUM_MATMUL_PUBLIC_INPUTS]) {
    program.generate_trace(
        a,
        b,
        &test_lambdas(program.h * program.k, 0xA24BAED4963EE407),
        &test_lambdas(program.w * program.k, 0x9FB21C651E98DF25),
    )
}

fn cell_words(program: &S, rows: &[Row]) -> Vec<u32> {
    rows[..program.live_rows()]
        .chunks(program.rows_per_cell())
        .map(|chunk| {
            let last: &MatmulTensixColumnsView<F> = chunk.last().unwrap().borrow();
            assert_eq!(last.is_cell_final, F::ONE);
            (to_u64(last.cell_result_f32_lo) | (to_u64(last.cell_result_f32_hi) << 16)) as u32
        })
        .collect()
}

fn violations(program: &S, rows: &[Row], pis: &[F]) -> Vec<usize> {
    let n = rows.len();
    (0..n)
        .filter(|&i| {
            let frame = StarkFrame::from_values(&rows[i], &rows[(i + 1) % n], pis);
            let mut consumer = ConstraintConsumer::new(
                vec![F::from_canonical_u64(2), F::from_canonical_u64(0x876543210)],
                F::from_bool(i != n - 1),
                F::from_bool(i == 0),
                F::from_bool(i == n - 1),
            );
            program.eval_packed_generic(&frame, &mut consumer);
            consumer.accumulators().into_iter().any(|acc| acc != F::ZERO)
        })
        .collect()
}

// ==================================================================================================
// Model vectors
// ==================================================================================================

struct Vectors {
    lines: Vec<Vec<String>>,
    from_file: bool,
}

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn hex32(s: &str) -> u32 {
    u32::from_str_radix(s, 16).unwrap()
}

fn hex64(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap()
}

/// The PIP's inline vectors (Test Vectors section) in the line format of the vector file.
fn inline_vectors() -> Vec<String> {
    let bytes = |pairs: &[(usize, u8, u8)], k: usize| {
        let (mut a, mut b) = (vec![0u8; k], vec![0u8; k]);
        for &(j, x, y) in pairs {
            a[j] = x;
            b[j] = y;
        }
        let hex = |v: &[u8]| v.iter().map(|x| format!("{x:02x}")).collect::<String>();
        (hex(&a), hex(&b))
    };
    let mut out = Vec::new();
    for (kind, name, acc, pairs, k, want) in [
        (
            "step",
            "lane_align_s5",
            "00000000",
            vec![(0, 0x60, 0x38), (1, 0x39, 0x39)],
            16,
            "42052000",
        ),
        (
            "step",
            "lane_s13_vanish",
            "00000000",
            vec![(0, 0x7e, 0x7e), (1, 0x57, 0x3f)],
            16,
            "48440000",
        ),
        (
            "step",
            "lane_cancel_raises_common_exp",
            "00000000",
            vec![(0, 0x7e, 0x7e), (1, 0xfe, 0x7e), (8, 0x38, 0x38), (9, 0x31, 0x31)],
            16,
            "3fa90000",
        ),
        (
            "step",
            "final_tie_away_pos",
            "3f800001",
            vec![(0, 0x38, 0x38)],
            16,
            "40000001",
        ),
        (
            "cell",
            "cell_large_then_small",
            "00000000",
            (0..16)
                .map(|j| (j, 0x7e, 0x7e))
                .chain((16..32).map(|j| (j, 0x39, 0x39)))
                .collect(),
            32,
            "4a440052",
        ),
        (
            "cell",
            "cell_minus_one_k64",
            "00000000",
            vec![
                (0, 0x70, 0x70),
                (8, 0x48, 0x48),
                (16, 0x81, 0x38),
                (32, 0xf0, 0x70),
                (40, 0xc8, 0x48),
            ],
            64,
            "bb000000",
        ),
    ] {
        let (a, b) = bytes(&pairs, k);
        out.push(format!("{kind} {name} {acc} {a} {b} {want}"));
    }
    out
}

fn vectors() -> Vectors {
    match std::env::var("TENSIX_MODEL_VECTORS") {
        Ok(path) => Vectors {
            lines: std::fs::read_to_string(path)
                .expect("TENSIX_MODEL_VECTORS is readable")
                .lines()
                .map(|l| l.split(' ').map(str::to_owned).collect())
                .collect(),
            from_file: true,
        },
        Err(_) => Vectors {
            lines: inline_vectors()
                .iter()
                .map(|l| l.split(' ').map(str::to_owned).collect())
                .collect(),
            from_file: false,
        },
    }
}

impl Vectors {
    fn records(&self, kind: &str) -> Vec<&Vec<String>> {
        self.lines.iter().filter(|f| f[0] == kind).collect()
    }
}

/// Cell results of `a` (rows) x `b` (rows) through the AIR witness, in chunks of `h_chunk` rows.
fn trace_cells(a: &[u8], b: &[u8], h: usize, w: usize, k: usize, h_chunk: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(h * w);
    for r0 in (0..h).step_by(h_chunk) {
        let hc = h_chunk.min(h - r0);
        let program = S::new(hc, w, k);
        let (rows, _) = trace_for(&program, &a[r0 * k..(r0 + hc) * k], b);
        out.extend(cell_words(&program, &rows));
    }
    out
}

#[test]
fn witness_matches_model_vectors() {
    let v = vectors();
    let (mut steps, mut cells) = (0, 0);
    for f in v.records("step") {
        let (acc, a, b, want) = (hex32(&f[2]), hex_bytes(&f[3]), hex_bytes(&f[4]), hex32(&f[5]));
        assert_eq!(step_bits(acc, &a, &b), want, "step {}", f[1]);
        assert_eq!(reference::step(acc, &a, &b), want, "reference step {}", f[1]);
        steps += 1;
    }
    for f in v.records("cell") {
        let (a, b, want) = (hex_bytes(&f[3]), hex_bytes(&f[4]), hex32(&f[5]));
        assert_eq!(cell_bits(&a, &b), want, "native cell {}", f[1]);
        let program = S::new(1, 1, a.len());
        let (rows, pis) = trace_for(&program, &a, &b);
        assert_eq!(cell_words(&program, &rows), vec![want], "trace cell {}", f[1]);
        assert!(violations(&program, &rows, &pis).is_empty(), "constraints on cell {}", f[1]);
        cells += 1;
    }
    println!("model vectors: {steps} steps, {cells} cells (from file: {})", v.from_file);
    assert!(steps >= 4 && cells >= 2);
    if !v.from_file {
        return;
    }
    assert!(steps >= 40 && cells >= 50);

    // Single products, explicit pairs and the 65,536-pair digest, through the trace.
    let a: Vec<u8> = (0..=255u8).flat_map(|x| core::iter::once(x).chain([0u8; 31])).collect();
    let words = trace_cells(&a, &a, 256, 256, 32, 16);
    let sentinel = |x: usize, y: usize| x & 0x7F == 0x7F || y & 0x7F == 0x7F;
    let outs: Vec<u32> = (0..65536)
        .map(|i| if sentinel(i / 256, i % 256) { 0xFFFF_FFFF } else { words[i] })
        .collect();
    let d = &v.records("single_digest")[0];
    assert_eq!(
        reference::fnv1a64(outs.iter().copied()),
        hex64(&d[2]),
        "single-product digest"
    );
    for f in v.records("single") {
        let (x, y) = (hex_bytes(&f[1])[0] as usize, hex_bytes(&f[2])[0] as usize);
        assert_eq!(outs[x * 256 + y], hex32(&f[3]), "single {x:#04x} {y:#04x}");
    }

    // 131,072 random steps with random accumulators (native step).
    let f = &v.records("steps_digest")[0];
    let mut rng = SplitMix64(hex64(&f[1]));
    let count: usize = f[2].parse().unwrap();
    let outs: Vec<u32> = (0..count)
        .map(|_| {
            let (acc, a, b) = reference::random_step(&mut rng);
            step_bits(acc, &a, &b)
        })
        .collect();
    assert_eq!(reference::fnv1a64(outs), hex64(&f[3]), "random steps digest");

    // The 16 x 16 x 4096 tile, through the trace.
    let f = &v.records("tile_digest")[0];
    let (h, w, k): (usize, usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap());
    let a = codes(h * k, hex64(&f[4]), reference::byte_realistic);
    let b = codes(w * k, hex64(&f[5]), reference::byte_realistic);
    assert_eq!(
        reference::fnv1a64(trace_cells(&a, &b, h, w, k, 4)),
        hex64(&f[6]),
        "tile digest"
    );
}

#[test]
fn trace_cells_match_reference_replay() {
    for (program, a, b) in fixtures() {
        let (rows, _) = trace_for(&program, &a, &b);
        let k = program.k;
        let expected: Vec<u32> = (0..program.h * program.w)
            .map(|cell| {
                let (r, c) = (cell / program.w, cell % program.w);
                *reference::cell_partials(&a[r * k..(r + 1) * k], &b[c * k..(c + 1) * k])
                    .last()
                    .unwrap()
            })
            .collect();
        assert_eq!(cell_words(&program, &rows), expected, "{}x{}x{}", program.h, program.w, k);
    }
}

// ==================================================================================================
// Constraints and lookups on honest traces
// ==================================================================================================

#[test]
fn honest_trace_satisfies_all_constraints() {
    for (program, a, b) in fixtures() {
        let (rows, pis) = trace_for(&program, &a, &b);
        let bad = violations(&program, &rows, &pis);
        assert!(
            bad.is_empty(),
            "{}x{}x{}: rows {:?}",
            program.h,
            program.w,
            program.k,
            &bad[..bad.len().min(8)]
        );
    }
}

fn columns_of(rows: &[Row]) -> Vec<PolynomialValues<F>> {
    (0..NUM_MATMUL_TENSIX_COLUMNS)
        .map(|c| PolynomialValues::new(rows.iter().map(|r| r[c]).collect()))
        .collect()
}

/// Native mirror of every table the inventory reads.
fn check_lookup(table: TensixLut, keys: &[u64], values: &[F]) -> Result<(), String> {
    let ensure = |ok: bool, msg: String| if ok { Ok(()) } else { Err(msg) };
    match table {
        TensixLut::Shared(LutTable::Range16) => ensure(keys[0] < 1 << 16, format!("RC16 key {}", keys[0])),
        TensixLut::Shared(LutTable::Bytes2) => ensure(keys[0] < 256 && keys[1] < 256, format!("BYTES2 {keys:?}")),
        TensixLut::Shared(LutTable::Width32) => {
            let w = keys[0];
            ensure((1..=32).contains(&w), format!("WIDTH32 key {w}"))?;
            let want = [1u64 << w.saturating_sub(24), 1u64 << 24u64.saturating_sub(w)].map(F::from_canonical_u64);
            ensure(values == want, format!("WIDTH32 values at {w}"))
        }
        TensixLut::TensixAlign => {
            let k = keys[0];
            let shift = k >> 16;
            ensure(shift < TENSIX_ALIGN_SLOTS, format!("TENSIXALIGN slot {shift}"))?;
            let (aligned, exponent, ca, cb, binade) = tensix_align_row((k & 0xFF) as u8, ((k >> 8) & 0xFF) as u8, shift);
            let aligned = if aligned < 0 {
                -F::from_canonical_u64(aligned.unsigned_abs())
            } else {
                F::from_canonical_u64(aligned as u64)
            };
            let want = [
                aligned,
                F::from_canonical_u64(exponent),
                F::from_canonical_u64(ca),
                F::from_canonical_u64(cb),
                F::from_canonical_u64(binade),
            ];
            ensure(values == want, format!("TENSIXALIGN values at key {k:#x}"))
        }
        TensixLut::TensixShift => {
            ensure(keys[0] < 256, format!("TENSIXSHIFT key {}", keys[0]))?;
            ensure(
                values == [F::from_canonical_u64(tensix_shift_power(keys[0]))],
                format!("TENSIXSHIFT value at {}", keys[0]),
            )
        }
        other => Err(format!("unexpected table {other:?}")),
    }
}

/// Every lookup instance of `rows` that the native table mirrors do not serve.
fn lookup_failures(rows: &[Row], pis: &[F]) -> Vec<String> {
    let cols = columns_of(rows);
    let mut failures = Vec::new();
    for (n, l) in matmul_tensix_lut_lookups::<F>().iter().enumerate() {
        for row in 0..rows.len() {
            let filter = l.filter.eval_table(&cols, row, pis);
            if filter == F::ZERO {
                continue;
            }
            let keys: Vec<u64> = l.keys.iter().map(|c| to_u64(c.eval_table(&cols, row, pis))).collect();
            let values: Vec<F> = l.values.iter().map(|c| c.eval_table(&cols, row, pis)).collect();
            if filter != F::ONE {
                failures.push(format!("lookup {n} row {row}: filter {filter}"));
            } else if let Err(e) = check_lookup(l.table, &keys, &values) {
                failures.push(format!("lookup {n} row {row}: {e}"));
            }
        }
    }
    failures
}

#[test]
fn honest_trace_satisfies_all_lookups() {
    for (program, a, b) in fixtures() {
        let (rows, pis) = trace_for(&program, &a, &b);
        let failures = lookup_failures(&rows, &pis);
        assert!(failures.is_empty(), "{:?}", &failures[..failures.len().min(8)]);
    }
}

#[test]
fn tampered_lookup_columns_are_caught() {
    let (program, a, b) = fixtures().remove(0);
    let (rows, pis) = trace_for(&program, &a, &b);
    let m = &MATMUL_TENSIX_COL_MAP;
    let view = |r: usize| -> &MatmulTensixColumnsView<F> { rows[r].borrow() };
    let live = (0..program.live_rows())
        .find(|&r| view(r).steps[0].sum_is_zero == F::ZERO)
        .unwrap();
    // Columns no AIR identity pins: only their lookups catch a change.
    for (what, col) in [
        ("product exponent (TENSIXALIGN)", m.product_exponents[1]),
        ("product binade (TENSIXALIGN)", m.product_binades[9]),
        ("lane shift power (TENSIXSHIFT)", m.lane_terms[1].shift_power),
        ("truncation power (WIDTH32)", m.steps[0].truncation_power),
    ] {
        let mut t = rows.clone();
        t[live][col] += F::ONE;
        assert!(
            !lookup_failures(&t, &pis).is_empty() || !violations(&program, &t, &pis).is_empty(),
            "{what} undetected"
        );
    }
    // Census anchors are lower bounds: raising them only adds skips, lowering them is caught.
    for (what, col) in [("lane grid", m.lanes[2].grid), ("E_CELL", m.e_cell)] {
        let mut t = rows.clone();
        for row in t.iter_mut().take(program.rows_per_cell()) {
            row[col] -= F::ONE;
        }
        assert!(!lookup_failures(&t, &pis).is_empty(), "{what} understated undetected");
    }
}

// ==================================================================================================
// Census (exact lane anchor): trace vs the definition, computed independently.
// ==================================================================================================

#[test]
fn census_matches_policy_definition() {
    let value = |code: u8| -> f64 {
        let (e, m) = (((code >> 3) & 0xF) as i32, (code & 7) as f64);
        let mag = if e == 0 {
            m * 2f64.powi(-9)
        } else {
            (8.0 + m) / 8.0 * 2f64.powi(e - 7)
        };
        if code >> 7 == 1 { -mag } else { mag }
    };
    for (program, a, b) in fixtures() {
        let (h, w, k) = (program.h, program.w, program.k);
        let la = test_lambdas(h * k, 0xA24BAED4963EE407);
        let lb = test_lambdas(w * k, 0x9FB21C651E98DF25);
        let (rows, _) = program.generate_trace(&a, &b, &la, &lb);
        for cell in 0..h * w {
            let (r, c) = (cell / w, cell % w);
            let (ar, bc) = (&a[r * k..(r + 1) * k], &b[c * k..(c + 1) * k]);
            let binade = |u: usize| magnitude_exponent((value(ar[u]) * value(bc[u])).abs());
            let partials = reference::cell_partials(ar, bc);
            let m = (0..k)
                .filter_map(binade)
                .chain(
                    partials
                        .iter()
                        .filter_map(|&p| magnitude_exponent(f32::from_bits(p).abs() as f64)),
                )
                .max();
            // M_L: largest exponent sum Ea + Eb over the lane's live products.
            let exponent_sum = |u: usize| {
                let (x, y) = (value(ar[u]).abs(), value(bc[u]).abs());
                Some(magnitude_exponent(x)? + magnitude_exponent(y)?)
            };
            let mut count = 0u64;
            for u in 0..k {
                let lane = u / LANE_WIDTH * LANE_WIDTH;
                let m_l = (lane..lane + LANE_WIDTH).filter_map(exponent_sum).max();
                let q = [m_l.map(|e| e - 10), m.map(|e| e - 18)].into_iter().flatten().max();
                let grid = q.map_or(0, |q| (q + 157) as u64);
                let row: &MatmulTensixColumnsView<F> = rows[cell * program.rows_per_cell() + u / GROUP_WIDTH].borrow();
                assert_eq!(
                    to_u64(row.lanes[lane_of(u % GROUP_WIDTH)].grid),
                    grid,
                    "grid cell {cell} product {u}"
                );
                count += skip(la[r * k + u], lb[c * k + u], grid) as u64;
            }
            let first: &MatmulTensixColumnsView<F> = rows[cell * program.rows_per_cell()].borrow();
            let last: &MatmulTensixColumnsView<F> = rows[(cell + 1) * program.rows_per_cell() - 1].borrow();
            assert_eq!(to_u64(first.e_cell), m.map_or(0, |e| (e + 139) as u64), "E_CELL cell {cell}");
            assert_eq!(to_u64(last.cell_skips), count, "skip count cell {cell}");
        }
    }
}

/// Cross-check against `pip/tensix_policy.py` (`lane_anchor`, W = 10) through the file written
/// by `pip/stark/policy_lane_anchor_grids.py`; skipped unless `TENSIX_POLICY_GRIDS` is set.
#[test]
fn census_matches_python_policy_port() {
    let Ok(path) = std::env::var("TENSIX_POLICY_GRIDS") else {
        println!("TENSIX_POLICY_GRIDS unset: skipped");
        return;
    };
    let text = std::fs::read_to_string(path).expect("TENSIX_POLICY_GRIDS is readable");
    let traces: Vec<(S, Vec<Row>)> = fixtures()
        .into_iter()
        .map(|(program, a, b)| {
            let rows = trace_for(&program, &a, &b).0;
            (program, rows)
        })
        .collect();
    let (mut grids, mut cells) = (0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let (fixture, cell): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
        let (program, rows) = &traces[fixture];
        let rpc = program.rows_per_cell();
        let numbers: Vec<u64> = f[3..].iter().map(|x| x.parse().unwrap()).collect();
        match f[0] {
            "grids" => {
                for (n, &want) in numbers.iter().enumerate() {
                    let row: &MatmulTensixColumnsView<F> = rows[cell * rpc + n / LANES_PER_ROW].borrow();
                    assert_eq!(
                        to_u64(row.lanes[n % LANES_PER_ROW].grid),
                        want,
                        "fixture {fixture} cell {cell} lane {n}"
                    );
                    grids += 1;
                }
            }
            "skips" => {
                let last: &MatmulTensixColumnsView<F> = rows[(cell + 1) * rpc - 1].borrow();
                assert_eq!(to_u64(last.cell_skips), numbers[0], "fixture {fixture} cell {cell}");
                cells += 1;
            }
            other => panic!("unknown record {other}"),
        }
    }
    println!("python policy port: {grids} lane grids, {cells} cell skip counts agree");
    assert!(grids > 0 && cells > 0);
}

// ==================================================================================================
// Degree census and starky's own checks
// ==================================================================================================

/// Counts constraints by kind and degree (columns have degree 1, constants and inputs 0).
#[derive(Default)]
struct DegreeCounter {
    counts: BTreeMap<(&'static str, usize), usize>,
}

impl Evaluator<usize, usize> for DegreeCounter {
    fn add(&mut self, a: usize, b: usize) -> usize {
        a.max(b)
    }
    fn sub(&mut self, a: usize, b: usize) -> usize {
        a.max(b)
    }
    fn mul(&mut self, a: usize, b: usize) -> usize {
        a + b
    }
    fn i32(&mut self, _: i32) -> usize {
        0
    }
    fn u64(&mut self, _: u64) -> usize {
        0
    }
    fn scalar(&mut self, _: usize) -> usize {
        0
    }
    fn constraint(&mut self, c: usize) {
        *self.counts.entry(("all-rows", c)).or_default() += 1;
    }
    fn constraint_transition(&mut self, c: usize) {
        *self.counts.entry(("transition", c)).or_default() += 1;
    }
    fn constraint_first_row(&mut self, c: usize) {
        *self.counts.entry(("first-row", c)).or_default() += 1;
    }
    fn constraint_last_row(&mut self, c: usize) {
        *self.counts.entry(("last-row", c)).or_default() += 1;
    }
}

#[test]
fn constraint_census_by_degree() {
    let ones = vec![1usize; NUM_MATMUL_TENSIX_COLUMNS];
    let frame =
        StarkFrame::<usize, usize, NUM_MATMUL_TENSIX_COLUMNS, NUM_MATMUL_PUBLIC_INPUTS>::from_values(&ones, &ones, &[0; 4]);
    let mut counter = DegreeCounter::default();
    eval_matmul_tensix_constraints(&frame, &mut counter);
    let total: usize = counter.counts.values().sum();
    for ((kind, degree), n) in &counter.counts {
        println!("constraints {kind} degree {degree}: {n}");
    }
    println!("constraints total: {total}; columns: {NUM_MATMUL_TENSIX_COLUMNS}");
    assert!(counter.counts.keys().all(|&(_, d)| d <= 3));

    // The same census for the existing device AIRs, for DESIGN.md's comparison.
    use crate::v4::circuit::matmul_b200_stark::columns::NUM_MATMUL_B200_COLUMNS;
    use crate::v4::circuit::matmul_h100::columns::NUM_MATMUL_COLUMNS;
    let ones = vec![1usize; NUM_MATMUL_B200_COLUMNS];
    let frame = StarkFrame::<usize, usize, NUM_MATMUL_B200_COLUMNS, NUM_MATMUL_PUBLIC_INPUTS>::from_values(&ones, &ones, &[0; 4]);
    let mut b200 = DegreeCounter::default();
    crate::v4::circuit::matmul_b200_stark::stark::eval_matmul_b200_constraints(&frame, &mut b200);
    let ones = vec![1usize; NUM_MATMUL_COLUMNS];
    let frame = StarkFrame::<usize, usize, NUM_MATMUL_COLUMNS, NUM_MATMUL_PUBLIC_INPUTS>::from_values(&ones, &ones, &[0; 4]);
    let mut h100 = DegreeCounter::default();
    crate::v4::circuit::matmul_h100::stark::eval_matmul_constraints(&frame, &mut h100);
    for (name, c) in [("B200", &b200), ("H100", &h100)] {
        println!(
            "{name} constraints: {:?}, total {}",
            c.counts,
            c.counts.values().sum::<usize>()
        );
    }
}

#[test]
fn degree_is_at_most_three() {
    test_stark_low_degree::<F, S, D>(S::new(4, 4, 128)).unwrap();
}

#[test]
fn circuit_constraints_match_native() {
    test_stark_circuit_constraints::<F, C, S, D>(S::new(4, 4, 128)).unwrap();
}

#[test]
fn tampered_cells_break_constraints() {
    let (program, a, b) = fixtures().remove(0);
    let (rows, pis) = trace_for(&program, &a, &b);
    let m = &MATMUL_TENSIX_COL_MAP;
    let view = |r: usize| -> &MatmulTensixColumnsView<F> { rows[r].borrow() };
    let live = (0..program.live_rows())
        .find(|&r| view(r).is_cell_final == F::ZERO && view(r).steps[1].sum_is_zero == F::ZERO)
        .unwrap();
    let final_row = (0..rows.len()).find(|&r| view(r).is_cell_final == F::ONE).unwrap();
    for (what, row, col) in [
        ("lane anchor (MT3)", live, m.lanes[0].anchor),
        ("lane attainment (MT3)", live, m.lanes[1].attainment[2]),
        ("aligned product (MT4)", live, m.aligned_products[3]),
        ("lane term value (MT4)", live, m.lane_terms[2].value_lo),
        ("acc term remainder (MT5)", live, m.steps[0].acc_term.remainder_lo),
        ("common exponent (MT6)", live, m.steps[1].common_exponent),
        ("sum magnitude (MT7)", live, m.steps[0].sum_abs),
        ("normalised limb (MT8)", live, m.steps[1].normalized_lo),
        ("round slack (MT9)", live, m.steps[0].round_slack),
        ("out exponent (MT11)", live, m.steps[0].out_exponent),
        ("out significand (MT11)", live, m.steps[1].out_significand),
        ("acc_in copy (MT12)", live + 1, m.acc_in_significand),
        ("cell result (MT13)", final_row, m.cell_result_f32_lo),
        ("E_CELL constancy (MT14)", live, m.e_cell),
        ("cell skips (MT16)", live, m.cell_skips),
    ] {
        let mut t = rows.clone();
        t[row][col] += F::ONE;
        assert!(
            !violations(&program, &t, &pis).is_empty(),
            "{what}: +1 at row {row} undetected"
        );
    }
    for (what, row, col) in [
        ("lane live (MT2)", live, m.lanes[0].live),
        ("round up (MT9)", live, m.steps[0].round_up),
        ("round carry (MT10)", live, m.steps[1].round_carry),
        ("sum sign (MT7)", live, m.steps[0].sum_sign),
        ("skip flag (MT16)", live, m.skip_flag[5]),
    ] {
        let mut t = rows.clone();
        t[row][col] = F::ONE - t[row][col];
        assert!(
            !violations(&program, &t, &pis).is_empty(),
            "{what}: flip at row {row} undetected"
        );
    }
}
