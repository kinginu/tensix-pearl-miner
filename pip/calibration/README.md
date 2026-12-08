# Tensix device constants for the Pearl V4 jackpot policy: calibration

All results come from the CPU only. The policy follows `pearl-fp8-upstream` (fp8-scheme 43a6e5f5) through `v4/golden_v4.py`. The Tensix arithmetic is `pip/tensix_replay.py` (LoFi, FP32 Dst). Full tables are in `tables.md` and `summary.txt`. The raw per-instance sweep records (`raw_*.json`) are not included; `calibrate_tensix.py` regenerates them.

## 1. What the four checks compute, and what comes from the device

Notation: `s_i = alpha_i * l2_i` is the row signal RMS in quantised units. `sigma_i = delta * s_i` is the row noise RMS. `delta = 2^lg2_delta`.

| check | computes | device inputs |
|---|---|---|
| 1 liveness | per side, count entries with `|X| >= 8 * delta * l2`; reject if the count exceeds 1/64 of the side | delta (AIR: `liveness_code_shift = (3 + lg2_delta) * 128`) |
| 2 noise floor | `sigma_i >= delta * 4` (A) and `delta * 8` (B). This is the same as `s_i >= 4` / `s_i >= 8`, independent of delta | delta only through `s = 448 / (linf/l2 + delta * sqrt(32))` |
| 3 unpredictable summands | replay `A' B'^T` on the device model. For each summand, `lambda_A + lambda_B < 128 * E_GRID + 45952`, with `E_GRID = max(e(Z) - W, e(M) - 18) + 157`. Reject if the count exceeds `k*h*w/20` | matmul model, window (H100: 128 products, Z includes the local accumulator; B200: Z = M), W (13 / 25), M (products and every partial), delta inside lambda (`sigma_encoding_offset = 14 + lg2_delta`) |
| 4 noise coverage | per row, `sum_u 21/32 * c/sigma * exp(-X^2 / 2 sigma^2) >= k/25`, where `c = E4M3(g * s)` is the strip code (small-noise branch below sigma 4) | g (and g_small), delta. The AIR hard-codes the small-noise slot at `encoding == 269` (B200's base slot) and its 8 cap classes for strip codes 0x2c..0x33 (`GAUSSIAN_CAPS`) |

Intent, from the code comments and the whitepaper:

- **Check 3** (whitepaper §5.1.4 and §5.2 "Unpredictability"). The expensive part of the noised product is the quantisation-error product `T_A * T_B`, whose variance is about `2^-21 (a^2 + sigma_a^2)(b^2 + sigma_b^2)`. A summand whose spread is below the device's accumulation grid can be skipped. The check caps such summands at 1/20.
- **Strip rewrite (downscale).** This is not in the whitepaper, which predates it. A noised entry with `|Q(y)| < g*s` passes a per-4-block coin (7/8). It is then rewritten to sign, the "safe" exponent `e(s) - 9`, and its low mantissa bits forced odd.
- **Check 4** guarantees that the expected fraction of entries landing in the strip, about `0.8 * c/sigma * gauss`, is at least 4% per row.
- **Inference about the strip's purpose.** The upstream code does not state why the strip exists. My guess from the data: it places a noise-selected ~5% of entries at a fixed small binade. Their products then straddle the device's truncation boundary, which ties the result to the exact datapath. Evidence: on B200, 99.9% of bit-losing products involve a strip operand (`v4/stats_v4_out.txt`). On H100, 99% of strip products lose bits (`baseline_drops.txt`).

## 2. Tensix census definition (chosen)

**Primary definition ("lane"):**

- Window: one 8-product lane, that is, k positions `8m .. 8m+7` (the replay's lane r0/r1 of each 16-product step).
- `Z_L = max |A'_iu B'_ju|` over the lane, using the magnitude binade, exactly as upstream does for H100 products.
- `W = 10`, so `q = max(e(Z_L) - 10, e(M) - 18)`.
- `M = max(|product| over the cell, |FP32 accumulator after every 16-product step|)`.

Why this is safe:

- The lane really aligns at `2^(M_L - 10)`, where `M_L` is the lane's largest exponent sum, and each product lies in `[2^T, 3.52 * 2^T)`. So `e(Z_L)` is either `M_L` or `M_L + 1`. The grid therefore equals or exceeds the true alignment unit by at most one binade: it is conservative, with the same convention and bias as upstream H100.
- The 3-term add aligns at `2^(max(lane exps, e(acc)) - 23)`. The M branch (`32 * ulp23(M)`) is at or above that.
- Round-to-nearest never lowers a binade, so the FP32 partials bound the exact unrounded sums. That is why M needs no exact-sum term.

Alternatives, all measured:

| variant | definition |
|---|---|
| `lane_anchor` | exact `M_L - 10`, i.e. the true unit. Its threshold is 4x lower in the lanes where `e(Z_L) = M_L + 1` |
| `step` | Z over the 16-product step. Coarser, and not physical: lanes align independently |
| `lane` with W 11..13 | looser than the hardware |

The choice of census changes the skippable count by about 2x per binade. See section 4.

## 3. Validation

`pip/test_tensix_policy.py` gives **103 passed, 10 skipped** (`validation.txt`). With H100/B200 parameters, `tensix_policy.py` reproduces golden_v4 bit for bit (A', strip mask, alpha/beta/l2, every check tuple and the diagnose text, tile output):

- on all 84 saved `v4/vecs_small` vectors that reach the policy (the 10 skips are rejected by golden before the policy);
- on all 8 sweep families × 2 devices × 2 tile shapes.

On the Tensix side:

- The vectorised replay with diagnostics equals `matmul_tensix_tile`.
- Per-product lost/vanished flags, lane anchors and 3-term-add rounding counters equal the scalar `step_diagnostics`.
- The rank-32 noise atom equals `matmul_tensix` (two 16-steps from +0).

## 4. Results (compact)

Families:

| family | description |
|---|---|
| tri | mine.rs triangular int8, unit scales |
| zero | noise only |
| uniform | uniform int8 in [-127, 127] |
| t3 | Student-t(3) with per-8-block absmax scales |
| anchorR | shape_v4 family c: column-0 spike with linf/l2 ≈ R |
| lanespike | adversarial for Tensix: a same-sign 127 in every lane's first column, body tri/8 |

Every cell below gives the pass rate of all checks, then census skippable/budget as mean/max.

**k=4096, 16x16, 20 seeds** (k=1024 at 16x16 and 4x64 gives the same picture; see tables.md)

| params | tri | zero | uniform | t3 | anchor8 | anchor16 | anchor24 | lanespike |
|---|---|---|---|---|---|---|---|---|
| H100 | 1.00 (0.39/0.42) | 1.00 (0/0) | 1.00 (0.19/0.21) | 0.95 floor (0.51/0.54) | 1.00 (0.41/0.46) | 1.00 (0.95/0.99) | 1.00 (0.89/0.91) | 0 census (17.5) |
| B200 | 1.00 (0/0) | 1.00 | 0 cov | 0.95 floor | 1.00 | 1.00 (0.03/0.06) | 0 census (4.5) | 0 census (17.5) |
| T δ=1/2 | 0 census (3.41) | 1.00 (0.37) | 0 census (2.43) | 0 census (4.19) | 0 census | 0 census | 0 census | 0 census |
| T δ=1 | 0 census (1.14/1.18) | 1.00 (0.02) | 1.00 (0.64/0.66) | 0 census (1.49/1.57) | 1.00 (0.68/0.70) | 0 census (1.04/1.07) | 1.00 (0.90/0.95) | 0 census (17.5) |
| T δ=2 | 1.00 (0.08/0.09) | 1.00 (0.07/0.08) | 1.00 (0.16/0.18) | 0.95 floor (0.53/0.60) | 1.00 (0.12/0.13) | 1.00 (0.12/0.13) | 1.00 (0.25/0.27) | 0 census (8.2/10.3) |
| T δ=4 | 1.00 (0.09/0.10) | 1.00 (0.14/0.15) | 1.00 (0.13/0.14) | 0.70 floor (0.23/0.28) | 1.00 (0.53/0.56) | 1.00 (0.06) | 1.00 (0.26/0.28) | 1.00 (0.10/0.12) |

Notes on the table:

- For Tensix, check 3 does not depend on g; the rows above assume a g that passes check 4.
- Tensix δ=2 with g=0.105 fails check 4 everywhere (coverage 0.031). δ=4 needs g ≥ 0.3.

At k=65536 (3 seeds): Tensix δ=2 passes tri, zero and anchor16 with ratios 0.08 / 0.07 / 0.09. Every device fails t3 on the noise floor. B200 fails tri at k=65536 on the census (1.32). That is an upstream observation, from 3 seeds only.

**Census variants at k=4096, 16x16** (skippable/budget mean/max):

| δ | variant | tri | uniform | t3 | anchor16 | lanespike |
|---|---|---|---|---|---|---|
| 1 | lane W10 | 1.14/1.18 | 0.64 | 1.49/1.57 | 1.04 | 17.5 |
| 1 | lane_anchor W10 | 0.52/0.54 | 0.23 | 0.78/0.82 | 0.49 | 17.5 |
| 1 | step W10 | 2.19 | 1.22 | 2.94 | 1.98 | 17.5 |
| 2 | lane W10 | 0.08/0.09 | 0.16 | 0.53/0.60 | 0.12 | 8.2/10.3 |
| 2 | lane_anchor W10 | 0.01 | 0.02 | 0.20/0.22 | 0.04 | 7.2/9.5 |

**Noise coverage, minimum row** (threshold 0.04; k=4096, minimum over seeds). Coverage scales with g/δ:

| params | tri | uniform | t3 | zero |
|---|---|---|---|---|
| H100 (g/δ = 0.105) | 0.0484 | 0.0460 | 0.0505 | 0.0681 |
| B200 | 0.0430 | **0.0371** | 0.0542 | 0.1010 |
| T δ=2 g=0.15 | 0.0446 | 0.0422 | 0.0429 | 0.0494 |
| T δ=2 g=0.2 | 0.0579 | 0.0591 | 0.0567 | 0.0674 |
| T δ=4 g=0.3 | 0.0485 | 0.0475 | 0.0451 | 0.0475 |
| T δ=4 g=0.4 | 0.0617 | 0.0647 | 0.0604 | 0.0648 |

**Signal share** is the mean `alpha * linf / 448`, the fraction of the E4M3 range left for the committed matrix; it equals `R / (R + delta * sqrt(32))` with `R = linf/l2`.

| δ | tri | uniform | t3 | anchor16 |
|---|---|---|---|---|
| 1/2 (B200) | 0.460 | 0.379 | 0.830 | 0.851 |
| 1 (H100) | 0.299 | 0.234 | 0.712 | 0.737 |
| 2 | 0.175 | 0.132 | 0.557 | 0.586 |
| 4 | 0.096 | 0.071 | 0.391 | 0.414 |

**Tensix model behaviour** (k=4096, tri; fractions of all products):

| params | lost bits in lane | vanished | vanished but not census-skippable | strip products vanishing |
|---|---|---|---|---|
| δ=1, no strip | 0.099 | 0.0026 | 0.0022 | n/a |
| δ=1, g=0.105 | 0.141 | 0.031 | 0.027 | 0.32 |
| δ=2, no strip | 0.100 | 0.0027 | 0.0027 | n/a |
| δ=2, g=0.2 | 0.156 | 0.034 | 0.034 | 0.29 |
| δ=4, g=0.3 | 0.142 | 0.052 | 0.051 | 0.54 |

Other Tensix behaviour:

- Lane terms or the accumulator are rounded in the 3-term add in fewer than 4e-6 of steps, and the normalised sum is rounded in fewer than 4e-6 of steps. All Tensix loss is in the lane.
- 100% of cells differ from RN32(exact sum). H100 is also 100%; B200 is 82% at k=1024 and 98% at k=4096.

Baselines (`baseline_drops.txt`, k=4096, tri): H100 has lost 0.113, vanished 0.028, vanished-not-skippable 0.027, strip-vanishing 0.29. B200 has vanished 0.00002.

**Strip safe-exponent offset** (`DOWNSCALING_OFFSET`, upstream 9; Tensix δ=2 g=0.2, k=4096, tri). Each cell gives strip products vanishing / losing bits / vanished-not-skippable of all products:

| offset 9 | 6 | 4 |
|---|---|---|
| 0.295 / 0.999 / 0.034 | 0.039 / 0.919 / 0.0046 | 0.002 / 0.674 / 0.0004 |

## 5. Recommendation

**Decision (project owner, 2026-12-08).** The main proposal for the Tensix constants matches Hopper: `lg2_delta = 0` (δ = 1), `downscale_g = (0.105, 0.105)`, `liveness_code_shift = 384`, `sigma_encoding_offset = 14`, `fp8_window_bits = 10`, with the exact lane-anchor census `q = max(M_L - 10, e(M) - 18)` (the second candidate below). The first candidate (δ = 2, upstream-style lane census, g = 0.2) is the alternative when more check-3 margin is wanted. g = 0.12 with δ = 1 is an option for more check-4 margin. The rest of this section and the second-candidate section record the analysis that preceded the decision.

**First candidate for Tensix** (the recommendation before the decision):

- `lg2_delta = +1` (δ = 2).
- `W = 10`, with the lane census of section 2.
- `downscale_g = (0.2, 0.2)`. 0.21 is the inferred value that reproduces H100's g/δ = 0.105 and so its coefficient range; it was not measured.
- Optionally `DOWNSCALING_OFFSET = 6` for Tensix instead of 9.

Margins:

- Census, honest families: worst-case max ratio 0.60 (t3), against 0.54 on H100. Tri 0.09 (H100 0.42), uniform 0.18 (H100 0.21).
- Coverage minimum 0.0563 (H100 0.0460), a 1.41x margin against H100's 1.15x.
- The noise floor behaves like H100 at k=4096 (t3 0.95 on both).

Constants that follow from `lg2_delta = 1`:

- `liveness_code_shift = 512` (bound ×16 = tau_idle · δ).
- `sigma_encoding_offset = 15`.
- Check-4 base encoding 271.
- Because σ = 2s ≥ 8, the small-noise branch never applies. The `encoding == 269` slot and `GAUSSIAN_CAPS` classes are never reached, so no new table entries are needed.
- The per-device coefficient range in the upstream test (`noise_coverage_row_parameters`) needs a Tensix entry. g = 0.21 puts it in H100's range.

Alternatives to the first candidate:

- **δ = 1/2** fails the census on every honest family except zero (ratio 2.4–4.2).
- **δ = 1 with the upstream-style lane census** fails tri (1.14) and t3 (1.49).
- **δ = 1 with `lane_anchor`** (the exact alignment unit) passes honest families, but t3 reaches 0.82, a thinner margin than H100's 0.54. It would keep H100's signal share (0.30 vs 0.175 for tri). This is the second candidate, which the decision above adopts; the AIR needs the lane's exponent-sum maximum instead of product binades.
- **δ = 4** works with g ≥ 0.3 (0.4 for margin), but it halves the signal share again, fails t3 on the noise floor more often (0.70), and accepts lanespike.

On adversarial families, Tensix δ=2 does not match H100's verdicts:

- It accepts anchor8/16/24 at k=1024, where H100 rejects; H100 accepts anchor8/16/24 at k=4096 with margins as thin as 0.99.
- The difference is physical. An anchor raises H100's grid for a whole 128-product window, but on Tensix it raises the grid only for its own 8-product lane. The census measures this correctly (Tensix anchor16: 0.12 of budget).
- So "at least as strict" does not hold as a pass/fail statement. In terms of summands the device can actually drop, it does hold (see section 6).
- lanespike is rejected as on H100 (8x the budget).

No tested δ reaches H100's signal share with the upstream-style census. The price of Tensix's LoFi lane (10 bits below an 8-product anchor, against H100's 13 bits below a 128-product anchor) is δ = 2, i.e. a signal share of 0.175 instead of 0.30 on triangular data.

## 6. Attacks and risks specific to the lane window

- **Predictable products sharing a lane with one huge product.** The census as mapped counts them: lanespike reaches 87.5% skippable at δ ≤ 1 and 8x budget at δ = 2, so it is rejected. The budget bounds this attack as on H100: each spiked lane yields at most 7 skippable summands, so about 5.7% of lanes spiked uses up the 5% budget. Liveness allows spikes up to `8 * delta * l2`, which gets looser with δ.
  - At δ = 4 the noise exceeds such spikes. The census counts nothing, and the products do not in fact vanish (vanished-not-skippable 0.0027 without strip), so this is consistent.
- **Strip products vanish uncounted.** With offset 9, about 30% of strip-operand products vanish in Tensix lanes (shift ≥ 13), so 3.4% of all products vanish without being census-skippable at δ=2 g=0.2. A miner knows A' and B' before the matmul, so these are free skips beyond the 5% budget.
  - Upstream H100 has the same effect at 2.7% (`baseline_drops.txt`), so the Tensix figure is comparable rather than new.
  - Offset 6 cuts it to 0.46% while 92% of strip products still lose bits, which keeps (by my inference) the strip's purpose. Offset 4 cuts it further, but only 67% lose bits.
  - The census is x-only by design, so this effect is not visible to check 3.
- **Census definition sensitivity.** Moving from the magnitude binade to the exact anchor, or from the lane to the step, changes the counts by about 2x. The AIR must use exactly the census the constants were calibrated for.
- Every Tensix result depends on the replay model being right (verified against the vendor simulator's arithmetic, not hardware).

## 7. Commands and what was dropped

Run in `pip/` with `python`:

```
nice -n 10 python -m pytest -q test_tensix_policy.py          # validation (about 70 s)
nice -n 10 python calibrate_tensix.py --only k1024 --procs 6  # 6 min wall
nice -n 10 python calibrate_tensix.py --only k4096,offset,k65536 --procs 6   # 11.5 min wall
nice -n 10 python baseline_drops.py                           # 13 s
python summarise_tensix.py                                    # summary.txt / summary.json / tables.md
```

Total sweep wall time was about 18 minutes with 6 processes.

Reductions made to stay within the time budget:

- k=4096 was run at 16x16 only (the 4x64 shape only at k=1024), on 13 settings. δ=1/2 was kept only with g=0.105, since it fails the census on every non-zero honest family at k=1024. g=0.08 was dropped for δ ≥ 1, since its coverage is below that of g=0.105.
- k=65536 was run on 4 families × 3 seeds with 8 settings.
- The offset study used 10 seeds.
- The baseline drop study used 5 seeds.

Measured: everything in the tables. Inferred:

- the purpose of the strip and of check 4;
- g = 0.21 (by the g/δ scaling, which the measurements confirm);
- that AIR tables need no new entries (from code reading, not built);
- that offset 6 preserves the strip's intent.

## Second candidate: δ = 1 (lg2_delta = 0) with the exact lane-anchor census

This section was added after the first sweep. Census: `q = max(M_L - 10, e(M) - 18)`, where `M_L` is the lane's largest exponent sum (`tensix(0, g, window="lane_anchor")`). This is the exact alignment unit of the lane, not a conservative bound on it. Everything else is unchanged. The seeds are the same as in the first sweep, so H100 and candidate 1 (δ=2, upstream-style lane census, g=0.2) are compared on identical inputs. Full tables are in `tables.md`, section "Second candidate". The check-4 encodings are in `coverage_encodings.txt`.

### Side-by-side comparison (k=4096, 16x16, 20 seeds)

Each cell gives the pass rate, then census skippable/budget max, then the check-4 minimum row coverage. Families marked * are the extra stress families: t2 = Student-t(2), lognormal = signed lognormal(0, 1), both with per-8 absmax scales; sparse75 = triangular with 75% exact zeros; scalespread = triangular codes with per-8-group scales 2^U{-4..4}.

| family | H100 | cand1 δ=2 lane g=0.2 | cand2 δ=1 anchor g=0.12 |
|---|---|---|---|
| tri | 1.00 / 0.42 / 0.0484 | 1.00 / 0.09 / 0.0579 | 1.00 / 0.54 / 0.0525 |
| zero | 1.00 / 0.00 / 0.0681 | 1.00 / 0.08 / 0.0674 | 1.00 / 0.00 / 0.0778 |
| uniform | 1.00 / 0.21 / 0.0460 | 1.00 / 0.18 / 0.0591 | 1.00 / 0.24 / 0.0503 |
| t3 | 0.95 floor / 0.54 / 0.0505 | 0.95 floor / 0.60 / 0.0567 | 0.95 floor / 0.82 / 0.0577 |
| t2 * | 0.40 floor / 0.77 | **0.10** floor / 0.64 | 0.40 floor / 0.83 |
| lognormal * | 1.00 / 0.70 | 1.00 / 0.62 | 1.00 / **0.94** |
| sparse75 * | **0.00** census / 1.93 | **1.00** / 0.69 | **0.00** census / 2.19 |
| scalespread * | 1.00 / 0.94 | 1.00 / 0.29 | 1.00 / 0.41 |
| anchor8 | 1.00 / 0.46 | 1.00 / 0.13 | 1.00 / 0.22 |
| anchor16 | 1.00 / 0.99 | 1.00 / 0.13 | 1.00 / 0.51 |
| anchor24 | 1.00 / 0.91 | 1.00 / 0.27 | 1.00 / 0.43 |
| lanespike | 0.00 census / 17.5 | 0.00 census / 10.3 | 0.00 census / 17.5 |
| signal share (tri / t3) | 0.299 / 0.712 | 0.175 / 0.557 | 0.299 / 0.712 |
| vanished but not counted (tri) | 0.027 | 0.034 | 0.030 |

Results at other sizes, from `tables.md`:

- **k=1024, 16x16 and 4x64.** Candidate 2 with g ≥ 0.105 passes every honest family. Its worst census max is t3 at 0.82 (16x16) and 0.84 (4x64). It passes anchor8/16/24, which H100 rejects at k=1024, and rejects lanespike (8.4x).
- **k=65536** (3 seeds, same families as candidate 1). Candidate 2 passes tri (0.61), zero and anchor16 (0.65). t3 fails on the noise floor for every device.
- **g only affects checks 1-4 through check 4.** The census is the same for every g. With g = 0.105, check 4 is identical to H100's, because check 4 depends only on clean data, δ and g. g = 0.08 fails check 4 on every non-zero family (min coverage 0.035).

Families where the candidates disagree:

- **sparse75.** Candidate 1 passes. Candidate 2 and H100 reject it on the census (2.19 and 1.93).
- **t2.** Both candidates fail it, through the noise floor. Candidate 1 passes 10% of tiles, against 40% for candidate 2 and H100: the larger δ lowers `s` and so tightens the floor.

No measured family has one candidate failing on the census where the other passes on the census, other than sparse75.

### Recommended g for candidate 2

`g = (0.12, 0.12)`.

Margins:

- Check-4 minimum 0.0502 (uniform), 1.26x the threshold, against H100's 1.15x. g = 0.15 would give 1.58x.
- Census max: 0.54 tri, 0.24 uniform, 0.82 t3, 0.94 lognormal. The lognormal figure is the thinnest margin of any accepted family, for any candidate.

`g = 0.105` gives exactly H100's check 4, margin included.

Behaviour at g = 0.12, k = 4096, tri:

- 14.8% of products lose bits and 3.3% vanish; 3.0% vanish without being counted (H100: 2.7%).
- About 32% of strip-operand products vanish.
- Steps rounding in the 3-term add: 0.
- Signal share 0.299, the same as H100.
- With the strip offset at 6: strip products vanishing 0.039, not counted 0.0038, and 93% still lose bits. With offset 4: 0.003 / 0.0004 / 70%.

### Check-4 encodings at lg2_delta = 0

Computed by `coverage_encodings.py`, a port of `noise_coverage_row_parameters`. The port reproduces the upstream B200 test range exactly (6476..7285). Its H100 range (4250..4781) sits inside the upstream test's 4200..4800 bound.

- **Base encoding.** It is 270, the same as H100's. Slot 269 and the `GAUSSIAN_CAPS` classes are never used: with σ = s ≥ 4, every row takes the large-noise branch and LOG16 region 1, which is uncapped.
- **g = 0.105.** Tensix reuses H100's entries exactly: the same strip codes (0x2d..0x5d), the same coefficients (4250..4781), and the same liveness/sigma offsets (384 / 14).
- **g = 0.12.** No LUT entries are needed. The strip codes are 0x2f..0x5f and the coefficients 4858..5464. Only the device's `downscale_g` and the per-device coefficient range in the upstream test differ.
- **For comparison, candidate 1.** With g = 0.21, its coefficients equal H100's (4250..4781). With g = 0.2 they are 4047..4553.

### Verdict between the candidates

Candidate 2 (δ = 1, lane_anchor, g = 0.12):

- keeps H100's precision: signal share 0.30 vs 0.175 on tri;
- keeps H100's noise floor behaviour (t2 0.40 vs 0.10);
- reuses H100's δ-derived constants, and reuses H100's check-4 entries exactly if g = 0.105.

Candidate 1 (δ = 2, upstream-style lane census) has much larger census margins:

- worst accepted max 0.64 (t2) vs 0.94 (lognormal) for candidate 2;
- it also accepts sparse rows (sparse75), which both H100 and candidate 2 reject.

On these measurements neither candidate was strictly better: candidate 2 if matching H100's precision and behaviour matters most, candidate 1 if census margin matters most. The decision at the top of section 5 takes candidate 2 with g = 0.105 and keeps candidate 1 as the alternative.

Two caveats for candidate 2:

- It relies on the exact anchor (the lane's exponent-sum maximum), so it has no one-binade slack.
- Its lognormal margin (0.94 max over 20 seeds) is thin.

### Commands and what was dropped

```
nice -n 10 python calibrate_tensix.py --only c2_k1024,c2_k4096,stress,c2_offset,c2_k65536 --procs 6   # 5.4 min wall
python coverage_encodings.py
python summarise_tensix.py
```

Dropped:

- H100 and candidate 1 were not re-run on the original families; their first-sweep records use the same seeds.
- B200 was not run on the stress families.
- At k=65536 only g = 0.105 and 0.12 were run.
- The offset variant was run only at g = 0.105 and 0.12, with 10 seeds.
- Nothing else in the request was dropped.

Measured vs inferred:

- Measured: all pass rates, ratios, coverages and behaviour figures above.
- Inferred: that no AIR lookup-table entries are needed (read from code and the port, not from building the AIR); the purpose of the strip.
