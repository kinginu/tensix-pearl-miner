# Pearl V3 (salted noise-seed) NoisyGEMM proof of work, as read from the code

Upstream: [`pearl-research-labs/pearl`](https://github.com/pearl-research-labs/pearl) at `94aaa613ec8196894869c2eff9216460c240eb87` (2026-11-30). File and line references below are relative to that checkout (`upstream/` after the clone in the README). Where code and docs disagree, the code wins. `golden/pearl_golden.py` implements every step below; `golden/test_golden_vs_official.py` checks it against the official binding.

## 1. Job key

`job_key = blake3(header_76 || mining_config_52)`, unkeyed (`zk-pow/src/v2/mine.rs:437-442`, `zk-pow/src/v2/api/proof_utils.rs:348-353`).

Header, 76 B (`proof_utils.rs:520-528`): `version u32 LE | prev_block (32 B, byte-reversed) | merkle_root (32 B, byte-reversed) | timestamp u32 LE | nbits u32 LE`. The two hash fields are stored reversed relative to the struct fields. Python's `IncompleteBlockHeader.to_bytes()` gives the same bytes.

Mining config, 52 B (`proof_utils.rs:448-457`): `common_dim k u32 | rank r u16 | mma_type u16 (=0, Int7xInt7ToInt32) | rows_pattern 6 B | cols_pattern 6 B | 32 B trailer`. For dense jobs the trailer is all zero. MoE puts `e u16 | top_k u16` at the start of the trailer.

Periodic pattern encoding (`proof_utils.rs:100-256`): up to 3 `(stride, length)` levels, innermost first. Each level is 2 bytes `(stride/prev_period - 1, length - 1)`, and unused levels are `(period, 1)`. `from_list` peels off the smallest period it can find, repeating until done. The period must be at most 2^24.

## 2. Matrices

A is m x k and B is k x n, both int8 in **[-64, 64] inclusive**. `verify.rs:117-121` rejects anything outside that range on the opened strips. `mine.rs:15-16,35` samples with an inclusive range. One upstream test comment says "[-64, 63]", which is wrong: 64 is accepted.

## 3. Commitments (raw roots, carried on the wire)

`hash_a = blake3(pad1024(A row-major int8 bytes), key=job_key)` and `hash_b = blake3(pad1024(B^T row-major), key=job_key)`, so B is hashed column-major (`mine.rs:43-58,457-458`). `pad1024` zero-pads up to a multiple of 1024 B and does nothing if the length is already a multiple (`pearl-blake3/src/merkle.rs:21-34`). These hashes equal the roots of the 1024-B-leaf Merkle trees used in the PlainProof (`mine.rs:560-575`).

## 4. V3 salt (`zk-pow/src/v2/api/seed.rs:20-59`)

`bound_a = blake3(hash_a || m u32 LE || 28 zero bytes, key=SEED_SALT_A)` and `bound_b = blake3(hash_b || n u32 LE || 28 zero, key=SEED_SALT_B)`. Each message is a single 64-B block. `SEED_SALT_A/B = blake3("pearl/cert-v3/noise-seed/A" / ".../B")` (`seed.rs:30-39,68-69`). In V1, V2 and V4 (`Legacy`), `bound_* = hash_*`. The certificate version selects the derivation (`zk-pow/src/ffi/mod.rs:33-38`).

## 5. Seeds (`mine.rs:481-482`, `proof_utils.rs:362-372`)

`b_noise_seed = blake3(job_key || bound_b)`, then `a_noise_seed = blake3(b_noise_seed || bound_a)`. Both are unkeyed. In MoE, `bound_a` is replaced by `hash_activations` (salt first, then fold).

## 6. Noise (`zk-pow/src/v2/circuit/pearl_noise.rs`)

The PRNG block is `blake3(msg64, key=seed)` (`:46-57`). `msg64` is eight i32 LE slots followed by a 32-B label. The slot is 0 for uniform matrices and 1 for permutations, and it holds `index+1`. All other slots are 0. The labels are `"A_tensor"` and `"B_tensor"`, zero-padded to 32 B (`:19-30`). The key is `a_noise_seed` for the A side and `b_noise_seed` for the B side.

- **Uniform factor** (`:61-80`): A_L is m x r and B_R^T is n x r. Element (i, c) is byte `i*r + c` of the concatenated PRNG stream, `(byte & 63) - 32`, so it lies in **[-32, 31]**. With r a multiple of 32, row i uses PRNG blocks `i*r/32 .. (i+1)*r/32 - 1`.
- **Sparse factor** (`:90-116`): k pairs, 8 pairs per PRNG block (u32 LE words). `first = u & (r-1)` and `second = first ^ (1 + mulhi32(r-1, u))`. `second != first` always holds. Indices can repeat across rows, so this is not a permutation in the strict sense.
- `E_A[i][l] = A_L[i][first_l] - A_L[i][second_l]` (`:35-43,149`), in [-63, 63], stored i8. B uses its own pairs (from `b_noise_seed`) and `E_B^T[j][l] = B_R^T[j][first'_l] - B_R^T[j][second'_l]`.
- r is `config.rank`. It is not fixed at 128 (see the constraints below).

## 7. Noised operands

`A' = A + E_A` and `B' = B + E_B`, both in **[-127, 127]**, so they fit int8 (`mine.rs:65-84`).

## 8. Hash tiles

Tiles are translates of the patterns (`mine.rs:87-88,491-503`, `proof_utils.rs:222-231`). A tile is `rows = o_r + rows_list` x `cols = o_c + cols_list`, for every offset `o` in `[0, dim)` with `offset_is_valid(o)`. The tiles of one dimension partition it exactly. The tile's elements are `C'[i][j]` for i in rows and j in cols, so a tile has h*w elements. The reference scan order is row-tile outer, col-tile inner, and `mine` returns the first hit.

For the reference miner's default pattern (`settings.py`), `rows=[0,8]` has period 16 and valid offsets `o % 16 < 8`. `cols` (64 entries) has period 256 and offsets `{0,2,4,6} mod 256`.

The reference miner panics unless m and n are multiples of the pattern periods. Consensus does not require that: it only needs `t_rows + max(rows) < m` and a valid offset (`plain_proof.rs:108-125`, `sanity_checks.rs:59-60`).

**The pattern is chosen by the miner.** The verifier and the gateway rebuild the rows/cols patterns from the opened indices (`plain_proof.rs:316-317`, `miner/pearl-gateway/.../mining_configuration.py:23-24`). The patterns, and so the job key, are whatever the opened indices imply, subject to the constraints in section 11. A device can choose a tile shape that suits its layout. Pool policy is not in the upstream repository.

## 9. Jackpot accumulation (`mine.rs:95-107`, verifier copy `circuit/chip/jackpot/helper.rs:9-35`)

The int32 accumulator for each tile element runs over l = 0..dpl and is never reset. `dpl = k - k % r` (`proof_utils.rs:496-501`). After each full chunk `c` (`c = 0 .. k/r - 1`):
- `x_c` is the XOR over the tile of the accumulators, reinterpreted as u32 (two's complement).
- `jackpot[c % 16] = rotl32(jackpot[c % 16], 13) ^ x_c`, with the jackpot starting at all zeros.

Constants are in `circuit/pearl_program.rs:23,25`. The `k % r` tail columns are committed in hash_a/hash_b but never enter the jackpot. Because `k >= 16r` there are always at least 16 chunks. At exactly 16 chunks every word receives a single XOR, so the rotation has no effect.

## 10. Jackpot hash and hit condition

`hash_jackpot = blake3(64 B, key=a_noise_seed)`. The 64 B are the 16 u32 words, each little-endian, word 0 first (`proof_utils.rs:1510-1514`).

`H` is the hash read as a little-endian U256. `T = nbits_to_difficulty(nbits)`, which is Bitcoin compact form. A set sign bit, a zero mantissa or a zero exponent gives T = 0 (`proof_utils.rs:54-82`). The verifier needs **both** of these (`verify.rs:137-139`):
- `H <= sat(T * h*w*dpl)` (`sanity_checks.rs:150-159,185-194,233-235`)
- `H <= sat(T * h*w*(dpl/r)*128)`, the rank penalty (`sanity_checks.rs:166-200`). It also requires r >= 128.

`sat` saturates at 2^256-1 (`:211-223`). The comparison is inclusive. For r = 128 the two bounds are equal. For r > 128 the effective bound is divided by r/128. The node applies the rank penalty from `RankPenaltyForkHeight`, while the plain verifier always applies it.

## 11. Consensus constraints (`sanity_checks.rs:15-60`, plus rank penalty and verifier)

| item | rule |
|---|---|
| r | power of two, 32..1024 (`:27-30`); multiple of 16 (`:34`); **>= 128** under the rank penalty (`:168`) |
| k | multiple of 64, <= 2^16, >= 1024, 16r <= k <= 4r^2 (`:35-39`) |
| h, w | h = len(rows), w = len(cols), both even (`TILE_H=2`, `:40-43`); 32 <= h*w <= 256 (`:44-45`) |
| dpl | multiple of 8 (`:46-49`); (h+w)*dpl <= 4 MiB (`:52-56`) |
| m, n | <= 2^24 (`:50-51`); t_rows + max(rows) < m, t_cols + max(cols) < n (`:59-60`) |
| patterns | periodic, start at 0, period <= 2^24, offset valid (`plain_proof.rs:108-125`) |
| signal | opened A/B^T strips in [-64, 64] (`verify.rs:117-121`) |
| MoE | rejected by `verify_plain_proof` (dense-only softfork, `verify.rs:114`) |

The reference miner defaults (`settings.py`) are r=128, rows `[0,8]` (h=2), cols 64 entries (w=64), so h*w=128. The noise range is 128 and there are 2 indices per column. The GEMM tiles are 128x256x128.

## 12. Accumulator magnitude (device-relevant)

- `|A'|, |B'| <= 127`, so `|product| <= 16129 < 2^14`.
- After c chunks, `|acc| <= 16129 * r * c`. The final value is at most `16129 * dpl`.
- With dpl <= k <= 65536 the bound is `16129 * 65536 = 1,057,030,144 < 2^31 - 1` (about 49 % of the range). **int32 never wraps for legal inputs.** The Rust `i32 +=` would panic in debug builds and wrap in release, but neither can happen. A miner that skips the range check (A outside [-64,64]) is rejected by the verifier anyway.
- For k=4096 the bound is `66,064,384 (about 2^25.98)`, which is above 2^24. **FP32 accumulation is not exact in the worst case.** On uniform random [-64,64] inputs the observed max is about 6.1e5 (sigma about 2069*sqrt(k)), well below 2^24. The XOR uses every bit of the int32, so a device must accumulate exactly. Integers in [-127,127] are exact in bf16, and products are exact in fp32.
- Noise alone (A=B=0) is bounded by `3969 * dpl`. For k=4096 that is 16.26M, which is below 2^24.

## 13. PlainProof and the verifier

The PlainProof (`zk-pow/src/v2/ffi/plain_proof.rs:71-82`) carries m, n, k, noise_rank and Merkle multiproofs. The A proof opens the tile's rows of A and the B^T proof opens the tile's columns of B, each with 1024-B leaves. `verify_plain_proof` (`verify.rs:102-142`) works as follows:

1. `parse_plain_proof` (`plain_proof.rs:288-376`) checks the tree sizes against m, n and k and derives the patterns and t_rows/t_cols from the indices.
2. It recomputes the roots through the BLAKE3 program, then runs the sanity checks, the range check and the MoE rejection.
3. It derives the noise from the **raw** roots plus the salt, then computes the jackpot and applies both difficulty checks.

The ZK public data (`zk-pow/src/v2/api/proof.rs:76-82`) is `config 52 | hash_a | hash_b | hash_jackpot | m | n | t_rows | t_cols`, so bytes 116..148 hold the exact hash_jackpot.

## 14. Fork heights (`node/chaincfg/params.go`)

| net | MoE | DenseOnly | RankPenalty | SaltedSeed (V3) | Fp8 (V4) |
|---|---|---|---|---|---|
| mainnet (`:381-390`) | 71935 | 91630 | 96251 | 99000 | **unset (0)**: "not scheduled on mainnet" (`:390`) |
| testnet (`:597-611`) | 1 | 28262 | 36763 | 38648 | **67415**, activated 2026-11-17 22:44 UTC |
| testnet2 (`:700-708`) | 54869 | 80051 | 80627 | 83109 | 150283 |
| regtest (`:485-494`) | 1 | (unset) | 1 | 1 | 1 |

Testnet already runs V4 (FP8), so the int7 V3 PoW applies only to mainnet and to testnet2 below
150283. The V4 code at the pinned commit lists `Device::{H100 = 0, B200 = 1}` as its supported devices (`zk-pow/src/v4/api/public_params.rs:148-156`); other discriminants are rejected with "unsupported Device discriminant" (`:212-220`). This repository does not implement V4; an arithmetic model of the Tensix FPU for the V4 matmul, and its check against hardware, are described in the README section "Pearl V4".

## 15. Degenerate operands (A = 0, B = 0, optional nonce)

The official code accepts these end to end (`test_degenerate_operands_end_to_end`). That covers `verify_plain_proof_for_cert_version(3, ..., nbits_override)` at a bracketing nbits, `generate_proof_v3` with an exact hash_jackpot, and `verify_proof_v3` (the ZK verifier the node calls) for three operand choices:
- A = B = 0, k = 4096.
- A = 0 except 8 nonce bytes in row 0, columns 0..7, which are inside the first 1 KiB chunk.
- k = 4160 with the nonce in the tail columns 4096..4103 of row 0. These columns are committed but never accumulated, since dpl = 4096.

**No content rule exists beyond the [-64, 64] range check.** Read for this:
- Plain verifier (`zk-pow/src/v2/api/verify.rs:102-142`): the only content check is the range check at `:117-121`. It covers the first dpl bytes of each opened strip only, because `extract_strips` uses `strip_len = dpl` (`api/plain_proof.rs:51-61,341,357-358`).
- ZK circuit: the only content constraint on matrix data is the range table `IRange7P1Chip = RangeTableChip<.., -64, 64>` (`circuit/chip/range_table.rs:19`, `circuit/pearl_layout.rs:14`).
- Node: `node/zkpow/verify.go:47-139` runs only the proof size and ZK verification, and `node/blockchain/validate.go:569-597` runs cert version at height, dense-only and rank penalty. There is no rank, entropy or non-zero test, no uniqueness check on hash_a/hash_b, and no index of past commitments.
- pearl-gateway: `miner_rpc/server.py:255-270` rejects stale headers and applies a queue limit. `:309-322` re-verifies against the pool share bits. `submission_service.py:57,80` deduplicates per **header** (one block per template), not per commitment.
- `pool_stratum_client.py` has no content check. The pool server is not in the upstream repository, so its duplicate-share policy is unknown.
- Nothing links A or B to an LLM ("useful work") job. `submitPlainProof` carries only the proof and `{incomplete_header_bytes, target, cert_version}` (`miner_rpc/schemas.py:27-46`).

**Noise range from code:** A_L and B_R^T are `(byte & 63) - 32`, which lies in [-32, 31] (`pearl_noise.rs:13-17,74`). E is a difference of two entries, so E is in [-63, 63], and both +63 and -63 are reachable. With A = B = 0, the max of |A'| and |B'| is 63 (observed 63), and the operands fit 7-bit signed. A nonce inside the accumulated columns raises |A'| on that row to at most 63 + |nonce|. A nonce in the k % r tail keeps A' in [-63, 63] exactly.

**Exact fp32 bound:** with operands in [-63, 63], `|acc| <= 3969 * dpl`, and this is at most 2^24 for **dpl <= 4227**. With r = 128 the largest legal dpl is 4224 (33 chunks, so k = 4224 or 4288). k = 4096 gives 16,257,024 < 2^24. For general operands in [-127, 127] the guarantee only holds for dpl <= 1040, which is below the legal minimum k of 2048 at r = 128.

**Nonce cost:** with B fixed (B = 0), hash_b, bound_b, b_noise_seed, the B pairs, B_R^T and so E_B = B' are constant per job and can stay resident. Each A nonce changes hash_a and every seed downstream of it, so E_A is fresh. The BLAKE3 cost per nonce is about:
- 16 + ~log2(#chunks) compressions for the commitment path;
- 3 for salt and seeds;
- m*r/32 for A_L;
- k/8 for the pairs.

At m = 256, k = 4160 that is about 1.6k compressions, against 2.7e8 MACs.

The pool gives one extranonce2 per gateway per job (`pool_stratum_client.py:183-185`), so devices behind one gateway must split the nonce space, or they produce identical shares.

## 16. Tile shapes for a 32x32 (4 x 16x16 faces) device tile

All shapes below are contiguous (stride-1) patterns. A contiguous run of L is the pattern `(1, L)`, and its translates partition the dimension. `test_tile_shapes_official_verifier` checks each one with the official verifier at m = n = 256, k = 4096.

| shape | h*w | legal | note |
|---|---|---|---|
| 16x16 | 256 | yes | one face per hash tile |
| 8x32 | 256 | yes | |
| 4x64 | 256 | yes | |
| 2x128 | 256 | yes | |
| 16x8 | 128 | yes | |
| 8x8 | 64 | yes | |
| [0,8] x 64-col reference | 128 | yes | settings.py |
| 32x32 | 1024 | **no** | "Inner hash size must be <= 256" |
| 2x8 | 16 | no | h*w < 32 |
| 1x64 | 64 | no | h odd |

A whole 32x32 device tile can never be one hash tile. As 16x16 hash tiles it holds 4.

**Revenue per MAC is shape independent.** P(hit per tile) is `T*h*w*dpl / 2^256` (at r = 128), and the MACs per tile are `h*w*dpl`, so the expected hits per MAC are `T / 2^256` whatever h, w or k are. The tail columns are neither counted nor needed. For r > 128 the rank penalty cuts the hits per MAC by r/128.

The shape only changes overhead:
- One XOR per output element per chunk, regardless of shape.
- One jackpot hash per tile. The hashes per output element go down as 1/(h*w), so h*w = 256 minimizes hashing.

**hash_jackpot costs exactly one BLAKE3 compression per tile.** The 64-B message is a single block of a single chunk, compressed with flags CHUNK_START|CHUNK_END|ROOT|KEYED_HASH, the key as the CV, counter 0 and block_len 64. The digest is output words 0..7.

## 17. Where a V3 share can be validated without mainnet

- **No stock local network runs V3.** Regtest and simnet set `SaltedSeedForkHeight: 1` and `Fp8ForkHeight: 1`. Since `RequiredCertVersion` (`node/chaincfg/params.go:344-355`) checks Fp8 first, both require **V4** from height 1. Signet sets no fork heights, so it requires V1.
- Running V3 locally would need two changes and a build:
  - Patch a local copy of `SimNetParams`: `Fp8ForkHeight: 0` and `SaltedSeedForkHeight: 1`.
  - Build `go build -tags xmss,zkpow -o bin/pearld ./node`, after `cargo build --release` in `zk-pow/bindings/go` (`Taskfile.yml:23-48`). This was not done.
- **Testnet2:**
  - It is V3 from 83109 until Fp8 at 150283. It has DNS seeds `{reef,tide,stream}.seeder.testnet2.pearlnetwork.net` (`params.go:681-685`) and P2P/RPC ports 44112/44111 (README.md:147).
  - The repo lists no testnet2 explorer. The blockbook URLs in `apps/apps/pearl-desktop-wallet/src/main/clients/blockbook-client.ts:4-5` cover testnet and mainnet only.
  - Its genesis is 2026-04-20 09:00 UTC (`node/chaincfg/genesis.go`). At the 194 s target spacing that puts the height at about 100.5k on 2026-12-04, so roughly 110 days before Fp8. This is an estimate only: the real height needs a synced `pearld --testnet2` and `prlctl --testnet2 getblockcount`.
- **Cheapest option (done):** validate offline with the same calls that pearl-gateway and the node make:
  - The gateway pool-mode check is `verify_plain_proof_for_cert_version(3, header, proof, nbits_override=share_bits)` (`miner_rpc/server.py:309-322`).
  - The block path is `generate_proof_v3` followed by `verify_proof_v3`. The node runs the same Rust `verify_block` through `verify_zk_proof` FFI (`node/zkpow/verify.go:141-`), and the rank penalty runs in `check_rank_penalty` inside the plain verifier.
  - `test_degenerate_operands_end_to_end` exercises all of these.

## 18. The FP8 (V4) fork on mainnet

- At the pinned commit, `MainNetParams` sets no height for the FP8 (V4) fork (`node/chaincfg/params.go:390`: "The FP8 (V4) hardfork is not scheduled on mainnet: Fp8ForkHeight is unset."). The fork itself is specified (PIP-3, and the testnet and testnet2 heights of section 14). Check the current status yourself before mining: the `Fp8ForkHeight` of `MainNetParams` in the upstream repository.
- This miner implements V3 only. It mines while mainnet requires certificate version 3; the pool client halts (no restart) on any job with another `cert_version`, so it never submits work of the wrong version.
- V4 is not implemented here, and there is no V4 miner kernel. The V4 code at the pinned commit lists its supported devices (section 14), and Tensix is not one of them; the README section "Pearl V4" describes the Tensix device model and what was checked.

## 19. Pool wire format (plain-proof pools, "object" dialect)

Used by `miner/py/pool_client.py`; confirmed against HeroMiners by accepted shares.

- Transport: newline-delimited JSON over TLS (the same port also accepts plain TCP). Requests carry no `jsonrpc` member (LuckyPool needs `"jsonrpc":"2.0"`, config `jsonrpc: true`).
- Client to pool, once per connection, no `mining.subscribe`: `{"id":1,"method":"mining.authorize","params":{"wallet":<address>,"worker":<name>,"agent":<string>}}`; reply `{"id":1,"error":null,"result":true}`.
- Pool to client: `{"id":null,"method":"mining.notify","params":{"job_id":"<8 hex>_<difficulty>","header":<152 hex>, "target":<64 hex>,"height":N,"cert_version":3}}`. `header` is the 76-byte incomplete block header and is used as is; `target` is the share target, big-endian, `floor(0xFFFF * 2^208 / difficulty)` (observed `0x7fff8 << 184` at difficulty 2,097,152). A new job about every 30-35 s and on every block. No extranonce: the pool puts the session's coinbase in the header and the miner varies only A.
- Client to pool, one per share, for the latest job only: `{"id":N,"method":"mining.submit","params":{"wallet":..,"worker":..,"job_id":..,"plain_proof":<base64(bincode(PlainProof))>}}`. The proof is the official `PlainProof.to_base64()` (about 182 KB for the miner's shape). Reply `result: true` or an `error` object (codes as in the Suprnova Pearl stratum spec: 21 stale, 22 duplicate, 23 low difficulty, 26 invalid proof, 24/25/27 wallet or authorization).
- Pool credit: one accepted share at difficulty d stands for about d x 2^32 MAC (`2^256 / target = d * 2^48 / 0xFFFF`).
- Sources: the HeroMiners public API (`/api/stats`), the Suprnova Pearl stratum spec (`prl.suprnova.cc/stratum-spec.html`), the source of two open-source Pearl miners (message member names and the proof encoding only; no code was copied), and our own wire logs.
- The official `pearl-gateway` pool mode speaks a different, positional dialect that sends ZK certificates; no public pool documents it, and it was not used.

## 20. Revenue per hash

The node difficulty ratio D is `powLimit / target` with mainnet `powLimit = 2^208 - 1` (`getDifficultyRatio` in `node/rpcserver.go`, `mainPowLimit` in `node/chaincfg/params.go`), and expected work per block is `2^256 / target` hashes, so one block takes D x 2^48 MAC on average and

    PRL/day = H * 86400 * R / (D * 2^48)        (H in MAC/s, R the block reward)

Check (WhatToMine, 2026-12-05): D = 69,203,427, network 1.0306e20 MAC/s gives D x 2^48 / H = 189.0 s, which is WhatToMine's block time. Hits per MAC do not depend on the tile shape or k (section 16); the rank penalty divides them by r / 128 for r > 128.
