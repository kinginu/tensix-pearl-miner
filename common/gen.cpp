// SPDX-License-Identifier: Apache-2.0
// Host hot path of the miner: Pearl noise (keyed BLAKE3 PRNG, index pairs, E = U[first] - U[second]) generated
// straight into the device's bfp8 tile layouts, multi-threaded. No tt-metal dependency (gen_selftest.cpp checks the
// bfp8 encoder against tt-metal's packer).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <immintrin.h>

#include "blake3_1block.h"

namespace {

constexpr uint32_t TB = 1088;   // bfp8_b tile: 64 exponent bytes (face-major, one per face row) + 1024 sign-magnitude bytes

void load_key(const uint8_t* seed, uint32_t* key) {
    for (int i = 0; i < 8; i++) memcpy(&key[i], seed + 4 * i, 4);
}

void label_words(char side, uint32_t* m) {   // msg words 8..15: "A_tensor" / "B_tensor" zero-padded to 32 bytes
    uint8_t lab[32] = {0};
    memcpy(lab, side == 'A' ? "A_tensor" : "B_tensor", 8);
    for (int i = 0; i < 8; i++) memcpy(&m[8 + i], lab + 4 * i, 4);
}

// One PRNG block: blake3(msg64, key=seed), msg = i32 slots (slot `slot` = index + 1) | label
inline void prng_block(const uint32_t* key, char side, uint32_t slot, uint32_t index, uint8_t* out32) {
    uint32_t m[16] = {0}, d[8];
    label_words(side, m);
    m[slot] = index + 1;
    pb3::keyed_hash_64_unrolled(key, m, d);
    memcpy(out32, d, 32);
}

// Uniform row i (r bytes): (byte & 63) - 32
inline void uniform_row(const uint32_t* key, char side, uint32_t i, uint32_t r, int8_t* out) {
    uint8_t buf[32];
    const uint32_t per = r / 32;
    for (uint32_t b = 0; b < per; b++) {
        prng_block(key, side, 0, i * per + b, buf);
        for (int t = 0; t < 32; t++) out[b * 32 + t] = (int8_t)((buf[t] & 63) - 32);
    }
}

void pairs(const uint32_t* key, char side, uint32_t K, uint32_t r, std::vector<uint16_t>& f, std::vector<uint16_t>& s) {
    f.resize(K); s.resize(K);
    uint8_t buf[32];
    for (uint32_t blk = 0; blk < (K + 7) / 8; blk++) {
        prng_block(key, side, 1, blk, buf);
        for (uint32_t t = 0; t < 8 && blk * 8 + t < K; t++) {
            uint32_t u; memcpy(&u, buf + 4 * t, 4);
            const uint32_t a = u & (r - 1);
            const uint32_t b = a ^ (uint32_t)(1 + (((uint64_t)(r - 1) * u) >> 32));
            f[blk * 8 + t] = (uint16_t)a; s[blk * 8 + t] = (uint16_t)b;
        }
    }
}

// Encode 16 integers in [-127, 127] as one bfp8_b face row: returns the shared exponent byte, writes 16 data bytes.
inline uint8_t enc16(const int8_t* v, uint8_t* out) {
    int mx = 0;
    for (int t = 0; t < 16; t++) mx = std::max(mx, std::abs((int)v[t]));
    if (mx == 0) { memset(out, 0, 16); return 0; }
    const int e = 31 - __builtin_clz((unsigned)mx);   // floor(log2 max)
    for (int t = 0; t < 16; t++) {
        const int a = std::abs((int)v[t]);
        out[t] = (uint8_t)((v[t] < 0 ? 0x80 : 0) | ((a << (6 - e)) & 0x7F));
    }
    return (uint8_t)(127 + e);
}

// Tile from a 32 x 32 int8 block (row-major, stride ld)
inline void enc_tile(const int8_t* x, uint32_t ld, uint8_t* t) {
    for (int f = 0; f < 4; f++)
        for (int i = 0; i < 16; i++) {
            const int row = (f / 2) * 16 + i, col = (f % 2) * 16;
            t[f * 16 + i] = enc16(x + (size_t)row * ld + col, t + 64 + f * 256 + i * 16);
        }
}


// ----- B' generator, AVX2/AVX-512 (byte-identical to pb_gen_b)
typedef uint32_t v16u __attribute__((vector_size(64)));
static inline v16u vror(v16u x, int n) { return (x >> n) | (x << (32 - n)); }
#define PB3V_G(a, b, c, d, i, j)                                       \
    do {                                                               \
        a = a + b + m[pb3::sched<RR>::idx(i)]; d = vror(d ^ a, 16);    \
        c = c + d;                             b = vror(b ^ c, 12);    \
        a = a + b + m[pb3::sched<RR>::idx(j)]; d = vror(d ^ a, 8);     \
        c = c + d;                             b = vror(b ^ c, 7);     \
    } while (0)
template <int RR>
static inline __attribute__((always_inline)) void vround(const v16u* m, v16u* s) {
    PB3V_G(s[0], s[4], s[8], s[12], 0, 1);
    PB3V_G(s[1], s[5], s[9], s[13], 2, 3);
    PB3V_G(s[2], s[6], s[10], s[14], 4, 5);
    PB3V_G(s[3], s[7], s[11], s[15], 6, 7);
    PB3V_G(s[0], s[5], s[10], s[15], 8, 9);
    PB3V_G(s[1], s[6], s[11], s[12], 10, 11);
    PB3V_G(s[2], s[7], s[8], s[13], 12, 13);
    PB3V_G(s[3], s[4], s[9], s[14], 14, 15);
}
#undef PB3V_G

// 16 PRNG blocks (slot 0, indices idx0 .. idx0 + 15) -> out[16][32]
static inline void prng16(const uint32_t* key, char side, uint32_t idx0, uint8_t (*out)[32]) {
    uint32_t mw[16] = {0};
    label_words(side, mw);
    v16u m[16], s[16];
    for (int i = 0; i < 16; i++) m[i] = (v16u){} + mw[i];
    for (int l = 0; l < 16; l++) m[0][l] = idx0 + l + 1;
    for (int i = 0; i < 8; i++) s[i] = (v16u){} + key[i];
    s[8] = (v16u){} + 0x6A09E667u; s[9] = (v16u){} + 0xBB67AE85u; s[10] = (v16u){} + 0x3C6EF372u; s[11] = (v16u){} + 0xA54FF53Au;
    s[12] = (v16u){}; s[13] = (v16u){}; s[14] = (v16u){} + 64u; s[15] = (v16u){} + (uint32_t)(1 | 2 | 8 | 16);
    vround<0>(m, s); vround<1>(m, s); vround<2>(m, s); vround<3>(m, s); vround<4>(m, s); vround<5>(m, s); vround<6>(m, s);
    for (int w = 0; w < 8; w++) {
        const v16u d = s[w] ^ s[w + 8];
        for (int l = 0; l < 16; l++) { const uint32_t x = d[l]; memcpy(&out[l][4 * w], &x, 4); }
    }
}

// Two bfp8 face rows (16 + 16 values in the two 128-bit lanes of v) -> exponent bytes e0/e1, data to d0/d1
static inline void enc32(__m256i v, uint8_t* e0, uint8_t* d0, uint8_t* e1, uint8_t* d1) {
    const __m256i a = _mm256_abs_epi8(v);
    __m256i mx = _mm256_max_epu8(a, _mm256_shuffle_epi32(a, 0x4E));
    mx = _mm256_max_epu8(mx, _mm256_shuffle_epi32(mx, 0xB1));
    mx = _mm256_max_epu8(mx, _mm256_srli_epi32(mx, 16));
    mx = _mm256_max_epu8(mx, _mm256_srli_epi16(mx, 8));
    const uint32_t m0 = (uint32_t)_mm256_extract_epi8(mx, 0), m1 = (uint32_t)_mm256_extract_epi8(mx, 16);
    const __m256i sg = _mm256_and_si256(v, _mm256_set1_epi8((char)0x80));
    const __m128i a0 = _mm256_castsi256_si128(a), a1 = _mm256_extracti128_si256(a, 1);
    const __m128i s0 = _mm256_castsi256_si128(sg), s1 = _mm256_extracti128_si256(sg, 1);
    if (m0) {
        const int e = 31 - __builtin_clz(m0);
        *e0 = (uint8_t)(127 + e);
        _mm_storeu_si128((__m128i*)d0, _mm_or_si128(_mm_sll_epi16(a0, _mm_cvtsi32_si128(6 - e)), s0));
    } else {
        *e0 = 0;
        _mm_storeu_si128((__m128i*)d0, _mm_setzero_si128());
    }
    if (m1) {
        const int e = 31 - __builtin_clz(m1);
        *e1 = (uint8_t)(127 + e);
        _mm_storeu_si128((__m128i*)d1, _mm_or_si128(_mm_sll_epi16(a1, _mm_cvtsi32_si128(6 - e)), s1));
    } else {
        *e1 = 0;
        _mm_storeu_si128((__m128i*)d1, _mm_setzero_si128());
    }
}

template <typename F>
void parallel(uint32_t n, int nth, F fn) {
    nth = std::max(1, std::min<int>(nth, (int)n));
    std::vector<std::thread> th;
    for (int t = 0; t < nth; t++) th.emplace_back([=]() { for (uint32_t i = t; i < n; i += nth) fn(i); });
    for (auto& x : th) x.join();
}

}  // namespace

extern "C" {
int pb_gen_a_fast(const uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint8_t*, int);
int pb_gen_b_fast(const uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint8_t*, int);

// E_A (m x dpl) into A' tiles: tile (mt, kt) at page mt * rps + kt / apt, byte (kt % apt) * 1088 of a page of apt
// tiles. Optional int8 copy (m x dpl). Pages beyond the data (row stride padding) are left untouched.
int pb_gen_a(const uint8_t* seed, uint32_t m, uint32_t dpl, uint32_t r, uint32_t apt, uint32_t rps, uint8_t* out,
             int8_t* out_i8, int nth) {
    if (m % 32 || dpl % 32 || r % 32 || r > 1024 || (dpl / 32) % apt) return -1;
    if (r == 128 && dpl % 64 == 0 && !out_i8 && !std::getenv("PB_GEN_REF")) return pb_gen_a_fast(seed, m, dpl, r, apt, rps, out, nth);
    uint32_t key[8];
    load_key(seed, key);
    std::vector<uint16_t> f, s;
    pairs(key, 'A', dpl, r, f, s);
    const uint32_t Kt = dpl / 32;
    parallel(m / 32, nth, [&](uint32_t mt) {
        std::vector<int8_t> al(r), blk((size_t)32 * dpl);
        for (uint32_t i = 0; i < 32; i++) {
            uniform_row(key, 'A', mt * 32 + i, r, al.data());
            int8_t* row = blk.data() + (size_t)i * dpl;
            for (uint32_t l = 0; l < dpl; l++) row[l] = (int8_t)(al[f[l]] - al[s[l]]);
        }
        if (out_i8) memcpy(out_i8 + (size_t)mt * 32 * dpl, blk.data(), blk.size());
        for (uint32_t kt = 0; kt < Kt; kt++)
            enc_tile(blk.data() + kt * 32, dpl, out + ((size_t)mt * rps + kt / apt) * apt * TB + (size_t)(kt % apt) * TB);
    });
    return 0;
}

// E_B (dpl x n) into B' panel pages: group g = tile columns g*ct .. g*ct+ct-1, page (g, kg) holds K tiles
// kg*kgt .. kg*kgt+kgt-1 in (k, c) order. Optional int8 copy (dpl x n, row-major).
int pb_gen_b(const uint8_t* seed, uint32_t n, uint32_t dpl, uint32_t r, uint32_t ct, uint32_t kgt, uint8_t* out,
             int8_t* out_i8, int nth) {
    const uint32_t Kt = dpl / 32;
    if (n % (32 * ct) || dpl % 32 || Kt % kgt || r % 32 || r > 1024) return -1;
    if (r == 128 && !out_i8 && !std::getenv("PB_GEN_REF") && !std::getenv("PB_BMASK")) return pb_gen_b_fast(seed, n, dpl, r, ct, kgt, out, nth);
    uint32_t key[8];
    load_key(seed, key);
    std::vector<uint16_t> f, s;
    pairs(key, 'B', dpl, r, f, s);
    const uint32_t Nt = n / 32;
    // PB_BMASK (negative control only, wrong hashes): AND every E_B value with this mask; a golden check must then fail
    const int8_t bmask = std::getenv("PB_BMASK") ? (int8_t)atoi(std::getenv("PB_BMASK")) : (int8_t)-1;
    parallel(Nt, nth, [&](uint32_t nt) {
        std::vector<int8_t> br(r), colmaj((size_t)32 * dpl), blk((size_t)dpl * 32);
        for (uint32_t jj = 0; jj < 32; jj++) {
            uniform_row(key, 'B', nt * 32 + jj, r, br.data());
            int8_t* c = colmaj.data() + (size_t)jj * dpl;
            for (uint32_t l = 0; l < dpl; l++) c[l] = (int8_t)((br[f[l]] - br[s[l]]) & bmask);
        }
        for (uint32_t l = 0; l < dpl; l++)   // transpose to dpl x 32
            for (uint32_t jj = 0; jj < 32; jj++) blk[(size_t)l * 32 + jj] = colmaj[(size_t)jj * dpl + l];
        if (out_i8)
            for (uint32_t l = 0; l < dpl; l++) memcpy(out_i8 + (size_t)l * n + nt * 32, blk.data() + (size_t)l * 32, 32);
        const uint32_t g = nt / ct, c = nt % ct;
        for (uint32_t kt = 0; kt < Kt; kt++) {
            const size_t page = (size_t)g * (Kt / kgt) + kt / kgt;
            enc_tile(blk.data() + (size_t)kt * 32 * 32, 32, out + page * kgt * ct * TB + (size_t)((kt % kgt) * ct + c) * TB);
        }
    });
    return 0;
}

// Same output as pb_gen_b (r = 128 only), vectorized: rows are generated 16 PRNG blocks at a time, kept transposed
// (UT[k][jj]), so each E_B row l of a tile column is UT[f[l]] - UT[s[l]] (32 bytes), encoded in place.
int pb_gen_b_fast(const uint8_t* seed, uint32_t n, uint32_t dpl, uint32_t r, uint32_t ct, uint32_t kgt, uint8_t* out, int nth) {
    const uint32_t Kt = dpl / 32;
    if (r != 128 || n % (32 * ct) || dpl % 32 || Kt % kgt) return -1;
    uint32_t key[8];
    load_key(seed, key);
    std::vector<uint16_t> f, s;
    pairs(key, 'B', dpl, r, f, s);
    const uint32_t Nt = n / 32;
    // PB_BMASK (negative control only, wrong hashes): AND every E_B value with this mask; a golden check must then fail
    const int8_t bmask = std::getenv("PB_BMASK") ? (int8_t)atoi(std::getenv("PB_BMASK")) : (int8_t)-1;
    parallel(Nt, nth, [&](uint32_t nt) {
        alignas(64) uint8_t blk[128][32];      // 32 rows x 4 blocks of 32 bytes, block index = jj * 4 + b
        alignas(64) int8_t ut[128][32];        // ut[k][jj] = uniform value k of row jj
        for (uint32_t q = 0; q < 8; q++) prng16(key, 'B', nt * 128 + q * 16, &blk[q * 16]);
        for (uint32_t jj = 0; jj < 32; jj++)
            for (uint32_t k = 0; k < 128; k++) ut[k][jj] = (int8_t)((blk[jj * 4 + k / 32][k % 32] & 63) - 32);
        const uint32_t g = nt / ct, c = nt % ct;
        for (uint32_t kt = 0; kt < Kt; kt++) {
            uint8_t* t = out + ((size_t)g * (Kt / kgt) + kt / kgt) * kgt * ct * TB + (size_t)((kt % kgt) * ct + c) * TB;
            for (uint32_t li = 0; li < 32; li++) {
                const uint32_t l = kt * 32 + li, i = li % 16, fb = (li / 16) * 2;
                const __m256i v = _mm256_sub_epi8(_mm256_load_si256((const __m256i*)ut[f[l]]), _mm256_load_si256((const __m256i*)ut[s[l]]));
                enc32(v, t + fb * 16 + i, t + 64 + fb * 256 + i * 16, t + (fb + 1) * 16 + i, t + 64 + (fb + 1) * 256 + i * 16);
            }
        }
    });
    return 0;
}

// Same output as pb_gen_a without the int8 copy (r = 128 only): each E_A row is gathered 64 columns at a time with
// AVX-512 VBMI byte permutes from its 128 uniform values.
int pb_gen_a_fast(const uint8_t* seed, uint32_t m, uint32_t dpl, uint32_t r, uint32_t apt, uint32_t rps, uint8_t* out, int nth) {
    if (r != 128 || m % 32 || dpl % 64 || (dpl / 32) % apt) return -1;
    uint32_t key[8];
    load_key(seed, key);
    std::vector<uint16_t> f16, s16;
    pairs(key, 'A', dpl, r, f16, s16);
    std::vector<uint8_t> fb(dpl), sb(dpl);
    for (uint32_t l = 0; l < dpl; l++) { fb[l] = (uint8_t)f16[l]; sb[l] = (uint8_t)s16[l]; }
    parallel(m / 32, nth, [&](uint32_t mt) {
        alignas(64) uint8_t blk[128][32];      // rows i = 0..31, 4 blocks each: block index = i * 4 + b
        for (uint32_t q = 0; q < 8; q++) prng16(key, 'A', mt * 128 + q * 16, &blk[q * 16]);
        const __m512i m63 = _mm512_set1_epi8(63), m32 = _mm512_set1_epi8(32);
        for (uint32_t i = 0; i < 32; i++) {
            const __m512i lo = _mm512_sub_epi8(_mm512_and_si512(_mm512_loadu_si512(blk[i * 4]), m63), m32);
            const __m512i hi = _mm512_sub_epi8(_mm512_and_si512(_mm512_loadu_si512(blk[i * 4 + 2]), m63), m32);
            const uint32_t fr = i % 16, fh = (i / 16) * 2;
            for (uint32_t l0 = 0; l0 < dpl; l0 += 64) {
                const __m512i e = _mm512_sub_epi8(_mm512_permutex2var_epi8(lo, _mm512_loadu_si512(&fb[l0]), hi),
                                                  _mm512_permutex2var_epi8(lo, _mm512_loadu_si512(&sb[l0]), hi));
                for (uint32_t h = 0; h < 2; h++) {
                    const uint32_t kt = l0 / 32 + h;
                    uint8_t* t = out + ((size_t)mt * rps + kt / apt) * apt * TB + (size_t)(kt % apt) * TB;
                    const __m256i v = h ? _mm512_extracti64x4_epi64(e, 1) : _mm512_castsi512_si256(e);
                    enc32(v, t + fh * 16 + fr, t + 64 + fh * 256 + fr * 16, t + (fh + 1) * 16 + fr, t + 64 + (fh + 1) * 256 + fr * 16);
                }
            }
        }
    });
    return 0;
}

// Test hooks: uniform rows and pairs as the golden model defines them
int pb_uniform_rows(const uint8_t* seed, char side, uint32_t row0, uint32_t nrows, uint32_t r, int8_t* out) {
    uint32_t key[8];
    load_key(seed, key);
    for (uint32_t i = 0; i < nrows; i++) uniform_row(key, side, row0 + i, r, out + (size_t)i * r);
    return 0;
}
int pb_pairs(const uint8_t* seed, char side, uint32_t K, uint32_t r, int32_t* out) {
    uint32_t key[8];
    load_key(seed, key);
    std::vector<uint16_t> f, s;
    pairs(key, side, K, r, f, s);
    for (uint32_t l = 0; l < K; l++) { out[2 * l] = f[l]; out[2 * l + 1] = s[l]; }
    return 0;
}
int pb_enc_tiles(const int8_t* x, uint32_t R, uint32_t C, uint8_t* out) {   // R x C row-major -> tiles row-major
    for (uint32_t rt = 0; rt < R / 32; rt++)
        for (uint32_t c = 0; c < C / 32; c++) enc_tile(x + (size_t)rt * 32 * C + c * 32, C, out + ((size_t)rt * (C / 32) + c) * TB);
    return 0;
}
}
