// SPDX-License-Identifier: Apache-2.0
// One BLAKE3 compression of a single 64-byte block (flags CHUNK_START | CHUNK_END | ROOT | KEYED_HASH, counter 0,
// block_len 64, key as the chaining value): the whole keyed hash of a 64-byte message. Device and host share it.
#pragma once
#include <cstdint>

namespace pb3 {

static inline uint32_t ror(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

#define PB3_G(a, b, c, d, x, y)                         \
    do {                                                \
        a = a + b + (x); d = ror(d ^ a, 16);            \
        c = c + d;       b = ror(b ^ c, 12);            \
        a = a + b + (y); d = ror(d ^ a, 8);             \
        c = c + d;       b = ror(b ^ c, 7);             \
    } while (0)

// out[0..7] = keyed BLAKE3 of the 16 little-endian words m (key: 8 little-endian words).
static inline void keyed_hash_64(const uint32_t* key, const uint32_t* min, uint32_t* out) {
    uint32_t m[16];
    for (int i = 0; i < 16; i++) m[i] = min[i];
    uint32_t s0 = key[0], s1 = key[1], s2 = key[2], s3 = key[3], s4 = key[4], s5 = key[5], s6 = key[6], s7 = key[7];
    uint32_t s8 = 0x6A09E667u, s9 = 0xBB67AE85u, s10 = 0x3C6EF372u, s11 = 0xA54FF53Au;
    uint32_t s12 = 0, s13 = 0, s14 = 64, s15 = 1 | 2 | 8 | 16;
    for (int r = 0; r < 7; r++) {
        PB3_G(s0, s4, s8, s12, m[0], m[1]);
        PB3_G(s1, s5, s9, s13, m[2], m[3]);
        PB3_G(s2, s6, s10, s14, m[4], m[5]);
        PB3_G(s3, s7, s11, s15, m[6], m[7]);
        PB3_G(s0, s5, s10, s15, m[8], m[9]);
        PB3_G(s1, s6, s11, s12, m[10], m[11]);
        PB3_G(s2, s7, s8, s13, m[12], m[13]);
        PB3_G(s3, s4, s9, s14, m[14], m[15]);
        if (r < 6) {   // message permutation 2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8
            const uint32_t t0 = m[0], t1 = m[1], t2 = m[2], t3 = m[3], t4 = m[4], t5 = m[5], t6 = m[6], t7 = m[7];
            const uint32_t t8 = m[8], t9 = m[9], t10 = m[10], t11 = m[11], t12 = m[12], t13 = m[13], t14 = m[14], t15 = m[15];
            m[0] = t2; m[1] = t6; m[2] = t3; m[3] = t10; m[4] = t7; m[5] = t0; m[6] = t4; m[7] = t13;
            m[8] = t1; m[9] = t11; m[10] = t12; m[11] = t5; m[12] = t9; m[13] = t14; m[14] = t15; m[15] = t8;
        }
    }
    out[0] = s0 ^ s8; out[1] = s1 ^ s9; out[2] = s2 ^ s10; out[3] = s3 ^ s11;
    out[4] = s4 ^ s12; out[5] = s5 ^ s13; out[6] = s6 ^ s14; out[7] = s7 ^ s15;
}
#undef PB3_G

// true if the hash read as a little-endian U256 is <= bound (both 8 little-endian words)
static inline bool le_u256_leq(const uint32_t* h, const uint32_t* bound) {
    for (int i = 7; i >= 0; i--) {
        if (h[i] < bound[i]) return true;
        if (h[i] > bound[i]) return false;
    }
    return true;
}

// Jackpot word t of face f from the transcript state tile (fp32 page, DST row-major 64 x 16): lane vectors at rows
// 4 c + f, word w of vector v at column 2 ((s_v - w) mod 8) + v; stored value S_t = J_t rotated by -13 (n_t - 1).
static inline void jackpot_from_state(const uint32_t* page, uint32_t c, uint32_t f, uint32_t nch, uint32_t* j16) {
    uint32_t n[16], s[2] = {0, 0};
    for (uint32_t t = 0; t < 16; t++) { n[t] = (nch + 15 - t) / 16; s[t / 8] += n[t]; }
    for (uint32_t t = 0; t < 16; t++) {
        const uint32_t v = t / 8, w = t % 8, p = (s[v] + 8 - w) % 8;
        const uint32_t raw = page[(4 * c + f) * 16 + 2 * p + v];
        const uint32_t rot = (13 * (n[t] - 1)) % 32;
        j16[t] = rot ? ((raw << rot) | (raw >> (32 - rot))) : raw;
    }
}


// Unrolled variant: message schedule as constants, the message in a local array (no per-round permutation copies).
template <int R>
struct sched {
    static constexpr int P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    static constexpr int idx(int i) { return R == 0 ? i : sched<R - 1>::idx(P[i]); }
};
template <>
struct sched<0> {
    static constexpr int idx(int i) { return i; }
};
#define PB3_GU(a, b, c, d, i, j)                                       \
    do {                                                               \
        a = a + b + m[sched<RR>::idx(i)]; d = ror(d ^ a, 16);          \
        c = c + d;                        b = ror(b ^ c, 12);          \
        a = a + b + m[sched<RR>::idx(j)]; d = ror(d ^ a, 8);           \
        c = c + d;                        b = ror(b ^ c, 7);           \
    } while (0)
template <int RR>
static inline __attribute__((always_inline)) void round_u(uint32_t* m, uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3,
    uint32_t& s4, uint32_t& s5, uint32_t& s6, uint32_t& s7, uint32_t& s8, uint32_t& s9, uint32_t& s10, uint32_t& s11,
    uint32_t& s12, uint32_t& s13, uint32_t& s14, uint32_t& s15) {
    PB3_GU(s0, s4, s8, s12, 0, 1);
    PB3_GU(s1, s5, s9, s13, 2, 3);
    PB3_GU(s2, s6, s10, s14, 4, 5);
    PB3_GU(s3, s7, s11, s15, 6, 7);
    PB3_GU(s0, s5, s10, s15, 8, 9);
    PB3_GU(s1, s6, s11, s12, 10, 11);
    PB3_GU(s2, s7, s8, s13, 12, 13);
    PB3_GU(s3, s4, s9, s14, 14, 15);
}
#undef PB3_GU
static inline void keyed_hash_64_unrolled(const uint32_t* key, uint32_t* m, uint32_t* out) {
    uint32_t s0 = key[0], s1 = key[1], s2 = key[2], s3 = key[3], s4 = key[4], s5 = key[5], s6 = key[6], s7 = key[7];
    uint32_t s8 = 0x6A09E667u, s9 = 0xBB67AE85u, s10 = 0x3C6EF372u, s11 = 0xA54FF53Au;
    uint32_t s12 = 0, s13 = 0, s14 = 64, s15 = 1 | 2 | 8 | 16;
    round_u<0>(m, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15);
    round_u<1>(m, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15);
    round_u<2>(m, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15);
    round_u<3>(m, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15);
    round_u<4>(m, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15);
    round_u<5>(m, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15);
    round_u<6>(m, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15);
    out[0] = s0 ^ s8; out[1] = s1 ^ s9; out[2] = s2 ^ s10; out[3] = s3 ^ s11;
    out[4] = s4 ^ s12; out[5] = s5 ^ s13; out[6] = s6 ^ s14; out[7] = s7 ^ s15;
}

// Compile-time readout plan for NCH chunks: word t of face f is at page word (4 c + f) * 16 + OFF[t], rotated by ROT[t].
template <uint32_t NCH>
struct plan {
    static constexpr uint32_t n(uint32_t t) { return (NCH + 15 - t) / 16; }
    static constexpr uint32_t s(uint32_t v) { uint32_t a = 0; for (uint32_t w = 0; w < 8; w++) a += n(8 * v + w); return a; }
    static constexpr uint32_t off(uint32_t t) { return 2 * ((s(t / 8) + 8 - t % 8) % 8) + t / 8; }
    static constexpr uint32_t rot(uint32_t t) { return (13 * (n(t) - 1)) % 32; }
};
template <uint32_t NCH, uint32_t T>
static inline __attribute__((always_inline)) void ext1(const volatile uint32_t* row, uint32_t* j16) {
    constexpr uint32_t o = plan<NCH>::off(T), r = plan<NCH>::rot(T);
    const uint32_t x = row[o];
    j16[T] = r ? ((x << r) | (x >> ((32 - r) & 31))) : x;
}
template <uint32_t NCH>
static inline void jackpot_fast(const volatile uint32_t* row, uint32_t* j16) {   // row = page + (4 c + f) * 16
    ext1<NCH, 0>(row, j16); ext1<NCH, 1>(row, j16); ext1<NCH, 2>(row, j16); ext1<NCH, 3>(row, j16);
    ext1<NCH, 4>(row, j16); ext1<NCH, 5>(row, j16); ext1<NCH, 6>(row, j16); ext1<NCH, 7>(row, j16);
    ext1<NCH, 8>(row, j16); ext1<NCH, 9>(row, j16); ext1<NCH, 10>(row, j16); ext1<NCH, 11>(row, j16);
    ext1<NCH, 12>(row, j16); ext1<NCH, 13>(row, j16); ext1<NCH, 14>(row, j16); ext1<NCH, 15>(row, j16);
}

}  // namespace pb3
