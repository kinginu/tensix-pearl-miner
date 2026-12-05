// SPDX-License-Identifier: Apache-2.0
// Pearl hash transcript on the Blackhole SFPU (raw TTI, absolute DST addressing). Include from a compute kernel after
// the compute API headers. DST is fp32 (Dst32b rows, 64 per tile); block row r uses tiles 4r .. 4r + CT - 1 and keeps
// its jackpot state in tile 4r + 3 (rows 4c .. 4c + 3: two 32-lane vectors per device tile c, even / odd columns).
// The algorithm and its proof against the golden model are in probes/transcript/proto/transcript.py.
#pragma once
#include <cstdint>

namespace tr {
constexpr uint32_t LD = 4;    // SFPLOAD / SFPSTORE mod0 INT32: raw 32-bit pattern, no conversion
constexpr uint32_t AM = 7;    // ADDR_MOD_7: no increments (programmed on every thread that issues these)

// XOR of the 8 SFPLOADs covering each face of the tile at DST row TB: faces in L0..L3 (lane layout of SFPLOAD).
template <uint32_t A>
ALWI void step() {
    TTI_SFPLOAD(4, LD, AM, A); TTI_SFPLOAD(5, LD, AM, A + 16); TTI_SFPLOAD(6, LD, AM, A + 32); TTI_SFPLOAD(7, LD, AM, A + 48);
    TTI_SFPXOR(0, 4, 0, 0); TTI_SFPXOR(0, 5, 1, 0); TTI_SFPXOR(0, 6, 2, 0); TTI_SFPXOR(0, 7, 3, 0);
}
template <uint32_t TB>
ALWI void faces() {
    TTI_SFPLOAD(0, LD, AM, TB); TTI_SFPLOAD(1, LD, AM, TB + 16); TTI_SFPLOAD(2, LD, AM, TB + 32); TTI_SFPLOAD(3, LD, AM, TB + 48);
    step<TB + 2>(); step<TB + 4>(); step<TB + 6>(); step<TB + 8>(); step<TB + 10>(); step<TB + 12>(); step<TB + 14>();
}
// L0..L3 -> L0: row group f = 8 partial lanes of face f, sign-extended from bit 22, reduced over the 8 lanes, then
// isolated in column 0 (the other 7 lanes of each group zero).
ALWI void tail() {
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPXOR(0, 1, 0, 0); TTI_SFPXOR(0, 2, 0, 0); TTI_SFPXOR(0, 3, 0, 0);
    TTI_SFPSHFT(9, 0, 0, 1); TTI_SFPSHFT((-9) & 0xfff, 0, 0, 3);
    TTI_SFPSHFT2(0, 0, 1, 3); TTI_SFPXOR(0, 1, 0, 0);
    TTI_SFPSHFT2(0, 0, 1, 3); TTI_SFPSHFT2(0, 1, 1, 3); TTI_SFPXOR(0, 1, 0, 0);
    TTI_SFPSHFT2(0, 0, 1, 3); TTI_SFPSHFT2(0, 1, 1, 3); TTI_SFPSHFT2(0, 1, 1, 3); TTI_SFPSHFT2(0, 1, 1, 3); TTI_SFPXOR(0, 1, 0, 0);
    TTI_SFPSHFT2(0, 0, 1, 4); TTI_SFPXOR(0, 1, 0, 0);
}
// Jackpot lane vector J (DST row JA, even or odd columns): J = ror1_lanes(J ^ rotl(L0, ROT)); FIRST: J = ror1(rotl(L0)).
template <uint32_t JA>
ALWI void jupd(uint32_t rot, bool first) {
    if (rot) { TT_SFPSHFT(rot, 0, 1, 5); TT_SFPSHFT((rot - 32) & 0xfff, 0, 0, 1); TTI_SFPOR(0, 1, 0, 0); }
    if (!first) { TTI_SFPLOAD(2, LD, AM, JA); TTI_SFPXOR(0, 2, 0, 0); }
    TTI_SFPSHFT2(0, 0, 0, 3);
    TTI_SFPSTORE(0, LD, AM, JA);
}
template <uint32_t R, uint32_t C>
ALWI void tile_chunk(uint32_t c) {
    constexpr uint32_t TB = (4 * R + C) * 64, S = (4 * R + 3) * 64 + 4 * C;
    faces<TB>();
    tail();
    const uint32_t t = c % 16, rot = (32 - (13 * (c / 16)) % 32) % 32;
    const bool first = c == 8 * (t / 8);
    if (t < 8) jupd<S>(rot, first); else jupd<S + 2>(rot, first);
}
template <uint32_t R, uint32_t CT>
ALWI void row_chunk(uint32_t c) {
    tile_chunk<R, 0>(c);
    if constexpr (CT > 1) tile_chunk<R, 1>(c);
    if constexpr (CT > 2) tile_chunk<R, 2>(c);
}
template <uint32_t TB>
ALWI void fill_tile() {   // L0 must hold the bias
    TTI_SFPSTORE(0, LD, AM, TB + 0);  TTI_SFPSTORE(0, LD, AM, TB + 2);  TTI_SFPSTORE(0, LD, AM, TB + 4);  TTI_SFPSTORE(0, LD, AM, TB + 6);
    TTI_SFPSTORE(0, LD, AM, TB + 8);  TTI_SFPSTORE(0, LD, AM, TB + 10); TTI_SFPSTORE(0, LD, AM, TB + 12); TTI_SFPSTORE(0, LD, AM, TB + 14);
    TTI_SFPSTORE(0, LD, AM, TB + 16); TTI_SFPSTORE(0, LD, AM, TB + 18); TTI_SFPSTORE(0, LD, AM, TB + 20); TTI_SFPSTORE(0, LD, AM, TB + 22);
    TTI_SFPSTORE(0, LD, AM, TB + 24); TTI_SFPSTORE(0, LD, AM, TB + 26); TTI_SFPSTORE(0, LD, AM, TB + 28); TTI_SFPSTORE(0, LD, AM, TB + 30);
    TTI_SFPSTORE(0, LD, AM, TB + 32); TTI_SFPSTORE(0, LD, AM, TB + 34); TTI_SFPSTORE(0, LD, AM, TB + 36); TTI_SFPSTORE(0, LD, AM, TB + 38);
    TTI_SFPSTORE(0, LD, AM, TB + 40); TTI_SFPSTORE(0, LD, AM, TB + 42); TTI_SFPSTORE(0, LD, AM, TB + 44); TTI_SFPSTORE(0, LD, AM, TB + 46);
    TTI_SFPSTORE(0, LD, AM, TB + 48); TTI_SFPSTORE(0, LD, AM, TB + 50); TTI_SFPSTORE(0, LD, AM, TB + 52); TTI_SFPSTORE(0, LD, AM, TB + 54);
    TTI_SFPSTORE(0, LD, AM, TB + 56); TTI_SFPSTORE(0, LD, AM, TB + 58); TTI_SFPSTORE(0, LD, AM, TB + 60); TTI_SFPSTORE(0, LD, AM, TB + 62);
}
template <uint32_t R, uint32_t CT>
ALWI void fill_row() {
    TTI_SFPLOADI(0, 0, 0x4B40);   // bf16 immediate -> fp32 0x4B400000 = 2^23 + 2^22
    fill_tile<(4 * R) * 64>();
    if constexpr (CT > 1) fill_tile<(4 * R + 1) * 64>();
    if constexpr (CT > 2) fill_tile<(4 * R + 2) * 64>();
    if constexpr (CT > 3) fill_tile<(4 * R + 3) * 64>();
}
// Per-thread SFPU setup for raw absolute addressing: config register, ADDR_MOD_7 = no increment, offset 0, RWC D 0.
ALWI void sfpu_thread_init() {
    TTI_SFPCONFIG(0, 0xF, 1);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    TTI_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
}  // namespace tr
