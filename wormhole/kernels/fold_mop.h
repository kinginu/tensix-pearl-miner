// SPDX-License-Identifier: Apache-2.0
// PB_FOLD=3 on Wormhole: one MOP per row-chunk (KB K-steps x CT tiles), the Wormhole form of blackhole/kernels/fold_mop.h.
// MVMUL selects ADDR_MOD_0..3; a mod with bias.incr toggles the bias bit, which adds 4 to the next MVMUL's index.
#pragma once
#ifdef TRISC_MATH
#include "ckernel_template.h"

template <uint32_t CT, uint32_t KB>
inline void pb_chunk_mop_init() {
    using namespace ckernel;
    constexpr int BACK = -64 * (int)(CT - 1);   // from the last tile's base to the row base
    // phase end (reached as index 1 + 4): Dst back to the tile base in its carriage-return register, next phase
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
        .bias = {.incr = 1},
    }
        .set(ADDR_MOD_5);
    // tile end (index 2 + 4): next tile base, fidelity back to phase 0
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
        .bias = {.incr = 1},
    }
        .set(ADDR_MOD_6);
    // K-step and row-chunk end (index 3 + 4): back to the row base
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = BACK, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
        .bias = {.incr = 1},
    }
        .set(ADDR_MOD_7);
    // the first 15 MVMULs of the stock Wormhole 32x32 sequence; entry 7 (index 0 after the bias bit) is ADDR_MOD_4
    static constexpr uint8_t AM[15] = {0, 1, 0, 2, 0, 1, 3, 0, 0, 1, 0, 2, 0, 1, 3};
    TT_INSN(TT_OP_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU | p_stall::MATH));
    TT_INSN(TT_OP_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F));
    TT_INSN(TT_OP_REPLAY(0, 31, 0, 1));
    for (uint32_t ph = 0; ph < 2; ph++) {
        for (uint32_t i = 0; i < 15; i++) TT_INSN(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, AM[i], 0));
        if (ph == 0) TT_INSN(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0));   // phase end, ADDR_MOD_5
    }
    ckernel_template tmp(KB, CT, TT_OP_REPLAY(0, 31, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_2, 0));
    tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0));
    tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0));
    tmp.program();
}

// Math side of the KB K-steps of block row r (Wormhole has no firmware matmul throttle)
template <uint32_t CT, uint32_t KB>
inline void pb_chunk_math(uint32_t r) {
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(4 * r);
    ckernel::ckernel_template::run();
}
#endif
