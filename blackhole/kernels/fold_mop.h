// SPDX-License-Identifier: Apache-2.0
// HiFi2 matmul MOP without the end op: the stock MOP runs the 16-MVMUL replay once per fidelity phase and then a
// SETRWC (clear SrcA valid, counters and fidelity to 0). Here the last MVMUL of the last phase does that itself.
#pragma once
#ifdef TRISC_MATH
#include "ckernel_template.h"

inline void pb_fold_mop() {
    using namespace ckernel;
    // as ADDR_MOD_5 (reset SrcA/SrcB/Dst counters) but clearing the fidelity phase instead of incrementing it
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_6);
    // replay entries 0..14 are the first 15 MVMULs of the stock 32x32 sequence; entry 15 (ADDR_MOD_5) becomes loop op 1
    ckernel_template tmp(1, 2, TT_OP_REPLAY(math::replay_buf_offset, 15, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_6, 0));
    tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_6, 0));
    tmp.program();
}

// One MOP per K-step over all CT tiles of a block row: Dst's carriage-return register holds the tile base, so the
// phase end returns to it and the tile end advances it by one tile; no SETC16 or SETRWC between tiles.
inline bool pb_kstep_mine;   // this MOP is programmed (set by the init, not by static initialisation)

template <uint32_t CT>
inline void pb_kstep_mop_init() {
    using namespace ckernel;
    // phase end: as the stock ADDR_MOD_5, but Dst returns to the tile base (cr) instead of 0
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(ADDR_MOD_5);
    // tile end: next tile base (one 32x32 tile = 64 Dst rows), fidelity back to phase 0
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3);
    // K-step end: everything to 0, as the stock end op
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_6);
    // the stock 16-MVMUL order again: after a throttle episode the replay buffer holds the throttled sequence
    static constexpr uint8_t AM[16] = {0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 5};
    TT_INSN(TT_OP_REPLAY(math::replay_buf_offset, 16, 0, 1));
    for (uint32_t i = 0; i < 16; i++) TT_INSN(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, AM[i], 0));
    ckernel_template tmp(CT, 2, TT_OP_REPLAY(math::replay_buf_offset, 15, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, 0));
    tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_6, 0));
    tmp.program();
    pb_kstep_mine = true;
}

// Math side of one matmul_block(rt 1, ct CT) K-step. Falls back to the stock (throttle-aware) path whenever the
// firmware's kernel-throttle word is odd, and re-programs this MOP when it is even again.
template <uint32_t CT>
inline void pb_kstep_math(uint32_t cb_a, uint32_t cb_b, uint32_t dst) {
    using namespace ckernel;
    if (*ckernel::throttle_ptr & 1) {
        pb_kstep_mine = false;
        ckernel::matmul_block_math_dynamic_throttle(cb_a, cb_b, dst, 0, CT, 1);
        return;
    }
    if (!pb_kstep_mine) {
        pb_kstep_mop_init<CT>();
        ckernel::throttled_mop_status = 2;   // the stock wrapper re-inits its own MOP next time it runs
    }
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst);
    ckernel::ckernel_template::run();
}
// One MOP per row-chunk (KB K-steps x CT tiles): a 31-entry replay per tile, the tile base in Dst's carriage-return
// register; TOGGLE also moves the base to the other Dst half at the row-chunk end.
inline uint8_t pb_chunk_mine;   // 0: this MOP is not programmed; else 1 + the row it was programmed in

template <uint32_t CT, uint32_t KB, bool TOGGLE>
inline void pb_chunk_mop_init(uint32_t r) {
    using namespace ckernel;
    constexpr int BACK = -64 * (int)(CT - 1);   // from the last tile's base to the row base
    // phase end (inside the replay): Dst back to the tile base, next fidelity phase
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(ADDR_MOD_5);
    // tile end: next tile base, fidelity back to phase 0
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3);
    // K-step end: back to the row base
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = BACK, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_6);
    // row-chunk end: as the K-step end; TOGGLE adds 512 rows (fp32 row bit 9 selects the same half as bit 8)
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = BACK + (TOGGLE ? 512 : 0), .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_7);
    // the 16-MVMUL order of the stock 32x32 sequence (address mods 0, 1, 2, 4 as the stock init programs them)
    static constexpr uint8_t AM[15] = {0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0};
    TT_INSN(TT_OP_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU | p_stall::MATH));
    TT_INSN(TT_OP_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F));
    // recorded with run-time stores, not adjacent .ttinsn words (a fused push must not load the replay buffer)
    TT_INSN(TT_OP_REPLAY(0, 31, 0, 1));
    for (uint32_t ph = 0; ph < 2; ph++) {
        for (uint32_t i = 0; i < 15; i++) TT_INSN(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, AM[i], 0));
        if (ph == 0) TT_INSN(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    }
    ckernel_template tmp(KB, CT, TT_OP_REPLAY(0, 31, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, 0));
    tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_6, 0));
    tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_7, 0));
    tmp.program();
    // TOGGLE: the Dst base alternates 0, 512 from the row this is programmed in (512 + 512 wraps to 0)
    if constexpr (TOGGLE) TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, r ? 512 : 0);
    pb_chunk_mine = 1 + r;
}

// Math side of the KB K-steps of block row r. Throttle word odd: the stock path, and this MOP is re-programmed later.
template <uint32_t CT, uint32_t KB, bool TOGGLE>
inline void pb_chunk_math(uint32_t cb_a, uint32_t cb_b, uint32_t r) {
    using namespace ckernel;
    if (*ckernel::throttle_ptr & 1) {
        pb_chunk_mine = 0;
        for (uint32_t k = 0; k < KB; k++) ckernel::matmul_block_math_dynamic_throttle(cb_a, cb_b, 4 * r, 0, CT, 1);
        return;
    }
    if (!pb_chunk_mine) {
        pb_chunk_mop_init<CT, KB, TOGGLE>(r);
        ckernel::throttled_mop_status = 2;   // the stock wrapper re-inits its own MOP next time it runs
    }
    if constexpr (!TOGGLE) ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(4 * r);
    ckernel::ckernel_template::run();
}

#endif
