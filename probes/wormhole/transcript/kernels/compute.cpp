// SPDX-License-Identifier: Apache-2.0
// WH P2 compute (port of probes/transcript/probe): exact integer GEMM with the Pearl hash transcript on the SFPU.
// DST (fp32, full sync) holds two block rows of CT <= 3 tiles, row r at tiles 4r .. 4r + CT - 1 (DST half r); tile 4r + 3
// is the transcript state of row r. Accumulators start at BIAS = 2^23 + 2^22 (fp32 0x4B400000), so the raw fp32 bits
// carry acc + 2^22 in the mantissa (see probes/transcript/proto/transcript.py). Rows alternate: math runs row r while the transcript
// thread works on row r ^ 1 in the other DST half; MATH_PACK (max 2) counts row chunks handed over.
// TR 0: no transcript (bias fill and hand-over only); TR 1: transcript on the pack thread (T2); TR 2: transcript on
// the math thread (T1) after each row chunk, serial with the MVMULs; TR 3: transcript on T2 with no MVMULs (its own cost);
// TR 4 (timing only, wrong results): T2 runs the transcript on the DST half that math is writing at the time.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

#include "../../../../wormhole/transcript_wh.h"


void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0), KB = get_compile_time_arg_val(1), Kt = get_compile_time_arg_val(2);
    constexpr uint32_t nRB = get_compile_time_arg_val(3), nCB = get_compile_time_arg_val(4), TR = get_compile_time_arg_val(5);
    constexpr uint32_t DUMPC = get_compile_time_arg_val(6), cb_a = get_compile_time_arg_val(7), cb_b = get_compile_time_arg_val(8);
    constexpr uint32_t cb_j = get_compile_time_arg_val(9);
    constexpr uint32_t RT = 2, NCH = Kt / KB, NBLK = nRB * nCB;
    static_assert(KB == 4, "one Pearl chunk (128 of K) per hand-over");
    static_assert(CT >= 1 && CT <= 4 && (TR == 0 || CT <= 3), "the transcript needs tile 4r + 3 for state");
    constexpr uint32_t MARK = TR ? 3 : CT - 1;   // tile packed once per block row (state tile, or a marker)
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_j);
    // Start-up handshake: math initialises MATH_PACK before the pack thread waits on it; the pack thread fills the bias
    // before the first MVMUL.
    MATH((TTI_SEMINIT(2, 0, p_stall::SEMAPHORE_1)));
    MATH((ckernel::tensix_sync()));
    MATH((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1)));
    PACK(((void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId)));
    matmul_block_init(cb_a, cb_b, 0, CT, 1, KB);
    if constexpr (TR != 2) {
        PACK((tr::sfpu_thread_init()));
        PACK((tr::fill_row<0, CT>()));
        PACK((tr::fill_row<1, CT>()));
        PACK((TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::WAIT_SFPU)));
        PACK((ckernel::tensix_sync()));
        PACK((ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 2)));
        MATH(((void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
    }
    for (uint32_t blk = 0; blk < NBLK; blk++) {
        for (uint32_t c = 0; c < NCH; c++) {
            cb_wait_front(cb_a, RT * KB);
            cb_wait_front(cb_b, KB * CT);
            const bool last = c + 1 == NCH;
            for (uint32_t r = 0; r < RT; r++) {
                MATH((ckernel::math::math_dest_wait()));
                if constexpr (TR == 2) {
                    if (c == 0) {
                        MATH((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH | p_stall::SFPU1)));
                        MATH((ckernel::math::set_addr_mod_base()));
                        MATH((tr::sfpu_thread_init<false>()));
                        MATH((r ? tr::fill_row<1, CT>() : tr::fill_row<0, CT>()));
                        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                        MATH((ckernel::math::clear_addr_mod_base()));
                    }
                }
                if constexpr (TR != 3) for (uint32_t k = 0; k < KB; k++) matmul_block(cb_a, cb_b, r * KB + k, k * CT, 4 * r, 0, CT, 1, KB);
                if constexpr (TR == 2) {
                    MATH((TTI_STALLWAIT(p_stall::STALL_CFG | p_stall::STALL_SFPU, p_stall::MATH)));
                    MATH((TTI_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 0)));
                    MATH((TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D)));
                    MATH((ckernel::math::set_addr_mod_base()));
                    MATH((r ? tr::row_chunk<1, CT>(c) : tr::row_chunk<0, CT>(c)));
                    MATH((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU)));
                    MATH((ckernel::math::clear_addr_mod_base()));
                }
                MATH((ckernel::math::set_math_semaphores()));
                PACK((TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO)));
                if constexpr (TR == 1 || TR == 3) PACK((r ? tr::row_chunk<1, CT>(c) : tr::row_chunk<0, CT>(c)));
                if constexpr (TR == 4) PACK((r ? tr::row_chunk<0, CT>(c) : tr::row_chunk<1, CT>(c)));   // timing only: the half math is writing
                if (last) {
                    PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
                    cb_reserve_back(cb_j, DUMPC ? CT + 1 : 1);
                    if constexpr (DUMPC) for (uint32_t t = 0; t < CT; t++) pack_tile(4 * r + t, cb_j);
                    pack_tile(4 * r + MARK, cb_j);
                    cb_push_back(cb_j, DUMPC ? CT + 1 : 1);
                    if constexpr (TR != 2) {
                        if (blk + 1 < NBLK) {
                            PACK((TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK)));
                            PACK((r ? tr::fill_row<1, CT>() : tr::fill_row<0, CT>()));
                        }
                    }
                }
                PACK((ckernel::t6_semaphore_get<p_stall::WAIT_SFPU | p_stall::PACK>(semaphore::MATH_PACK)));
            }
            cb_pop_front(cb_a, RT * KB);
            cb_pop_front(cb_b, KB * CT);
        }
    }
}
