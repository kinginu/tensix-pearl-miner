// SPDX-License-Identifier: Apache-2.0
// Transcript grid compute: every core owns CT tile columns of B (a panel over all of K, resident in L1) and walks all row
// blocks of A (2 tile rows, broadcast chunk by chunk); per row block the 2 x CT accumulators live in DST over all of K
// with the hash transcript on the pack thread (see probes/transcript/probe/kernels/compute.cpp for the DST layout and hand-over).
// After the last chunk of a block row the state tile is packed to cb_j (NCRISC hashes) and, with HSPLIT, to cb_j2
// (BRISC hashes the other faces). TR 0: GEMM only (bias fill and hand-over, no transcript, no state pages).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

#include "../../common/transcript.h"

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0), KB = get_compile_time_arg_val(1), Kt = get_compile_time_arg_val(2);
    constexpr uint32_t nRB = get_compile_time_arg_val(3), TR = get_compile_time_arg_val(4), cb_a = get_compile_time_arg_val(5);
    constexpr uint32_t cb_b = get_compile_time_arg_val(6), cb_j = get_compile_time_arg_val(7), cb_j2 = get_compile_time_arg_val(8);
    constexpr uint32_t HSPLIT = get_compile_time_arg_val(9);
    constexpr uint32_t RT = 2, NCH = Kt / KB;
    static_assert(KB == 4 && CT >= 1 && CT <= 3, "one Pearl chunk per hand-over; tile 4r + 3 holds the state");
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_j);
    MATH((TTI_SEMINIT(2, 0, p_stall::SEMAPHORE_1)));
    MATH((ckernel::tensix_sync()));
    MATH((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1)));
    PACK((ckernel::mailbox_read(ckernel::ThreadId::MathThreadId)));
    matmul_block_init(cb_a, cb_b, 0, CT, 1, KB);
    PACK((tr::sfpu_thread_init()));
    PACK((tr::fill_row<0, CT>()));
    PACK((tr::fill_row<1, CT>()));
    PACK((TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::WAIT_SFPU)));
    PACK((ckernel::tensix_sync()));
    PACK((ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 2)));
    MATH((ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
    cb_wait_front(cb_b, Kt * CT);   // the B panel, never popped until the end
    for (uint32_t rb = 0; rb < nRB; rb++) {
        for (uint32_t c = 0; c < NCH; c++) {
            cb_wait_front(cb_a, RT * KB);
            const bool last = c + 1 == NCH;
            for (uint32_t r = 0; r < RT; r++) {
                MATH((ckernel::math::math_dest_wait()));
                for (uint32_t k = 0; k < KB; k++) matmul_block(cb_a, cb_b, r * KB + k, (c * KB + k) * CT, 4 * r, 0, CT, 1, KB);
                MATH((ckernel::math::set_math_semaphores()));
                PACK((TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO)));
                if constexpr (TR == 1) PACK((r ? tr::row_chunk<1, CT>(c) : tr::row_chunk<0, CT>(c)));
                if (last) {
                    if constexpr (TR == 1) {
                        PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
                        cb_reserve_back(cb_j, 1);
                        pack_tile(4 * r + 3, cb_j);
                        cb_push_back(cb_j, 1);
                        if constexpr (HSPLIT) {
                            cb_reserve_back(cb_j2, 1);
                            pack_tile(4 * r + 3, cb_j2);
                            cb_push_back(cb_j2, 1);
                        }
                        PACK((TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK)));
                    }
                    if (rb + 1 < nRB) PACK((r ? tr::fill_row<1, CT>() : tr::fill_row<0, CT>()));
                }
                PACK((ckernel::t6_semaphore_get<p_stall::WAIT_SFPU | p_stall::PACK>(semaphore::MATH_PACK)));
            }
            cb_pop_front(cb_a, RT * KB);
        }
    }
    cb_pop_front(cb_b, Kt * CT);
    cb_reserve_back(cb_j, 1);   // end marker: the writer stamps the end of compute
    pack_tile(0, cb_j);
    cb_push_back(cb_j, 1);
}
