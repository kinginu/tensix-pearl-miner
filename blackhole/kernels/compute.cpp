// SPDX-License-Identifier: Apache-2.0
// Miner compute: the transcript-grid block schedule (2 x CT accumulators in DST over all of K, transcript on the pack thread) run once
// per B' panel. cb_b holds two panels; the writer loads panel p + 2 while panels p and p + 1 are resident, and each
// panel is popped after the last row block that uses it. After the last chunk of a block row the state tile is packed
// to cb_j (NCRISC hashes) and cb_j2 (BRISC hashes the other faces).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

#include "../transcript.h"

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0), KB = get_compile_time_arg_val(1), Kt = get_compile_time_arg_val(2);
    constexpr uint32_t nRB = get_compile_time_arg_val(3), cb_a = get_compile_time_arg_val(4), cb_b = get_compile_time_arg_val(5);
    constexpr uint32_t cb_j = get_compile_time_arg_val(6), cb_j2 = get_compile_time_arg_val(7), P = get_compile_time_arg_val(8);
    constexpr uint32_t KREP = get_compile_time_arg_val(9);   // K-steps per chunk; != KB only in power tests (wrong results)
    constexpr uint32_t PWR = get_compile_time_arg_val(10), SPIN = get_compile_time_arg_val(11);   // power tests only (dev.cpp)
    constexpr uint32_t RT = 2, NCH = Kt / KB, PANEL = Kt * CT;
    if constexpr (PWR & 48) {   // each TRISC only polls (an L1 word, or with 32 a register) for SPIN wall-clock cycles
        volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        volatile tt_l1_ptr uint32_t* w = get_cb_tiles_received_ptr(cb_a);   // what cb_wait_front polls
        const uint32_t t0 = *clk;
        uint32_t x = 0;
        while (*clk - t0 < SPIN) if constexpr (!(PWR & 32)) x += *w;
        if (x == 0x12345678u) *(w + 1) = 0;   // never true; keeps the loads
        return;
    }
    static_assert(KB == 4 && CT >= 1 && CT <= 3, "one Pearl chunk per hand-over; tile 4r + 3 holds the state");
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_j);
    MATH((TTI_SEMINIT(2, 0, p_stall::SEMAPHORE_1)));
    MATH((ckernel::tensix_sync()));
    MATH((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1)));
    PACK(((void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId)));
    matmul_block_init(cb_a, cb_b, 0, CT, 1, KB);
    PACK((tr::sfpu_thread_init()));
    PACK((tr::fill_row<0, CT>()));
    PACK((tr::fill_row<1, CT>()));
    PACK((TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::WAIT_SFPU)));
    PACK((ckernel::tensix_sync()));
    PACK((ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 2)));
    MATH(((void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
    for (uint32_t p = 0; p < P; p++) {
        cb_wait_front(cb_b, PANEL);
        const bool last_panel = p + 1 == P;
        for (uint32_t rb = 0; rb < nRB; rb++) {
            for (uint32_t c = 0; c < NCH; c++) {
                cb_wait_front(cb_a, RT * KB);
                const bool last = c + 1 == NCH;
                for (uint32_t r = 0; r < RT; r++) {
                    MATH((ckernel::math::math_dest_wait()));
                    for (uint32_t k = 0; k < KREP; k++) matmul_block(cb_a, cb_b, r * KB + k % KB, (c * KB + k % KB) * CT, 4 * r, 0, CT, 1, KB);
                    MATH((ckernel::math::set_math_semaphores()));
                    PACK((TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO)));
                    if constexpr (!(PWR & 4)) PACK((r ? tr::row_chunk<1, CT>(c) : tr::row_chunk<0, CT>(c)));
                    if (last) {
                        PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
                        cb_reserve_back(cb_j, 1);
                        pack_tile(4 * r + 3, cb_j);
                        cb_push_back(cb_j, 1);
                        cb_reserve_back(cb_j2, 1);
                        pack_tile(4 * r + 3, cb_j2);
                        cb_push_back(cb_j2, 1);
                        PACK((TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK)));
                        if (!(PWR & 4) && (rb + 1 < nRB || !last_panel)) PACK((r ? tr::fill_row<1, CT>() : tr::fill_row<0, CT>()));
                    }
                    PACK((ckernel::t6_semaphore_get<p_stall::WAIT_SFPU | p_stall::PACK>(semaphore::MATH_PACK)));
                }
                cb_pop_front(cb_a, RT * KB);
            }
        }
        cb_pop_front(cb_b, PANEL);
    }
    cb_reserve_back(cb_j, 1);   // end marker: the writer stamps the end of compute
    pack_tile(0, cb_j);
    cb_push_back(cb_j, 1);
}
