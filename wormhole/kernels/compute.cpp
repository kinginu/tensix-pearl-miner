// SPDX-License-Identifier: Apache-2.0
// WH miner compute (Wormhole counterpart of blackhole/kernels): the transcript-grid block schedule (2 x CT accumulators in DST over all of K, transcript on the pack thread) run once
// per B' panel. cb_b holds two panels; the writer loads panel p + 2 while panels p and p + 1 are resident, and each
// panel is popped after the last row block that uses it. After the last chunk of a block row the state tile is packed
// to cb_j (NCRISC hashes) and cb_j2 (BRISC hashes the other faces).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

#include "../transcript_wh.h"
#include "fold_mop.h"
#include "w6.h"

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0), KB = get_compile_time_arg_val(1), Kt = get_compile_time_arg_val(2);
    constexpr uint32_t nRB = get_compile_time_arg_val(3), cb_a = get_compile_time_arg_val(4), cb_b = get_compile_time_arg_val(5);
    constexpr uint32_t cb_j = get_compile_time_arg_val(6), cb_j2 = get_compile_time_arg_val(7), P = get_compile_time_arg_val(8);
    constexpr uint32_t RT = 2, NCH = Kt / KB, PANEL = Kt * CT, ACH = PB_W6 ? KB : RT * KB, AR = PB_W6 ? 0 : KB;
    static_assert(!PB_W6 || P % 2 == 0, "PB_W6: X and Y chains of P / 2 panels each");
#ifndef PB_HO
#define PB_HO 0   // dev.cpp PB_HO=1: no math STALLWAIT before the hand-over to the pack thread
#endif
#ifndef PB_DEFER
#define PB_DEFER 0   // dev.cpp PB_DEFER=1: the state tile of a block row is packed at the next visit of its Dst half
#endif
#ifndef PB_FOLD
#define PB_FOLD 0   // dev.cpp PB_FOLD=3: one MOP per row-chunk (fold_mop.h)
#endif
    constexpr bool HO = PB_HO, DEFER = PB_DEFER, FOLD = PB_FOLD == 3;
    [[maybe_unused]] bool pend[RT] = {};
    static_assert(KB == 4 && CT >= 1 && CT <= 3, "one Pearl chunk per hand-over; tile 4r + 3 holds the state");
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_j);
    MATH((TTI_SEMINIT(2, 0, p_stall::SEMAPHORE_1)));
    MATH((ckernel::tensix_sync()));
    MATH((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1)));
    PACK(((void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId)));
    matmul_block_init(cb_a, cb_b, 0, CT, 1, KB);
    if constexpr (FOLD) MATH((pb_chunk_mop_init<CT, KB>()));
    PACK((tr::sfpu_thread_init()));
    PACK((tr::fill_row<0, CT>()));
    PACK((tr::fill_row<1, CT>()));
    PACK((TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::WAIT_SFPU)));
    PACK((ckernel::tensix_sync()));
    PACK((ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 2)));
    MATH(((void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
    for (uint32_t p = 0; p < P; p++) {
        cb_wait_front(cb_b, PB_W6 ? 2 * PANEL : PANEL);
        const bool last_panel = p + 1 == P;
        // W6 (w6.h): the front one of the two resident panels is Y in even segments; the other's offset wraps
#if PB_W6
        const uint32_t nxt = p % 3 == 2 ? 0u - 2 * PANEL : PANEL, boff[RT] = {p % 2 == 0 ? nxt : 0u, p % 2 == 0 ? 0u : nxt};
#define W6OFF(r) boff[r]
#else
#define W6OFF(r) 0
#endif
        for (uint32_t rb = 0; rb < nRB; rb++) {
            for (uint32_t c = 0; c < NCH; c++) {
                cb_wait_front(cb_a, ACH);
                const bool last = c + 1 == NCH;
                for (uint32_t r = 0; r < RT; r++) {
                    MATH((ckernel::math::math_dest_wait()));
                    if constexpr (FOLD) {
                        for (uint32_t k = 0; k < KB; k++) UNPACK((llk_unpack_AB_matmul(cb_a, cb_b, r * AR + k, W6OFF(r) + (c * KB + k) * CT, CT, 1, KB)));
                        MATH((pb_chunk_math<CT, KB>(r)));
                    } else {
                        for (uint32_t k = 0; k < KB; k++) matmul_block(cb_a, cb_b, r * AR + k, W6OFF(r) + (c * KB + k) * CT, 4 * r, 0, CT, 1, KB);
                    }
                    // HO: no wait for the FPU; the transcript reads the tile written last more than 100 instructions later
                    if constexpr (HO && CT > 1) MATH((TTI_SEMPOST(semaphore::t6_sem(semaphore::MATH_PACK))));
                    else MATH((ckernel::math::set_math_semaphores()));
                    PACK((TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO)));
                    if constexpr (DEFER) {   // the previous block row's state, before this chunk's first jackpot store
                        if (pend[r]) {
                            pend[r] = false;
                            cb_reserve_back(cb_j, 1);
                            pack_tile(4 * r + 3, cb_j);
                            cb_push_back(cb_j, 1);
                            cb_reserve_back(cb_j2, 1);
                            pack_tile(4 * r + 3, cb_j2);
                            cb_push_back(cb_j2, 1);
                            PACK((TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK)));
                        }
                    }
                    PACK((r ? tr::row_chunk<1, CT>(c) : tr::row_chunk<0, CT>(c)));
                    if (DEFER && last && (rb + 1 < nRB || !last_panel)) {
                        PACK((r ? tr::fill_row<1, CT>() : tr::fill_row<0, CT>()));
                        pend[r] = true;
                    } else if (last) {
                        PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
                        cb_reserve_back(cb_j, 1);
                        pack_tile(4 * r + 3, cb_j);
                        cb_push_back(cb_j, 1);
                        cb_reserve_back(cb_j2, 1);
                        pack_tile(4 * r + 3, cb_j2);
                        cb_push_back(cb_j2, 1);
                        PACK((TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK)));
                        if (rb + 1 < nRB || !last_panel) PACK((r ? tr::fill_row<1, CT>() : tr::fill_row<0, CT>()));
                    }
                    PACK((ckernel::t6_semaphore_get<p_stall::WAIT_SFPU | p_stall::PACK>(semaphore::MATH_PACK)));
                }
                cb_pop_front(cb_a, ACH);
            }
        }
        cb_pop_front(cb_b, PANEL);
#if PB_W6
        if (last_panel) cb_pop_front(cb_b, PANEL);   // y0 again; one panel per pop keeps each pop inside the ring
#endif
    }
    cb_reserve_back(cb_j, 1);   // end marker: the writer stamps the end of compute
    pack_tile(0, cb_j);
    cb_push_back(cb_j, 1);
}
