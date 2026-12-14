// SPDX-License-Identifier: Apache-2.0
// Miner compute: the transcript-grid block schedule (2 x CT accumulators in DST over all of K, transcript on the pack thread) run once
// per B' panel. cb_b holds two panels; the writer loads panel p + 2 while panels p and p + 1 are resident, and each
// panel is popped after the last row block that uses it. After the last chunk of a block row the state tile is packed
// to cb_j (NCRISC hashes) and cb_j2 (BRISC hashes the other faces). Kernel switches (dev.cpp): FOLD, HO, DEFER,
// T1H, and PB_W6 (w6.h), where cb_b holds three panels and each block row pairs one A' tile row with two panels.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

#include "../transcript.h"
#include "../../common/blake3_1block.h"
#include "fold_mop.h"
#include "t1hash.h"
#include "w6.h"

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0), KB = get_compile_time_arg_val(1), Kt = get_compile_time_arg_val(2);
    constexpr uint32_t nRB = get_compile_time_arg_val(3), cb_a = get_compile_time_arg_val(4), cb_b = get_compile_time_arg_val(5);
    constexpr uint32_t cb_j = get_compile_time_arg_val(6), cb_j2 = get_compile_time_arg_val(7), P = get_compile_time_arg_val(8);
    constexpr uint32_t KREP = get_compile_time_arg_val(9);   // K-steps per chunk; != KB only in power tests (wrong results)
    constexpr uint32_t PWR = get_compile_time_arg_val(10), SPIN = get_compile_time_arg_val(11);   // power tests only (dev.cpp)
    // FOLD (fold_mop.h): 0 stock LLK MOP, 1 end op folded into the last MVMUL, 2 one MOP per K-step, 3 one MOP per
    // row-chunk, 4 the same with the Dst half toggled by the MOP itself
    constexpr uint32_t FOLD = get_compile_time_arg_val(12);
    // HO: no math STALLWAIT before the hand-over to the pack thread; DEFER: the state tile of a block row is packed at
    // the next visit of its Dst half, after the fill of the new row
    constexpr bool HO = get_compile_time_arg_val(13) != 0, DEFER = get_compile_time_arg_val(14) != 0;
    constexpr uint32_t T1H = get_compile_time_arg_val(15);   // TRISC1 hashes faces for the NCRISC (t1hash.h)
    static_assert(T1H == 0 || (FOLD >= 3 && T1H <= 2), "T1H needs the row-chunk MOP; a face per 5 row-chunks at most");
    constexpr uint32_t RT = 2, NCH = Kt / KB, PANEL = Kt * CT, ACH = PB_W6 ? KB : RT * KB, AR = PB_W6 ? 0 : KB;
    static_assert(!PB_W6 || P % 2 == 0, "PB_W6: X and Y chains of P / 2 panels each");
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
    static_assert(FOLD < 3 || KREP == KB, "the row-chunk MOP runs exactly KB K-steps");
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_j);
    MATH((TTI_SEMINIT(2, 0, p_stall::SEMAPHORE_1)));
    MATH((ckernel::tensix_sync()));
    MATH((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1)));
    PACK(((void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId)));
    matmul_block_init(cb_a, cb_b, 0, CT, 1, KB);
    if constexpr (FOLD == 1) MATH((pb_fold_mop()));
    if constexpr (FOLD == 2) MATH((pb_kstep_mop_init<CT>()));
    if constexpr (FOLD >= 3) MATH((pb_chunk_mop_init<CT, KB, FOLD == 4>(0)));
    PACK((tr::sfpu_thread_init()));
    PACK((tr::fill_row<0, CT>()));
    PACK((tr::fill_row<1, CT>()));
    PACK((TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::WAIT_SFPU)));
    PACK((ckernel::tensix_sync()));
    PACK((ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 2)));
    MATH(((void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
    [[maybe_unused]] bool pend[RT] = {};   // DEFER: the state tile of this block row is packed at its next visit
    [[maybe_unused]] uint32_t t1a = 0;
    if constexpr (T1H) t1a = get_tile_address(t1::CB, 0);   // the unpack thread hands the address to the other two
#ifdef TRISC_MATH
    [[maybe_unused]] t1::Worker<NCH, CT> t1w;
    if constexpr (T1H) t1w.init(t1::CB, t1a);
#endif
    for (uint32_t p = 0; p < P; p++) {
        cb_wait_front(cb_b, PB_W6 ? 2 * PANEL : PANEL);
        const bool last_panel = p + 1 == P;
        // W6: the two oldest panels of the 3-slot cb_b are resident; the front one is Y (half 1) in even segments. The
        // other's offset wraps from slot 2 to slot 0 (unsigned arithmetic in the unpack address, mod 2^32).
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
                    if constexpr (FOLD >= 3) {
                        for (uint32_t k = 0; k < KB; k++) UNPACK((llk_unpack_AB_matmul(cb_a, cb_b, r * AR + k, W6OFF(r) + (c * KB + k) * CT, CT, 1, KB)));
                        MATH((pb_chunk_math<CT, KB, FOLD == 4>(cb_a, cb_b, r)));
                    } else {
                        for (uint32_t k = 0; k < KREP; k++) {
                            if constexpr (FOLD == 2) {
                                UNPACK((llk_unpack_AB_matmul(cb_a, cb_b, r * AR + k % KB, W6OFF(r) + (c * KB + k % KB) * CT, CT, 1, KB)));
                                MATH((pb_kstep_math<CT>(cb_a, cb_b, 4 * r)));
                            } else {
                                matmul_block(cb_a, cb_b, r * AR + k % KB, W6OFF(r) + (c * KB + k % KB) * CT, 4 * r, 0, CT, 1, KB);
                            }
                        }
                    }
                    // HO: no wait for the FPU; the transcript reads the tile written last more than 100 instructions later
                    if constexpr (HO && CT > 1) MATH((TTI_SEMPOST(semaphore::t6_sem(semaphore::MATH_PACK))));
                    else MATH((ckernel::math::set_math_semaphores()));
#ifdef TRISC_MATH
                    if constexpr (T1H) t1w.tick();
#endif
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
                    if constexpr (!(PWR & 4)) PACK((r ? tr::row_chunk<1, CT>(c) : tr::row_chunk<0, CT>(c)));
                    if (DEFER && last && !(PWR & 4) && (rb + 1 < nRB || !last_panel)) {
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
                        if (!(PWR & 4) && (rb + 1 < nRB || !last_panel)) PACK((r ? tr::fill_row<1, CT>() : tr::fill_row<0, CT>()));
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
#ifdef TRISC_MATH
    if constexpr (T1H) t1w.drain();
#endif
    cb_reserve_back(cb_j, 1);   // end marker: the writer stamps the end of compute
    pack_tile(0, cb_j);
    cb_push_back(cb_j, 1);
}
