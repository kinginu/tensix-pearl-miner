// SPDX-License-Identifier: Apache-2.0
// WH P1 compute (copy of probes/exact-matmul/probe): every output block of RT x CT tiles accumulates over all of K in DST without any reset.
// SNAP > 0: every SNAP K tiles the packer copies the block out of DST (fp32 or int32) while math waits on the
// MATH_PACK semaphore; the release skips the DST clear, so accumulation continues on top of the same values.
// OVL (RT = 2): each block row is its own DST region; the packer copies row r out while math works on the other row
// (MATH_PACK max 2: math waits only until the pack of the row it is about to touch has finished). The packer clears DST
// after the last row of a block.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

void kernel_main() {
    constexpr uint32_t RT = get_compile_time_arg_val(0), CT = get_compile_time_arg_val(1), KB = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3), nRB = get_compile_time_arg_val(4), nCB = get_compile_time_arg_val(5);
    constexpr uint32_t SNAP = get_compile_time_arg_val(6), cb_a = get_compile_time_arg_val(7), cb_b = get_compile_time_arg_val(8);
    constexpr uint32_t cb_s = get_compile_time_arg_val(9), OVL = get_compile_time_arg_val(10);
    constexpr uint32_t NT = RT * CT;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_s);
    if constexpr (OVL) {
        static_assert(!OVL || (RT == 2 && SNAP > 0), "overlap mode needs two block rows and snapshots");
        MATH((TTI_SEMINIT(2, 0, p_stall::SEMAPHORE_1)));
        matmul_block_init(cb_a, cb_b, 0, CT, 1, KB);
        for (uint32_t blk = 0; blk < nRB * nCB; blk++) {
            for (uint32_t k0 = 0; k0 < Kt; k0 += KB) {
                cb_wait_front(cb_a, RT * KB);
                cb_wait_front(cb_b, KB * CT);
                const bool snap = (k0 + KB) % SNAP == 0, last = k0 + KB == Kt;
                for (uint32_t r = 0; r < RT; r++) {
                    MATH((ckernel::math::math_dest_wait()));
                    for (uint32_t k = 0; k < KB; k++) matmul_block(cb_a, cb_b, r * KB + k, k * CT, r * CT, 0, CT, 1, KB);
                    if (snap) {
                        MATH((ckernel::math::set_math_semaphores()));
                        PACK((llk_packer_wait_for_math_done()));
                        cb_reserve_back(cb_s, CT);
                        for (uint32_t c = 0; c < CT; c++) pack_tile(r * CT + c, cb_s);
                        cb_push_back(cb_s, CT);
                        if (last && r == RT - 1) {
                            PACK((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK)));
#ifdef ARCH_WORMHOLE
                            PACK((TTI_ZEROACC(p_zeroacc::CLR_ALL, ADDR_MOD_1, 0)));
#else
                            PACK((TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0)));
#endif
                        }
                        PACK((_llk_packer_set_math_semaphore_<p_stall::PACK>()));
                    }
                }
                cb_pop_front(cb_a, RT * KB);
                cb_pop_front(cb_b, KB * CT);
            }
            MATH((ckernel::tensix_sync()));
            MATH(({ while (ckernel::semaphore_read(ckernel::semaphore::MATH_PACK) > 0) {} }));
        }
        return;
    }
    matmul_block_init(cb_a, cb_b, 0, CT, RT, KB);
    for (uint32_t blk = 0; blk < nRB * nCB; blk++) {
        tile_regs_acquire();
        for (uint32_t k0 = 0; k0 < Kt; k0 += KB) {
            cb_wait_front(cb_a, RT * KB);
            cb_wait_front(cb_b, KB * CT);
            for (uint32_t k = 0; k < KB; k++) matmul_block(cb_a, cb_b, k, k * CT, 0, 0, CT, RT, KB);
            cb_pop_front(cb_a, RT * KB);
            cb_pop_front(cb_b, KB * CT);
            if constexpr (SNAP > 0) {
                if ((k0 + KB) % SNAP == 0 && k0 + KB != Kt) {
                    MATH((ckernel::math::set_math_semaphores()));
                    MATH((ckernel::math::math_dest_wait()));
                    PACK((llk_packer_wait_for_math_done()));
                    cb_reserve_back(cb_s, NT);
                    for (uint32_t t = 0; t < NT; t++) pack_tile(t, cb_s);
                    cb_push_back(cb_s, NT);
                    PACK((_llk_packer_set_math_semaphore_<p_stall::PACK>()));
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_s, NT);
        for (uint32_t t = 0; t < NT; t++) pack_tile(t, cb_s);
        cb_push_back(cb_s, NT);
        tile_regs_release();
    }
}
