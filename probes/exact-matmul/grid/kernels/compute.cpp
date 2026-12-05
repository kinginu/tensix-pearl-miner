// SPDX-License-Identifier: Apache-2.0
// grid compute, adapted from an earlier GEMM benchmark kernel (transpose removed, K group KB a parameter,
// fp32 or int32 output). Output-stationary blocks of up to 8 x 8 tiles; for every K group of KB tiles one DST round per
// output row segment of SW tiles: KB matmul_block calls (rt 1, ct <= SW). SW = 4 runs DST half-sync, so the packer
// drains one half while math fills the other.
// Running sums: a 64-page partials CB (tile (r, j) at r * 8 + j) packed with packer L1 accumulation (plain for g = 0), so
// after group g it holds the exact sum over K tiles [0, KB (g + 1)); the last group reloads the row's partials into DST
// (unpack to dest, 32 bit), accumulates on top and packs the final row into cb_out.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0), cb_w = get_compile_time_arg_val(1), cb_part = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3), KB = get_compile_time_arg_val(4), SW = get_compile_time_arg_val(5);   // SW: DST tiles per round (8 full sync, 4 half sync)
    constexpr uint32_t BW = 8, CH = KB * 8, PCH = 64;
    const uint32_t nRB = get_arg_val<uint32_t>(0), nCB = get_arg_val<uint32_t>(1), KG = get_arg_val<uint32_t>(2);
    const uint32_t htab = 3, wtab = 3 + nRB;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_part);
    for (uint32_t rb = 0; rb < nRB; rb++) {
        const uint32_t h = get_arg_val<uint32_t>(htab + rb);
        for (uint32_t cb = 0; cb < nCB; cb++) {
            const uint32_t w = get_arg_val<uint32_t>(wtab + cb);
            const bool active = h != 0 && w != 0;
            uint32_t wcur = 0;
            for (uint32_t g = 0; g < KG; g++) {
                cb_wait_front(cb_x, CH);
                cb_wait_front(cb_w, CH);
                const bool last = g + 1 == KG;
                if (active) {
                    if (!last) {
                        cb_reserve_back(cb_part, PCH);
                        pack_reconfig_data_format(cb_part);
                        pack_reconfig_l1_acc(g == 0 ? 0 : 1);
                    } else {
                        pack_reconfig_data_format(cb_out);
                        pack_reconfig_l1_acc(0);
                        if (KG > 1) cb_wait_front(cb_part, PCH);
                    }
                    for (uint32_t r = 0; r < h; r++) {
                        if (last) cb_reserve_back(cb_out, BW);
                        for (uint32_t c0 = 0; c0 < w; c0 += SW) {
                            const uint32_t wn = w - c0 < SW ? w - c0 : SW;
                            if (wn != wcur) { matmul_block_init(cb_x, cb_w, 0, wn, 1, KB); wcur = wn; }
                            tile_regs_acquire();
                            if (last && KG > 1) {
                                reconfig_data_format_srca(cb_w, cb_part);
                                copy_init(cb_part);
                                for (uint32_t j = 0; j < wn; j++) copy_tile(cb_part, r * BW + c0 + j, j);
                                reconfig_data_format_srca(cb_part, cb_w);
                                matmul_block_init(cb_x, cb_w, 0, wn, 1, KB);
                            }
                            for (uint32_t k = 0; k < KB; k++) matmul_block(cb_x, cb_w, r * KB + k, k * BW + c0, 0, 0, wn, 1, KB);
                            tile_regs_commit();
                            tile_regs_wait();
                            if (!last) { for (uint32_t j = 0; j < wn; j++) pack_tile<true>(j, cb_part, r * BW + c0 + j); }
                            else { for (uint32_t j = 0; j < wn; j++) pack_tile<true>(j, cb_out, c0 + j); }
                            tile_regs_release();
                        }
                        if (last) cb_push_back(cb_out, BW);
                    }
                    if (!last) {
                        cb_push_back(cb_part, PCH);
                        if (g + 2 < KG) { cb_wait_front(cb_part, PCH); cb_pop_front(cb_part, PCH); }
                    } else if (KG > 1) {
                        cb_pop_front(cb_part, PCH);
                    }
                }
                cb_pop_front(cb_x, CH);
                cb_pop_front(cb_w, CH);
            }
        }
    }
}
