// SPDX-License-Identifier: Apache-2.0
// grid reader (BRISC, NoC 0): the A (in0) stream, adapted from an earlier GEMM benchmark kernel.
// A [Mt x Kt] tiles in DRAM, one DRAM page per tile row (or per tile: XP). Chunk (rb, cb, g) = block rows [m0, m0 + h), K tiles
// [KB g, KB g + KB), ring slot of BH * KB pages, tile (r, k) at r * KB + k. The row leader (logical x = 0) reads it and
// multicasts it along the grid row, then bumps a_valid; receivers credit a_ready on the leader when their slot is free.
// MODE bit 0: no DRAM reads; bit 1: no data movement (compute alone). Profile words: 0 start, 1 end.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0), XB = get_compile_time_arg_val(1), MODE = get_compile_time_arg_val(2);
    constexpr uint32_t cb_prof = get_compile_time_arg_val(3), KB = get_compile_time_arg_val(4), XP = get_compile_time_arg_val(5);   // XP: one-tile DRAM pages
    constexpr auto x_a = TensorAccessorArgs<6>();
    constexpr uint32_t BH = 8, CH = BH * KB;
    uint32_t a = 0;
    const uint32_t x_base = get_arg_val<uint32_t>(a++), Kt = get_arg_val<uint32_t>(a++);
    const uint32_t nRB = get_arg_val<uint32_t>(a++), nCB = get_arg_val<uint32_t>(a++), KG = get_arg_val<uint32_t>(a++);
    const uint32_t leader = get_arg_val<uint32_t>(a++), lx = get_arg_val<uint32_t>(a++), ly = get_arg_val<uint32_t>(a++);
    const uint32_t r0x0 = get_arg_val<uint32_t>(a++), r0x1 = get_arg_val<uint32_t>(a++), r0n = get_arg_val<uint32_t>(a++);
    const uint32_t r1x0 = get_arg_val<uint32_t>(a++), r1x1 = get_arg_val<uint32_t>(a++), r1n = get_arg_val<uint32_t>(a++);
    const uint32_t vy = get_arg_val<uint32_t>(a++), nrecv = get_arg_val<uint32_t>(a++);
    const uint32_t tab = a;   // nRB pairs (m0, h)
    const auto x = TensorAccessor(x_a, x_base, XP ? XB : Kt * XB);
    volatile tt_l1_ptr uint32_t* x_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* x_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_prof));
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    prof[0] = *clk;
    const uint64_t ready_noc = get_noc_addr(lx, ly, (uint32_t)x_ready);
    const uint32_t total = nRB * nCB * KG;
    for (uint32_t i = 0; i < total; i++) {
        const uint32_t h = get_arg_val<uint32_t>(tab + 2 * (i / (KG * nCB)) + 1);
        cb_reserve_back(cb_x, CH);
        if constexpr (!(MODE & 2)) {
            if (leader) {
                const uint32_t slot = get_write_ptr(cb_x);
                if constexpr (!(MODE & 1)) {
                    const uint32_t g = i % KG, m0 = get_arg_val<uint32_t>(tab + 2 * (i / (KG * nCB)));
                    if constexpr (XP) { for (uint32_t r = 0; r < h; r++) for (uint32_t k = 0; k < KB; k++) noc_async_read_page((m0 + r) * Kt + g * KB + k, x, slot + (r * KB + k) * XB); }
                    else { for (uint32_t r = 0; r < h; r++) noc_async_read(x.get_noc_addr(m0 + r, g * KB * XB), slot + r * KB * XB, KB * XB); }
                }
                noc_async_read_barrier();
                noc_semaphore_wait_min(x_ready, (i + 1) * nrecv);
                const uint32_t bytes = h * KB * XB;
                if (bytes) {
                    if (r0n) noc_async_write_multicast(slot, get_noc_multicast_addr(r0x0, vy, r0x1, vy, slot), bytes, r0n);
                    if (r1n) noc_async_write_multicast(slot, get_noc_multicast_addr(r1x0, vy, r1x1, vy, slot), bytes, r1n);
                }
                noc_async_write_barrier();
                *word = i + 1;
                if (r0n) noc_semaphore_set_multicast((uint32_t)word, get_noc_multicast_addr(r0x0, vy, r0x1, vy, (uint32_t)x_valid), r0n);
                if (r1n) noc_semaphore_set_multicast((uint32_t)word, get_noc_multicast_addr(r1x0, vy, r1x1, vy, (uint32_t)x_valid), r1n);
                noc_async_writes_flushed();
            } else {
                noc_semaphore_inc(ready_noc, 1);   // credits are summed over receivers: never credit chunk i + 1 before holding chunk i
                noc_semaphore_wait_min(x_valid, i + 1);
            }
        }
        cb_push_back(cb_x, CH);
    }
    noc_async_write_barrier(); noc_async_atomic_barrier();
    prof[1] = *clk;
    *x_ready = 0; *x_valid = 0;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6)) = 1;   // the writer ships the profile page
}
