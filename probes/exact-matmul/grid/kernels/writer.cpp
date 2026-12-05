// SPDX-License-Identifier: Apache-2.0
// grid writer (NCRISC, NoC 1): the B (in1) stream and the C output, adapted from an earlier GEMM benchmark kernel.
// B [Kt x Nt] tiles in DRAM, one page per tile row (or per tile: WP). Chunk (rb, cb, g) = B rows [KB g, KB g + KB), columns [n0, n0 + w),
// ring slot of KB * BW pages, tile (k, j) at k * BW + j. The column leader (logical y = NY - 1) reads and multicasts it
// up the grid column. Output rows (BW pages, w valid, fp32 or int32) drain to C (page (m, n) = m * Nt + n) between chunks.
// Profile page words 64..: 0 end.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0), cb_out = get_compile_time_arg_val(1), WB = get_compile_time_arg_val(2), OB = get_compile_time_arg_val(3);
    constexpr uint32_t MODE = get_compile_time_arg_val(4), cb_prof = get_compile_time_arg_val(5), KB = get_compile_time_arg_val(6), WP = get_compile_time_arg_val(7);   // WP: one-tile DRAM pages
    constexpr uint32_t DR = get_compile_time_arg_val(8);   // output rows drained per chunk (between chunks)
    constexpr auto w_a = TensorAccessorArgs<9>();
    constexpr auto y_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    constexpr uint32_t BW = 8, CH = KB * BW;
    uint32_t a = 0;
    const uint32_t w_base = get_arg_val<uint32_t>(a++), y_base = get_arg_val<uint32_t>(a++), p_base = get_arg_val<uint32_t>(a++);
    const uint32_t Nt = get_arg_val<uint32_t>(a++), nRB = get_arg_val<uint32_t>(a++), nCB = get_arg_val<uint32_t>(a++), KG = get_arg_val<uint32_t>(a++);
    const uint32_t leader = get_arg_val<uint32_t>(a++), lx = get_arg_val<uint32_t>(a++), ly = get_arg_val<uint32_t>(a++);
    const uint32_t vx = get_arg_val<uint32_t>(a++), gy0 = get_arg_val<uint32_t>(a++), gy1 = get_arg_val<uint32_t>(a++), nrecv = get_arg_val<uint32_t>(a++);
    const uint32_t core_idx = get_arg_val<uint32_t>(a++);
    const uint32_t rtab = a, ctab = a + 2 * nRB;   // (m0, h) x nRB, then (n0, w) x nCB
    const auto wacc = TensorAccessor(w_a, w_base, WP ? WB : Nt * WB);
    const auto yacc = TensorAccessor(y_a, y_base, OB);
    volatile tt_l1_ptr uint32_t* w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    volatile tt_l1_ptr uint32_t* rdone = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    const uint32_t prof_l1 = get_write_ptr(cb_prof);
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prof_l1 + 256);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    auto mc = [&](uint32_t addr) { return get_noc_multicast_addr(vx, gy1, vx, gy0, addr); };   // NoC 1: end-first rectangle
    const uint64_t ready_noc = get_noc_addr(lx, ly, (uint32_t)w_ready);
    uint32_t ob = 0, orow = 0;
    const uint32_t nblk = nRB * nCB;
    auto drain = [&](bool block) {
        uint32_t done = 0;
        while (ob < nblk && (block || done < DR)) {
            const uint32_t rb = ob / nCB, cb = ob % nCB;
            const uint32_t m0 = get_arg_val<uint32_t>(rtab + 2 * rb), h = get_arg_val<uint32_t>(rtab + 2 * rb + 1);
            const uint32_t n0 = get_arg_val<uint32_t>(ctab + 2 * cb), w = get_arg_val<uint32_t>(ctab + 2 * cb + 1);
            if (h == 0 || w == 0 || orow == h) { ob++; orow = 0; continue; }
            if (!block && !cb_pages_available_at_front(cb_out, BW)) break;
            cb_wait_front(cb_out, BW);
            const uint32_t l1 = get_read_ptr(cb_out);
            if constexpr (!(MODE & 8)) for (uint32_t j = 0; j < w; j++) noc_async_write_page((m0 + orow) * Nt + n0 + j, yacc, l1 + j * OB);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, BW);
            orow++; done++;
        }
    };
    const uint32_t total = nRB * nCB * KG;
    for (uint32_t i = 0; i < total; i++) {
        const uint32_t w = get_arg_val<uint32_t>(ctab + 2 * ((i / KG) % nCB) + 1);
        cb_reserve_back(cb_w, CH);
        if constexpr (!(MODE & 2)) {
            if (leader) {
                const uint32_t slot = get_write_ptr(cb_w);
                if constexpr (!(MODE & 1)) {
                    const uint32_t g = i % KG, n0 = get_arg_val<uint32_t>(ctab + 2 * ((i / KG) % nCB));
                    if constexpr (WP) { for (uint32_t k = 0; k < KB; k++) for (uint32_t j = 0; j < w; j++) noc_async_read_page((g * KB + k) * Nt + n0 + j, wacc, slot + (k * BW + j) * WB); }
                    else if (w) { for (uint32_t k = 0; k < KB; k++) noc_async_read(wacc.get_noc_addr(g * KB + k, n0 * WB), slot + k * BW * WB, w * WB); }   // never a 0-byte read
                }
                noc_async_read_barrier();
                noc_semaphore_wait_min(w_ready, (i + 1) * nrecv);
                const uint32_t bytes = w ? ((KB - 1) * BW + w) * WB : 0;
                if (bytes && nrecv) noc_async_write_multicast(slot, mc(slot), bytes, nrecv);
                noc_async_write_barrier();
                *word = i + 1;
                if (nrecv) noc_semaphore_set_multicast((uint32_t)word, mc((uint32_t)w_valid), nrecv);
                noc_async_writes_flushed();
            } else {
                noc_semaphore_inc(ready_noc, 1);
                noc_semaphore_wait_min(w_valid, i + 1);
            }
        }
        cb_push_back(cb_w, CH);
        drain(false);
    }
    drain(true);
    noc_async_write_barrier(); noc_async_atomic_barrier();
    prof[0] = *clk;
    noc_semaphore_wait_min(rdone, 1);
    { const auto p = TensorAccessor(p_a, p_base, 512); noc_async_write_page(core_idx, p, prof_l1); noc_async_write_barrier(); }
    *w_ready = 0; *w_valid = 0; *rdone = 0;
}
