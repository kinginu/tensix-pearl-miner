// SPDX-License-Identifier: Apache-2.0
// probe writer (NCRISC): drains NS snapshots of every output block (RT x CT tiles, row-major in the block) to DRAM page
// (s * Mt + m) * Nt + n; DROP pops without writing. Records wall-clock ticks: start, last snapshot seen, end.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t RT = get_compile_time_arg_val(0), CT = get_compile_time_arg_val(1), nRB = get_compile_time_arg_val(2);
    constexpr uint32_t nCB = get_compile_time_arg_val(3), NS = get_compile_time_arg_val(4), Mt = get_compile_time_arg_val(5);
    constexpr uint32_t Nt = get_compile_time_arg_val(6), cb_s = get_compile_time_arg_val(7), DROP = get_compile_time_arg_val(8);
    constexpr uint32_t cb_prof = get_compile_time_arg_val(9), PO = get_compile_time_arg_val(10);
    constexpr auto o_args = TensorAccessorArgs<11>();
    constexpr auto p_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto o = TensorAccessor(o_args, get_arg_val<uint32_t>(0), PO);
    const auto p = TensorAccessor(p_args, get_arg_val<uint32_t>(1), 64);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = *clk;
    uint32_t t1 = t0, tfirst = 0;
    for (uint32_t rb = 0; rb < nRB; rb++)
        for (uint32_t cbk = 0; cbk < nCB; cbk++)
            for (uint32_t s = 0; s < NS; s++) {
                cb_wait_front(cb_s, RT * CT);
                t1 = *clk;
                if (tfirst == 0) tfirst = t1;
                if (!DROP) {
                    const uint32_t l1 = get_read_ptr(cb_s);
                    for (uint32_t r = 0; r < RT; r++)
                        for (uint32_t c = 0; c < CT; c++)
                            noc_async_write_page((s * Mt + rb * RT + r) * Nt + cbk * CT + c, o, l1 + (r * CT + c) * PO);
                    noc_async_write_barrier();
                }
                cb_pop_front(cb_s, RT * CT);
            }
    const uint32_t t2 = *clk;
    cb_reserve_back(cb_prof, 1);
    volatile tt_l1_ptr uint32_t* pr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_prof));
    pr[0] = t0; pr[1] = tfirst; pr[2] = t1; pr[3] = t2;
    noc_async_write_page(0, p, get_write_ptr(cb_prof));
    noc_async_write_barrier();
}
