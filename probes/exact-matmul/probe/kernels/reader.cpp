// SPDX-License-Identifier: Apache-2.0
// probe reader (BRISC): for every output block (rb, cb) streams all of K in chunks of KB tiles.
// cb_a chunk: tile (r, k) at r * KB + k; cb_b chunk: tile (k, c) at k * CT + c. NODRAM: only the first two chunks are
// read (they fill the two ring slots), later chunks are pushed without reads (timing only, data stale).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t RT = get_compile_time_arg_val(0), CT = get_compile_time_arg_val(1), KB = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3), nRB = get_compile_time_arg_val(4), nCB = get_compile_time_arg_val(5);
    constexpr uint32_t Nt = get_compile_time_arg_val(6), cb_a = get_compile_time_arg_val(7), cb_b = get_compile_time_arg_val(8);
    constexpr uint32_t PA = get_compile_time_arg_val(9), PB = get_compile_time_arg_val(10), NODRAM = get_compile_time_arg_val(11);
    constexpr auto a_args = TensorAccessorArgs<12>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto a = TensorAccessor(a_args, get_arg_val<uint32_t>(0), PA);
    const auto b = TensorAccessor(b_args, get_arg_val<uint32_t>(1), PB);
    uint32_t chunk = 0;
    for (uint32_t rb = 0; rb < nRB; rb++)
        for (uint32_t cbk = 0; cbk < nCB; cbk++)
            for (uint32_t k0 = 0; k0 < Kt; k0 += KB, chunk++) {
                cb_reserve_back(cb_a, RT * KB);
                cb_reserve_back(cb_b, KB * CT);
                if (!NODRAM || chunk < 2) {
                    const uint32_t la = get_write_ptr(cb_a), lb = get_write_ptr(cb_b);
                    for (uint32_t r = 0; r < RT; r++)
                        for (uint32_t k = 0; k < KB; k++) noc_async_read_page((rb * RT + r) * Kt + k0 + k, a, la + (r * KB + k) * PA);
                    for (uint32_t k = 0; k < KB; k++)
                        for (uint32_t c = 0; c < CT; c++) noc_async_read_page((k0 + k) * Nt + cbk * CT + c, b, lb + (k * CT + c) * PB);
                    noc_async_read_barrier();
                }
                cb_push_back(cb_a, RT * KB);
                cb_push_back(cb_b, KB * CT);
            }
}
