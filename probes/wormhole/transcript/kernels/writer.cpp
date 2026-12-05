// SPDX-License-Identifier: Apache-2.0
// WH P2 writer (copy of probes/transcript/probe, NCRISC): per block row receives [CT accumulator tiles if DUMPC] + one state tile (fp32 pages).
// TR: rebuilds the 16 jackpot words of each 16 x 16 hash tile, hashes them (one keyed BLAKE3 compression), compares
// with the bound, writes 32 words per hash tile (16 jackpot, 8 hash, hit flag) and appends hits to a list.
// Profile words: 0 start, 1 first state page, 2 last state page, 3 end, 4 blake3 cycles, 5 compressions, 6 hits,
// 7 jackpot extraction cycles, 8 busy cycles (page arrival to pop, summed).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../../../common/blake3_1block.h"

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0), nRB = get_compile_time_arg_val(1), nCB = get_compile_time_arg_val(2);
    constexpr uint32_t Nt = get_compile_time_arg_val(3), cb_j = get_compile_time_arg_val(4), TR = get_compile_time_arg_val(5);
    constexpr uint32_t DUMPC = get_compile_time_arg_val(6), NCH = get_compile_time_arg_val(7), cb_prof = get_compile_time_arg_val(8);
    constexpr uint32_t HASH = get_compile_time_arg_val(9), DROP = get_compile_time_arg_val(10), MAXHITS = get_compile_time_arg_val(11);
    constexpr auto c_args = TensorAccessorArgs<12>();
    constexpr auto j_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<j_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    uint32_t a = 0;
    const auto cacc = TensorAccessor(c_args, get_arg_val<uint32_t>(a++), 4096);
    const auto jacc = TensorAccessor(j_args, get_arg_val<uint32_t>(a++), 512);
    const auto hacc = TensorAccessor(h_args, get_arg_val<uint32_t>(a++), 8 * (MAXHITS + 1));
    const auto pacc = TensorAccessor(p_args, get_arg_val<uint32_t>(a++), 64);
    uint32_t key[8], bound[8];
    for (uint32_t i = 0; i < 8; i++) key[i] = get_arg_val<uint32_t>(a++);
    for (uint32_t i = 0; i < 8; i++) bound[i] = get_arg_val<uint32_t>(a++);
    constexpr uint32_t PG = DUMPC ? CT + 1 : 1;

    const uint32_t prof_l1 = get_write_ptr(cb_prof);
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prof_l1);
    volatile tt_l1_ptr uint32_t* jbuf = prof + 16;              // 4 hash tiles x 32 words
    volatile tt_l1_ptr uint32_t* hits = prof + 16 + 128;        // [count, (row, col) ...]
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = *clk;
    uint32_t tfirst = 0, tlast = 0, bcyc = 0, ncomp = 0, nhit = 0, xcyc = 0, busy = 0;
    for (uint32_t rb = 0; rb < nRB; rb++)
        for (uint32_t cbk = 0; cbk < nCB; cbk++)
            for (uint32_t r = 0; r < 2; r++) {
                cb_wait_front(cb_j, PG);
                tlast = *clk;
                if (tfirst == 0) tfirst = tlast;
                const uint32_t l1 = get_read_ptr(cb_j);
                const uint32_t mt = rb * 2 + r;
                if constexpr (DUMPC) {
                    if (!DROP) for (uint32_t c = 0; c < CT; c++) noc_async_write_page(mt * Nt + cbk * CT + c, cacc, l1 + c * 4096);
                }
                if constexpr (TR != 0) {
                    const uint32_t* st = reinterpret_cast<const uint32_t*>(l1 + (PG - 1) * 4096);
                    for (uint32_t c = 0; c < CT; c++) {
                        const uint32_t nt = cbk * CT + c;
                        noc_async_write_barrier();   // jbuf is reused per device tile
                        for (uint32_t f = 0; f < 4; f++) {
                            uint32_t j16[16], h[8];
                            const uint32_t x0 = *clk;
                            pb3::jackpot_fast<NCH>(reinterpret_cast<const volatile uint32_t*>(st) + (4 * c + f) * 16, j16);
                            xcyc += *clk - x0;
                            bool hit = false;
                            if constexpr (HASH) {
                                const uint32_t b0 = *clk;
                                pb3::keyed_hash_64_unrolled(key, j16, h);
                                bcyc += *clk - b0;
                                ncomp++;
                                hit = pb3::le_u256_leq(h, bound);
                            } else {
                                for (uint32_t i = 0; i < 8; i++) h[i] = 0;
                            }
                            const uint32_t hr = 2 * mt + f / 2, hc = 2 * nt + f % 2;
                            if (hit) {
                                if (nhit < MAXHITS) { hits[1 + 2 * nhit] = hr; hits[2 + 2 * nhit] = hc; }
                                nhit++;
                            }
                            for (uint32_t i = 0; i < 16; i++) jbuf[32 * f + i] = j16[i];
                            for (uint32_t i = 0; i < 8; i++) jbuf[32 * f + 16 + i] = h[i];
                            jbuf[32 * f + 24] = hit ? 1 : 0;
                            jbuf[32 * f + 25] = hr;
                            jbuf[32 * f + 26] = hc;
                        }
                        if (!DROP) noc_async_write_page(mt * Nt + nt, jacc, (uint32_t)jbuf);
                    }
                }
                noc_async_write_barrier();
                busy += *clk - tlast;
                cb_pop_front(cb_j, PG);
            }
    hits[0] = nhit;
    noc_async_write_page(0, hacc, (uint32_t)hits);
    const uint32_t t3 = *clk;
    prof[0] = t0; prof[1] = tfirst; prof[2] = tlast; prof[3] = t3; prof[4] = bcyc; prof[5] = ncomp; prof[6] = nhit; prof[7] = xcyc; prof[8] = busy;
    noc_async_write_page(0, pacc, prof_l1);
    noc_async_write_barrier();
}
