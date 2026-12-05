// SPDX-License-Identifier: Apache-2.0
// Transcript grid writer (NCRISC, NoC 1): loads this core's B panel (CT tile columns from col0, all Kt K tiles; panel tile
// (k, c) at k * CT + c) into cb_b, then hashes faces 0 .. nfaces - 1 of every device tile of the state pages from cb_j
// (BRISC hashes the rest with HSPLIT), keeps the hit list and, for row blocks rb % VSTRIDE == 0, writes the
// verification words. NCF on a leader: also the DRAM fetch engine of the reader's A ring (pump()).
// Profile words (page 2 * core): 0 start, 1 B panel loaded, 2 first state page, 3 last state page, 4 end, 5 hits,
// 6 compressions, 7 busy cycles, 8 compute end marker.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../common/hashing.h"

void kernel_main() {
    constexpr uint32_t cb_b = get_compile_time_arg_val(0), BB = get_compile_time_arg_val(1), Kt = get_compile_time_arg_val(2);
    constexpr uint32_t CT = get_compile_time_arg_val(3), NT = get_compile_time_arg_val(4), cb_j = get_compile_time_arg_val(5);
    constexpr uint32_t nRB = get_compile_time_arg_val(6), TR = get_compile_time_arg_val(7), MAXHITS = get_compile_time_arg_val(8);
    constexpr uint32_t VSTRIDE = get_compile_time_arg_val(9), cb_prof = get_compile_time_arg_val(10), HSPLIT = get_compile_time_arg_val(11);
    constexpr uint32_t MODE = get_compile_time_arg_val(12), KB = get_compile_time_arg_val(13);
    constexpr uint32_t NCF = get_compile_time_arg_val(14), cb_a = get_compile_time_arg_val(15), AB = get_compile_time_arg_val(16);
    constexpr uint32_t APT = get_compile_time_arg_val(17), RPS = get_compile_time_arg_val(18), G = get_compile_time_arg_val(19);
    constexpr uint32_t D = get_compile_time_arg_val(20);
    constexpr bool HASHON = get_compile_time_arg_val(21);
    constexpr auto b_args = TensorAccessorArgs<22>();
    constexpr auto j_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<j_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr uint32_t NCH = Kt / KB, CH = 2 * KB, CHT = G * CH, TOTAL = nRB * NCH / G;
    uint32_t a = 0;
    const uint32_t b_base = get_arg_val<uint32_t>(a++), j_base = get_arg_val<uint32_t>(a++), h_base = get_arg_val<uint32_t>(a++);
    const uint32_t p_base = get_arg_val<uint32_t>(a++), col0 = get_arg_val<uint32_t>(a++), core_idx = get_arg_val<uint32_t>(a++);
    const uint32_t leader = get_arg_val<uint32_t>(a++), nfaces = get_arg_val<uint32_t>(a++), rb0 = get_arg_val<uint32_t>(a++), a_base = get_arg_val<uint32_t>(a++);
    HashCtx h;
    for (uint32_t i = 0; i < 8; i++) h.key[i] = get_arg_val<uint32_t>(a++);
    for (uint32_t i = 0; i < 8; i++) h.bound[i] = get_arg_val<uint32_t>(a++);
    const auto bacc = TensorAccessor(b_args, b_base, BB);
    const auto jacc = TensorAccessor(j_args, j_base, 512);
    const auto hacc = TensorAccessor(h_args, h_base, 8 * (MAXHITS + 1));
    const auto pacc = TensorAccessor(p_args, p_base, 64);
    const auto aacc = TensorAccessor(a_args, a_base, APT * AB);
    // Leader with NCF: a DRAM fetch engine for the reader's A ring (requests and completions in two L1 words).
    volatile tt_l1_ptr uint32_t* fetch_req = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* fetch_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t a_ring = get_write_ptr(cb_a);
    const bool fetcher = NCF && leader;
    uint32_t fetched = 0, completed = 0;
    auto pump = [&]() {
        if (!fetcher) return;
        invalidate_l1_cache();
        const uint32_t rq = *fetch_req;
        for (; fetched < rq; fetched++) {
            const uint32_t slot = a_ring + (fetched % D) * CHT * AB, ci = fetched * G, rb = (rb0 + ci / NCH) % nRB, kt = (ci % NCH) * KB;
            noc_async_read_set_trid(1 + fetched % 8);
            for (uint32_t r = 0; r < 2; r++) {
                const uint64_t src = aacc.get_noc_addr((2 * rb + r) * RPS + kt / APT, (kt % APT) * AB);
                for (uint32_t j = 0; j < G; j++) noc_async_read(src + j * KB * AB, slot + (j * CH + r * KB) * AB, KB * AB);
            }
        }
        while (completed < fetched && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + completed % 8)) *fetch_done = ++completed;
    };
    const uint32_t prof_l1 = get_write_ptr(cb_prof);
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prof_l1);
    h.jbuf = prof + 16;
    h.hits = prof + 16 + 128;
    h.nhit = 0; h.ncomp = 0;
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = *clk;
    cb_reserve_back(cb_b, Kt * CT);
    if constexpr (!(MODE & 3)) {
        const uint32_t l1 = get_write_ptr(cb_b);
        for (uint32_t k = 0; k < Kt; k++) {
            for (uint32_t c = 0; c < CT; c++) noc_async_read_page(k * NT + col0 + c, bacc, l1 + (k * CT + c) * BB);
            if (k % 16 == 15) noc_async_read_barrier();
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb_b, Kt * CT);
    const uint32_t tb = *clk;
    uint32_t tfirst = 0, tlast = 0, busy = 0;
    if constexpr (TR != 0) {
        for (uint32_t j = 0; j < nRB; j++)
            for (uint32_t r = 0; r < 2; r++) {
                const uint32_t rb = (rb0 + j) % nRB;
                while (!cb_pages_available_at_front(cb_j, 1)) pump();
                cb_wait_front(cb_j, 1);
                tlast = *clk;
                if (tfirst == 0) tfirst = tlast;
                const bool verify = VSTRIDE && rb % (VSTRIDE ? VSTRIDE : 1) == 0;
                const uint32_t l1 = get_read_ptr(cb_j);
                for (uint32_t c = 0; c < CT; c++) {
                    for (uint32_t f = 0; f < nfaces; f++) hash_face<NCH, MAXHITS, NT, HASHON>(h, l1, 2 * rb + r, col0, c, f, verify, jacc);
                    pump();
                }
                if (verify) noc_async_write_barrier();
                busy += *clk - tlast;
                cb_pop_front(cb_j, 1);
            }
    }
    while (fetcher && completed < TOTAL) pump();
    noc_async_read_set_trid(0);
    cb_wait_front(cb_j, 1);   // end-of-compute marker
    const uint32_t tend = *clk;
    cb_pop_front(cb_j, 1);
    noc_async_write_barrier();
    h.hits[0] = h.nhit;
    noc_async_write_page(2 * core_idx, hacc, (uint32_t)h.hits);
    prof[0] = t0; prof[1] = tb; prof[2] = tfirst; prof[3] = tlast; prof[4] = *clk; prof[8] = tend; prof[5] = h.nhit; prof[6] = h.ncomp; prof[7] = busy;
    noc_async_write_page(2 * core_idx, pacc, prof_l1);
    noc_async_write_barrier();
}
