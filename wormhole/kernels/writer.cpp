// SPDX-License-Identifier: Apache-2.0
// WH miner writer (copy of blackhole/kernels, NCRISC, NoC 1): streams this core's B' panels (group g = p * NCORES + core, CT tile columns over all K,
// Kt / KGT DRAM pages of KGT x CT tiles) into the two panel slots of cb_b, panel p + 2 as soon as the compute pops
// panel p (transaction id PTRID, polled, never blocking), hashes faces 0 .. nfaces - 1 of every state page from cb_j,
// and on a row leader is also the DRAM fetch engine of the reader's A ring (pump()).
// PACE: see panel(). NOREL (timing only): panels after the first two are not read again, the slots keep their old contents.
// Profile words (page 2 * core): 0 start, 1 first panel loaded, 2 first state page, 3 last state page, 4 end, 5 hits,
// 6 compressions, 7 busy cycles, 8 compute end marker, 9 cycles with a panel load in flight, 10 last panel pushed.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../common/hashing.h"
#include "w6.h"
#ifdef PB_NOHASH   // diagnostics only: state pages are consumed but not hashed
#define PB_HASH_FACE(...) do {} while (0)
#else
#define PB_HASH_FACE(...) hash_face<NCH, MAXHITS, NT>(__VA_ARGS__)
#endif

void kernel_main() {
    constexpr uint32_t cb_b = get_compile_time_arg_val(0), BB = get_compile_time_arg_val(1), Kt = get_compile_time_arg_val(2);
    constexpr uint32_t CT = get_compile_time_arg_val(3), NT = get_compile_time_arg_val(4), cb_j = get_compile_time_arg_val(5);
    constexpr uint32_t nRB = get_compile_time_arg_val(6), MAXHITS = get_compile_time_arg_val(7), VSTRIDE = get_compile_time_arg_val(8);
    constexpr uint32_t cb_prof = get_compile_time_arg_val(9), KB = get_compile_time_arg_val(10), cb_a = get_compile_time_arg_val(11);
    constexpr uint32_t AB = get_compile_time_arg_val(12), APT = get_compile_time_arg_val(13), RPS = get_compile_time_arg_val(14);
    constexpr uint32_t G = get_compile_time_arg_val(15), D = get_compile_time_arg_val(16), P = get_compile_time_arg_val(17);
    constexpr uint32_t KGT = get_compile_time_arg_val(18), NCORES = get_compile_time_arg_val(19), NOREL = get_compile_time_arg_val(20);
    constexpr uint32_t PACE = get_compile_time_arg_val(21);
    constexpr auto b_args = TensorAccessorArgs<22>();
    constexpr auto j_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<j_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr uint32_t NFREE = PB_W6 ? 3 : 2;   // panel slots free at pass start (loaded unpaced)
    constexpr uint32_t NCH = Kt / KB, CH = (PB_W6 ? 1 : 2) * KB, CHT = G * CH, TOTAL = P * nRB * NCH / G, PANEL = Kt * CT;
    constexpr uint32_t PB = KGT * CT * BB, NPG = Kt / KGT, HP = (4 * (1 + HIT_WORDS * MAXHITS) + 63) / 64 * 64;
    constexpr uint32_t PTRID = 12, FTRID0 = 1;   // panel reads use one transaction id, A fetches 1 .. 8
    static_assert(Kt % KGT == 0 && PB % 64 == 0, "panel pages are whole 64-byte multiples");
    static_assert(PACE * NPG <= 2 * nRB, "a paced panel load must finish within one panel");
    uint32_t a = 0;
    const uint32_t b_base = get_arg_val<uint32_t>(a++), j_base = get_arg_val<uint32_t>(a++), h_base = get_arg_val<uint32_t>(a++);
    const uint32_t p_base = get_arg_val<uint32_t>(a++), core_idx = get_arg_val<uint32_t>(a++), leader = get_arg_val<uint32_t>(a++);
    const uint32_t nfaces = get_arg_val<uint32_t>(a++), rb0 = get_arg_val<uint32_t>(a++), a_base = get_arg_val<uint32_t>(a++);
    const uint32_t q_base = get_arg_val<uint32_t>(a++), pbase = get_arg_val<uint32_t>(a++);   // pbase: global first panel
    const auto bacc = TensorAccessor(b_args, b_base, PB);
    const auto jacc = TensorAccessor(j_args, j_base, 512);
    const auto hacc = TensorAccessor(h_args, h_base, HP);
    const auto pacc = TensorAccessor(p_args, p_base, 64);
    const auto aacc = TensorAccessor(a_args, a_base, APT * AB);
    const auto qacc = TensorAccessor(q_args, q_base, 64);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = *clk;
    const uint32_t prof_l1 = get_write_ptr(cb_prof);
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prof_l1);
    // layout of the profile CB: 16 profile words | 128 verification words | 16 parameter words | hit list
    volatile tt_l1_ptr uint32_t* par = prof + 16 + 128;
    noc_async_read_page(0, qacc, (uint32_t)par);
    noc_async_read_barrier();
    HashCtx h;
    for (uint32_t i = 0; i < 8; i++) { h.key[i] = par[i]; h.bound[i] = par[8 + i]; }
    h.jbuf = prof + 16;
    h.hits = prof + 16 + 128 + 16;
    h.nhit = 0; h.ncomp = 0;
    // Leader: a DRAM fetch engine for the reader's A ring (requests and completions in two L1 words).
    volatile tt_l1_ptr uint32_t* fetch_req = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* fetch_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t a_ring = get_write_ptr(cb_a);
    uint32_t fetched = 0, completed = 0;
    auto pump = [&]() {
        if (!leader) return;
        invalidate_l1_cache();
        const uint32_t rq = *fetch_req;
        for (; fetched < rq; fetched++) {
#if PB_W6
            const uint32_t slot = a_ring + (fetched % D) * CHT * AB, ci = fetched * G, kt = (ci % NCH) * KB;
            noc_async_read_set_trid(FTRID0 + fetched % 8);
            {   // one tile row per step
                const uint64_t src = aacc.get_noc_addr(((2 * rb0 + ci / NCH) % (2 * nRB)) * RPS + kt / APT, (kt % APT) * AB);
                for (uint32_t j = 0; j < G; j++) noc_async_read(src + j * KB * AB, slot + j * CH * AB, KB * AB);
            }
#else
            const uint32_t slot = a_ring + (fetched % D) * CHT * AB, ci = fetched * G, rb = (rb0 + ci / NCH) % nRB, kt = (ci % NCH) * KB;
            noc_async_read_set_trid(FTRID0 + fetched % 8);
            for (uint32_t r = 0; r < 2; r++) {
                const uint64_t src = aacc.get_noc_addr((2 * rb + r) * RPS + kt / APT, (kt % APT) * AB);
                for (uint32_t j = 0; j < G; j++) noc_async_read(src + j * KB * AB, slot + (j * CH + r * KB) * AB, KB * AB);
            }
#endif
        }
        while (completed < fetched && ncrisc_noc_read_with_transaction_id_flushed(noc_index, FTRID0 + completed % 8)) *fetch_done = ++completed;
    };
    // B' panels: one panel load and one of its pages in flight at a time; with PACE, page q of panels 2.. is issued
    // only after PACE * q more state pages, which spreads the loads of all cores over the panel instead of a burst.
#ifndef PB_BSTG
#define PB_BSTG 0   // dev.cpp PB_BSTG=1
#endif
    static_assert(!(PB_BSTG || PB_W6) || nRB >= 2, "the panel pacing needs two block rows");
    [[maybe_unused]] const uint32_t bstg = PB_BSTG ? ((core_idx * 3) % 32) * PACE / 32 : 0u;
    uint32_t issued = 0, pushed = 0, t_issue = 0, inflight_cycles = 0, t_lastpush = 0, tb = 0, q = 0, pg0 = 0, l1p = 0, pgc = 0;
    bool loading = false, page_inflight = false;
    auto panel = [&]() {
        if (page_inflight) {
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, PTRID)) return;
            page_inflight = false;
            if (q == NPG) {
                cb_push_back(cb_b, PANEL);
                t_lastpush = *clk;
                inflight_cycles += t_lastpush - t_issue;
                if (pushed++ == 0) tb = t_lastpush;
                loading = false;
            }
        }
        if (!loading && issued < w6::NLOAD(P) && cb_pages_reservable_at_back(cb_b, PANEL)) {
            cb_reserve_back(cb_b, PANEL);
            l1p = get_write_ptr(cb_b);
            t_issue = *clk;
            pg0 = pgc; q = 0; loading = true;
            issued++;
        }
        bool due;
#if PB_W6
        {   // W6: load issued - 1 runs during segment issued - 3, the first three unpaced; capped as below
            const uint32_t t = PACE * q + bstg, cap = 2 * nRB - 4;
            const int32_t d = (int16_t)(uint16_t)(pgc - 2 * nRB * (issued - 3));
            due = issued <= NFREE || d >= (int32_t)(t < cap ? t : cap);
        }
#elif PB_BSTG
        // BSTG: per-core stagger of the paced page loads, on the absolute schedule capped two block rows before the end
        // of the panel being computed (the Blackhole writer's PB_BSTG path)
        {
            const uint32_t t = PACE * q + bstg, cap = 2 * nRB - 4;
            const int32_t d = (int16_t)(uint16_t)(pgc - 2 * nRB * (issued - 2));
            due = issued <= 2 || d >= (int32_t)(t < cap ? t : cap);
        }
#else
        due = issued <= 2 || pgc >= pg0 + PACE * q;
#endif
        if (loading && q < NPG && due) {
            if (!NOREL || issued <= NFREE) {
                noc_async_read_set_trid(PTRID);
                noc_async_read(bacc.get_noc_addr(w6::load<P>(issued - 1) * NCORES * NPG + core_idx * NPG + q), l1p + q * PB, PB);
            }
            q++;
            page_inflight = true;
        }
    };
    uint32_t tfirst = 0, tlast = 0, busy = 0;
    for (uint32_t pg = 0; pg < 2 * nRB * P; pg++) {
#if PB_W6
        const uint32_t mt = w6::row<nRB>(pg, rb0), col0 = ((pbase + w6::panel<P, nRB>(pg)) * NCORES + core_idx) * CT;
        const bool verify = VSTRIDE && (mt / 2) % (VSTRIDE ? VSTRIDE : 1) == 0;
#else
        const uint32_t rb = (rb0 + pg / 2) % nRB, r = pg % 2, col0 = ((pbase + pg / (2 * nRB)) * NCORES + core_idx) * CT, mt = 2 * rb + r;
        const bool verify = VSTRIDE && rb % (VSTRIDE ? VSTRIDE : 1) == 0;
#endif
        while (!cb_pages_available_at_front(cb_j, 1)) { pump(); panel(); }
        cb_wait_front(cb_j, 1);
        tlast = *clk;
        if (tfirst == 0) tfirst = tlast;
        const uint32_t l1 = get_read_ptr(cb_j);
        for (uint32_t c = 0; c < CT; c++) {
            for (uint32_t f = 0; f < nfaces; f++) PB_HASH_FACE(h, l1, mt, col0, c, f, verify, jacc);
            pump();
            panel();
        }
        if (verify) noc_async_write_barrier();
        busy += *clk - tlast;
        cb_pop_front(cb_j, 1);
        pgc++;
    }
    while (leader && completed < TOTAL) pump();
    noc_async_read_set_trid(0);
    cb_wait_front(cb_j, 1);   // end-of-compute marker
    const uint32_t tend = *clk;
    cb_pop_front(cb_j, 1);
    noc_async_write_barrier();
    h.hits[0] = h.nhit;
    noc_async_write_page(2 * core_idx, hacc, (uint32_t)h.hits);
    prof[0] = t0; prof[1] = tb; prof[2] = tfirst; prof[3] = tlast; prof[4] = *clk; prof[8] = tend; prof[5] = h.nhit; prof[6] = h.ncomp;
    prof[7] = busy; prof[9] = inflight_cycles; prof[10] = t_lastpush;
    noc_async_write_page(2 * core_idx, pacc, prof_l1);
    noc_async_write_barrier();
}
