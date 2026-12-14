// SPDX-License-Identifier: Apache-2.0
// Miner writer (NCRISC, NoC 1): streams this core's B' panels (group g = p * NCORES + core, CT tile columns over all K,
// Kt / KGT DRAM pages of KGT x CT tiles) into the two panel slots of cb_b, panel p + 2 as soon as the compute pops
// panel p (transaction id PTRID, polled, never blocking), hashes faces 0 .. nfaces - 1 of every state page from cb_j,
// and on a row leader is also the DRAM fetch engine of the reader's A ring (pump()).
// PACE: see panel(). NOREL (timing only): panels after the first two are not read again, the slots keep their old contents.
// Profile words (page 2 * core): 0 start, 1 first panel loaded, 2 first state page, 3 last state page, 4 end, 5 hits,
// 6 compressions, 7 busy cycles, 8 compute end marker, 9 cycles with a panel load in flight, 10 last panel pushed.
// PB_W6 (w6.h): three panel slots, P + 1 loads in the order w6::load, and one A' tile row per ring slot.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../common/hashing.h"
#include "t1hash.h"
#include "w6.h"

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
    constexpr uint32_t PWR = get_compile_time_arg_val(q_args.next_compile_time_args_offset());       // power tests only
    constexpr uint32_t SPIN = get_compile_time_arg_val(q_args.next_compile_time_args_offset() + 1);
    // T1H (default 0): on a row leader TRISC1 computes the last T1H of this RISC's faces (jobs through cb_t1, t1hash.h)
    constexpr uint32_t T1H = get_compile_time_arg_val(q_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t cb_t1 = get_compile_time_arg_val(q_args.next_compile_time_args_offset() + 3);
    constexpr uint32_t T1HN = get_compile_time_arg_val(q_args.next_compile_time_args_offset() + 4);   // the same on non-leaders
    // BSTG: each core shifts its paced B' page loads by its own share of the pace interval, so the cores do not issue
    // the same page of their panels at the same moment (that burst holds up the A' fetches)
    constexpr uint32_t BSTG = get_compile_time_arg_val(q_args.next_compile_time_args_offset() + 5);
    constexpr uint32_t NCH = Kt / KB, CH = (PB_W6 ? 1 : 2) * KB, CHT = G * CH, TOTAL0 = P * nRB * NCH / G, PANEL = Kt * CT;
    constexpr uint32_t TOTAL = (PWR & 2) ? (D < TOTAL0 ? D : TOTAL0) : TOTAL0;   // A fetches (2: the first ring fill only)
    constexpr uint32_t PB = KGT * CT * BB, NPG = Kt / KGT, HP = (4 * (1 + HIT_WORDS * MAXHITS) + 63) / 64 * 64;
    constexpr uint32_t NFREE = PB_W6 ? 3 : 2;   // panel slots free at pass start (loaded unpaced)
    constexpr uint32_t PTRID = 12, FTRID0 = 1;   // panel reads use one transaction id, A fetches 1 .. 8
    static_assert(Kt % KGT == 0 && PB % 64 == 0, "panel pages are whole 64-byte multiples");
    static_assert(PACE * NPG <= 2 * nRB, "a paced panel load must finish within one panel");
    static_assert(nRB >= 2, "the panel pacing needs two block rows");
    uint32_t a = 0;
    const uint32_t b_base = get_arg_val<uint32_t>(a++), j_base = get_arg_val<uint32_t>(a++), h_base = get_arg_val<uint32_t>(a++);
    const uint32_t p_base = get_arg_val<uint32_t>(a++), core_idx = get_arg_val<uint32_t>(a++), leader = get_arg_val<uint32_t>(a++);
    const uint32_t nfaces = get_arg_val<uint32_t>(a++), rb0 = get_arg_val<uint32_t>(a++), a_base = get_arg_val<uint32_t>(a++);
    const uint32_t q_base = get_arg_val<uint32_t>(a++);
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
    if constexpr (PWR & 48) {
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        uint32_t x = 0;
        while (*clk - t0 < SPIN) if constexpr (!(PWR & 32)) { invalidate_l1_cache(); x += *w; }
        if (x == 0x12345678u) *w = 0;
        h.hits[0] = 0;
        noc_async_write_page(2 * core_idx, hacc, (uint32_t)h.hits);
        prof[0] = t0; prof[1] = t0; prof[2] = t0; prof[3] = t0; prof[4] = *clk; prof[8] = prof[4];
        prof[5] = 0; prof[6] = 0; prof[7] = 0; prof[9] = 0; prof[10] = t0;
        noc_async_write_page(2 * core_idx, pacc, prof_l1);
        noc_async_write_barrier();
        return;
    }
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
    uint32_t issued = 0, pushed = 0, t_issue = 0, inflight_cycles = 0, t_lastpush = 0, tb = 0, q = 0, pg0 = 0, l1p = 0, pgc = 0;
    bool loading = false, page_inflight = false;
    const uint32_t bstg = BSTG ? ((core_idx * 3) % 32) * PACE / 32 : 0u;   // distinct for any 32 consecutive cores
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
        // T1H: pace by the state pages that have arrived, not by the ones done. The compute may be waiting for this
        // panel, and then TRISC1, blocked in a push, cannot deliver the digests that the count of done pages waits for.
        if constexpr (T1H || T1HN) pgc = get_cb_tiles_received_ptr(cb_j)[0] & 0xffff;
        bool due;
#if PB_W6
        // W6: load issued - 1 runs during segment issued - 3 (three slots, the first three unpaced); the cap, two block
        // rows before that segment ends, keeps any pace and stagger from deadlocking
        {
            const uint32_t t = PACE * q + bstg, cap = 2 * nRB - 4;
            const int32_t d = (int16_t)(uint16_t)(pgc - 2 * nRB * (issued - 3));
            due = issued <= NFREE || d >= (int32_t)(t < cap ? t : cap);
        }
#else
        if constexpr (T1H || T1HN || BSTG) {
            // absolute schedule: panel issued - 1 loads during panel issued - 2 (block row k starts at state page
            // 2 nRB (issued - 2) + 2 k); no threshold later than two block rows before that panel ends
            const uint32_t t = PACE * q + bstg, cap = 2 * nRB - 4;
            const int32_t d = (int16_t)(uint16_t)(pgc - 2 * nRB * (issued - 2));
            due = issued <= 2 || d >= (int32_t)(t < cap ? t : cap);
        } else {
            due = issued <= 2 || ((pgc - pg0) & 0xffff) >= PACE * q;
        }
#endif
        if (loading && q < NPG && due) {
            if (!(NOREL || (PWR & 2)) || issued <= NFREE) {
                noc_async_read_set_trid(PTRID);
                noc_async_read(bacc.get_noc_addr(w6::load<P>(issued - 1) * NCORES * NPG + core_idx * NPG + q), l1p + q * PB, PB);
            }
            q++;
            page_inflight = true;
        }
    };
    uint32_t tfirst = 0, tlast = 0, busy = 0;
    const uint32_t t1w = leader ? T1H : T1HN, t1n = t1w < nfaces ? t1w : nfaces, nown = nfaces - t1n;
    volatile tt_l1_ptr uint32_t* job = reinterpret_cast<volatile tt_l1_ptr uint32_t*>((T1H || T1HN) ? get_write_ptr(cb_t1) : 0u);
    // One job at a time (t1hash.h): done words cleared, header, sequence number, then the claim words are opened.
    // Every L1 store is settled before the next step becomes visible to TRISC1.
    uint32_t t1seq = 0;
    static_assert(CT * (T1H > T1HN ? T1H : T1HN) <= t1::MAXF);
    auto t1_post = [&](uint32_t l1, uint32_t n) {
        for (uint32_t i = 0; i < CT * n; i++) job[t1::DONE + i] = 0;
        job[t1::ST] = l1; job[t1::F0] = nown; job[t1::N] = n;
        for (uint32_t i = 0; i < 8; i++) job[t1::KEY + i] = h.key[i];
        t1::settle(job + t1::KEY + 7);
        job[t1::SEQ] = ++t1seq;
        t1::settle(job + t1::SEQ);
        for (uint32_t i = 0; i < CT * n; i++) job[t1::CLAIM + i] = 0;
        if (n) t1::settle(job + t1::CLAIM + CT * n - 1);
    };
    if constexpr (T1H || T1HN) {   // a clean page for this launch, then the one push that tells TRISC1 so
        for (uint32_t i = 0; i < t1::MAXF; i++) { job[t1::CLAIM + i] = 1; job[t1::DONE + i] = 0; }
        job[t1::SEQ] = 0; job[t1::N] = 1;
        t1::settle(job + t1::SEQ);
        cb_reserve_back(cb_t1, 1);
        cb_push_back(cb_t1, 1);
    }
    for (uint32_t pg = 0; pg < 2 * nRB * P; pg++) {
#if PB_W6
        const uint32_t mt = w6::row<nRB>(pg, rb0), col0 = (w6::panel<P, nRB>(pg) * NCORES + core_idx) * CT;
        const bool verify = VSTRIDE && (mt / 2) % (VSTRIDE ? VSTRIDE : 1) == 0;
#else
        const uint32_t rb = (rb0 + pg / 2) % nRB, r = pg % 2, col0 = ((pg / (2 * nRB)) * NCORES + core_idx) * CT, mt = 2 * rb + r;
        const bool verify = VSTRIDE && rb % (VSTRIDE ? VSTRIDE : 1) == 0;
#endif
        while (!cb_pages_available_at_front(cb_j, 1)) { pump(); panel(); }
        cb_wait_front(cb_j, 1);
        tlast = *clk;
        if (tfirst == 0) tfirst = tlast;
        const uint32_t l1 = get_read_ptr(cb_j);
        if constexpr ((T1H || T1HN) && !(PWR & 1)) { if (t1n) t1_post(l1, t1n); }
        for (uint32_t c = 0; c < CT; c++) {
            if constexpr (!(PWR & 1))
                for (uint32_t f = 0; f < nown; f++) hash_face<NCH, MAXHITS, NT>(h, l1, mt, col0, c, f, verify, jacc);
            pump();
            panel();
        }
        if constexpr ((T1H || T1HN) && !(PWR & 1)) {
            if (t1n) {
                // record TRISC1's finished faces; once TAKE state pages wait in cb_j, claim and hash the unclaimed
                // ones here, so the pack thread never blocks on TRISC1
                constexpr uint32_t TAKE = 4;
                uint32_t left = CT * t1n, state[t1::MAXF] = {};   // 0 open, 1 owned by TRISC1, 2 handled
                while (left) {
                    invalidate_l1_cache();
                    const bool take = ((get_cb_tiles_received_ptr(cb_j)[0] - get_cb_tiles_acked_ptr(cb_j)[0]) & 0xffff) >= TAKE;
                    for (uint32_t i = 0; i < CT * t1n; i++) {
                        if (state[i] == 2) continue;
                        const uint32_t c = i / t1n, f = nown + i % t1n;
                        if (job[t1::DONE + i]) {
                            record_face<MAXHITS, NT>(h, job + t1::RES + i * t1::RW, mt, col0, c, f, verify, jacc);
                            state[i] = 2; left--;
                        } else if (take && state[i] == 0) {
                            if (t1::claim(job + t1::CLAIM + i)) { state[i] = 1; continue; }
                            hash_face<NCH, MAXHITS, NT>(h, l1, mt, col0, c, f, verify, jacc);
                            state[i] = 2; left--;
                            break;   // look at the counts again after a face of 1,000 cycles
                        }
                    }
                    if (left) { pump(); panel(); }
                }
            }
        }
        if (verify) noc_async_write_barrier();
        busy += *clk - tlast;
        cb_pop_front(cb_j, 1);
        if constexpr (!(T1H || T1HN)) pgc++;
    }
    if constexpr (T1H || T1HN) t1_post(0, 0);   // every core: tells TRISC1 that no more jobs follow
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
