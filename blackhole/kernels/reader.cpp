// SPDX-License-Identifier: Apache-2.0
// Miner reader (BRISC, NoC 0): the transcript-grid A stream, repeated once per B' panel. A chunk (row block rb, K chunk c) is 2 x KB
// tiles; G chunks form one transfer (one ring slot of D). The leader of each grid row (logical x 0) gets transfer t
// into its own slot (its NCRISC reads DRAM over NoC 1), then multicasts it to the same slot of the other cores of its
// row with a_valid = t + 1 linked behind it; the others credit a_ready on the leader once their slot is free. Grid row
// y walks the row blocks from rb0 = y nRB / NY (wrapping), the same order in every panel.
// Also hashes faces f0 .. 3 of the state pages from cb_j2, one face at a time, including while it waits.
// The jackpot key and the bound come from a 64-byte parameter page in DRAM (written by the host per nonce).
// Profile words (page 2 * core + 1): 0 start, 1 end, 2 hits, 3 compressions, 4..7 leader cycles in flush / DRAM wait /
// credit wait / multicast issue.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../common/hashing.h"
#include "w6.h"

#ifndef PB_RAMP
#define PB_RAMP 0
#endif

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0), AB = get_compile_time_arg_val(1), Kt = get_compile_time_arg_val(2);
    constexpr uint32_t nRB = get_compile_time_arg_val(3), KB = get_compile_time_arg_val(4), P = get_compile_time_arg_val(5);
    constexpr uint32_t cb_j2 = get_compile_time_arg_val(6), CT = get_compile_time_arg_val(7), MAXHITS = get_compile_time_arg_val(8);
    constexpr uint32_t NT = get_compile_time_arg_val(9), VSTRIDE = get_compile_time_arg_val(10), cb_prof = get_compile_time_arg_val(11);
    constexpr uint32_t D = get_compile_time_arg_val(12), PF = get_compile_time_arg_val(13), G = get_compile_time_arg_val(14);
    constexpr uint32_t APT = get_compile_time_arg_val(15), NCORES = get_compile_time_arg_val(16);
    constexpr auto j_args = TensorAccessorArgs<17>();
    constexpr auto h_args = TensorAccessorArgs<j_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr uint32_t PWR = get_compile_time_arg_val(q_args.next_compile_time_args_offset());       // power tests only
    constexpr uint32_t SPIN = get_compile_time_arg_val(q_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t CH = (PB_W6 ? 1 : 2) * KB, NCH = Kt / KB, CHT = G * CH, HP = (4 * (1 + HIT_WORDS * MAXHITS) + 63) / 64 * 64;
    static_assert(NCH % G == 0 && APT % (G * KB) == 0 && Kt % APT == 0, "a transfer never spans row blocks or DRAM pages");
    uint32_t a = 0;
    const uint32_t j_base = get_arg_val<uint32_t>(a++), h_base = get_arg_val<uint32_t>(a++), p_base = get_arg_val<uint32_t>(a++);
    const uint32_t q_base = get_arg_val<uint32_t>(a++), sender = get_arg_val<uint32_t>(a++), sx = get_arg_val<uint32_t>(a++);
    const uint32_t sy = get_arg_val<uint32_t>(a++), nrecv = get_arg_val<uint32_t>(a++), core_idx = get_arg_val<uint32_t>(a++);
    const uint32_t rb0 = get_arg_val<uint32_t>(a++), f0 = get_arg_val<uint32_t>(a++);   // BRISC hashes faces f0 .. 3
    uint32_t rx0[3], ry0[3], rx1[3], ry1[3], rn[3];
    for (uint32_t i = 0; i < 3; i++) { rx0[i] = get_arg_val<uint32_t>(a++); ry0[i] = get_arg_val<uint32_t>(a++); rx1[i] = get_arg_val<uint32_t>(a++); ry1[i] = get_arg_val<uint32_t>(a++); rn[i] = get_arg_val<uint32_t>(a++); }
    const auto jacc = TensorAccessor(j_args, j_base, 512);
    const auto hacc = TensorAccessor(h_args, h_base, HP);
    const auto pacc = TensorAccessor(p_args, p_base, 64);
    const auto qacc = TensorAccessor(q_args, q_base, 64);
    volatile tt_l1_ptr uint32_t* a_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* a_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* fetch_req = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* fetch_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t prof_l1 = get_write_ptr(cb_prof);
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prof_l1);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    prof[0] = *clk;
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
        uint32_t x = 0;
        while (*clk - prof[0] < SPIN) if constexpr (!(PWR & 32)) { invalidate_l1_cache(); x += *a_valid; }
        if (x == 0x12345678u) *word = 0;
        h.hits[0] = 0;
        noc_async_write_page(2 * core_idx + 1, hacc, (uint32_t)h.hits);
        prof[1] = *clk; prof[2] = 0; prof[3] = 0;
        noc_async_write_page(2 * core_idx + 1, pacc, prof_l1);
        noc_async_write_barrier();
        return;
    }
#if PB_RAMP
    if (sender) {   // staged start: grid row y starts its A' stream y x step cycles late (step: parameter page 1)
        noc_async_read_page(1, qacc, (uint32_t)h.jbuf);
        noc_async_read_barrier();
        const uint64_t wait = (uint64_t)(core_idx / nrecv) * h.jbuf[0];
        uint64_t waited = 0;
        for (uint32_t last = *clk; waited < wait;) { const uint32_t now = *clk; waited += now - last; last = now; }
    }
#endif
    const uint64_t ready_noc = get_noc_addr(sx, sy, (uint32_t)a_ready);
    uint32_t pages = 0, tc = 0, tf = f0;   // state pages done, device tile and face within the current page
    auto hash_one = [&]() {   // one face per call (faces f0 .. 3), so the A hand-over is never held up for long
        cb_wait_front(cb_j2, 1);
        if (tf < 4) {
#if PB_W6
            const uint32_t mt = w6::row<nRB>(pages, rb0), col0 = (w6::panel<P, nRB>(pages) * NCORES + core_idx) * CT;
            if constexpr (!(PWR & 1)) hash_face<NCH, MAXHITS, NT>(h, get_read_ptr(cb_j2), mt, col0, tc, tf, VSTRIDE && (mt / 2) % (VSTRIDE ? VSTRIDE : 1) == 0, jacc);
#else
            const uint32_t rb = (rb0 + pages / 2) % nRB, r = pages % 2, col0 = ((pages / (2 * nRB)) * NCORES + core_idx) * CT;
            if constexpr (!(PWR & 1)) hash_face<NCH, MAXHITS, NT>(h, get_read_ptr(cb_j2), 2 * rb + r, col0, tc, tf, VSTRIDE && rb % (VSTRIDE ? VSTRIDE : 1) == 0, jacc);
#endif
            if (++tf < 4) return;
        }
        tf = f0;
        if (++tc == CT || f0 == 4) {
            if (VSTRIDE) noc_async_write_barrier();
            cb_pop_front(cb_j2, 1);
            pages++; tc = 0;
        }
    };
    // Waits that may depend on this core's own compute (a free ring slot) keep draining cb_j2, since the compute can be
    // blocked on a full cb_j2 that only this RISC empties.
    auto reserve = [&](uint32_t n) {
        while (!cb_pages_reservable_at_back(cb_a, n)) if (cb_pages_available_at_front(cb_j2, 1)) hash_one();
        cb_reserve_back(cb_a, n);
    };
    const uint32_t total = P * nRB * NCH / G, nfetch = (PWR & 2) ? (D < total ? D : total) : total;   // 2: ring filled once
    if (sender) {
        // Leader: its NCRISC reads DRAM PF transfers ahead into its own ring slots; each transfer is multicast with the
        // valid flag linked behind it on the same NoC and VC, so no write barrier is needed.
        const uint32_t base = get_write_ptr(cb_a), nother = nrecv - 1;
        uint32_t issued = 0, c_fl = 0, c_rd = 0, c_cr = 0, c_mc = 0;
        for (uint32_t i = 0; i < total; i++) {
            uint32_t q0 = *clk;
            noc_async_writes_flushed();   // earlier multicasts have left their source slot and flag word
            uint32_t q1 = *clk; c_fl += q1 - q0;
            if ((PWR & 2) && i >= nfetch) {
                reserve(CHT);
                cb_push_back(cb_a, CHT);
                if (cb_pages_available_at_front(cb_j2, 1)) hash_one();
                continue;
            }
            for (; issued < nfetch && issued <= i + PF; issued++) {
                reserve((issued - i + 1) * CHT);   // slots i .. issued free in this core
                *fetch_req = issued + 1;
            }
            while (true) {
                invalidate_l1_cache();
                if (*fetch_done >= i + 1) break;
                if (cb_pages_available_at_front(cb_j2, 1)) hash_one();
            }
            const uint32_t slot = base + (i % D) * CHT * AB;
            uint32_t q2 = *clk; c_rd += q2 - q1;
            while (true) {
                invalidate_l1_cache();
                if (*a_ready >= (i + 1) * nother) break;
                if (cb_pages_available_at_front(cb_j2, 1)) hash_one();
            }
            uint32_t q3 = *clk; c_cr += q3 - q2;
            *word = i + 1;
            for (uint32_t q = 0; q < 3; q++)
                if (rn[q]) {
                    const uint64_t dst = get_noc_multicast_addr(rx0[q], ry0[q], rx1[q], ry1[q], slot);
                    noc_async_write_multicast(slot, dst, CHT * AB, rn[q], true);
                    noc_semaphore_set_multicast((uint32_t)word, get_noc_multicast_addr(rx0[q], ry0[q], rx1[q], ry1[q], (uint32_t)a_valid), rn[q]);
                }
            c_mc += *clk - q3;
            cb_push_back(cb_a, CHT);
            if (cb_pages_available_at_front(cb_j2, 1)) hash_one();
        }
        prof[4] = c_fl; prof[5] = c_rd; prof[6] = c_cr; prof[7] = c_mc;
    } else {
        for (uint32_t i = 0; i < total; i++) {
            reserve(CHT);
            if ((PWR & 2) && i >= nfetch) {
                cb_push_back(cb_a, CHT);
                if (cb_pages_available_at_front(cb_j2, 1)) hash_one();
                continue;
            }
            noc_semaphore_inc(ready_noc, 1);
            while (true) {
                invalidate_l1_cache();
                if (*a_valid >= i + 1) break;
                if (cb_pages_available_at_front(cb_j2, 1)) hash_one();
            }
            cb_push_back(cb_a, CHT);
            if (cb_pages_available_at_front(cb_j2, 1)) hash_one();
        }
    }
    while (pages < 2 * nRB * P) hash_one();
    noc_async_write_barrier(); noc_async_atomic_barrier();
    h.hits[0] = h.nhit;
    noc_async_write_page(2 * core_idx + 1, hacc, (uint32_t)h.hits);
    prof[1] = *clk; prof[2] = h.nhit; prof[3] = h.ncomp;
    noc_async_write_page(2 * core_idx + 1, pacc, prof_l1);
    noc_async_write_barrier();
    *a_ready = 0; *a_valid = 0; *fetch_req = 0;
}
