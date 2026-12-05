// SPDX-License-Identifier: Apache-2.0
// Transcript grid reader (BRISC, NoC 0): the A stream. A chunk (row block rb, K chunk c) is 2 x KB tiles (tile (r, k) at
// r * KB + k); G chunks form one transfer (one ring slot of D). The leader of each grid row (logical x 0) gets transfer
// t into its own slot (DRAM reads PF ahead, by its NCRISC over NoC 1 with NCF), then multicasts it to the same slot of
// the other cores of its row (one rectangle per x run) with a_valid = t + 1 linked behind it; the others credit
// a_ready on the leader once their slot is free. Grid row y walks the row blocks from rb0 = y nRB / NY (wrapping).
// HSPLIT: also hashes faces f0 .. 3 of the state pages from cb_j2, one face at a time, including while it waits.
// Profile words (page 2 * core + 1): 0 start, 1 end, 2 hits, 3 compressions, 4..7 leader cycles in flush / DRAM or
// own-slot wait / credit wait / multicast issue.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../common/hashing.h"

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0), AB = get_compile_time_arg_val(1), Kt = get_compile_time_arg_val(2);
    constexpr uint32_t nRB = get_compile_time_arg_val(3), KB = get_compile_time_arg_val(4), MODE = get_compile_time_arg_val(5);
    constexpr uint32_t HSPLIT = get_compile_time_arg_val(6), cb_j2 = get_compile_time_arg_val(7), CT = get_compile_time_arg_val(8);
    constexpr uint32_t MAXHITS = get_compile_time_arg_val(9), NT = get_compile_time_arg_val(10), VSTRIDE = get_compile_time_arg_val(11);
    constexpr uint32_t cb_prof = get_compile_time_arg_val(12), D = get_compile_time_arg_val(13), PF = get_compile_time_arg_val(14);
    constexpr uint32_t G = get_compile_time_arg_val(15), APT = get_compile_time_arg_val(16), RPS = get_compile_time_arg_val(17);
    constexpr uint32_t NCF = get_compile_time_arg_val(18);   // leaders: NCRISC does the DRAM reads (NoC 1)
    constexpr bool HASHON = get_compile_time_arg_val(19);
    constexpr auto a_args = TensorAccessorArgs<20>();
    constexpr auto j_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<j_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr uint32_t CH = 2 * KB, NCH = Kt / KB, CHT = G * CH;
    static_assert(NCH % G == 0 && APT % (G * KB) == 0 && Kt % APT == 0, "a transfer never spans row blocks or DRAM pages");
    uint32_t a = 0;
    const uint32_t a_base = get_arg_val<uint32_t>(a++), j_base = get_arg_val<uint32_t>(a++), h_base = get_arg_val<uint32_t>(a++);
    const uint32_t p_base = get_arg_val<uint32_t>(a++), sender = get_arg_val<uint32_t>(a++), sx = get_arg_val<uint32_t>(a++);
    const uint32_t sy = get_arg_val<uint32_t>(a++), nrecv = get_arg_val<uint32_t>(a++), core_idx = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++), rb0 = get_arg_val<uint32_t>(a++), f0 = get_arg_val<uint32_t>(a++);   // BRISC hashes faces f0 .. 3   // this row walks row blocks from rb0
    uint32_t rx0[3], ry0[3], rx1[3], ry1[3], rn[3];
    for (uint32_t i = 0; i < 3; i++) { rx0[i] = get_arg_val<uint32_t>(a++); ry0[i] = get_arg_val<uint32_t>(a++); rx1[i] = get_arg_val<uint32_t>(a++); ry1[i] = get_arg_val<uint32_t>(a++); rn[i] = get_arg_val<uint32_t>(a++); }
    HashCtx h;
    for (uint32_t i = 0; i < 8; i++) h.key[i] = get_arg_val<uint32_t>(a++);
    for (uint32_t i = 0; i < 8; i++) h.bound[i] = get_arg_val<uint32_t>(a++);
    const auto aacc = TensorAccessor(a_args, a_base, APT * AB);
    const auto jacc = TensorAccessor(j_args, j_base, 512);
    const auto hacc = TensorAccessor(h_args, h_base, 8 * (MAXHITS + 1));
    const auto pacc = TensorAccessor(p_args, p_base, 64);
    volatile tt_l1_ptr uint32_t* a_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* a_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* fetch_req = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* fetch_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t prof_l1 = get_write_ptr(cb_prof);
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prof_l1);
    h.jbuf = prof + 16;
    h.hits = prof + 16 + 128;
    h.nhit = 0; h.ncomp = 0;
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    prof[0] = *clk;
    const uint64_t ready_noc = get_noc_addr(sx, sy, (uint32_t)a_ready);
    uint32_t pages = 0, tc = 0, tf = f0;   // state pages done, device tile and face within the current page (HSPLIT)
    auto hash_one = [&]() {   // one face per call (faces f0 .. 3), so the A hand-over is never held up for long
        cb_wait_front(cb_j2, 1);
        if (tf < 4) {
            const uint32_t rb = (rb0 + pages / 2) % nRB, r = pages % 2;
            hash_face<NCH, MAXHITS, NT, HASHON>(h, get_read_ptr(cb_j2), 2 * rb + r, col0, tc, tf, VSTRIDE && rb % (VSTRIDE ? VSTRIDE : 1) == 0, jacc);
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
        if constexpr (HSPLIT) { while (!cb_pages_reservable_at_back(cb_a, n)) if (cb_pages_available_at_front(cb_j2, 1)) hash_one(); }
        cb_reserve_back(cb_a, n);
    };
    const uint32_t total = nRB * NCH / G;
    if (sender && !(MODE & 2)) {   // MODE 4: leaders read DRAM but multicast nothing (the others run as MODE 2)
        // Sender: DRAM reads run PF transfers ahead into its own ring slots (transaction id per slot); each transfer is
        // multicast with the valid flag linked behind it on the same NoC and VC, so no write barrier is needed.
        const uint32_t base = get_write_ptr(cb_a), nother = nrecv - 1;
        uint32_t issued = 0, c_fl = 0, c_rd = 0, c_cr = 0, c_mc = 0;
        for (uint32_t i = 0; i < total; i++) {
            uint32_t q0 = *clk;
            noc_async_writes_flushed();   // earlier multicasts have left their source slot and flag word
            uint32_t q1 = *clk; c_fl += q1 - q0;
            for (; issued < total && issued <= i + PF; issued++) {
                reserve((issued - i + 1) * CHT);   // slots i .. issued free in this core
                if constexpr (NCF) {
                    *fetch_req = issued + 1;   // NCRISC reads it over NoC 1
                } else if constexpr (!(MODE & 1)) {
                    const uint32_t slot = base + (issued % D) * CHT * AB;
                    noc_async_read_set_trid(1 + issued % 8);
                    // the G chunks of one row are contiguous in a DRAM page of APT tiles: one read per row
                    const uint32_t ci = issued * G, rb = (rb0 + ci / NCH) % nRB, kt = (ci % NCH) * KB;
                    for (uint32_t r = 0; r < 2; r++) {
                        const uint64_t src = aacc.get_noc_addr((2 * rb + r) * RPS + kt / APT, (kt % APT) * AB);
                        if constexpr (G == 1) noc_async_read(src, slot + r * KB * AB, KB * AB);
                        else for (uint32_t j = 0; j < G; j++) noc_async_read(src + j * KB * AB, slot + (j * CH + r * KB) * AB, KB * AB);
                    }
                }
            }
            if constexpr (NCF) {
                while (true) {
                    invalidate_l1_cache();
                    if (*fetch_done >= i + 1) break;
                    if constexpr (HSPLIT) { if (cb_pages_available_at_front(cb_j2, 1)) hash_one(); }
                }
            }
            else if constexpr (!(MODE & 1)) noc_async_read_barrier_with_trid(1 + i % 8);
            const uint32_t slot = base + (i % D) * CHT * AB;
            uint32_t q2 = *clk; c_rd += q2 - q1;
            if constexpr (!(MODE & 4)) {
                while (true) {
                    invalidate_l1_cache();
                    if (*a_ready >= (i + 1) * nother) break;
                    if constexpr (HSPLIT) { if (cb_pages_available_at_front(cb_j2, 1)) hash_one(); }
                }
            }
            uint32_t q3 = *clk; c_cr += q3 - q2;
            *word = i + 1;
            for (uint32_t q = 0; q < 3; q++)
                if (rn[q] && !(MODE & 4)) {
                    const uint64_t dst = get_noc_multicast_addr(rx0[q], ry0[q], rx1[q], ry1[q], slot);
                    noc_async_write_multicast(slot, dst, CHT * AB, rn[q], true);
                    noc_semaphore_set_multicast((uint32_t)word, get_noc_multicast_addr(rx0[q], ry0[q], rx1[q], ry1[q], (uint32_t)a_valid), rn[q]);
                }
            c_mc += *clk - q3;
            cb_push_back(cb_a, CHT);
            if constexpr (HSPLIT) { if (cb_pages_available_at_front(cb_j2, 1)) hash_one(); }
        }
        noc_async_read_set_trid(0);
        prof[4] = c_fl; prof[5] = c_rd; prof[6] = c_cr; prof[7] = c_mc;
    } else {
        for (uint32_t i = 0; i < total; i++) {
            reserve(CHT);
            if constexpr (!(MODE & 6)) {
                noc_semaphore_inc(ready_noc, 1);
                if constexpr (HSPLIT) {
                    while (true) {
                        invalidate_l1_cache();
                        if (*a_valid >= i + 1) break;
                        if (cb_pages_available_at_front(cb_j2, 1)) hash_one();
                    }
                } else {
                    noc_semaphore_wait_min(a_valid, i + 1);
                }
            }
            cb_push_back(cb_a, CHT);
            if constexpr (HSPLIT) { if (cb_pages_available_at_front(cb_j2, 1)) hash_one(); }
        }
    }
    if constexpr (HSPLIT) {
        while (pages < 2 * nRB) hash_one();
    }
    noc_async_write_barrier(); noc_async_atomic_barrier();
    h.hits[0] = h.nhit;
    noc_async_write_page(2 * core_idx + 1, hacc, (uint32_t)h.hits);
    prof[1] = *clk; prof[2] = h.nhit; prof[3] = h.ncomp;
    noc_async_write_page(2 * core_idx + 1, pacc, prof_l1);
    noc_async_write_barrier();
    *a_ready = 0; *a_valid = 0; *fetch_req = 0;
}
