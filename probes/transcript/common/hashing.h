// SPDX-License-Identifier: Apache-2.0
// Dataflow-RISC side of the transcript: for one face (hash tile) of a device tile of a state page (one block row of CT
// tiles), rebuild the jackpot, hash, compare, record hits; optionally write 32 words per hash tile for verification
// (16 jackpot, 8 hash, hit, hash-tile row, hash-tile column) at byte 128 f of DRAM page mt * Nt + nt.
#pragma once
#include <cstdint>
#include "blake3_1block.h"

struct HashCtx {
    uint32_t key[8], bound[8];
    volatile tt_l1_ptr uint32_t* jbuf;   // 4 x 32 words of L1 scratch
    volatile tt_l1_ptr uint32_t* hits;   // [count, (row, col) x MAXHITS]
    uint32_t nhit, ncomp;
};

// Face f of device tile c of the state page at l1 (block row mt, tile column nt0 + c).
template <uint32_t NCH, uint32_t MAXHITS, uint32_t NT, bool HASH = true, typename Acc>
inline void hash_face(HashCtx& h, uint32_t l1, uint32_t mt, uint32_t nt0, uint32_t c, uint32_t f, bool verify, const Acc& jp) {
    const volatile uint32_t* st = reinterpret_cast<const volatile uint32_t*>(l1);
    const uint32_t nt = nt0 + c;
    uint32_t j16[16], d[8];
    pb3::jackpot_fast<NCH>(st + (4 * c + f) * 16, j16);
    if constexpr (HASH) {
        pb3::keyed_hash_64_unrolled(h.key, j16, d);
        h.ncomp++;
    } else {
        for (uint32_t i = 0; i < 8; i++) d[i] = j16[i] ^ j16[8 + i];   // keeps the extraction live
    }
    const bool hit = pb3::le_u256_leq(d, h.bound);
    const uint32_t hr = 2 * mt + f / 2, hc = 2 * nt + f % 2;
    if (hit) {
        if (h.nhit < MAXHITS) { h.hits[1 + 2 * h.nhit] = hr; h.hits[2 + 2 * h.nhit] = hc; }
        h.nhit++;
    }
    if (verify) {
        noc_async_write_barrier();   // the face's jbuf slot may still be in flight
        volatile tt_l1_ptr uint32_t* o = h.jbuf + 32 * f;
        for (uint32_t i = 0; i < 16; i++) o[i] = j16[i];
        for (uint32_t i = 0; i < 8; i++) o[16 + i] = d[i];
        o[24] = hit ? 1 : 0; o[25] = hr; o[26] = hc;
        noc_async_write((uint32_t)o, jp.get_noc_addr(mt * NT + nt, 128 * f), 128);
    }
}
