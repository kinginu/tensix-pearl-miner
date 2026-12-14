// SPDX-License-Identifier: Apache-2.0
// Dataflow-RISC side of the transcript: for one face (hash tile) of a device tile of a state page (one block row of CT
// tiles), rebuild the jackpot, hash, compare, record hits as (hash row, hash col, hash[8]); optionally write 32 words
// per hash tile for verification (16 jackpot, 8 hash, hit, row, col) at byte 128 f of DRAM page mt * NT + nt.
#pragma once
#include <cstdint>
#include "blake3_1block.h"

constexpr uint32_t HIT_WORDS = 10;

struct HashCtx {
    uint32_t key[8], bound[8];
    volatile tt_l1_ptr uint32_t* jbuf;   // 4 x 32 words of L1 scratch
    volatile tt_l1_ptr uint32_t* hits;   // [count, record x MAXHITS]
    uint32_t nhit, ncomp;
};

// Face f of device tile c of the state page at l1 (block row mt, tile column nt0 + c).
template <uint32_t NCH, uint32_t MAXHITS, uint32_t NT, typename Acc>
inline void hash_face(HashCtx& h, uint32_t l1, uint32_t mt, uint32_t nt0, uint32_t c, uint32_t f, bool verify, const Acc& jp) {
    const volatile uint32_t* st = reinterpret_cast<const volatile uint32_t*>(l1);
    const uint32_t nt = nt0 + c;
    uint32_t j16[16], d[8];
    pb3::jackpot_fast<NCH>(st + (4 * c + f) * 16, j16);
    pb3::keyed_hash_64_unrolled(h.key, j16, d);
    h.ncomp++;
    const bool hit = pb3::le_u256_leq(d, h.bound);
    const uint32_t hr = 2 * mt + f / 2, hc = 2 * nt + f % 2;
    if (hit) {
        if (h.nhit < MAXHITS) {
            volatile tt_l1_ptr uint32_t* o = h.hits + 1 + HIT_WORDS * h.nhit;
            o[0] = hr; o[1] = hc;
            for (uint32_t i = 0; i < 8; i++) o[2 + i] = d[i];
        }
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

// The same for a face whose jackpot and digest another RISC computed (res: 16 jackpot words, 8 digest words in L1).
template <uint32_t MAXHITS, uint32_t NT, typename Acc>
inline void record_face(HashCtx& h, const volatile uint32_t* res, uint32_t mt, uint32_t nt0, uint32_t c, uint32_t f, bool verify, const Acc& jp) {
    const uint32_t nt = nt0 + c;
    uint32_t d[8];
    for (uint32_t i = 0; i < 8; i++) d[i] = res[16 + i];
    h.ncomp++;
    const bool hit = pb3::le_u256_leq(d, h.bound);
    const uint32_t hr = 2 * mt + f / 2, hc = 2 * nt + f % 2;
    if (hit) {
        if (h.nhit < MAXHITS) {
            volatile tt_l1_ptr uint32_t* o = h.hits + 1 + HIT_WORDS * h.nhit;
            o[0] = hr; o[1] = hc;
            for (uint32_t i = 0; i < 8; i++) o[2 + i] = d[i];
        }
        h.nhit++;
    }
    if (verify) {
        noc_async_write_barrier();
        volatile tt_l1_ptr uint32_t* o = h.jbuf + 32 * f;
        for (uint32_t i = 0; i < 16; i++) o[i] = res[i];
        for (uint32_t i = 0; i < 8; i++) o[16 + i] = d[i];
        o[24] = hit ? 1 : 0; o[25] = hr; o[26] = hc;
        noc_async_write((uint32_t)o, jp.get_noc_addr(mt * NT + nt, 128 * f), 128);
    }
}
