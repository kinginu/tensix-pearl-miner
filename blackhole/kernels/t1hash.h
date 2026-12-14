// SPDX-License-Identifier: Apache-2.0
// T1H: TRISC1 hashes some of the NCRISC's faces, one job per state page in cb_t1; each face goes to whoever swaps
// its claim word first, so a blocked TRISC1 never holds up the NCRISC. A job with N = 0 ends the stream.
#pragma once
#include <cstdint>

namespace t1 {
constexpr uint32_t CB = 21, BYTES = 1024;
// word offsets; one claim, one done and RW result words per face (face index i = tile * N + k), at most MAXF faces
constexpr uint32_t SEQ = 0, ST = 1, F0 = 2, N = 3, KEY = 8, CLAIM = 16, DONE = 24, RES = 32, RW = 24, MAXF = 8;
static_assert(RES + MAXF * RW <= BYTES / 4);

inline __attribute__((always_inline)) uint32_t claim(volatile uint32_t* w) {   // 0: the caller owns the face
    return __atomic_exchange_n(const_cast<uint32_t*>(w), 1u, __ATOMIC_SEQ_CST);
}

// A store to L1 and a later store to a register may be processed in either order. Reading the L1 word back and
// consuming the value holds every later instruction until that store (and the earlier ones to L1) has landed.
inline __attribute__((always_inline)) void settle(const volatile uint32_t* p) {
    uint32_t t;
    __asm__ __volatile__("lw %0, 0(%1)\n\tand zero, zero, %0" : "=&r"(t) : "r"(p) : "memory");
}

#ifdef TRISC_MATH
// A lower bound of the instruction FIFO depth (1/64 row-chunks; a blocked push means full); a face of about 1,300
// cycles starts only when NEED is queued, so the FPU never runs short of instructions.
template <uint32_t NCH, uint32_t CT, uint32_t BLOCKED = 200, uint32_t CAP = 9 * 64, uint32_t NEED = 352>
struct Worker {
    volatile uint32_t* job = nullptr;
    volatile uint32_t* rcv = nullptr;
    volatile uint32_t* clk = nullptr;
    const volatile uint32_t* st = nullptr;
    uint32_t f0 = 0, n = 0, seq = 0, last = 0, faces = 0, cyc = 0, depth = 0, fmax = 0;
    bool ready = false, ended = false, keyed = false;
    uint32_t key[8] = {};

    void init(uint32_t cb, uint32_t page) {
        job = reinterpret_cast<volatile uint32_t*>(page);
        rcv = get_cb_tiles_received_ptr(cb);
        clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        last = *clk;
    }
    void header() {   // the key is the same for every job of a launch
        st = reinterpret_cast<const volatile uint32_t*>(job[ST]);
        f0 = job[F0]; n = job[N];
        if (!keyed) { for (uint32_t k = 0; k < 8; k++) key[k] = job[KEY + k]; keyed = true; }
    }
    // no-schedule-insns: with the Tensix extension the first scheduling pass triples the stack traffic of the hash
    [[gnu::noinline, gnu::optimize("no-schedule-insns")]] void face(uint32_t i) {
        const uint32_t c = i / n, f = f0 + i % n;
        uint32_t j16[16], d[8];
        pb3::jackpot_fast<NCH>(st + (4 * c + f) * 16, j16);
        volatile uint32_t* o = job + RES + i * RW;
        for (uint32_t k = 0; k < 16; k++) o[k] = j16[k];
        pb3::keyed_hash_64_unrolled(key, j16, d);
        for (uint32_t k = 0; k < 8; k++) o[16 + k] = d[k];
        settle(o + 16 + 7);
        job[DONE + i] = 1;
        faces++;
    }
    // Claims and hashes one face of the current job if there is one; false when nothing is open.
    bool step() {
        if (ended) return false;
        if (!ready) {   // the NCRISC pushes cb_t1 once per launch after it has cleared the page
            if ((*rcv & 0xffff) == 0) return false;
            ready = true;
        }
        __asm__ __volatile__("fence");   // header, claims and the state page are written by other RISCs
        uint32_t s = job[SEQ];
        if (s == seq) return false;
        n = job[N];
        if (n == 0) { ended = true; return false; }
        for (uint32_t i = 0; i < CT * n; i++) {
            if (job[CLAIM + i]) continue;
            if (claim(job + CLAIM + i)) continue;
            // the claim word is cleared only after the header of its job is complete: read the header it belongs to
            __asm__ __volatile__("fence");
            s = job[SEQ];
            header();
            face(i);
            return true;
        }
        seq = s;   // every face of this job is taken
        return false;
    }
    // once per pushed row-chunk
    void tick() {
        uint32_t now = *clk;
        const uint32_t dt = now - last;
        if (dt > BLOCKED) depth = CAP;
        else { const uint32_t d = dt / (2 * CT); depth = depth + 64 > d ? depth + 64 - d : 0; if (depth > CAP) depth = CAP; }   // a row-chunk: 128 x CT cycles
        if (depth >= NEED && step()) {
            const uint32_t t = *clk, used = (t - now) / (2 * CT);
            depth = depth > used ? depth - used : 0;
            cyc += t - now; if (t - now > fmax) fmax = t - now; now = t;
        }
        last = now;
    }
    // after the last push: everything that is left, until the end job
    void drain() {
        while (!ended) step();
    }
};
#endif
}  // namespace t1
