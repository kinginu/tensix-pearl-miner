// SPDX-License-Identifier: Apache-2.0
// Block schedule of a state page and B' panel load order. Default: block row rb holds tile rows 2 rb, 2 rb + 1 of
// one panel. PB_W6 ("1 x 6 staggered", docs/DESIGN.md): one A' tile row per step t, half 0 against the X chain (even
// panels, panel 2 f for flow f), half 1 against the Y chain (odd panels, half a flow later; panel 1 again at the end).
#pragma once
#include <cstdint>

#ifndef PB_W6
#define PB_W6 0
#endif

namespace w6 {
// device tile row of state page pg (pages alternate halves r = pg % 2); rb0: this grid row's first block row
template <uint32_t nRB>
inline uint32_t row(uint32_t pg, uint32_t rb0) {
    if constexpr (PB_W6) return (2 * rb0 + pg / 2) % (2 * nRB);
    else return 2 * ((rb0 + pg / 2) % nRB) + pg % 2;
}
// B' panel of half r in segment p (nRB steps each); P is even with PB_W6
template <uint32_t P>
inline uint32_t half_panel(uint32_t p, uint32_t r) {
    if constexpr (PB_W6) return r == 0 ? (p & ~1u) : (p + 1 == P ? 1u : ((p + 1) | 1u));
    else return p;
}
template <uint32_t P, uint32_t nRB>
inline uint32_t panel(uint32_t pg) { return half_panel<P>(pg / (2 * nRB), pg % 2); }
// B' panel of load i: y0, x0, y1, x1, .., y(F-1), x(F-1), y0 again (P + 1 loads)
template <uint32_t P>
inline uint32_t load(uint32_t i) {
    if constexpr (PB_W6) return i == P ? 1u : (i % 2 ? i - 1 : i + 1);
    else return i;
}
constexpr uint32_t NLOAD(uint32_t P) { return PB_W6 ? P + 1 : P; }
}  // namespace w6
