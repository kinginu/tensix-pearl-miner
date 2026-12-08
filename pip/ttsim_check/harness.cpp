// Runs ttsim's own mvmul (copied verbatim by extract.sh) on FP32 Dst, fidelity phase 0, 8-bit exponent Src.
// stdin, one cell per line, hex: k acc srca[0..k) srcb[0..k), Src datums in ttsim's 19-bit layout
// (sign bit 18, exponent bits 17..10, mantissa bits 9..0). stdout: final Dst bits per line.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "ttsim_fpu_extract.inc"

int main() {
    unsigned k, acc;
    while (std::scanf("%x %x", &k, &acc) == 2) {
        std::vector<uint32_t> a(k), b(k);
        for (auto &x : a) if (std::scanf("%x", &x) != 1) return 1;
        for (auto &x : b) if (std::scanf("%x", &x) != 1) return 1;
        const bool fp32_acc = true, fp_exponent_8b = true;
        const uint32_t phase = 0;
        int32_t adj = fpu_exp_prod_adj(fp32_acc, phase, fp_exponent_8b);
        for (unsigned g = 0; g + 16 <= k; g += 16) {
            acc = mvmul(&a[g], &b[g], acc, adj, fp32_acc, phase, fp_exponent_8b);
        }
        std::printf("%08x\n", acc);
    }
    return 0;
}
