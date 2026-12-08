// SPDX-License-Identifier: Apache-2.0
// pip probe compute: every RT x CT output block accumulates over all of K in FP32 Dst (one acquire, no pack until the
// end). Per K tile, the LLK matmul issues for each Dst row group the in0/in1 faces of inner 0-15 before those of 16-31.
// RELOAD: Dst starts from FP32 tiles unpacked straight to Dst (UnpackToDestFp32), otherwise from zero.
// PIN: before the first MVMUL, write FIDELITY_BASE phase, ALU_ROUNDING_MODE GS_LF and Bfp8_HF to 0 (tt-metal never does).
// The math thread copies the ALU config words and FIDELITY_BASE to L1 (runtime arg 0) there and after the first block.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"

#ifdef TRISC_MATH
// Config[bank][0..2] (ALU format spec, rounding mode / formats / acc ctrl, zero flags), ThreadConfig[t][FIDELITY_BASE]
// and ThreadConfig[1][CFG_STATE_ID]; layout of the RISC view from the ISA BackendConfiguration page.
// FULL = 0 (ttsim): only Config[0] is RISC-readable there, the other words are written as 0xFFFFFFFF.
template <uint32_t FULL>
static void dump_cfg(volatile uint32_t* out) {
    ckernel::tensix_sync();
    volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(TENSIX_CFG_BASE);
    constexpr uint32_t THD = 3 * CFG_STATE_SIZE * 4;
    for (uint32_t w = 0; w < 3; w++) out[w] = cfg[ALU_CFGREG_BASE_ADDR32 + w];
    for (uint32_t w = 3; w < 10; w++) out[w] = 0xFFFFFFFFu;
    if constexpr (FULL) {
        for (uint32_t w = 0; w < 3; w++) out[3 + w] = cfg[CFG_STATE_SIZE * 4 + ALU_CFGREG_BASE_ADDR32 + w];
        for (uint32_t t = 0; t < 3; t++) out[6 + t] = cfg[THD + t * THD_STATE_SIZE + FIDELITY_BASE_Phase_ADDR32] & 0xFFFF;
        out[9] = cfg[THD + 1 * THD_STATE_SIZE + CFG_STATE_ID_StateID_ADDR32] & 0xFFFF;
    }
    out[15] = 0x50495043u;
}
#endif

void kernel_main() {
    constexpr uint32_t RT = get_compile_time_arg_val(0), CT = get_compile_time_arg_val(1), KB = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3), nRB = get_compile_time_arg_val(4), nCB = get_compile_time_arg_val(5);
    constexpr uint32_t cb_a = get_compile_time_arg_val(6), cb_b = get_compile_time_arg_val(7), cb_s = get_compile_time_arg_val(8);
    constexpr uint32_t RELOAD = get_compile_time_arg_val(9), cb_c = get_compile_time_arg_val(10), PIN = get_compile_time_arg_val(11);
    constexpr uint32_t FULLRD = get_compile_time_arg_val(12);
    volatile uint32_t* dbg = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0));
    constexpr uint32_t NT = RT * CT;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_s);
    matmul_block_init(cb_a, cb_b, 0, CT, RT, KB);
    if constexpr (PIN) {
        MATH((TTI_SETC16(FIDELITY_BASE_Phase_ADDR32, 0)));
        MATH((ckernel::cfg_reg_rmw_tensix<ALU_ROUNDING_MODE_GS_LF_RMW>(0)));
        MATH((ckernel::cfg_reg_rmw_tensix<ALU_ROUNDING_MODE_Bfp8_HF_RMW>(0)));
    }
    MATH((dump_cfg<FULLRD>(dbg)));
    for (uint32_t blk = 0; blk < nRB * nCB; blk++) {
        tile_regs_acquire();
        if constexpr (RELOAD) {
            reconfig_data_format_srca(cb_b, cb_c);
            copy_init(cb_c);
            cb_wait_front(cb_c, NT);
            for (uint32_t t = 0; t < NT; t++) copy_tile(cb_c, t, t);
            cb_pop_front(cb_c, NT);
            reconfig_data_format_srca(cb_c, cb_b);
            matmul_block_init(cb_a, cb_b, 0, CT, RT, KB);
        }
        for (uint32_t k0 = 0; k0 < Kt; k0 += KB) {
            cb_wait_front(cb_a, RT * KB);
            cb_wait_front(cb_b, KB * CT);
            for (uint32_t k = 0; k < KB; k++) matmul_block(cb_a, cb_b, k, k * CT, 0, 0, CT, RT, KB);
            cb_pop_front(cb_a, RT * KB);
            cb_pop_front(cb_b, KB * CT);
        }
        if (blk == 0) MATH((dump_cfg<FULLRD>(dbg + 16)));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_s, NT);
        for (uint32_t t = 0; t < NT; t++) pack_tile(t, cb_s);
        cb_push_back(cb_s, NT);
        tile_regs_release();
    }
}
