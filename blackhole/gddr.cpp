// SPDX-License-Identifier: Apache-2.0
// GDDR instance access of the open chip for miner/py/gddr.py, through tt-metal's own UMD cluster: the DRAM tiles of
// each channel, 32-bit register reads, firmware telemetry entries, and the one write the parking needs (an opcode into
// the memory controller's message register). Compiled against tt-metal internal headers (see CMakeLists.txt).
#include <cstdint>
#include <cstdio>
#include <exception>

#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#if __has_include(<tt-umd/tt_device/tt_device.hpp>)   // UMD header layout of newer tt-metal trees
#include <tt-umd/tt_device/tt_device.hpp>
#include <tt-umd/firmware_telemetry/firmware_telemetry_reader.hpp>
#else
#include <umd/device/tt_device/tt_device.hpp>
#include <umd/device/firmware_telemetry/firmware_telemetry_reader.hpp>
#endif

extern "C" int pb_open_device_id();

namespace {
constexpr uint64_t MRISC_MSG = (1ull << 40) | 0xFFB14018ull;   // the memory controller's message register
}

extern "C" {

// out: per DRAM channel and subchannel (3 per channel) NOC0 x, NOC0 y, translated x, translated y. Returns the
// channel count, or -1 (no open device, or more than max_ch channels, or a channel without 3 subchannels).
int pb_gddr_tiles(int32_t* out, int max_ch) {
    const int chip = pb_open_device_id();
    if (chip < 0) return -1;
    try {
        const auto& sd = tt::tt_metal::MetalContext::instance().get_cluster().get_soc_desc(chip);
        const auto cores = sd.get_dram_cores();
        const int nch = (int)cores.size();
        if (nch > max_ch) return -1;
        for (int ch = 0; ch < nch; ch++) {
            if (cores[ch].size() != 3) return -1;
            for (int p = 0; p < 3; p++) {
                const auto n0 = sd.get_dram_core_for_channel(ch, p, tt::CoordSystem::NOC0);
                const auto tr = sd.get_dram_core_for_channel(ch, p, tt::CoordSystem::TRANSLATED);
                int32_t* o = out + 12 * ch + 4 * p;
                o[0] = (int32_t)n0.x; o[1] = (int32_t)n0.y; o[2] = (int32_t)tr.x; o[3] = (int32_t)tr.y;
            }
        }
        return nch;
    } catch (const std::exception& e) {
        fprintf(stderr, "pb_gddr_tiles: %s\n", e.what());
        return -1;
    }
}

// One 32-bit read at a translated tile coordinate. Returns 0, or -1.
int pb_gddr_rd32(int x, int y, uint64_t addr, uint32_t* v) {
    const int chip = pb_open_device_id();
    if (chip < 0) return -1;
    try {
        tt::tt_metal::MetalContext::instance().get_cluster().read_core(v, 4, tt_cxy_pair(chip, tt_xy_pair(x, y)), addr);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "pb_gddr_rd32: %s\n", e.what());
        return -1;
    }
}

// Opcode 1 (PHY power-down) or 2 (PHY wake-up) into the message register of the tile; nothing else can be written.
int pb_gddr_msg(int x, int y, uint32_t op) {
    const int chip = pb_open_device_id();
    if (chip < 0 || (op != 1 && op != 2)) return -1;
    try {
        tt::tt_metal::MetalContext::instance().get_cluster().write_core_immediate(&op, 4, tt_cxy_pair(chip, tt_xy_pair(x, y)), MRISC_MSG);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "pb_gddr_msg: %s\n", e.what());
        return -1;
    }
}

// One firmware telemetry entry by tag. Returns 0, 1 if the firmware does not publish the tag, or -1.
int pb_fw_tel(uint32_t tag, uint32_t* v) {
    const int chip = pb_open_device_id();
    if (chip < 0 || tag > 255) return -1;
    try {
        auto* r = tt::tt_metal::MetalContext::instance().get_cluster().get_driver()->get_tt_device(chip)->get_firmware_telemetry_reader();
        if (!r || !r->is_entry_available((uint8_t)tag)) return 1;
        *v = r->read_entry((uint8_t)tag);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "pb_fw_tel: %s\n", e.what());
        return -1;
    }
}
}
