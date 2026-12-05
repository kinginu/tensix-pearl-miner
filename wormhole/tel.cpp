// SPDX-License-Identifier: Apache-2.0
// ARC firmware telemetry of an open chip through tt-metal's own UMD cluster (works for the Ethernet-attached R chip,
// which has no hwmon entry). Read-only; compiled against tt-metal internal headers (see CMakeLists.txt).
#include <cstdint>

#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#if __has_include(<tt-umd/firmware/firmware_info_provider.hpp>)   // UMD header layout of newer tt-metal trees
#include <tt-umd/firmware/firmware_info_provider.hpp>
#include <tt-umd/tt_device/tt_device.hpp>
#else
#include <umd/device/firmware/firmware_info_provider.hpp>
#include <umd/device/tt_device/tt_device.hpp>
#endif

// out[0..7]: aiclk MHz, vcore mV, TDP W, TDC A, ASIC C, board C, fan %, raw throttler word (WH telemetry tag 27); -1 = n/a
extern "C" int pb_tel_chip(int chip_id, double* out) {
    auto* d = tt::tt_metal::MetalContext::instance().get_cluster().get_driver()->get_tt_device(chip_id);
    if (!d) return -1;
    auto* f = d->get_firmware_info_provider();
    auto v = [](auto o) { return o ? (double)*o : -1.0; };
    out[0] = v(f->get_aiclk());
    out[1] = v(f->get_vcore());
    out[2] = v(f->get_tdp());
    out[3] = v(f->get_tdc());
    out[4] = v(f->get_asic_temperature());
    out[5] = v(f->get_board_temperature());
    auto fans = f->get_fan_speeds();
    out[6] = fans.empty() ? -1.0 : v(fans[0]);
    auto* r = d->get_firmware_telemetry_reader();
    out[7] = r && r->is_entry_available(27) ? (double)r->read_entry(27) : -1.0;
    return 0;
}
