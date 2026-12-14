// SPDX-License-Identifier: Apache-2.0
// WH miner device side (Wormhole counterpart of blackhole/dev.cpp) as a C library for the Python driver: one Wormhole chip, 2 command queues. CQ0 runs the passes, CQ1
// uploads A' + the parameter page of the next nonce and reads hit lists, so uploads overlap the running pass. Two
// slots (A', parameters, hits, profile, program) alternate; B' (all panels of the job) is resident in DRAM.
// One pass = every core walks P B' panels; per panel all row blocks of A' (the transcript-grid schedule).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/dispatch_core_common.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_event.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/allocator.hpp>

using namespace tt;
using namespace tt::tt_metal;

extern "C" int pb_tel_chip(int chip_id, double* out);
extern "C" int pb_enc_tiles(const int8_t* x, uint32_t R, uint32_t C, uint8_t* out);

namespace {

struct Cfg {
    uint32_t m, P, D, PF, G, APT, RPS, KGT, MAXHITS, VSTRIDE, NOREL, LBH, PACE, CT, Kt;
};

struct State {
    Cfg c{};
    std::shared_ptr<distributed::MeshDevice> mesh;
    std::shared_ptr<distributed::MeshBuffer> A[2], B, J, H[2], PR[2], Q[2];
    std::optional<distributed::MeshWorkload> wl[2];
    std::optional<distributed::MeshEvent> done[2];
    uint32_t ncores = 0, NX = 0, NY = 0, HP = 0, N = 0, nchips = 1;
    std::vector<distributed::MeshCoordinate> coords;   // chip c of the mesh handles B' panels p0[c] .. p0[c] + pc[c] - 1
    std::vector<uint32_t> pc, p0;                       // panels per chip (P each by default, PB_PSPLIT) and first panel
    double mhz = 0;
};
State* S = nullptr;

uint32_t hit_page(uint32_t maxhits) { return (4 * (1 + 10 * maxhits) + 63) / 64 * 64; }

// PB_GRID_NX / PB_GRID_NY, if set, must be positive integers (digits only); false and a message otherwise.
bool grid_env_ok() {
    for (const char* v : {"PB_GRID_NX", "PB_GRID_NY"}) {
        const char* e = std::getenv(v);
        if (!e) continue;
        bool ok = *e != 0;
        for (const char* q = e; *q; q++) ok = ok && isdigit((unsigned char)*q);
        if (!ok || atoi(e) < 1) {
            fprintf(stderr, "pb_open: %s must be a positive integer (a number of worker columns / rows), not '%s'\n", v, e);
            return false;
        }
    }
    return true;
}

// Kernel switches (wormhole/README.md): unset, the Wormhole default; with PB_KERNEL set, the kernel before the port (all 0).
// Values other than the listed ones are refused, so the Python side (pbcommon.wh_w6_expected) reads them the same way.
struct WhSwitches {
    uint32_t fold, ho, defer, bstg, w6;
};
WhSwitches g_wsw{};

bool wsw_env(const char* name, uint32_t def, std::initializer_list<uint32_t> ok, uint32_t& out) {
    const char* e = std::getenv(name);
    if (!e) {
        out = std::getenv("PB_KERNEL") ? 0u : def;
        return true;
    }
    for (uint32_t v : ok)
        if (std::to_string(v) == e) { out = v; return true; }
    fprintf(stderr, "pb_open: %s='%s' is not one of the accepted values\n", name, e);
    return false;
}

}  // namespace

extern "C" {

// Encoder check against tt-metal's packer (the call the transcript probe uses): random [-63, 63] with some all-zero and small face rows.
int pb_selftest_bfp8(uint32_t seed) {
    const uint32_t R = 64, C = 128;
    std::mt19937 rng(seed);
    std::vector<int8_t> x((size_t)R * C);
    for (size_t i = 0; i < x.size(); i++) x[i] = (int8_t)((int)(rng() % 127) - 63);
    for (uint32_t i = 0; i < 16; i++) x[5 * C + 16 + i] = 0;                          // all-zero face row
    for (uint32_t i = 0; i < 16; i++) x[7 * C + 32 + i] = (int8_t)((int)(rng() % 3) - 1);   // tiny values
    for (uint32_t i = 0; i < 16; i++) x[9 * C + 64 + i] = (int8_t)(i == 3 ? -63 : 0);
    std::vector<float> t((size_t)R * C);
    for (uint32_t r = 0; r < R; r++)
        for (uint32_t c = 0; c < C; c++) t[((size_t)(r / 32) * (C / 32) + c / 32) * 1024 + (r % 32) * 32 + c % 32] = (float)x[(size_t)r * C + c];
    auto ref = pack_as_bfp8_tiles(ttsl::Span<const float>(t.data(), t.size()), true, false);
    std::vector<uint8_t> mine((size_t)(R / 32) * (C / 32) * 1088);
    pb_enc_tiles(x.data(), R, C, mine.data());
    if (ref.size() * 4 != mine.size()) return -1;
    return memcmp(ref.data(), mine.data(), mine.size()) == 0 ? 0 : 1;
}

// cfg: m, P, D, PF, G, APT, RPS, KGT, MAXHITS, VSTRIDE, NOREL, LBH, PACE; info out: ncores, NX, NY, n, mhz*1000, dram MB
int pb_open(const uint32_t* cfg, const char* kdir, uint32_t* info) {
    S = new State();
    Cfg& c = S->c;
    c = Cfg{cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], cfg[7], cfg[8], cfg[9], cfg[10], cfg[11], cfg[12], 3, 128};
    const uint32_t KB = 4, AB = 1088, BB = 1088, Mt = c.m / 32, nRB = Mt / 2;
    if (std::getenv("PB_ONERECT")) fprintf(stderr, "pb_open: PB_ONERECT is a Blackhole kernel switch; ignored on Wormhole\n");
    if (const char* k = std::getenv("PB_KERNEL"); k && std::string(k) != "0.1.0" && std::string(k) != "0.2.0") {
        fprintf(stderr, "pb_open: PB_KERNEL on Wormhole must be 0.1.0 or 0.2.0 (or unset), not '%s'\n", k);
        return -5;
    }
    WhSwitches& w = g_wsw;
    uint32_t w6req = 0;
    if (!wsw_env("PB_FOLD", 3, {0, 3}, w.fold) || !wsw_env("PB_HO", 1, {0, 1}, w.ho) || !wsw_env("PB_DEFER", 1, {0, 1}, w.defer) ||
        !wsw_env("PB_BSTG", 1, {0, 1}, w.bstg) || !wsw_env("PB_W6", 1, {0, 1}, w6req))
        return -5;
    if (c.m % 64 || c.PF + 1 >= c.D || (c.Kt / KB) % c.G || c.APT % (4 * c.G) || c.Kt % c.APT || c.Kt % c.KGT) return -2;
    if (!grid_env_ok()) return -10;
    int dev_id = 0;
    if (const char* e = std::getenv("TT_DEV")) dev_id = atoi(e);
    // PB_DISPATCH_ETH=1: dispatch on Ethernet cores (needed for the R chip, whose tunnel otherwise wants Tensix dispatch
    // cores on the L chip; also frees the dispatch row of the L chip)
    const bool eth = std::getenv("PB_DISPATCH_ETH") && atoi(std::getenv("PB_DISPATCH_ETH"));
    const DispatchCoreConfig dcc = eth ? DispatchCoreConfig{DispatchCoreType::ETH} : DispatchCoreConfig{};
    if (const char* e = std::getenv("PEARL_MESH")) {   // "RxC": one process drives a mesh of chips (an n300 board: 1x2)
        const uint32_t r = atoi(e), cc = atoi(strchr(e, 'x') + 1);
        S->mesh = distributed::MeshDevice::create(distributed::MeshDeviceConfig(distributed::MeshShape(r, cc)), DEFAULT_L1_SMALL_SIZE,
                                                  DEFAULT_TRACE_REGION_SIZE, 2, dcc);
    } else {
        S->mesh = distributed::MeshDevice::create_unit_mesh(dev_id, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 2, dcc);
    }
    auto& mesh = S->mesh;
    for (const auto& co : distributed::MeshCoordinateRange(mesh->shape())) S->coords.push_back(co);
    S->nchips = S->coords.size();
    const uint32_t nchips = S->nchips;
    S->mhz = mesh->get_devices()[0]->get_clock_rate_mhz();
    CoreCoord grid = mesh->compute_with_storage_grid_size();
    // PB_GRID_NX / PB_GRID_NY: optional smaller grid (power-limit experiments); default is the full worker grid
    auto lim = [](const char* v, uint32_t full) { const char* e = std::getenv(v); return e ? std::min<uint32_t>(full, atoi(e)) : full; };
    const uint32_t NX = lim("PB_GRID_NX", grid.x), NY = lim("PB_GRID_NY", grid.y), n_cores = NX * NY;
    S->NX = NX; S->NY = NY; S->ncores = n_cores;
    // PB_PSPLIT="a,b,...": panels per chip (sum nchips x P), to balance chips that run at different clocks under the
    // same power cap; a pass ends when the slowest chip ends
    S->pc.assign(nchips, c.P);
    if (const char* e = std::getenv("PB_PSPLIT")) {
        uint32_t sum = 0, i = 0;
        for (const char* q = e; *q && i < nchips; i++) { S->pc[i] = atoi(q); sum += S->pc[i]; q = strchr(q, ','); if (!q) break; q++; }
        if (sum != nchips * c.P) {
            fprintf(stderr, "pb_open: PB_PSPLIT '%s' must give %u panels in total (%u chips x %u)\n", e, nchips * c.P, nchips, c.P);
            S->mesh->close();
            return -11;
        }
    }
    // PB_W6 needs an even panel count on every chip: unset, it is on only then; set to 1 otherwise, pb_open refuses
    bool even = true;
    for (uint32_t i = 0; i < nchips; i++) even = even && S->pc[i] % 2 == 0;
    w.w6 = std::getenv("PB_W6") ? w6req : (even ? w6req : 0u);
    if (!even && !std::getenv("PB_W6") && !std::getenv("PB_KERNEL"))
        fprintf(stderr, "pb_open: warning: an odd panel count on a chip turns the 1 x 6 block (PB_W6) off; use an even --panels and even PEARL_PSPLIT shares\n");
    if (w.w6 && !even) {
        fprintf(stderr, "pb_open: PB_W6=1 needs an even panel count on every chip of the mesh (PB_PSPLIT)\n");
        S->mesh->close();
        return -7;
    }
    S->p0.assign(nchips, 0);
    for (uint32_t i = 1; i < nchips; i++) S->p0[i] = S->p0[i - 1] + S->pc[i - 1];
    const uint32_t pmax = *std::max_element(S->pc.begin(), S->pc.end());
    const uint32_t N = nchips * n_cores * c.CT * 32 * c.P, Nt = N / 32, NG = pmax * n_cores, NPG = c.Kt / c.KGT, PB = c.KGT * c.CT * BB;
    S->N = N;
    info[0] = n_cores; info[1] = NX; info[2] = NY; info[3] = N; info[4] = (uint32_t)(S->mhz * 1000);
    info[5] = (uint32_t)((uint64_t)mesh->dram_size_per_channel() * mesh->num_dram_channels() >> 20);
    info[6] = nchips;
    CoreRangeSet crs(CoreRange({0, 0}, {NX - 1, NY - 1}));
    std::vector<uint32_t> vx(NX); for (uint32_t x = 0; x < NX; x++) vx[x] = mesh->worker_core_from_logical_core(CoreCoord{x, 0}).x;
    std::vector<std::pair<uint32_t, uint32_t>> runs; for (uint32_t x = 0; x < NX; x++) { if (runs.empty() || vx[x] != runs.back().second + 1) runs.push_back({vx[x], vx[x]}); else runs.back().second = vx[x]; }
    std::vector<uint32_t> vy(NY); for (uint32_t y = 0; y < NY; y++) vy[y] = mesh->worker_core_from_logical_core(CoreCoord{0, y}).y;
    if (runs.size() > 2 || vx[0] != runs[0].first) {
        S->mesh->close();
        return -4;
    }
    auto row_rects = [&](uint32_t y, uint32_t (&rect)[3][5]) {
        for (auto& r : rect) for (auto& v : r) v = 0;
        if (runs[0].second > runs[0].first) { rect[0][0] = runs[0].first + 1; rect[0][1] = vy[y]; rect[0][2] = runs[0].second; rect[0][3] = vy[y]; rect[0][4] = runs[0].second - runs[0].first; }
        if (runs.size() > 1) { rect[1][0] = runs[1].first; rect[1][1] = vy[y]; rect[1][2] = runs[1].second; rect[1][3] = vy[y]; rect[1][4] = runs[1].second - runs[1].first + 1; }
    };
    auto mk = [&](uint32_t page, uint64_t bytes) {
        distributed::DeviceLocalBufferConfig local{.page_size = page, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig rep{.size = bytes};
        return distributed::MeshBuffer::create(rep, local, mesh.get());
    };
    S->HP = hit_page(c.MAXHITS);
    const uint32_t HP = S->HP;
    S->B = mk(PB, (uint64_t)NG * NPG * PB);
    for (int s = 0; s < 2; s++) {
        S->A[s] = mk(c.APT * AB, (uint64_t)Mt * c.RPS * c.APT * AB);
        S->H[s] = mk(HP, (uint64_t)2 * n_cores * HP);
        S->PR[s] = mk(64, (uint64_t)2 * n_cores * 64);
        S->Q[s] = mk(64, 64);
    }
    S->J = c.VSTRIDE ? mk(512, (uint64_t)Mt * Nt * 512) : mk(512, 512);
    const uint32_t cb_a = 0, cb_b = 1, cb_j = 16, cb_j2 = 17, cb_prof = 18, cb_prof2 = 19;
    const uint32_t PROFB = 4 * (16 + 128 + 16) + HP;
    {   // circular buffers against L1, checked here rather than at the first enqueue
        const uint64_t cbs = (uint64_t)(w.w6 ? 3 : 2) * c.Kt * c.CT * BB + (uint64_t)c.D * c.G * (w.w6 ? 1 : 2) * KB * AB + 2 * 2 * 4096 + 2 * PROFB;
        IDevice* d0 = mesh->get_devices()[0];
        const uint64_t base = d0->allocator()->get_base_allocator_addr(HalMemType::L1), l1 = d0->l1_size_per_core();
        if (base + cbs > l1) {
            fprintf(stderr, "pb_open: circular buffers of %llu B from %llu end beyond L1 (%llu B)%s\n", (unsigned long long)cbs,
                    (unsigned long long)base, (unsigned long long)l1, w.w6 ? "; PB_W6 needs A' transfers of at most 4 chunks (--g 4)" : "");
            S->mesh->close();
            return -12;
        }
    }
    for (int s = 0; s < 2; s++) {
      S->wl[s].emplace();
      for (uint32_t chip = 0; chip < nchips; chip++) {
        Program program = CreateProgram();
        auto cb = [&](uint32_t id, uint32_t pages, uint32_t page, DataFormat f) { CreateCircularBuffer(program, crs, CircularBufferConfig((uint64_t)pages * page, {{id, f}}).set_page_size(id, page)); };
        // PB_W6 (kernels/w6.h): three B' panel slots and a half-size A' ring
        const bool w6 = w.w6;
        cb(cb_b, (w6 ? 3 : 2) * c.Kt * c.CT, BB, DataFormat::Bfp8_b);
        cb(cb_a, c.D * c.G * (w6 ? 1 : 2) * KB, AB, DataFormat::Bfp8_b);
        cb(cb_j, 2, 4096, DataFormat::Float32);
        cb(cb_j2, 2, 4096, DataFormat::Float32);
        cb(cb_prof, 1, PROFB, DataFormat::Float32);
        cb(cb_prof2, 1, PROFB, DataFormat::Float32);
        for (uint32_t q = 0; q < 5; q++) CreateSemaphore(program, crs, 0);   // 0 a_ready 1 a_valid 2 word 3 fetch_req 4 fetch_done
        const uint32_t Pc = S->pc[chip];
        std::vector<uint32_t> rct = {cb_a, AB, c.Kt, nRB, KB, Pc, cb_j2, c.CT, c.MAXHITS, Nt, c.VSTRIDE, cb_prof2, c.D, c.PF, c.G, c.APT, n_cores};
        for (auto* b : {&S->J, &S->H[s], &S->PR[s], &S->Q[s]}) TensorAccessorArgs(*(*b)->get_backing_buffer()).append_to(rct);
        std::vector<uint32_t> wct = {cb_b, BB, c.Kt, c.CT, Nt, cb_j, nRB, c.MAXHITS, c.VSTRIDE, cb_prof, KB, cb_a, AB, c.APT, c.RPS, c.G, c.D, Pc, c.KGT, n_cores, c.NOREL, c.PACE};
        for (auto* b : {&S->B, &S->J, &S->H[s], &S->PR[s], &S->A[s], &S->Q[s]}) TensorAccessorArgs(*(*b)->get_backing_buffer()).append_to(wct);
        const std::string kd = std::string(kdir) + "/";
        std::map<std::string, std::string> dmdef;
        if (std::getenv("PEARL_NOHASH")) dmdef["PB_NOHASH"] = "1";
        std::map<std::string, std::string> cdef;
        if (w.ho) cdef["PB_HO"] = "1";
        if (w.defer) cdef["PB_DEFER"] = "1";
        if (w.fold == 3) cdef["PB_FOLD"] = "3";
        if (w.bstg) dmdef["PB_BSTG"] = "1";
        if (w6) { dmdef["PB_W6"] = "1"; cdef["PB_W6"] = "1"; }
        auto reader = CreateKernel(program, kd + "reader.cpp", crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = rct, .defines = dmdef});
        auto writer = CreateKernel(program, kd + "writer.cpp", crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = wct, .defines = dmdef});
        ComputeConfig cc;
        cc.math_fidelity = MathFidelity::HiFi2;
        cc.fp32_dest_acc_en = true;
        cc.dst_full_sync_en = true;
        cc.compile_args = {c.CT, KB, c.Kt, nRB, cb_a, cb_b, cb_j, cb_j2, Pc};
        cc.defines = cdef;
        CreateKernel(program, kd + "compute.cpp", crs, cc);
        for (uint32_t y = 0; y < NY; y++)
            for (uint32_t x = 0; x < NX; x++) {
                const CoreCoord core{x, y};
                // PB_SEG=1: each contiguous physical run of the row (4 + 4 cores) is its own A multicast group with its own
                // leader, so every multicast is one rectangle; default: one leader (logical x 0) per row, two rectangles
                const bool seg = std::getenv("PB_SEG") && atoi(std::getenv("PB_SEG"));
                const uint32_t split = runs.size() > 1 ? (uint32_t)(std::find(vx.begin(), vx.end(), runs[1].first) - vx.begin()) : NX;
                const uint32_t sg = seg && x >= split ? 1u : 0u, lx = sg ? split : 0u, ngrp = seg && split < NX ? 2u : 1u;
                const uint32_t gsize = !seg ? NX : (sg ? NX - split : split);   // cores in this multicast group
                const uint32_t idx = y * NX + x, sender = x == lx ? 1u : 0u;
                const uint32_t f0 = sender ? c.LBH : (std::getenv("PEARL_NBH") ? (uint32_t)atoi(std::getenv("PEARL_NBH")) : 3u);   // NCRISC hashes faces 0 .. f0 - 1, BRISC the rest
                const CoreCoord snd = mesh->worker_core_from_logical_core(CoreCoord{lx, y});
                uint32_t rect[3][5];
                row_rects(y, rect);
                if (seg) {   // only this segment's run, without the leader
                    const auto& rr = runs[sg];
                    for (auto& r : rect) for (auto& v : r) v = 0;
                    if (rr.second > rr.first) { rect[0][0] = rr.first + 1; rect[0][1] = vy[y]; rect[0][2] = rr.second; rect[0][3] = vy[y]; rect[0][4] = rr.second - rr.first; }
                }
                const uint32_t rb0 = (y * ngrp + sg) * nRB / (NY * ngrp);   // A start row block of this multicast group
                std::vector<uint32_t> ra = {(uint32_t)S->J->address(), (uint32_t)S->H[s]->address(), (uint32_t)S->PR[s]->address(), (uint32_t)S->Q[s]->address(),
                                            sender, (uint32_t)snd.x, (uint32_t)snd.y, gsize, idx, rb0, f0, S->p0[chip]};
                for (auto& r : rect) for (uint32_t q = 0; q < 5; q++) ra.push_back(r[q]);
                std::vector<uint32_t> wa = {(uint32_t)S->B->address(), (uint32_t)S->J->address(), (uint32_t)S->H[s]->address(), (uint32_t)S->PR[s]->address(),
                                            idx, sender, f0, rb0, (uint32_t)S->A[s]->address(), (uint32_t)S->Q[s]->address(), S->p0[chip]};
                SetRuntimeArgs(program, reader, core, ra);
                SetRuntimeArgs(program, writer, core, wa);
            }
        S->wl[s]->add_program(distributed::MeshCoordinateRange(S->coords[chip], S->coords[chip]), std::move(program));
      }
    }
    return 0;
}

// Blocking B' upload on CQ0 (the caller has collected every pass, so nothing runs).
int pb_upload_b(const void* data) {
    distributed::Finish(S->mesh->mesh_command_queue(0));
    distributed::Finish(S->mesh->mesh_command_queue(1));
    auto& cq0 = S->mesh->mesh_command_queue(0);
    if (S->nchips == 1) { cq0.enqueue_write_mesh_buffer(S->B, data, true); return 0; }
    // chip c gets the bytes of panels p0[c] .. p0[c] + pc[c] - 1 (the host B' is panel-major)
    const size_t panel = (size_t)S->ncores * (S->c.Kt / S->c.KGT) * S->c.KGT * S->c.CT * 1088;
    std::vector<distributed::ShardDataTransfer> tr;
    for (uint32_t c = 0; c < S->nchips; c++)
        tr.push_back(distributed::ShardDataTransfer{S->coords[c]}
                         .host_data(const_cast<uint8_t*>(static_cast<const uint8_t*>(data) + S->p0[c] * panel))
                         .region(BufferRegion(0, S->pc[c] * panel)));
    cq0.enqueue_write_shards(S->B, tr, true);
    return 0;
}

// Firmware telemetry of every chip of the mesh, 8 doubles per chip (tel.cpp); returns the chip count
int pb_tel(double* out) {
    int i = 0;
    for (auto* d : S->mesh->get_devices()) pb_tel_chip(d->id(), out + 8 * i++);
    return i;
}

// Single B' buffer on Wormhole: the pool miner's second-buffer entry points report "not available"
int pb_upload_b_async(int, const void*) { return -1; }
int pb_set_b(int buf) { return buf == 0 ? 0 : -1; }
int pb_num_b() { return 1; }

// Upload A' + parameters of slot s on CQ1 (after the slot's previous pass), then the pass on CQ0 behind that upload.
// times_us out: [upload wall]
int pb_submit(int s, const void* a_tiles, const uint32_t* params16, double* times_us) {
    auto& cq0 = S->mesh->mesh_command_queue(0);
    auto& cq1 = S->mesh->mesh_command_queue(1);
    auto t0 = std::chrono::steady_clock::now();
    if (S->done[s]) cq1.enqueue_wait_for_event(*S->done[s]);
    std::vector<uint32_t> q(16);
    memcpy(q.data(), params16, 64);
    if (a_tiles) cq1.enqueue_write_mesh_buffer(S->A[s], a_tiles, false);
    cq1.enqueue_write_mesh_buffer(S->Q[s], q.data(), true);
    auto up = cq1.enqueue_record_event();
    times_us[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6;
    cq0.enqueue_wait_for_event(up);
    try {
        distributed::EnqueueMeshWorkload(cq0, *S->wl[s], false);
    } catch (const std::exception& e) {   // e.g. the CB region check at the first enqueue: nothing was dispatched
        fprintf(stderr, "pb_submit: enqueue refused: %s\n", e.what());
        return -6;
    }
    S->done[s] = cq0.enqueue_record_event_to_host();
    return 0;
}

// Wait for the pass of slot s (host polling with a timeout), then read its hit and profile pages on CQ1.
// Returns 0, or 124 on timeout (the device is probably hung: exit without closing, then reset the pair).
int pb_collect(int s, uint32_t* hits, uint32_t* prof, double timeout_s, double* wait_us) {
    auto t0 = std::chrono::steady_clock::now();
    while (!distributed::EventQuery(*S->done[s])) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) return 124;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    wait_us[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6;
    auto& cq1 = S->mesh->mesh_command_queue(1);
    std::vector<uint32_t> hv, pv;
    for (uint32_t c = 0; c < S->nchips; c++) {   // chip-major concatenation
        distributed::ReadShard(cq1, hv, S->H[s], S->coords[c], true);
        distributed::ReadShard(cq1, pv, S->PR[s], S->coords[c], true);
        memcpy(hits + (size_t)c * 2 * S->ncores * S->HP / 4, hv.data(), (size_t)2 * S->ncores * S->HP);
        memcpy(prof + (size_t)c * 2 * S->ncores * 16, pv.data(), (size_t)2 * S->ncores * 64);
    }
    return 0;
}

int pb_read_verify(uint32_t* out) {   // verification words (VSTRIDE runs): Mt x Nt pages of 128 words
    std::vector<uint32_t> jv;
    const uint32_t Nt = S->N / 32, Ntc = Nt / S->nchips, CT = S->c.CT;
    for (uint32_t c = 0; c < S->nchips; c++) {   // each chip wrote only the tile columns of its own panels
        distributed::ReadShard(S->mesh->mesh_command_queue(1), jv, S->J, S->coords[c], true);
        if (S->nchips == 1) { memcpy(out, jv.data(), jv.size() * 4); break; }
        const size_t pages = jv.size() / 128;
        for (size_t pg = 0; pg < pages; pg++) {
            const uint32_t nt = pg % Nt;
            const uint32_t pn = nt / (CT * S->ncores);   // global panel of this tile column
            if (pn >= S->p0[c] && pn < S->p0[c] + S->pc[c]) memcpy(out + pg * 128, jv.data() + pg * 128, 512);
        }
        (void)Ntc;
    }
    return 0;
}

int pb_fill_verify(uint32_t v) {
    std::vector<uint32_t> z(S->J->size() / 4, v);
    S->mesh->mesh_command_queue(0).enqueue_write_mesh_buffer(S->J, z.data(), true);
    return 0;
}

uint32_t pb_hit_page_bytes() { return S->HP; }

// The kernel switches pb_open used, as "NAME=VALUE ..." (for logs and result files).
int pb_switches(char* out, uint32_t n) {
    const WhSwitches& w = g_wsw;
    return snprintf(out, n, "PB_FOLD=%u PB_HO=%u PB_DEFER=%u PB_BSTG=%u PB_W6=%u", w.fold, w.ho, w.defer, w.bstg, w.w6);
}

int pb_close() {
    distributed::Finish(S->mesh->mesh_command_queue(0));
    distributed::Finish(S->mesh->mesh_command_queue(1));
    S->mesh->close();
    S->mesh.reset();
    return 0;
}
}
