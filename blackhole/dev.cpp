// SPDX-License-Identifier: Apache-2.0
// Miner device side as a C library for the Python driver: one Blackhole chip, 2 command queues. CQ0 runs the passes, CQ1
// uploads A' + the parameter page of the next nonce and reads hit lists, so uploads overlap the running pass. Two
// slots (A', parameters, hits, profile, program) alternate; B' (all panels of the job) is resident in DRAM.
// One pass = every core walks P B' panels; per panel all row blocks of A' (the transcript-grid schedule).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_event.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>

using namespace tt;
using namespace tt::tt_metal;

extern "C" int pb_enc_tiles(const int8_t* x, uint32_t R, uint32_t C, uint8_t* out);

namespace {

struct Cfg {
    uint32_t m, P, D, PF, G, APT, RPS, KGT, MAXHITS, VSTRIDE, NOREL, LBH, PACE, CT, Kt;
};

struct State {
    Cfg c{};
    std::shared_ptr<distributed::MeshDevice> mesh;
    std::shared_ptr<distributed::MeshBuffer> A[2], B[2], J, H[2], PR[2], Q[2];
    std::shared_ptr<distributed::MeshBuffer> AW[2], BW[2]; // what the A' and B' uploads write: the buffer or its view
    std::shared_ptr<distributed::MeshBuffer> CHK;          // bank subset only: pattern check of the banks in use
    uint32_t nbanks = 0, nbanks_dev = 0;                   // DRAM banks the buffers use (PB_DRAM_BANKS), banks of the chip
    std::optional<distributed::MeshWorkload> wl[2][2];   // [slot][B' buffer]
    uint32_t nb = 1, bsel = 0;                             // B' buffers (2 with PB_BBUF2=1) and the one passes use
    std::optional<distributed::MeshEvent> done[2];
    uint32_t ncores = 0, NX = 0, NY = 0, HP = 0, N = 0;
    double mhz = 0;
    bool ramp = false;        // PB_RAMP_MS: a second parameter page carries the row start step
    uint32_t ramp_step = 0;
    std::string layout;       // grid, dispatch and multicast layout in effect (pb_layout)
};
State* S = nullptr;

uint32_t hit_page(uint32_t maxhits) { return (4 * (1 + 10 * maxhits) + 63) / 64 * 64; }

// Core kinds by coordinate from tt-metal's Blackhole soc descriptor: 1 Tensix, 2 another core (DRAM, router, ...).
// Empty if the file cannot be read; path gets the file looked for (PB_SOC_DESC: another file, for tests).
std::map<std::pair<uint32_t, uint32_t>, int> soc_cores(std::string& path) {
    std::map<std::pair<uint32_t, uint32_t>, int> out;
    std::string root;
    for (const char* v : {"TT_METAL_RUNTIME_ROOT", "TT_METAL_HOME"})
        if (const char* e = std::getenv(v); e && *e) { root = e; break; }
    if (const char* e = std::getenv("PB_SOC_DESC"); e && *e) path = e;
    else if (root.empty()) { path = "(TT_METAL_HOME not set)"; return out; }
    else path = root + "/tt_metal/soc_descriptors/blackhole_140_arch.yaml";
    std::ifstream f(path);
    std::string line, key;
    while (std::getline(f, line)) {
        line = line.substr(0, line.find('#'));
        if (!line.empty() && line[0] != ' ' && line[0] != '[' && line[0] != ']' && line.find(':') != std::string::npos) key = line.substr(0, line.find(':'));
        const int kind = (key == "functional_workers" || key == "harvested_workers") ? 1
                         : (key == "arc" || key == "pcie" || key == "dram" || key == "eth" || key == "router_only") ? 2 : 0;
        if (!kind) continue;
        for (size_t i = 0; i < line.size();) {   // entries are "X-Y"
            if (!isdigit((unsigned char)line[i])) { i++; continue; }
            size_t j = i;
            uint32_t x = 0;
            while (j < line.size() && isdigit((unsigned char)line[j])) x = 10 * x + (line[j++] - '0');
            if (j + 1 < line.size() && line[j] == '-' && isdigit((unsigned char)line[j + 1])) {
                uint32_t y = 0;
                for (j++; j < line.size() && isdigit((unsigned char)line[j]); j++) y = 10 * y + (line[j] - '0');
                int& v = out[{x, y}];
                v = v == 1 ? 1 : kind;
            }
            i = j;
        }
    }
    return out;
}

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

// PB_RAMP_MS: digits with an optional fraction (the grammar of mine.sh and pbcommon.parse_ramp_ms); unset = 0, -1 if invalid.
double ramp_ms_env() {
    const char* e = std::getenv("PB_RAMP_MS");
    if (!e || !*e) return 0;
    const char* q = e;
    size_t d = 0;
    while (isdigit((unsigned char)*q)) { q++; d++; }
    if (*q == '.') {
        size_t f = 0;
        for (q++; isdigit((unsigned char)*q); q++) f++;
        if (!f) return -1;
    }
    return d && !*q ? atof(e) : -1;
}

// Kernel switches (environment, see blackhole/README.md). An unset switch takes its default, which is the v0.2.0
// kernel; PB_KERNEL=0.1.0 makes the default of every switch 0, the v0.1.0 kernel.
struct Switches {
    uint32_t fold, ho, defer, bstg, onerect, w6, t1h, t1hn, nbh;
};
Switches g_sw{};

uint32_t sw_env(const char* name, uint32_t v020) {
    if (const char* e = std::getenv(name)) return (uint32_t)atoi(e);
    const char* k = std::getenv("PB_KERNEL");
    return k && std::string(k) == "0.1.0" ? 0u : v020;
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

// cfg: m, P, D, PF, G, APT, RPS, KGT, MAXHITS, VSTRIDE, NOREL, LBH, PACE; info out: ncores, NX, NY, n, mhz*1000, dram MB,
// chips (1), flags (1 Ethernet dispatch, 2 one merged multicast rectangle per row). The grid is whatever tt-metal reports.
int pb_open(const uint32_t* cfg, const char* kdir, uint32_t* info) {
    S = new State();
    Cfg& c = S->c;
    c = Cfg{cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], cfg[7], cfg[8], cfg[9], cfg[10], cfg[11], cfg[12], 3, 128};
    const uint32_t KB = 4, AB = 1088, BB = 1088, Mt = c.m / 32, nRB = Mt / 2;
    if (const char* k = std::getenv("PB_KERNEL"); k && std::string(k) != "0.1.0" && std::string(k) != "0.2.0") {
        fprintf(stderr, "pb_open: PB_KERNEL must be 0.1.0 or 0.2.0 (or unset), not '%s'\n", k);
        return -5;
    }
    Switches& w = g_sw;
    w.fold = sw_env("PB_FOLD", 4); w.ho = sw_env("PB_HO", 1) ? 1 : 0; w.defer = sw_env("PB_DEFER", 1) ? 1 : 0;
    w.bstg = sw_env("PB_BSTG", 1) ? 1 : 0; w.onerect = sw_env("PB_ONERECT", 1) ? 1 : 0;
    // PB_W6 needs an even P: unset, it is on only then; set to 1 with an odd P, pb_open refuses (-7)
    w.w6 = sw_env("PB_W6", c.P % 2 == 0 ? 1 : 0) ? 1 : 0;
    // T1H, T1HN and NBH have the same default in both versions, so PB_KERNEL does not change them
    auto envu = [](const char* v, uint32_t d) { const char* e = std::getenv(v); return e ? (uint32_t)atoi(e) : d; };
    w.t1h = envu("PB_T1H", 0); w.t1hn = envu("PB_T1HN", 0); w.nbh = std::min<uint32_t>(4u, envu("PB_NBH", 2));
    if (w.t1h > 2 || w.t1hn > 2) {
        fprintf(stderr, "pb_open: PB_T1H and PB_T1HN take 0, 1 or 2\n");
        return -5;
    }
    if (w.fold > 4) return -5;
    if (w.w6 && c.P % 2) return -7;
    const uint32_t t1any = std::max(w.t1h, w.t1hn);
    if (t1any && w.fold < 3) return -5;   // TRISC1 hashing paces itself by the row-chunk MOP
    if (c.m % 64 || c.PF + 1 >= c.D || (c.Kt / KB) % c.G || c.APT % (4 * c.G) || c.Kt % c.APT || c.Kt % c.KGT) return -2;
    if (!grid_env_ok()) return -10;
    const double ramp_ms = ramp_ms_env();
    if (ramp_ms < 0) {
        fprintf(stderr, "pb_open: PB_RAMP_MS must be a non-negative number of milliseconds, not '%s'\n", std::getenv("PB_RAMP_MS"));
        return -5;
    }
    int dev_id = 0;
    if (const char* e = std::getenv("TT_DEV")) dev_id = atoi(e);
    // PB_DISPATCH_ETH=1: dispatch on Ethernet cores, so the Tensix column tt-metal keeps for dispatch becomes workers
    const bool eth = std::getenv("PB_DISPATCH_ETH") && atoi(std::getenv("PB_DISPATCH_ETH"));
    try {
        const DispatchCoreConfig dcc = eth ? DispatchCoreConfig{DispatchCoreType::ETH} : DispatchCoreConfig{};
        S->mesh = distributed::MeshDevice::create_unit_mesh(dev_id, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 2, dcc);
    } catch (const std::exception& e) {
        fprintf(stderr, "pb_open: tt-metal refused to open the device with %s dispatch: %s\n", eth ? "Ethernet" : "Tensix", e.what());
        // -14 only for the refusal stock tt-metal gives (its Ethernet-dispatch descriptor names cores the chip lacks)
        const bool refused = eth && std::strstr(e.what(), "No core coordinate found") && std::strstr(e.what(), "ETH");
        if (refused)
            fprintf(stderr, "pb_open: Ethernet dispatch on Blackhole needs a patched tt-metal (stock tt-metal cannot open it); "
                            "see patches/README.md of this repository, or run without PB_DISPATCH_ETH / --dispatch-eth\n");
        return refused ? -14 : -9;
    }
    auto& mesh = S->mesh;
    auto fail = [&](int rc) { mesh->close(); mesh.reset(); return rc; };   // close what was opened before an error return
    S->mhz = mesh->get_devices()[0]->get_clock_rate_mhz();
    CoreCoord grid = mesh->compute_with_storage_grid_size();
    // PB_GRID_NX / PB_GRID_NY: optional smaller grid (power-limit experiments); default is the full worker grid
    auto lim = [](const char* v, uint32_t full) { const char* e = std::getenv(v); return e ? std::min<uint32_t>(full, atoi(e)) : full; };
    const uint32_t NX = lim("PB_GRID_NX", grid.x), NY = lim("PB_GRID_NY", grid.y), n_cores = NX * NY;
    if (NX < 1 || NY < 1) return fail(-10);
    S->NX = NX; S->NY = NY; S->ncores = n_cores;
    const uint32_t N = n_cores * c.CT * 32 * c.P, Nt = N / 32, NG = Nt / c.CT, NPG = c.Kt / c.KGT, PB = c.KGT * c.CT * BB;
    S->N = N;
    info[0] = n_cores; info[1] = NX; info[2] = NY; info[3] = N; info[4] = (uint32_t)(S->mhz * 1000);
    info[5] = (uint32_t)((uint64_t)mesh->dram_size_per_channel() * mesh->num_dram_channels() >> 20);
    info[6] = 1;
    CoreRangeSet crs(CoreRange({0, 0}, {NX - 1, NY - 1}));
    // Worker columns and rows in the NoC coordinates tt-metal hands out; every core must sit on that cross product
    std::vector<uint32_t> vx(NX); for (uint32_t x = 0; x < NX; x++) vx[x] = mesh->worker_core_from_logical_core(CoreCoord{x, 0}).x;
    std::vector<uint32_t> vy(NY); for (uint32_t y = 0; y < NY; y++) vy[y] = mesh->worker_core_from_logical_core(CoreCoord{0, y}).y;
    for (uint32_t y = 0; y < NY; y++)
        for (uint32_t x = 0; x < NX; x++) {
            const CoreCoord v = mesh->worker_core_from_logical_core(CoreCoord{x, y});
            if (v.x != vx[x] || v.y != vy[y]) return fail(-3);
        }
    for (uint32_t y = 1; y < NY; y++) if (vy[y] != vy[y - 1] + 1) return fail(-3);
    for (uint32_t x = 1; x < NX; x++) if (vx[x] <= vx[x - 1]) return fail(-4);   // the leader (logical x 0) is the leftmost
    std::vector<std::pair<uint32_t, uint32_t>> runs; for (uint32_t x = 0; x < NX; x++) { if (runs.empty() || vx[x] != runs.back().second + 1) runs.push_back({vx[x], vx[x]}); else runs.back().second = vx[x]; }
    // the reader takes three rectangles: the leader's run without the leader, then the other runs
    if (runs.size() - 1 + (runs[0].second > runs[0].first ? 1 : 0) > 3) {
        fprintf(stderr, "pb_open: the worker columns form %zu separate runs; the A' multicast takes at most 3 rectangles\n", runs.size());
        return fail(-4);
    }
    // PB_ONERECT: one rectangle over all runs. Only if every column it spans between the runs holds no Tensix core in
    // tt-metal's soc descriptor; otherwise one rectangle per run.
    bool one = false;
    std::string rect_why;
    if (runs.size() == 1) {
        rect_why = "one rectangle per row (the worker columns are contiguous)";
    } else if (!w.onerect) {
        rect_why = "one rectangle per run of columns (PB_ONERECT=0)";
    } else {
        std::string path;
        const auto soc = soc_cores(path);
        auto kind = [&](uint32_t x, uint32_t y) { auto it = soc.find({x, y}); return it == soc.end() ? 0 : it->second; };
        std::string bad;
        if (soc.empty()) bad = "soc descriptor " + path + " not readable";
        for (uint32_t y = 0; y < NY && bad.empty(); y++)
            for (uint32_t x = 0; x < NX && bad.empty(); x++)
                if (kind(vx[x], vy[y]) != 1) bad = "worker " + std::to_string(vx[x]) + "-" + std::to_string(vy[y]) + " is not a Tensix core in " + path;
        std::string gaps;
        for (uint32_t cx = runs.front().first; cx <= runs.back().second && bad.empty(); cx++) {
            if (std::find(vx.begin(), vx.end(), cx) != vx.end()) continue;
            for (uint32_t y = 0; y < NY && bad.empty(); y++)
                if (kind(cx, vy[y]) != 2) bad = "column " + std::to_string(cx) + " between the runs holds a core that is not known to be non-Tensix";
            if (bad.empty()) gaps += (gaps.empty() ? "" : ",") + std::to_string(cx);
        }
        one = bad.empty();
        rect_why = one ? "one rectangle per row over columns " + std::to_string(runs.front().first) + ".." + std::to_string(runs.back().second) +
                             " (non-Tensix columns " + gaps + " between the runs)"
                       : "one rectangle per run of columns (merged rectangle not used: " + bad + ")";
    }
    info[7] = (eth ? 1u : 0u) | (one ? 2u : 0u);
    if (runs.size() > 1) w.onerect = one ? 1 : 0;   // pb_switches reports the rectangles in effect
    {
        std::string cols;
        for (auto& r : runs) cols += (cols.empty() ? "" : ",") + std::to_string(r.first) + ".." + std::to_string(r.second);
        S->layout = std::to_string(NX) + " x " + std::to_string(NY) + " = " + std::to_string(n_cores) + " workers (device grid " + std::to_string(grid.x) +
                    " x " + std::to_string(grid.y) + "), " + (eth ? "Ethernet" : "Tensix") + " dispatch, NoC columns " + cols + ", A' multicast: " + rect_why;
    }
    fprintf(stderr, "pb_open: %s\n", S->layout.c_str());
    auto row_rects = [&](uint32_t y, uint32_t (&rect)[3][5]) {
        for (auto& r : rect) for (auto& v : r) v = 0;
        auto set = [&](uint32_t i, uint32_t x0, uint32_t x1, uint32_t n) { rect[i][0] = x0; rect[i][1] = vy[y]; rect[i][2] = x1; rect[i][3] = vy[y]; rect[i][4] = n; };
        if (one) {   // destinations: every worker of the row except the leader
            set(0, runs.front().first + 1, runs.back().second, NX - 1);
            return;
        }
        uint32_t i = 0;
        if (runs[0].second > runs[0].first) set(i++, runs[0].first + 1, runs[0].second, runs[0].second - runs[0].first);
        for (size_t r = 1; r < runs.size(); r++) set(i++, runs[r].first, runs[r].second, runs[r].second - runs[r].first + 1);
    };
    S->HP = hit_page(c.MAXHITS);
    const uint32_t HP = S->HP;
    // PB_BBUF2=1: a second B' buffer, so the next job's B' can be uploaded on CQ1 while the last passes still run
    S->nb = std::getenv("PB_BBUF2") && atoi(std::getenv("PB_BBUF2")) ? 2 : 1;
    // PB_RAMP_MS > 0: staged start (the host sets a per-pass row step in a second parameter page, kernels/reader.cpp)
    S->ramp = ramp_ms > 0;
    const uint32_t QB = S->ramp ? 128 : 64;
    // PB_DRAM_BANKS=N (set by miner/py/gddr.py): every DRAM buffer on banks 0..N-1, one page per shard; else stock
    S->nbanks_dev = mesh->allocator()->get_num_banks(BufferType::DRAM);
    S->nbanks = S->nbanks_dev;
    if (const char* e = std::getenv("PB_DRAM_BANKS"); e && *e) {
        char* end = nullptr;
        const long v = strtol(e, &end, 10);
        if (*end || v < 1) {
            fprintf(stderr, "pb_open: PB_DRAM_BANKS must be a bank count from 1 to %u, not '%s'\n", S->nbanks_dev, e);
            return fail(-5);
        }
        S->nbanks = std::min<uint32_t>(v, S->nbanks_dev);
    }
    const bool subset = S->nbanks < S->nbanks_dev;
    std::vector<CoreCoord> banks;
    for (uint32_t b = 0; b < S->nbanks; b++) banks.push_back(CoreCoord{b, 0});
    // DRAM: B' grows with the core count; check the buffers fit the free space of a bank before allocating them
    {
        const uint32_t nbank = S->nbanks;
        auto per_bank = [&](uint64_t pages, uint64_t page) { return (pages + nbank - 1) / nbank * page; };
        const uint64_t b_bank = per_bank((uint64_t)NG * NPG, PB);
        const uint64_t rest = 2 * (per_bank((uint64_t)Mt * c.RPS, c.APT * AB) + per_bank(2ull * n_cores, HP) + per_bank(2ull * n_cores, 64) + per_bank(QB / 64, 64)) +
                              (c.VSTRIDE ? per_bank((uint64_t)Mt * Nt, 512) : per_bank(1, 512));
        const uint64_t need = S->nb * b_bank + rest, have = mesh->allocator()->get_statistics(BufferType::DRAM).largest_free_block_bytes;
        if (need > have) {
            const uint64_t per_panel = S->nb * b_bank / c.P;
            uint64_t pmax = have > rest && per_panel ? (have - rest) / per_panel : 0;
            if (w.w6) pmax &= ~1ull;   // W6 runs only an even panel count
            fprintf(stderr, "pb_open: the buffers need %.2f GB per DRAM bank (%u banks), %.2f GB are free: at most %llu panels fit at %u cores\n",
                    need / 1e9, nbank, have / 1e9, (unsigned long long)pmax, n_cores);
            return fail(subset ? -13 : -8);
        }
    }
    // spp pages per shard and an address: the write views below
    auto mk = [&](uint32_t page, uint64_t bytes, uint32_t spp = 1, std::optional<DeviceAddr> at = std::nullopt) {
        distributed::DeviceLocalBufferConfig local{.page_size = page, .buffer_type = BufferType::DRAM};
        if (subset) local.sharding_args = BufferShardingArgs(BufferDistributionSpec(Shape{1, (uint32_t)(bytes / page)}, Shape{1, spp}, banks));
        distributed::ReplicatedBufferConfig rep{.size = bytes};
        return distributed::MeshBuffer::create(rep, local, mesh.get(), at);
    };
    // Host writes of sharded pages above the dispatch command limit can stop a command queue: on a bank subset A' and
    // B' are written through a view at the same address with k equal pieces per page (k per shard), the same bytes.
    auto wview = [&](const std::shared_ptr<distributed::MeshBuffer>& buf, uint32_t page, uint64_t bytes) {
        if (!subset || page <= 30720) return buf;
        uint32_t k = 2;
        while (page % k || (page / k) % 64 || page / k > 30720) k++;
        return mk(page / k, bytes, k, buf->address());
    };
    for (uint32_t b = 0; b < S->nb; b++) {
        S->B[b] = mk(PB, (uint64_t)NG * NPG * PB);
        S->BW[b] = wview(S->B[b], PB, (uint64_t)NG * NPG * PB);
    }
    for (int s = 0; s < 2; s++) {
        S->A[s] = mk(c.APT * AB, (uint64_t)Mt * c.RPS * c.APT * AB);
        S->AW[s] = wview(S->A[s], c.APT * AB, (uint64_t)Mt * c.RPS * c.APT * AB);
        S->H[s] = mk(HP, (uint64_t)2 * n_cores * HP);
        S->PR[s] = mk(64, (uint64_t)2 * n_cores * 64);
        S->Q[s] = mk(64, QB);
    }
    if (subset) S->CHK = mk(2048, 2048ull * 4 * S->nbanks);   // 4 pages per bank in use
    S->J = c.VSTRIDE ? mk(512, (uint64_t)Mt * Nt * 512) : mk(512, 512);
    const uint32_t cb_a = 0, cb_b = 1, cb_j = 16, cb_j2 = 17, cb_prof = 18, cb_prof2 = 19, t1_cb = 21;
    const uint32_t PROFB = 4 * (16 + 128 + 16) + HP;
    for (int sb = 0; sb < 2 * (int)S->nb; sb++) {
        const int s = sb % 2, bb = sb / 2;
        Program program = CreateProgram();
        auto cb = [&](uint32_t id, uint32_t pages, uint32_t page, DataFormat f) { CreateCircularBuffer(program, crs, CircularBufferConfig((uint64_t)pages * page, {{id, f}}).set_page_size(id, page)); };
        // PB_W6 (kernels/w6.h): one A' tile row per step against two panels; three B' panel slots, half-size A' ring
        cb(cb_b, (w.w6 ? 3 : 2) * c.Kt * c.CT, BB, DataFormat::Bfp8_b);
        cb(cb_a, c.D * c.G * (w.w6 ? 1 : 2) * KB, AB, DataFormat::Bfp8_b);
        std::map<std::string, std::string> kdef;
        if (w.w6) kdef["PB_W6"] = "1";
        if (S->ramp) kdef["PB_RAMP"] = "1";
        // with T1H the NCRISC keeps a state page until TRISC1 has delivered: six more pages of slack
        cb(cb_j, t1any ? 8 : 2, 4096, DataFormat::Float32);
        cb(cb_j2, 2, 4096, DataFormat::Float32);
        cb(cb_prof, 1, PROFB, DataFormat::Float32);
        cb(cb_prof2, 1, PROFB, DataFormat::Float32);
        if (t1any) cb(t1_cb, 1, 1024, DataFormat::Float32);   // the job page (kernels/t1hash.h)
        for (uint32_t q = 0; q < 5; q++) CreateSemaphore(program, crs, 0);   // 0 a_ready 1 a_valid 2 word 3 fetch_req 4 fetch_done
        std::vector<uint32_t> rct = {cb_a, AB, c.Kt, nRB, KB, c.P, cb_j2, c.CT, c.MAXHITS, Nt, c.VSTRIDE, cb_prof2, c.D, c.PF, c.G, c.APT, n_cores};
        for (auto* b : {&S->J, &S->H[s], &S->PR[s], &S->Q[s]}) TensorAccessorArgs(*(*b)->get_backing_buffer()).append_to(rct);
        // PB_PWR (bit mask, power tests only, 0 = mining): 1 no BLAKE3, 2 no A/B data movement after the first ring fill
        // and panels, 4 no SFPU transcript, 16 every RISC only polls L1 for PB_SPIN cycles, 32 the same without L1 reads
        const uint32_t pwr = std::getenv("PB_PWR") ? (uint32_t)atoi(std::getenv("PB_PWR")) : 0u;
        const uint32_t spin = std::getenv("PB_SPIN") ? (uint32_t)atoi(std::getenv("PB_SPIN")) : 200000000u;
        rct.push_back(pwr); rct.push_back(spin);
        std::vector<uint32_t> wct = {cb_b, BB, c.Kt, c.CT, Nt, cb_j, nRB, c.MAXHITS, c.VSTRIDE, cb_prof, KB, cb_a, AB, c.APT, c.RPS, c.G, c.D, c.P, c.KGT, n_cores, c.NOREL, c.PACE};
        for (auto* b : {&S->B[bb], &S->J, &S->H[s], &S->PR[s], &S->A[s], &S->Q[s]}) TensorAccessorArgs(*(*b)->get_backing_buffer()).append_to(wct);
        wct.push_back(pwr); wct.push_back(spin);
        wct.push_back(w.t1h); wct.push_back(t1_cb); wct.push_back(w.t1hn); wct.push_back(w.bstg);
        const std::string kd = std::string(kdir) + "/";
        auto reader = CreateKernel(program, kd + "reader.cpp", crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = rct, .defines = kdef});
        auto writer = CreateKernel(program, kd + "writer.cpp", crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = wct, .defines = kdef});
        ComputeConfig cc;
        // PB_FIDELITY (LoFi..HiFi4) and PB_KREP (matmul K-steps per 4-tile chunk) exist for power tests only: any value
        // other than the defaults (HiFi2, 4) gives wrong hashes
        const char* fid = std::getenv("PB_FIDELITY");
        const std::string fs = fid ? fid : "HiFi2";
        cc.math_fidelity = fs == "LoFi" ? MathFidelity::LoFi : fs == "HiFi3" ? MathFidelity::HiFi3 : fs == "HiFi4" ? MathFidelity::HiFi4 : MathFidelity::HiFi2;
        cc.fp32_dest_acc_en = true;
        cc.dst_full_sync_en = true;
        const uint32_t krep = std::getenv("PB_KREP") ? (uint32_t)atoi(std::getenv("PB_KREP")) : KB;
        cc.defines = kdef;
        cc.compile_args = {c.CT, KB, c.Kt, nRB, cb_a, cb_b, cb_j, cb_j2, c.P, krep, pwr, spin, w.fold, w.ho, w.defer, t1any};
        CreateKernel(program, kd + "compute.cpp", crs, cc);
        for (uint32_t y = 0; y < NY; y++)
            for (uint32_t x = 0; x < NX; x++) {
                const CoreCoord core{x, y};
                const uint32_t idx = y * NX + x, sender = x == 0 ? 1u : 0u;
                const uint32_t f0 = sender ? c.LBH : w.nbh;   // NCRISC hashes faces 0 .. f0 - 1, BRISC the rest
                const CoreCoord snd = mesh->worker_core_from_logical_core(CoreCoord{0, y});
                uint32_t rect[3][5];
                row_rects(y, rect);
                std::vector<uint32_t> ra = {(uint32_t)S->J->address(), (uint32_t)S->H[s]->address(), (uint32_t)S->PR[s]->address(), (uint32_t)S->Q[s]->address(),
                                            sender, (uint32_t)snd.x, (uint32_t)snd.y, NX, idx, y * nRB / NY, f0};
                for (auto& r : rect) for (uint32_t q = 0; q < 5; q++) ra.push_back(r[q]);
                std::vector<uint32_t> wa = {(uint32_t)S->B[bb]->address(), (uint32_t)S->J->address(), (uint32_t)S->H[s]->address(), (uint32_t)S->PR[s]->address(),
                                            idx, sender, f0, y * nRB / NY, (uint32_t)S->A[s]->address(), (uint32_t)S->Q[s]->address()};
                SetRuntimeArgs(program, reader, core, ra);
                SetRuntimeArgs(program, writer, core, wa);
            }
        S->wl[s][bb].emplace();
        S->wl[s][bb]->add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    }
    return 0;
}

// Blocking B' upload on CQ0 (the caller has collected every pass, so nothing runs).
int pb_upload_b(const void* data) {
    distributed::Finish(S->mesh->mesh_command_queue(0));
    distributed::Finish(S->mesh->mesh_command_queue(1));
    S->mesh->mesh_command_queue(0).enqueue_write_mesh_buffer(S->BW[0], data, true);
    S->bsel = 0;
    return 0;
}

// B' upload into buffer buf on CQ1, non-blocking for the device: passes already queued on CQ0 keep running on the
// other buffer; the next pb_submit's CQ1 event orders its pass behind this upload. Then pb_set_b(buf).
int pb_upload_b_async(int buf, const void* data) {
    if (buf < 0 || buf >= (int)S->nb || buf == (int)S->bsel) return -1;
    S->mesh->mesh_command_queue(1).enqueue_write_mesh_buffer(S->BW[buf], data, false);
    return 0;
}

int pb_set_b(int buf) {
    if (buf < 0 || buf >= (int)S->nb) return -1;
    S->bsel = buf;
    return 0;
}

int pb_num_b() { return (int)S->nb; }

// Upload A' + parameters of slot s on CQ1 (after the slot's previous pass), then the pass on CQ0 behind that upload.
// times_us out: [upload wall]
int pb_submit(int s, const void* a_tiles, const uint32_t* params16, double* times_us) {
    auto& cq0 = S->mesh->mesh_command_queue(0);
    auto& cq1 = S->mesh->mesh_command_queue(1);
    auto t0 = std::chrono::steady_clock::now();
    if (S->done[s]) cq1.enqueue_wait_for_event(*S->done[s]);
    std::vector<uint32_t> q(S->ramp ? 32 : 16);
    memcpy(q.data(), params16, 64);
    if (S->ramp) q[16] = S->ramp_step;
    if (a_tiles) cq1.enqueue_write_mesh_buffer(S->AW[s], a_tiles, false);
    cq1.enqueue_write_mesh_buffer(S->Q[s], q.data(), true);
    auto up = cq1.enqueue_record_event();
    times_us[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6;
    cq0.enqueue_wait_for_event(up);
    try {
        distributed::EnqueueMeshWorkload(cq0, *S->wl[s][S->bsel], false);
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
    distributed::EnqueueReadMeshBuffer(cq1, hv, S->H[s], true);
    distributed::EnqueueReadMeshBuffer(cq1, pv, S->PR[s], true);
    memcpy(hits, hv.data(), (size_t)2 * S->ncores * S->HP);
    memcpy(prof, pv.data(), (size_t)2 * S->ncores * 64);
    return 0;
}

int pb_read_verify(uint32_t* out) {   // verification words (VSTRIDE runs): Mt x Nt pages of 128 words
    std::vector<uint32_t> jv;
    distributed::EnqueueReadMeshBuffer(S->mesh->mesh_command_queue(1), jv, S->J, true);
    memcpy(out, jv.data(), jv.size() * 4);
    return 0;
}

int pb_fill_verify(uint32_t v) {
    std::vector<uint32_t> z(S->J->size() / 4, v);
    S->mesh->mesh_command_queue(0).enqueue_write_mesh_buffer(S->J, z.data(), true);
    return 0;
}

uint32_t pb_hit_page_bytes() { return S->HP; }

// Staged start (PB_RAMP_MS set at open): grid row y of the passes submitted from now on starts y x step wall-clock
// cycles after the pass. Returns -1 if the device was opened without the ramp.
int pb_set_ramp(uint32_t step) {
    if (!S->ramp) return -1;
    S->ramp_step = step;
    return 0;
}

// DRAM banks of the buffers: out = [banks used, banks of the chip]; banks used are 0..out[0]-1.
int pb_dram(uint32_t* out) {
    out[0] = S->nbanks;
    out[1] = S->nbanks_dev;
    return 0;
}

// Write a pattern from seed into the check buffer on the banks in use and read it back (device idle, CQ0).
// Returns 0 equal, 1 different, -1 no check buffer (stock placement) or an error.
int pb_dram_check(uint32_t seed) {
    if (!S || !S->mesh || !S->CHK) return -1;
    try {
        std::vector<uint32_t> w(S->CHK->size() / 4), r;
        uint32_t x = seed * 2654435761u + 1;
        for (auto& v : w) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; v = x; }
        auto& cq = S->mesh->mesh_command_queue(0);
        cq.enqueue_write_mesh_buffer(S->CHK, w.data(), true);
        distributed::EnqueueReadMeshBuffer(cq, r, S->CHK, true);
        return r == w ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "pb_dram_check: %s\n", e.what());
        return -1;
    }
}

// Device id of the open chip for gddr.cpp, -1 when no device is open.
int pb_open_device_id() { return S && S->mesh ? (int)S->mesh->get_device_ids()[0] : -1; }

// Grid, dispatch and A' multicast layout chosen by pb_open (for logs and result files).
int pb_layout(char* out, uint32_t n) { return snprintf(out, n, "%s", S->layout.c_str()); }

// The kernel switches pb_open used, as "NAME=VALUE ..." (for logs and result files).
int pb_switches(char* out, uint32_t n) {
    const Switches& w = g_sw;
    return snprintf(out, n, "PB_FOLD=%u PB_HO=%u PB_DEFER=%u PB_BSTG=%u PB_ONERECT=%u PB_W6=%u PB_T1H=%u PB_T1HN=%u PB_NBH=%u", w.fold, w.ho, w.defer,
                    w.bstg, w.onerect, w.w6, w.t1h, w.t1hn, w.nbh);
}

int pb_close() {
    distributed::Finish(S->mesh->mesh_command_queue(0));
    distributed::Finish(S->mesh->mesh_command_queue(1));
    S->mesh->close();
    S->mesh.reset();
    return 0;
}
}
