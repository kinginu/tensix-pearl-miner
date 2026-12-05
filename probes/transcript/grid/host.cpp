// SPDX-License-Identifier: Apache-2.0
// Transcript grid: full-chip exact integer GEMM + Pearl hash transcript. Every core owns CT tile columns of B' (a panel over
// all of K in L1); the leader of each grid row streams A' to its row by multicast; per 2 x CT block the accumulators
// stay in DST over all of K with the transcript on the pack thread; jackpots are hashed on NCRISC (and BRISC: --hsplit).
//   grid --vec FILE | --rand --m 8192 --k 4096 ; [--ct 3] [--tr 0|1] [--ncf] [--hsplit] [--lbh 3] [--hash 0|1]
//        [--vstride S] [--fmta bf16|bfp8] [--d 6] [--pf 2] [--g 4] [--apt 32] [--reps 3] [--mode full|nodram|nodm|nomcast]
//        [--perturb R,C] [--out DIR] [--timeout 300]
// N is fixed by the grid: 110 cores x CT x 32 (10560 for CT 3). K here is dpl (the accumulated columns).
// FILE: "PBV1", m, n, K (u32), key[32], bound[32], A' (m x K int8), B' (K x n int8) (probes/transcript/tools/genbig.py).
// --ncf: the leaders' NCRISC does their DRAM reads; --lbh F: on leaders NCRISC hashes faces 0 .. F - 1, BRISC the rest
// (other cores split 2 / 2); --vstride S: verification words for row blocks rb % S == 0 (0: none). One CSV line "res,...".
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/bfloat8.hpp>

using namespace tt;
using namespace tt::tt_metal;

static std::atomic<int> g_phase{0};
static std::atomic<bool> g_done{false};

static std::vector<float> to_tiles(const int8_t* x, uint32_t R, uint32_t C, bool face_order) {
    std::vector<float> t((size_t)R * C);
    const uint32_t Ct = C / 32;
    for (uint32_t r = 0; r < R; r++)
        for (uint32_t c = 0; c < C; c++) {
            const uint32_t i = r % 32, j = c % 32;
            const uint32_t w = face_order ? ((i / 16) * 2 + j / 16) * 256 + (i % 16) * 16 + j % 16 : i * 32 + j;
            t[((size_t)(r / 32) * Ct + c / 32) * 1024 + w] = (float)x[(size_t)r * C + c];
        }
    return t;
}
static std::vector<uint32_t> encode(const int8_t* x, uint32_t R, uint32_t C, const std::string& fmt, bool& ok) {
    ok = true;
    if (fmt == "bf16") {
        auto t = to_tiles(x, R, C, true);
        std::vector<uint32_t> o(t.size() / 2);
        auto bf = [](float f) { uint32_t u; memcpy(&u, &f, 4); return u >> 16; };
        for (size_t i = 0; i < o.size(); i++) o[i] = bf(t[2 * i]) | (bf(t[2 * i + 1]) << 16);
        return o;
    }
    auto t = to_tiles(x, R, C, false);
    auto o = pack_as_bfp8_tiles(ttsl::Span<const float>(t.data(), t.size()), true, false);
    auto back = unpack_bfp8_tiles_into_float_vec(ttsl::Span<const uint32_t>(o.data(), o.size()), true, false);
    for (size_t i = 0; i < t.size(); i++) if (back[i] != t[i]) { ok = false; break; }
    return o;
}
static uint32_t tile_bytes(const std::string& f) { return f == "bf16" ? 2048 : 1088; }
static DataFormat dfmt(const std::string& f) { return f == "bf16" ? DataFormat::Float16_b : DataFormat::Bfp8_b; }

int main(int argc, char** argv) {
    uint32_t M = 8192, K = 4096, CT = 3, TR = 1, VSTRIDE = 0, D = 6, PF = 2, G = 4, APT = 32, HASH = 1, LBH = 3, reps = 3, seed = 1, timeout_s = 300, MAXHITS = 256;
    bool hsplit = false, rnd = false, ncf = false;
    int pr = -1, pc = -1;
    std::string vec, out, fmta = "bfp8", mode_s = "full";
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (s == "--m") M = std::stoul(next()); else if (s == "--k") K = std::stoul(next()); else if (s == "--ct") CT = std::stoul(next());
        else if (s == "--tr") TR = std::stoul(next()); else if (s == "--vstride") VSTRIDE = std::stoul(next()); else if (s == "--d") D = std::stoul(next()); else if (s == "--pf") PF = std::stoul(next()); else if (s == "--g") G = std::stoul(next()); else if (s == "--apt") APT = std::stoul(next()); else if (s == "--hash") HASH = std::stoul(next()); else if (s == "--lbh") LBH = std::stoul(next());
        else if (s == "--reps") reps = std::stoul(next()); else if (s == "--seed") seed = std::stoul(next()); else if (s == "--timeout") timeout_s = std::stoul(next());
        else if (s == "--hsplit") hsplit = true; else if (s == "--ncf") ncf = true; else if (s == "--rand") rnd = true; else if (s == "--vec") vec = next(); else if (s == "--out") out = next();
        else if (s == "--fmta") fmta = next(); else if (s == "--mode") mode_s = next();
        else if (s == "--perturb") { auto v = next(); pr = std::stoi(v.substr(0, v.find(','))); pc = std::stoi(v.substr(v.find(',') + 1)); }
        else { fprintf(stderr, "unknown arg %s\n", s.c_str()); return 2; }
    }
    const uint32_t MODE = mode_s == "full" ? 0 : mode_s == "nodram" ? 1 : mode_s == "nodm" ? 2 : mode_s == "nomcast" ? 4 : 99;
    if (MODE == 99 || (TR == 0 && hsplit) || (ncf && (MODE || D > 8)) || PF + 1 >= D || (K / 128) % G || APT % (4 * G) || (K / 32) % APT) { fprintf(stderr, "bad mode / tr 0 with hsplit\n"); return 2; }
    std::thread([timeout_s]() {
        auto t0 = std::chrono::steady_clock::now();
        while (!g_done.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(timeout_s)) {
                fprintf(stderr, "TIMEOUT after %u s in phase %d: the device is probably hung; reset the pair before the next open\n", timeout_s, g_phase.load());
                fflush(stderr);
                std::_Exit(124);
            }
        }
    }).detach();

    constexpr uint32_t NCORES_EXPECTED = 110, KB = 4;
    uint32_t N = NCORES_EXPECTED * CT * 32;
    uint32_t key[8] = {0}, bound[8] = {0};
    std::vector<int8_t> A, B;
    if (!vec.empty()) {
        std::ifstream f(vec, std::ios::binary);
        char magic[4]; uint32_t dims[3];
        f.read(magic, 4); f.read((char*)dims, 12); f.read((char*)key, 32); f.read((char*)bound, 32);
        if (!f || memcmp(magic, "PBV1", 4)) { fprintf(stderr, "bad vector file\n"); return 2; }
        M = dims[0]; K = dims[2];
        if (dims[1] != N) { fprintf(stderr, "vector n %u != grid n %u (CT %u)\n", dims[1], N, CT); return 2; }
        A.resize((size_t)M * K); B.resize((size_t)K * N);
        f.read((char*)A.data(), A.size()); f.read((char*)B.data(), B.size());
        if (!f) { fprintf(stderr, "short vector file\n"); return 2; }
    } else {
        if (!rnd) { fprintf(stderr, "need --vec FILE or --rand\n"); return 2; }
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> uni(-63, 63);
        A.resize((size_t)M * K); B.resize((size_t)K * N);
        for (auto& v : A) v = (int8_t)uni(rng);
        for (auto& v : B) v = (int8_t)uni(rng);
    }
    if (M % 64 || K % 128 || K / 128 < 16) { fprintf(stderr, "M multiple of 64, K multiple of 128, >= 16 chunks\n"); return 2; }
    if (pr >= 0) A[(size_t)pr * K + pc] += A[(size_t)pr * K + pc] > 0 ? -1 : 1;   // the device sees A'[pr][pc] moved by one
    const uint32_t Mt = M / 32, Kt = K / 32, Nt = N / 32, nRB = Mt / 2, AB = tile_bytes(fmta), BB = 1088;
    if (APT * AB > 256 * 1024) { fprintf(stderr, "A DRAM page over 256 KiB\n"); return 2; }
    bool oka, okb;
    auto av0 = encode(A.data(), M, K, fmta, oka), bv = encode(B.data(), K, N, "bfp8", okb);
    if (!oka || !okb) { fprintf(stderr, "inputs not representable exactly\n"); return 3; }
    // A rows of DRAM pages (APT tiles each) at an odd row stride RPS, so rows (and the leaders) spread over the banks
    const uint32_t PPR = Kt / APT, RPS = PPR | 1, PW = APT * AB / 4;
    std::vector<uint32_t> av((size_t)Mt * RPS * PW, 0);
    for (uint32_t mt = 0; mt < Mt; mt++) memcpy(&av[(size_t)mt * RPS * PW], &av0[(size_t)mt * PPR * PW], (size_t)PPR * PW * 4);
    av0.clear(); av0.shrink_to_fit();

    g_phase = 1;
    int dev_id = 0; if (const char* e = std::getenv("TT_DEV")) dev_id = atoi(e);
    auto mesh = distributed::MeshDevice::create_unit_mesh(dev_id);
    auto& cq = mesh->mesh_command_queue();
    const double mhz = mesh->get_devices()[0]->get_clock_rate_mhz();
    CoreCoord grid = mesh->compute_with_storage_grid_size();
    const uint32_t NX = grid.x, NY = grid.y, n_cores = NX * NY;
    if (n_cores != NCORES_EXPECTED) { fprintf(stderr, "expected 110 cores, got %u\n", n_cores); return 2; }
    CoreRangeSet crs(CoreRange({0, 0}, {NX - 1, NY - 1}));
    std::vector<uint32_t> vx(NX); for (uint32_t x = 0; x < NX; x++) vx[x] = mesh->worker_core_from_logical_core(CoreCoord{x, 0}).x;
    std::vector<std::pair<uint32_t, uint32_t>> runs; for (uint32_t x = 0; x < NX; x++) { if (runs.empty() || vx[x] != runs.back().second + 1) runs.push_back({vx[x], vx[x]}); else runs.back().second = vx[x]; }
    std::vector<uint32_t> vy(NY); for (uint32_t y = 0; y < NY; y++) vy[y] = mesh->worker_core_from_logical_core(CoreCoord{0, y}).y;
    for (uint32_t y = 1; y < NY; y++) if (vy[y] != vy[y - 1] + 1) { fprintf(stderr, "worker rows are not contiguous in virtual y\n"); return 2; }
    if (runs.size() > 2 || vx[0] != runs[0].first) { fprintf(stderr, "unexpected virtual x runs\n"); return 2; }
    // per grid row: the leader (logical x 0) multicasts to the rest of run 0 and to run 1 of its row
    auto row_rects = [&](uint32_t y, uint32_t (&rect)[3][5]) {
        for (auto& r : rect) for (auto& v : r) v = 0;
        if (runs[0].second > runs[0].first) { rect[0][0] = runs[0].first + 1; rect[0][1] = vy[y]; rect[0][2] = runs[0].second; rect[0][3] = vy[y]; rect[0][4] = runs[0].second - runs[0].first; }
        if (runs.size() > 1) { rect[1][0] = runs[1].first; rect[1][1] = vy[y]; rect[1][2] = runs[1].second; rect[1][3] = vy[y]; rect[1][4] = runs[1].second - runs[1].first + 1; }
    };
    const uint64_t l1 = (uint64_t)Kt * CT * BB + (uint64_t)D * G * 2 * KB * AB + 2 * 2 * 4096 + 2 * (4 * 144 + 8 * (MAXHITS + 1));
    fprintf(stderr, "grid %u x %u = %u cores, aiclk %.0f MHz; M %u K %u N %u CT %u, row blocks %u, chunks %u; L1 %llu KiB; x runs %zu\n",
            NX, NY, n_cores, mhz, M, K, N, CT, nRB, Kt / KB, (unsigned long long)(l1 / 1024), runs.size());
    auto mk = [&](uint32_t page, uint64_t bytes) {
        distributed::DeviceLocalBufferConfig local{.page_size = page, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig rep{.size = bytes};
        return distributed::MeshBuffer::create(rep, local, mesh.get());
    };
    const uint32_t HP = 8 * (MAXHITS + 1);
    auto ba = mk(APT * AB, (uint64_t)av.size() * 4), bb = mk(BB, (uint64_t)Kt * Nt * BB), bj = mk(512, (uint64_t)Mt * Nt * 512);
    auto bh = mk(HP, (uint64_t)2 * n_cores * HP), bp = mk(64, (uint64_t)2 * n_cores * 64);
    distributed::EnqueueWriteMeshBuffer(cq, ba, av, true);
    distributed::EnqueueWriteMeshBuffer(cq, bb, bv, true);
    if (VSTRIDE) { std::vector<uint32_t> z((size_t)Mt * Nt * 128, 0xDEADBEEFu); distributed::EnqueueWriteMeshBuffer(cq, bj, z, true); }

    Program program = CreateProgram();
    const uint32_t cb_a = 0, cb_b = 1, cb_j = 16, cb_j2 = 17, cb_prof = 18, cb_prof2 = 19;
    auto cb = [&](uint32_t id, uint32_t pages, uint32_t page, DataFormat f) { CreateCircularBuffer(program, crs, CircularBufferConfig((uint64_t)pages * page, {{id, f}}).set_page_size(id, page)); };
    cb(cb_a, D * G * 2 * KB, AB, dfmt(fmta));
    cb(cb_b, Kt * CT, BB, DataFormat::Bfp8_b);
    cb(cb_j, 2, 4096, DataFormat::Float32);
    cb(cb_j2, 2, 4096, DataFormat::Float32);
    cb(cb_prof, 1, 4 * 144 + HP, DataFormat::Float32);
    cb(cb_prof2, 1, 4 * 144 + HP, DataFormat::Float32);
    for (uint32_t s = 0; s < 5; s++) CreateSemaphore(program, crs, 0);   // 0 a_ready 1 a_valid 2 word 3 fetch_req 4 fetch_done
    std::vector<uint32_t> rct = {cb_a, AB, Kt, nRB, KB, MODE, hsplit ? 1u : 0u, cb_j2, CT, MAXHITS, Nt, VSTRIDE, cb_prof2, D, PF, G, APT, RPS, ncf ? 1u : 0u, HASH};
    for (auto& b : {ba, bj, bh, bp}) TensorAccessorArgs(*b->get_backing_buffer()).append_to(rct);
    std::vector<uint32_t> wct = {cb_b, BB, Kt, CT, Nt, cb_j, nRB, TR, MAXHITS, VSTRIDE, cb_prof, hsplit ? 1u : 0u, MODE, KB, ncf ? 1u : 0u, cb_a, AB, APT, RPS, G, D, HASH};
    for (auto& b : {bb, bj, bh, bp, ba}) TensorAccessorArgs(*b->get_backing_buffer()).append_to(wct);
    const char* home = std::getenv("GRID_HOME");
    const std::string kdir = std::string(home ? home : ".") + "/kernels/";
    auto reader = CreateKernel(program, kdir + "reader.cpp", crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = rct});
    auto writer = CreateKernel(program, kdir + "writer.cpp", crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = wct});
    ComputeConfig cc;
    cc.math_fidelity = MathFidelity::HiFi2;
    cc.fp32_dest_acc_en = true;
    cc.dst_full_sync_en = true;
    cc.compile_args = {CT, KB, Kt, nRB, TR, cb_a, cb_b, cb_j, cb_j2, hsplit ? 1u : 0u};
    CreateKernel(program, kdir + "compute.cpp", crs, cc);
    for (uint32_t y = 0; y < NY; y++)
        for (uint32_t x = 0; x < NX; x++) {
            const CoreCoord core{x, y};
            const uint32_t idx = y * NX + x, sender = x == 0 ? 1u : 0u;
            const uint32_t f0 = !hsplit ? 4u : sender ? (ncf ? LBH : 4u) : 2u;   // NCRISC hashes faces 0 .. f0 - 1, BRISC the rest
            const CoreCoord snd = mesh->worker_core_from_logical_core(CoreCoord{0, y});
            uint32_t rect[3][5];
            row_rects(y, rect);
            std::vector<uint32_t> ra = {(uint32_t)ba->address(), (uint32_t)bj->address(), (uint32_t)bh->address(), (uint32_t)bp->address(), sender,
                                        (uint32_t)snd.x, (uint32_t)snd.y, NX, idx, idx * CT, y * nRB / NY, f0};
            for (auto& r : rect) for (uint32_t q = 0; q < 5; q++) ra.push_back(r[q]);
            for (int i = 0; i < 8; i++) ra.push_back(key[i]);
            for (int i = 0; i < 8; i++) ra.push_back(bound[i]);
            std::vector<uint32_t> wa = {(uint32_t)bb->address(), (uint32_t)bj->address(), (uint32_t)bh->address(), (uint32_t)bp->address(), idx * CT, idx, sender, f0, y * nRB / NY, (uint32_t)ba->address()};
            for (int i = 0; i < 8; i++) wa.push_back(key[i]);
            for (int i = 0; i < 8; i++) wa.push_back(bound[i]);
            SetRuntimeArgs(program, reader, core, ra);
            SetRuntimeArgs(program, writer, core, wa);
        }
    distributed::MeshWorkload wl; wl.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    g_phase = 2;
    auto h0 = std::chrono::steady_clock::now();
    distributed::EnqueueMeshWorkload(cq, wl, false);
    distributed::Finish(cq);
    const double first_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count() * 1e6;
    g_phase = 3;
    double host_us = 0;
    if (reps) {
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < reps; i++) distributed::EnqueueMeshWorkload(cq, wl, false);
        distributed::Finish(cq);
        host_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps * 1e6;
    }
    g_phase = 4;
    std::vector<uint32_t> pv, hv, jv;
    distributed::EnqueueReadMeshBuffer(cq, pv, bp, true);
    distributed::EnqueueReadMeshBuffer(cq, hv, bh, true);
    if (VSTRIDE) distributed::EnqueueReadMeshBuffer(cq, jv, bj, true);
    // NCRISC page 2i: 0 start, 1 panel, 2 first page, 3 last page, 4 end, 5 hits, 6 comps, 7 busy, 8 compute end; BRISC page 2i + 1: 0 start, 1 end, 2 hits, 3 comps
    uint32_t base = pv[0];
    for (uint32_t c = 0; c < n_cores; c++) for (uint32_t q = 0; q < 2; q++) if ((int32_t)(pv[(2 * c + q) * 16] - base) < 0) base = pv[(2 * c + q) * 16];
    double t_end = 0, t_panel = 0, t_cend = 0, busy_max = 0;
    uint64_t hits = 0, comps = 0;
    for (uint32_t c = 0; c < n_cores; c++) {
        const uint32_t* w = pv.data() + 2 * c * 16; const uint32_t* r = w + 16;
        t_panel = std::max(t_panel, (double)(int32_t)(w[1] - base));
        t_cend = std::max(t_cend, (double)(int32_t)(w[8] - base));
        t_end = std::max({t_end, (double)(int32_t)(w[4] - base), (double)(int32_t)(r[1] - base)});
        busy_max = std::max(busy_max, (double)w[7]);
        hits += w[5] + r[2]; comps += w[6] + r[3];
    }
    const double macs = (double)M * K * N;
    const double dev_us = t_end / mhz, steady_us = (t_end - t_panel) / mhz;
    const double tiles_per_core = (double)nRB * 2 * CT * Kt;
    printf("res,tr=%u,hash=%u,leader_f0=%u,ct=%u,ncf=%d,hsplit=%d,vstride=%u,fmta=%s,mode=%s,d=%u,pf=%u,g=%u,M=%u,K=%u,N=%u,cores=%u,aiclk_mhz=%.0f,dev_us=%.1f,panel_us=%.1f,steady_us=%.1f,compute_end_us=%.1f,"
           "host_us=%.1f,first_launch_us=%.0f,chip_TMACs_dev=%.2f,chip_TMACs_steady=%.2f,chip_TMACs_host=%.2f,per_core_TMACs_steady=%.3f,"
           "cycles_per_tile_steady=%.2f,cycles_per_device_tile_per_chunk=%.1f,hits=%llu,compressions=%llu,ncrisc_busy_max=%.0f\n",
           TR, HASH, LBH, CT, ncf ? 1 : 0, hsplit ? 1 : 0, VSTRIDE, fmta.c_str(), mode_s.c_str(), D, PF, G, M, K, N, n_cores, mhz, dev_us, t_panel / mhz, steady_us, t_cend / mhz,
           host_us, first_us, macs / dev_us / 1e6, macs / steady_us / 1e6, reps ? macs / host_us / 1e6 : 0.0, macs / steady_us / 1e6 / n_cores,
           (t_end - t_panel) / tiles_per_core, 4 * (t_end - t_panel) / tiles_per_core, (unsigned long long)hits, (unsigned long long)comps, busy_max);
    {
        const uint32_t* r = pv.data() + 16;   // sender BRISC (core 0): cycles in flush, DRAM read wait, credit wait, multicast issue
        printf("sender,flush=%u,read=%u,credit=%u,mcast=%u,per_chunk_total=%.0f\n", r[4], r[5], r[6], r[7], (double)(r[4] + r[5] + r[6] + r[7]) / (nRB * Kt / KB));
    }
    fflush(stdout);
    if (!out.empty()) {
        auto wf = [&](const std::string& f, const void* p, size_t bytes) { std::ofstream o(out + "/" + f, std::ios::binary); o.write((const char*)p, bytes); };
        wf("hits.bin", hv.data(), hv.size() * 4);
        if (VSTRIDE) wf("jp.bin", jv.data(), jv.size() * 4);
        wf("prof.bin", pv.data(), pv.size() * 4);
        std::ofstream m(out + "/meta.txt");
        m << "M " << M << "\nN " << N << "\nK " << K << "\nCT " << CT << "\nVSTRIDE " << VSTRIDE << "\nMAXHITS " << MAXHITS
          << "\nPERTURB " << pr << " " << pc << "\nCORES " << n_cores << "\n";
    }
    g_phase = 5;
    mesh->close();
    g_done = true;
    return 0;
}
