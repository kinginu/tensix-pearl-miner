// SPDX-License-Identifier: Apache-2.0
// grid: full-chip integer matmul C[M, N] = A[M, K] . B[K, N] (exact-matmul grid), adapted from an
// earlier GEMM benchmark of the same author: 2D multicast, output-stationary blocks of <= 8 x 8 tiles on the full worker grid, K in groups of KB tiles,
// running sums in fp32 (or int32) L1 partials, fp32 / int32 output.
//   grid [--m 8192] [--k 2048] [--n 8192] [--fmta bf16|bfp8|int8] [--fmtb ...] [--fid 1|2|4] [--range 63] [--pattern rand|max]
//        [--split] [--kb 8|4] [--maxpage 262144] [--dr 1] [--half 1|0] [--d 3] [--reps 5] [--mode full|nodram|nodm|noout] [--dump DIR] [--perturb] [--seed 1] [--timeout 300]
// --split: B = 32 hi + lo (lo in [0, 31]), run as one GEMM with K' = 2K (A tile column k duplicated into 2k and 2k + 1,
//          B tile row 2k = 32 hi_k, 2k + 1 = lo_k); rates are reported per logical MAC (M K N).
// --mode nodram: leaders multicast without DRAM reads; nodm: no data movement (compute alone, garbage data);
//        noout: no output writes. --dump DIR: A.bin, B.bin (int8 row-major, the logical operands), C.bin (raw output tiles),
//        meta.txt for check_grid.py. --perturb: the device sees A[0][0] moved by one (row 0 of C must fail).
// One CSV line: res,... dev_us = max core end - min core start (last launch), host_us = wall per launch over --reps.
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

// row-major int matrix [R x C] -> tiles in page order (tr, tc), each tile in face order (or row-major for the bfp8 helper)
static std::vector<float> to_tiles(const std::vector<int8_t>& x, uint32_t R, uint32_t C, bool face_order) {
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
static std::vector<uint32_t> encode(const std::vector<int8_t>& x, uint32_t R, uint32_t C, const std::string& fmt, bool& ok) {
    ok = true;
    if (fmt == "bf16") {
        auto t = to_tiles(x, R, C, true);
        std::vector<uint32_t> o(t.size() / 2);
        auto bf = [](float f) { uint32_t u; memcpy(&u, &f, 4); return u >> 16; };   // exact for small integers
        for (size_t i = 0; i < o.size(); i++) o[i] = bf(t[2 * i]) | (bf(t[2 * i + 1]) << 16);
        return o;
    }
    if (fmt == "bfp8") {
        auto t = to_tiles(x, R, C, false);
        auto o = pack_as_bfp8_tiles(ttsl::Span<const float>(t.data(), t.size()), true, false);
        auto back = unpack_bfp8_tiles_into_float_vec(ttsl::Span<const uint32_t>(o.data(), o.size()), true, false);
        for (size_t i = 0; i < t.size(); i++) if (back[i] != t[i]) { ok = false; break; }
        return o;
    }
    auto t = to_tiles(x, R, C, true);   // int8: sign-magnitude bytes
    std::vector<uint32_t> o(t.size() / 4, 0);
    for (size_t i = 0; i < t.size(); i++) {
        const int v = (int)t[i];
        const uint8_t b = v < 0 ? (uint8_t)(0x80 | (uint8_t)(-v)) : (uint8_t)v;
        o[i / 4] |= (uint32_t)b << (8 * (i % 4));
    }
    return o;
}
static uint32_t tile_bytes(const std::string& f) { return f == "bf16" ? 2048 : f == "bfp8" ? 1088 : 1024; }
static DataFormat dfmt(const std::string& f) { return f == "bf16" ? DataFormat::Float16_b : f == "bfp8" ? DataFormat::Bfp8_b : DataFormat::Int8; }

int main(int argc, char** argv) {
    uint32_t M = 8192, K = 2048, N = 8192, fid = 2, D = 3, reps = 5, seed = 1, timeout_s = 300, KB = 8, maxpage = 256 * 1024, DR = 1, half = 1;
    int range = 63;
    std::string mode_s = "full", dump, fmta = "bf16", fmtb = "bf16", pattern = "rand";
    bool perturb = false, split = false;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (s == "--m") M = std::stoul(next()); else if (s == "--k") K = std::stoul(next()); else if (s == "--n") N = std::stoul(next());
        else if (s == "--fid") fid = std::stoul(next()); else if (s == "--d") D = std::stoul(next()); else if (s == "--reps") reps = std::stoul(next());
        else if (s == "--mode") mode_s = next(); else if (s == "--dump") dump = next(); else if (s == "--perturb") perturb = true;
        else if (s == "--split") split = true; else if (s == "--kb") KB = std::stoul(next()); else if (s == "--range") range = std::stoi(next());
        else if (s == "--fmta") fmta = next(); else if (s == "--fmtb") fmtb = next(); else if (s == "--pattern") pattern = next();
        else if (s == "--half") half = std::stoul(next()); else if (s == "--dr") DR = std::stoul(next()); else if (s == "--maxpage") maxpage = std::stoul(next()); else if (s == "--seed") seed = std::stoul(next()); else if (s == "--timeout") timeout_s = std::stoul(next());
        else { fprintf(stderr, "unknown arg %s\n", s.c_str()); return 2; }
    }
    const uint32_t MODE = mode_s == "full" ? 0 : mode_s == "nodram" ? 1 : mode_s == "nodm" ? 2 : mode_s == "noout" ? 8 : 99;
    if (MODE == 99) { fprintf(stderr, "unknown mode\n"); return 2; }
    const bool int8 = fmta == "int8" || fmtb == "int8";
    if (int8 && fmta != fmtb) { fprintf(stderr, "int8 needs both operands int8\n"); return 2; }
    const uint32_t Kd = split ? 2 * K : K;   // device K
    if (M % 32 || N % 32 || Kd % (32 * KB) || (KB != 4 && KB != 8)) { fprintf(stderr, "M, N multiples of 32; device K a multiple of 32 KB; KB 4 or 8\n"); return 2; }
    const uint32_t Mt = M / 32, Kt = Kd / 32, Nt = N / 32, KG = Kt / KB, XB = tile_bytes(fmta), WB = tile_bytes(fmtb), OB = 4096;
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

    // ---- data (logical operands, int8 range)
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> uni(-range, range);
    std::vector<int8_t> A((size_t)M * K), B((size_t)K * N);
    for (auto& v : A) v = (int8_t)(pattern == "max" ? range : uni(rng));
    for (auto& v : B) v = (int8_t)(pattern == "max" ? range : uni(rng));
    std::vector<int8_t> Ad, Bd;
    const std::vector<int8_t>* pa = &A; const std::vector<int8_t>* pb = &B;
    if (split) {
        Ad.resize((size_t)M * Kd); Bd.resize((size_t)Kd * N);
        for (uint32_t m = 0; m < M; m++) for (uint32_t k = 0; k < K; k++) {
            const int8_t v = A[(size_t)m * K + k]; const uint32_t kt = k / 32, kk = k % 32;
            Ad[(size_t)m * Kd + 2 * kt * 32 + kk] = v; Ad[(size_t)m * Kd + (2 * kt + 1) * 32 + kk] = v;
        }
        for (uint32_t k = 0; k < K; k++) for (uint32_t n = 0; n < N; n++) {
            const int v = B[(size_t)k * N + n], hi = v >= 0 ? v / 32 : -((-v + 31) / 32), lo = v - 32 * hi; const uint32_t kt = k / 32, kk = k % 32;
            Bd[((size_t)2 * kt * 32 + kk) * N + n] = (int8_t)(32 * hi);   // 32 hi in [-128, 96]: fits int8 storage, exact in bf16 / bfp8
            Bd[((size_t)(2 * kt + 1) * 32 + kk) * N + n] = (int8_t)lo;
        }
        pa = &Ad; pb = &Bd;
    }
    std::vector<int8_t> Apert;
    if (perturb) { Apert = *pa; Apert[0] = (int8_t)(Apert[0] > 0 ? Apert[0] - 1 : Apert[0] + 1); if (split) Apert[32] = Apert[0]; pa = &Apert; }
    bool oka, okb;
    auto av = encode(*pa, M, Kd, fmta, oka), bv = encode(*pb, Kd, N, fmtb, okb);
    if (!oka || !okb) { fprintf(stderr, "inputs not representable exactly\n"); return 3; }

    g_phase = 1;
    int dev_id = 0; if (const char* e = std::getenv("TT_DEV")) dev_id = atoi(e);
    auto mesh = distributed::MeshDevice::create_unit_mesh(dev_id);
    auto& cq = mesh->mesh_command_queue();
    const double mhz = mesh->get_devices()[0]->get_clock_rate_mhz();
    CoreCoord grid = mesh->compute_with_storage_grid_size();
    {
        auto* d0 = mesh->get_devices()[0];
        fprintf(stderr, "worker grid: logical %zu x %zu, compute_with_storage %zu x %zu\n", d0->logical_grid_size().x, d0->logical_grid_size().y, grid.x, grid.y);
    }
    const uint32_t NX = grid.x, NY = grid.y, n_cores = NX * NY;
    CoreRangeSet crs(CoreRange({0, 0}, {NX - 1, NY - 1}));
    std::vector<uint32_t> vx(NX); for (uint32_t x = 0; x < NX; x++) vx[x] = mesh->worker_core_from_logical_core(CoreCoord{x, 0}).x;
    std::vector<std::pair<uint32_t, uint32_t>> runs; for (uint32_t x = 0; x < NX; x++) { if (runs.empty() || vx[x] != runs.back().second + 1) runs.push_back({vx[x], vx[x]}); else runs.back().second = vx[x]; }
    std::vector<uint32_t> vy(NY); for (uint32_t y = 0; y < NY; y++) vy[y] = mesh->worker_core_from_logical_core(CoreCoord{0, y}).y;
    for (uint32_t y = 1; y < NY; y++) if (vy[y] != vy[y - 1] + 1) { fprintf(stderr, "worker rows are not contiguous in virtual y\n"); return 2; }
    if (runs.size() > 2 || vx[0] != runs[0].first) { fprintf(stderr, "unexpected virtual x runs\n"); return 2; }
    const uint32_t gy0 = vy[0], gy1 = vy[NY - 1];
    std::vector<uint32_t> R0(NY), RN(NY), C0(NX), CN(NX); uint32_t maxR = 0, maxC = 0;
    for (uint32_t y = 0; y < NY; y++) { R0[y] = Mt * y / NY; RN[y] = Mt * (y + 1) / NY - R0[y]; maxR = std::max(maxR, RN[y]); }
    for (uint32_t x = 0; x < NX; x++) { C0[x] = Nt * x / NX; CN[x] = Nt * (x + 1) / NX - C0[x]; maxC = std::max(maxC, CN[x]); }
    auto blocks = [](uint32_t base, uint32_t n, uint32_t nb) { std::vector<std::pair<uint32_t, uint32_t>> v; for (uint32_t i = 0; i < nb; i++) { uint32_t a = n * i / nb, b = n * (i + 1) / nb; v.push_back({base + a, b - a}); } return v; };
    const uint32_t nRB = (maxR + 7) / 8, nCB = (maxC + 7) / 8;
    const uint32_t CH = 8 * KB;
    const uint64_t l1 = (uint64_t)D * CH * (XB + WB) + 64ull * OB * 2 + 512;
    fprintf(stderr, "grid %u x %u = %u cores, aiclk %.0f MHz; device M %u K %u N %u, busiest core %u x %u tiles, blocks %u x %u, K groups %u of %u; L1 %llu KiB\n",
            NX, NY, n_cores, mhz, M, Kd, N, maxR, maxC, nRB, nCB, KG, KB, (unsigned long long)(l1 / 1024));
    auto mk = [&](uint32_t page, uint64_t bytes) {
        distributed::DeviceLocalBufferConfig local{.page_size = page, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig rep{.size = bytes};
        return distributed::MeshBuffer::create(rep, local, mesh.get());
    };
    // DRAM pages: one tile row, or one tile when the row exceeds --maxpage (512 KiB row pages hung relaunches)
    const uint32_t XP = (uint64_t)Kt * XB > maxpage ? 1 : 0, WP = (uint64_t)Nt * WB > maxpage ? 1 : 0;
    fprintf(stderr, "DRAM pages: A %s, B %s\n", XP ? "one tile" : "one tile row", WP ? "one tile" : "one tile row");
    auto bx = mk(XP ? XB : Kt * XB, (uint64_t)Mt * Kt * XB), bw = mk(WP ? WB : Nt * WB, (uint64_t)Kt * Nt * WB), by = mk(OB, (uint64_t)Mt * Nt * OB), bp = mk(512, (uint64_t)n_cores * 512);
    distributed::EnqueueWriteMeshBuffer(cq, bx, av, true);
    distributed::EnqueueWriteMeshBuffer(cq, bw, bv, true);
    { std::vector<uint32_t> z((size_t)Mt * Nt * OB / 4, 0x7FC00001u); distributed::EnqueueWriteMeshBuffer(cq, by, z, true); }   // NaN fill: unwritten output shows

    Program program = CreateProgram();
    const uint32_t cb_x = 0, cb_w = 1, cb_part = 2, cb_out = 3, cb_prof = 4;
    const auto OF = int8 ? DataFormat::Int32 : DataFormat::Float32;
    auto cb = [&](uint32_t id, uint32_t pages, uint32_t page, DataFormat f) { CreateCircularBuffer(program, crs, CircularBufferConfig((uint64_t)pages * page, {{id, f}}).set_page_size(id, page)); };
    cb(cb_x, D * CH, XB, dfmt(fmta));
    cb(cb_w, D * CH, WB, dfmt(fmtb));
    cb(cb_part, 64, OB, OF);
    cb(cb_out, 64, OB, OF);
    cb(cb_prof, 1, 512, DataFormat::Float32);
    for (uint32_t s = 0; s < 8; s++) CreateSemaphore(program, crs, 0);   // 0 a_ready 1 a_valid 2 b_ready 3 b_valid 4/5 words 6 reader done
    std::vector<uint32_t> rct = {cb_x, XB, MODE & 3, cb_prof, KB, XP}; TensorAccessorArgs(*bx->get_backing_buffer()).append_to(rct);
    std::vector<uint32_t> wct = {cb_w, cb_out, WB, OB, MODE & 11, cb_prof, KB, WP, DR};
    TensorAccessorArgs(*bw->get_backing_buffer()).append_to(wct); TensorAccessorArgs(*by->get_backing_buffer()).append_to(wct); TensorAccessorArgs(*bp->get_backing_buffer()).append_to(wct);
    auto reader = CreateKernel(program, std::string(std::getenv("GRID_HOME")) + "/kernels/reader.cpp", crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = rct});
    auto writer = CreateKernel(program, std::string(std::getenv("GRID_HOME")) + "/kernels/writer.cpp", crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = wct});
    ComputeConfig cc;
    cc.math_fidelity = fid == 1 ? MathFidelity::LoFi : fid == 2 ? MathFidelity::HiFi2 : fid == 3 ? MathFidelity::HiFi3 : MathFidelity::HiFi4;
    cc.fp32_dest_acc_en = true; cc.dst_full_sync_en = half == 0;
    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default); cc.unpack_to_dest_mode[cb_part] = UnpackToDestMode::UnpackToDestFp32;
    cc.compile_args = {cb_x, cb_w, cb_part, cb_out, KB, half ? 4u : 8u};
    auto compute = CreateKernel(program, std::string(std::getenv("GRID_HOME")) + "/kernels/compute.cpp", crs, cc);
    const uint32_t r0n = runs[0].second - runs[0].first + 1, r1n = runs.size() > 1 ? runs[1].second - runs[1].first + 1 : 0;
    for (uint32_t y = 0; y < NY; y++) for (uint32_t x = 0; x < NX; x++) {
        const CoreCoord core{x, y};
        const auto rbl = blocks(R0[y], RN[y], nRB), cbl = blocks(C0[x], CN[x], nCB);
        const CoreCoord rl = mesh->worker_core_from_logical_core(CoreCoord{0, y}), cl = mesh->worker_core_from_logical_core(CoreCoord{x, NY - 1});
        std::vector<uint32_t> ra = {(uint32_t)bx->address(), Kt, nRB, nCB, KG, x == 0 ? 1u : 0u, (uint32_t)rl.x, (uint32_t)rl.y,
                                    runs[0].first, runs[0].second, r0n - 1, runs.size() > 1 ? runs[1].first : 0u, runs.size() > 1 ? runs[1].second : 0u, r1n, vy[y], NX - 1};
        for (auto& b : rbl) { ra.push_back(b.first); ra.push_back(b.second); }
        std::vector<uint32_t> wa = {(uint32_t)bw->address(), (uint32_t)by->address(), (uint32_t)bp->address(), Nt, nRB, nCB, KG, y == NY - 1 ? 1u : 0u, (uint32_t)cl.x, (uint32_t)cl.y,
                                    vx[x], gy0, gy1, NY - 1, y * NX + x};
        for (auto& b : rbl) { wa.push_back(b.first); wa.push_back(b.second); }
        for (auto& b : cbl) { wa.push_back(b.first); wa.push_back(b.second); }
        std::vector<uint32_t> ca = {nRB, nCB, KG};
        for (auto& b : rbl) ca.push_back(b.second);
        for (auto& b : cbl) ca.push_back(b.second);
        SetRuntimeArgs(program, reader, core, ra); SetRuntimeArgs(program, writer, core, wa); SetRuntimeArgs(program, compute, core, ca);
    }
    distributed::MeshWorkload wl; wl.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    g_phase = 2;
    distributed::EnqueueMeshWorkload(cq, wl, false);
    distributed::Finish(cq);
    g_phase = 3;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < reps; i++) distributed::EnqueueMeshWorkload(cq, wl, false);
    distributed::Finish(cq);
    const double host_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / std::max(reps, 1u) * 1e6;
    g_phase = 4;
    std::vector<uint32_t> pv; distributed::EnqueueReadMeshBuffer(cq, pv, bp, true);
    uint32_t base = pv[0];
    for (uint32_t c = 1; c < n_cores; c++) if ((int32_t)(pv[c * 128] - base) < 0) base = pv[c * 128];
    double dev_cyc = 0;
    for (uint32_t c = 0; c < n_cores; c++) {
        const uint32_t* r = pv.data() + c * 128;
        dev_cyc = std::max({dev_cyc, (double)(int32_t)(r[1] - base), (double)(int32_t)(r[64] - base)});
    }
    const double dev_us = dev_cyc / mhz;
    const double macs = (double)M * K * N;   // logical MACs
    const double busiest_tiles = (double)maxR * maxC * Kt;   // device tile-matmuls on the busiest core
    printf("res,half=%u,dr=%u,xp=%u,wp=%u,fmta=%s,fmtb=%s,fid=%u,split=%d,range=%d,pattern=%s,kb=%u,mode=%s,M=%u,K=%u,N=%u,cores=%u,aiclk_mhz=%.0f,dev_us=%.1f,host_us=%.1f,"
           "chip_TMACs_dev=%.2f,chip_TMACs_host=%.2f,per_core_GMACs=%.2f,chip_MAC_per_cycle=%.0f,busiest_core_cycles_per_tile=%.2f\n",
           half, DR, XP, WP, fmta.c_str(), fmtb.c_str(), fid, split ? 1 : 0, range, pattern.c_str(), KB, mode_s.c_str(), M, K, N, n_cores, mhz, dev_us, host_us,
           macs / dev_us / 1e6, macs / host_us / 1e6, macs / dev_us / 1e3 / n_cores, macs / dev_cyc, dev_cyc / busiest_tiles);
    fflush(stdout);
    if (!dump.empty()) {
        std::vector<uint32_t> yv; distributed::EnqueueReadMeshBuffer(cq, yv, by, true);
        auto wf = [&](const std::string& f, const void* p, size_t bytes) { std::ofstream o(dump + "/" + f, std::ios::binary); o.write((const char*)p, bytes); };
        wf("A.bin", A.data(), A.size()); wf("B.bin", B.data(), B.size()); wf("C.bin", yv.data(), yv.size() * 4);
        std::ofstream m(dump + "/meta.txt");
        m << "M " << M << "\nK " << K << "\nN " << N << "\nout " << (int8 ? "int32" : "fp32") << "\n";
    }
    g_phase = 5;
    mesh->close();
    g_done = true;
    return 0;
}
