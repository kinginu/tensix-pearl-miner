// SPDX-License-Identifier: Apache-2.0
// WH P2 probe (port of probes/transcript/probe/host.cpp): single-core exact integer GEMM + Pearl hash transcript (jackpot, keyed BLAKE3, hit test).
//   probe --vec FILE | --rand --mt 2 --nt 6 --kt 128 ; [--ct 3] [--tr 0|1|2] [--dumpc] [--hash 0|1] [--fmta bf16|bfp8]
//         [--fmtb bf16|bfp8] [--nodram] [--drop] [--perturb R,C] [--reps N] [--out DIR]
// FILE (from probes/transcript/tools/genvec.py): "PBV1", m, n, K (u32), key[32], bound[32], A' (m x K int8), B' (K x n int8); K = dpl.
// Output DIR: jp.bin (per device tile page mt * Nt + nt: 4 hash tiles x 32 words), hits.bin, C.bin (DUMPC), meta.txt.
// One CSV line "res,...": ticks are aiclk cycles from the writer (first and last state page).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/bfloat8.hpp>

using namespace tt;
using namespace tt::tt_metal;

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
    auto t = to_tiles(x, R, C, false);
    auto o = pack_as_bfp8_tiles(ttsl::Span<const float>(t.data(), t.size()), true, false);
    auto back = unpack_bfp8_tiles_into_float_vec(ttsl::Span<const uint32_t>(o.data(), o.size()), true, false);
    for (size_t i = 0; i < t.size(); i++) if (back[i] != t[i]) { ok = false; break; }
    return o;
}

int main(int argc, char** argv) {
    uint32_t Mt = 2, Nt = 3, Kt = 128, CT = 3, TR = 1, HASH = 1, reps = 0, seed = 1, MAXHITS = 1024;
    bool dumpc = false, nodram = false, drop = false, rnd = false;
    int pr = -1, pc = -1;
    std::string vec, out, fmta = "bf16", fmtb = "bfp8";
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (s == "--mt") Mt = std::stoul(next()); else if (s == "--nt") Nt = std::stoul(next()); else if (s == "--kt") Kt = std::stoul(next());
        else if (s == "--ct") CT = std::stoul(next()); else if (s == "--tr") TR = std::stoul(next()); else if (s == "--hash") HASH = std::stoul(next());
        else if (s == "--reps") reps = std::stoul(next()); else if (s == "--seed") seed = std::stoul(next());
        else if (s == "--dumpc") dumpc = true; else if (s == "--nodram") nodram = true; else if (s == "--drop") drop = true;
        else if (s == "--rand") rnd = true; else if (s == "--vec") vec = next(); else if (s == "--out") out = next();
        else if (s == "--fmta") fmta = next(); else if (s == "--fmtb") fmtb = next();
        else if (s == "--perturb") { auto v = next(); pr = std::stoi(v.substr(0, v.find(','))); pc = std::stoi(v.substr(v.find(',') + 1)); }
        else { fprintf(stderr, "unknown arg %s\n", s.c_str()); return 2; }
    }
    uint32_t M, N, K;
    uint32_t key[8] = {0}, bound[8] = {0};
    std::vector<int8_t> A, B;
    if (!vec.empty()) {
        std::ifstream f(vec, std::ios::binary);
        char magic[4]; uint32_t dims[3];
        f.read(magic, 4); f.read((char*)dims, 12); f.read((char*)key, 32); f.read((char*)bound, 32);
        if (!f || memcmp(magic, "PBV1", 4)) { fprintf(stderr, "bad vector file\n"); return 2; }
        M = dims[0]; N = dims[1]; K = dims[2];
        A.resize((size_t)M * K); B.resize((size_t)K * N);
        f.read((char*)A.data(), A.size()); f.read((char*)B.data(), B.size());
        if (!f) { fprintf(stderr, "short vector file\n"); return 2; }
        Mt = M / 32; Nt = N / 32; Kt = K / 32;
    } else {
        if (!rnd) { fprintf(stderr, "need --vec FILE or --rand\n"); return 2; }
        M = Mt * 32; N = Nt * 32; K = Kt * 32;
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> uni(-63, 63);
        A.resize((size_t)M * K); B.resize((size_t)K * N);
        for (auto& v : A) v = (int8_t)uni(rng);
        for (auto& v : B) v = (int8_t)uni(rng);
    }
    constexpr uint32_t RT = 2, KB = 4;
    if (Mt % RT || Nt % CT || Kt % KB || Kt / KB < 16) { fprintf(stderr, "bad blocking: Mt %% 2, Nt %% CT, Kt %% 4, >= 16 chunks\n"); return 2; }
    std::vector<int8_t> Ad = A;
    if (pr >= 0) Ad[(size_t)pr * K + pc] += Ad[(size_t)pr * K + pc] > 0 ? -1 : 1;   // the device sees A'[pr][pc] moved by one
    bool oka, okb;
    auto av = encode(Ad, M, K, fmta, oka), bv = encode(B, K, N, fmtb, okb);
    if (!oka || !okb) { fprintf(stderr, "inputs not representable exactly\n"); return 3; }
    const uint32_t PA = (uint32_t)(av.size() * 4 / ((size_t)Mt * Kt)), PB = (uint32_t)(bv.size() * 4 / ((size_t)Kt * Nt));
    const auto fa = fmta == "bf16" ? DataFormat::Float16_b : DataFormat::Bfp8_b, fb = fmtb == "bf16" ? DataFormat::Float16_b : DataFormat::Bfp8_b;

    int dev_id = 0; if (const char* e = std::getenv("TT_DEV")) dev_id = atoi(e);
    auto mesh = distributed::MeshDevice::create_unit_mesh(dev_id);
    auto& cq = mesh->mesh_command_queue();
    printf("info,dev=%d,mhz=%d\n", dev_id, mesh->get_devices()[0]->get_clock_rate_mhz());
    auto mk = [&](uint32_t page, uint64_t bytes) {
        distributed::DeviceLocalBufferConfig local{.page_size = page, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig rep{.size = bytes};
        return distributed::MeshBuffer::create(rep, local, mesh.get());
    };
    const uint32_t HP = 8 * (MAXHITS + 1);
    auto b_a = mk(PA, (uint64_t)av.size() * 4), b_b = mk(PB, (uint64_t)bv.size() * 4);
    auto b_c = mk(4096, (uint64_t)Mt * Nt * 4096), b_j = mk(512, (uint64_t)Mt * Nt * 512), b_h = mk(HP, HP), b_p = mk(64, 64);
    distributed::EnqueueWriteMeshBuffer(cq, b_a, av, true);
    distributed::EnqueueWriteMeshBuffer(cq, b_b, bv, true);
    { std::vector<uint32_t> z((size_t)Mt * Nt * 128, 0xDEADBEEFu); distributed::EnqueueWriteMeshBuffer(cq, b_j, z, true); }
    { std::vector<uint32_t> z((size_t)Mt * Nt * 1024, 0x7FC00001u); distributed::EnqueueWriteMeshBuffer(cq, b_c, z, true); }
    const char* home = std::getenv("PROBE_HOME");
    const std::string kdir = std::string(home ? home : ".") + "/kernels/";
    CoreCoord core{0, 0};
    Program program = CreateProgram();
    const uint32_t cb_a = 0, cb_b = 1, cb_j = 16, cb_prof = 17;
    auto cb = [&](uint32_t id, uint32_t pages, uint32_t page, DataFormat f) {
        CreateCircularBuffer(program, core, CircularBufferConfig((uint64_t)pages * page, {{id, f}}).set_page_size(id, page));
    };
    const uint32_t PG = dumpc ? CT + 1 : 1;
    cb(cb_a, 2 * RT * KB, PA, fa);
    cb(cb_b, 2 * KB * CT, PB, fb);
    cb(cb_j, 2 * PG, 4096, DataFormat::Float32);
    cb(cb_prof, 1, 4 * (16 + 128) + HP, DataFormat::Float32);
    const uint32_t nRB = Mt / RT, nCB = Nt / CT, NCH = Kt / KB;
    std::vector<uint32_t> rct = {RT, CT, KB, Kt, nRB, nCB, Nt, cb_a, cb_b, PA, PB, nodram ? 1u : 0u};
    TensorAccessorArgs(*b_a->get_backing_buffer()).append_to(rct);
    TensorAccessorArgs(*b_b->get_backing_buffer()).append_to(rct);
    std::vector<uint32_t> wct = {CT, nRB, nCB, Nt, cb_j, TR, dumpc ? 1u : 0u, NCH, cb_prof, HASH, drop ? 1u : 0u, MAXHITS};
    for (auto& b : {b_c, b_j, b_h, b_p}) TensorAccessorArgs(*b->get_backing_buffer()).append_to(wct);
    auto reader = CreateKernel(program, kdir + "reader.cpp", core, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = rct});
    auto writer = CreateKernel(program, kdir + "writer.cpp", core, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = wct});
    ComputeConfig cc;
    cc.math_fidelity = MathFidelity::HiFi2;
    cc.fp32_dest_acc_en = true;
    cc.dst_full_sync_en = true;
    cc.compile_args = {CT, KB, Kt, nRB, nCB, TR, dumpc ? 1u : 0u, cb_a, cb_b, cb_j};
    CreateKernel(program, kdir + "compute.cpp", core, cc);
    SetRuntimeArgs(program, reader, core, {(uint32_t)b_a->address(), (uint32_t)b_b->address()});
    std::vector<uint32_t> wa = {(uint32_t)b_c->address(), (uint32_t)b_j->address(), (uint32_t)b_h->address(), (uint32_t)b_p->address()};
    for (int i = 0; i < 8; i++) wa.push_back(key[i]);
    for (int i = 0; i < 8; i++) wa.push_back(bound[i]);
    SetRuntimeArgs(program, writer, core, wa);
    distributed::MeshWorkload wl;
    wl.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    auto h0 = std::chrono::steady_clock::now();
    distributed::EnqueueMeshWorkload(cq, wl, false);
    distributed::Finish(cq);
    const double first_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count() * 1e6;
    double host_us = 0;
    if (reps) {
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0; r < reps; r++) distributed::EnqueueMeshWorkload(cq, wl, false);
        distributed::Finish(cq);
        host_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps * 1e6;
    }
    std::vector<uint32_t> pv, jv, hv, cv;
    distributed::EnqueueReadMeshBuffer(cq, pv, b_p, true);
    distributed::EnqueueReadMeshBuffer(cq, jv, b_j, true);
    distributed::EnqueueReadMeshBuffer(cq, hv, b_h, true);
    if (dumpc) distributed::EnqueueReadMeshBuffer(cq, cv, b_c, true);
    mesh->close();
    const uint32_t tk_first = pv[1] - pv[0], tk_last = pv[2] - pv[0], tk_end = pv[3] - pv[0];
    const double tiles = (double)Mt * Nt * Kt;
    printf("res,tr=%u,ct=%u,fmta=%s,fmtb=%s,M=%u,N=%u,K=%u,nodram=%d,hash=%u,dumpc=%d,ticks_first=%u,ticks_last=%u,ticks_end=%u,"
           "ticks_per_tile=%.2f,blake3_cycles=%u,compressions=%u,cycles_per_compression=%.1f,hits=%u,extract_cycles=%u,writer_busy=%u,writer_busy_per_hash_tile=%.1f,first_launch_us=%.1f,host_us=%.1f\n",
           TR, CT, fmta.c_str(), fmtb.c_str(), M, N, K, nodram ? 1 : 0, HASH, dumpc ? 1 : 0, tk_first, tk_last, tk_end, tk_last / tiles,
           pv[4], pv[5], pv[5] ? (double)pv[4] / pv[5] : 0.0, pv[6], pv[7], pv[8], (double)pv[8] / (Mt * Nt * 4), first_us, host_us);
    if (!out.empty()) {
        auto wr = [&](const std::string& name, const void* p, size_t n) { std::ofstream f(out + "/" + name, std::ios::binary); f.write((const char*)p, n); };
        wr("jp.bin", jv.data(), jv.size() * 4);
        wr("hits.bin", hv.data(), hv.size() * 4);
        if (dumpc) wr("C.bin", cv.data(), cv.size() * 4);
        std::ofstream m(out + "/meta.txt");
        m << "M " << M << "\nN " << N << "\nK " << K << "\nTR " << TR << "\nHASH " << HASH << "\nDUMPC " << (dumpc ? 1 : 0)
          << "\nPERTURB " << pr << " " << pc << "\n";
    }
    return 0;
}
