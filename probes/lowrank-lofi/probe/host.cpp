// SPDX-License-Identifier: Apache-2.0
// probe: single-core integer matmul exactness and running-accumulation snapshots (exact-matmul probe).
//   probe --mt 4 --nt 4 --kt 64 [--fmt bf16|bfp8|int8] [--fid 1..4] [--range 63] [--pattern rand|max|mixed|alt|small]
//         [--snap S] [--ovl] [--split] [--perturb] [--nodram] [--drop] [--rt R --ct C] [--kb 4] [--reps N] [--seed s] [--dump dir]
//         [--in dir]   (operands from dir/A.bin, dir/B.bin (int32 row-major) and dir/meta.txt "M N K S"; overrides mt/nt/kt/snap)
// C[M, N] = A[M, K] . B[K, N] (A = in0 -> SrcB, B = in1 -> SrcA). Output: NS snapshots of C (fp32 or int32 tiles), snapshot s
// holds the sum over K tiles [0, (s + 1) * S). --split: B = 32 hi + lo, run as one matmul with K doubled (tile 2k: A_k, 32 hi_k;
// tile 2k + 1: A_k, lo_k). --dump writes A, B (int32 row-major), the raw snapshot tiles and meta.txt for check.py.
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

static uint16_t bf16_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }   // exact for small ints

// row-major [R x C] int matrix -> tiles in page order (tr, tc) = tr * (C / 32) + tc, each tile in face order
static std::vector<float> to_tiles(const std::vector<int32_t>& x, uint32_t R, uint32_t C, bool face_order) {
    std::vector<float> t((size_t)R * C);
    const uint32_t Ct = C / 32;
    for (uint32_t r = 0; r < R; r++)
        for (uint32_t c = 0; c < C; c++) {
            const uint32_t tr = r / 32, tc = c / 32, i = r % 32, j = c % 32;
            const uint32_t w = face_order ? ((i / 16) * 2 + j / 16) * 256 + (i % 16) * 16 + j % 16 : i * 32 + j;
            t[((size_t)tr * Ct + tc) * 1024 + w] = (float)x[(size_t)r * C + c];
        }
    return t;
}

static std::vector<uint32_t> encode(const std::vector<int32_t>& x, uint32_t R, uint32_t C, const std::string& fmt, bool& ok) {
    ok = true;
    if (fmt == "bf16") {
        auto t = to_tiles(x, R, C, true);
        std::vector<uint32_t> o(t.size() / 2);
        for (size_t i = 0; i < o.size(); i++) o[i] = bf16_bits(t[2 * i]) | ((uint32_t)bf16_bits(t[2 * i + 1]) << 16);
        return o;
    }
    if (fmt == "bfp8") {
        auto t = to_tiles(x, R, C, false);   // row-major within each tile; the packer helper converts to faces
        auto o = pack_as_bfp8_tiles(ttsl::Span<const float>(t.data(), t.size()), true, false);
        auto back = unpack_bfp8_tiles_into_float_vec(ttsl::Span<const uint32_t>(o.data(), o.size()), true, false);
        size_t bad = 0;
        for (size_t i = 0; i < t.size(); i++) if (back[i] != t[i]) bad++;
        if (bad) { fprintf(stderr, "bfp8 round trip: %zu of %zu values not exact\n", bad, t.size()); ok = false; }
        return o;
    }
    // int8: sign-magnitude bytes (bit 7 sign), face order
    auto t = to_tiles(x, R, C, true);
    std::vector<uint32_t> o(t.size() / 4, 0);
    for (size_t i = 0; i < t.size(); i++) {
        const int v = (int)t[i];
        if (v < -127 || v > 127) ok = false;
        const uint8_t b = v < 0 ? (uint8_t)(0x80 | (uint8_t)(-v)) : (uint8_t)v;
        o[i / 4] |= (uint32_t)b << (8 * (i % 4));
    }
    return o;
}

int main(int argc, char** argv) {
    uint32_t Mt = 2, Nt = 2, Kt = 64, fid = 2, S = 0, KB = 4, reps = 0, seed = 1, RT = 0, CT = 0;
    int range = 63;
    bool split = false, perturb = false, nodram = false, drop = false, ovl = false;
    std::string fmt = "bf16", pattern = "rand", dump, in;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (s == "--mt") Mt = std::stoul(next()); else if (s == "--nt") Nt = std::stoul(next()); else if (s == "--kt") Kt = std::stoul(next());
        else if (s == "--fid") fid = std::stoul(next()); else if (s == "--snap") S = std::stoul(next()); else if (s == "--kb") KB = std::stoul(next());
        else if (s == "--reps") reps = std::stoul(next()); else if (s == "--seed") seed = std::stoul(next());
        else if (s == "--rt") RT = std::stoul(next()); else if (s == "--ct") CT = std::stoul(next());
        else if (s == "--range") range = std::stoi(next()); else if (s == "--fmt") fmt = next(); else if (s == "--pattern") pattern = next();
        else if (s == "--split") split = true; else if (s == "--perturb") perturb = true; else if (s == "--nodram") nodram = true;
        else if (s == "--drop") drop = true; else if (s == "--ovl") ovl = true; else if (s == "--dump") dump = next();
        else if (s == "--in") in = next();
        else { fprintf(stderr, "unknown arg %s\n", s.c_str()); return 2; }
    }
    if (!in.empty()) {
        std::ifstream f(in + "/meta.txt");
        uint32_t m_, n_, k_, s_;
        if (!(f >> m_ >> n_ >> k_ >> s_)) { fprintf(stderr, "bad %s/meta.txt\n", in.c_str()); return 2; }
        Mt = m_ / 32; Nt = n_ / 32; Kt = k_ / 32; S = s_;
    }
    const uint32_t M = Mt * 32, N = Nt * 32, K = Kt * 32;
    if (CT == 0) CT = Nt < 8 ? Nt : 8;
    if (RT == 0) { RT = 8 / CT; if (RT > Mt) RT = Mt; }
    if (Mt % RT || Nt % CT || RT * CT > 8 || Kt % KB || (S && (S % KB || Kt % S))) { fprintf(stderr, "bad blocking\n"); return 2; }
    // host data
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> uni(-range, range), coin(0, 1);
    std::vector<int32_t> A((size_t)M * K), B((size_t)K * N);
    auto gen = [&](std::vector<int32_t>& x, bool is_a, uint32_t rows, uint32_t cols) {
        for (uint32_t r = 0; r < rows; r++)
            for (uint32_t c = 0; c < cols; c++) {
                const uint32_t k = is_a ? c : r;   // the K index of the element
                int v;
                if (pattern == "rand") v = uni(rng);
                else if (pattern == "max") v = range;
                else if (pattern == "mixed") v = coin(rng) ? range : -range;
                else if (pattern == "alt") v = (k % 2 ? 1 : range) * (coin(rng) ? 1 : -1);           // R next to 1 along K
                else if (pattern == "small") v = (k % 8 == 0 ? range : (int)(rng() % 3) - 1);         // one big product per lane of 8, the rest -1..1
                else if (pattern == "zero") v = 0;
                else { fprintf(stderr, "bad pattern\n"); exit(2); }
                x[(size_t)r * cols + c] = v;
            }
    };
    if (in.empty()) {
        gen(A, true, M, K);
        gen(B, false, K, N);
    } else {
        auto rd = [&](const std::string& name, std::vector<int32_t>& x) {
            std::ifstream f(in + "/" + name, std::ios::binary);
            f.read((char*)x.data(), x.size() * 4);
            return (size_t)f.gcount() == x.size() * 4;
        };
        if (!rd("A.bin", A) || !rd("B.bin", B)) { fprintf(stderr, "short read in %s\n", in.c_str()); return 2; }
        pattern = "file";
    }
    // device operands
    uint32_t Kd = Kt, Sd = S;
    std::vector<int32_t> Ad = A, Bd = B;
    if (split) {   // tile 2k: (A_k, 32 hi_k); tile 2k + 1: (A_k, lo_k), lo in [0, 31]
        Kd = 2 * Kt; Sd = 2 * S;
        Ad.assign((size_t)M * K * 2, 0); Bd.assign((size_t)K * 2 * N, 0);
        for (uint32_t m = 0; m < M; m++)
            for (uint32_t k = 0; k < K; k++) {
                const uint32_t kt = k / 32, kk = k % 32;
                Ad[(size_t)m * 2 * K + (2 * kt) * 32 + kk] = A[(size_t)m * K + k];
                Ad[(size_t)m * 2 * K + (2 * kt + 1) * 32 + kk] = A[(size_t)m * K + k];
            }
        for (uint32_t k = 0; k < K; k++)
            for (uint32_t n = 0; n < N; n++) {
                const int v = B[(size_t)k * N + n], hi = (v >= 0 ? v / 32 : -((-v + 31) / 32)), lo = v - 32 * hi;
                const uint32_t kt = k / 32, kk = k % 32;
                Bd[((size_t)(2 * kt) * 32 + kk) * N + n] = 32 * hi;
                Bd[((size_t)(2 * kt + 1) * 32 + kk) * N + n] = lo;
            }
    }
    if (perturb) Ad[0] += (Ad[0] > 0 ? -1 : 1);   // the device sees A[0][0] moved by one; the dump keeps the original
    const uint32_t NS = Sd ? Kd / Sd : 1;
    bool ok_a, ok_b;
    auto av = encode(Ad, M, Kd * 32, fmt, ok_a), bv = encode(Bd, Kd * 32, N, fmt, ok_b);
    if (!ok_a || !ok_b) { fprintf(stderr, "inputs not representable in %s\n", fmt.c_str()); return 3; }
    const uint32_t PA = (uint32_t)(av.size() * 4 / ((size_t)Mt * Kd)), PB = PA, PO = 4096;
    const auto IF = fmt == "bf16" ? DataFormat::Float16_b : fmt == "bfp8" ? DataFormat::Bfp8_b : DataFormat::Int8;
    const auto OF = fmt == "int8" ? DataFormat::Int32 : DataFormat::Float32;

    int dev_id = 0; if (const char* e = std::getenv("TT_DEV")) dev_id = atoi(e);
    auto mesh = distributed::MeshDevice::create_unit_mesh(dev_id);
    auto& cq = mesh->mesh_command_queue();
    auto mk = [&](uint32_t page, uint64_t bytes) {
        distributed::DeviceLocalBufferConfig local{.page_size = page, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig rep{.size = bytes};
        return distributed::MeshBuffer::create(rep, local, mesh.get());
    };
    auto b_a = mk(PA, (uint64_t)av.size() * 4), b_b = mk(PB, (uint64_t)bv.size() * 4);
    auto b_o = mk(PO, (uint64_t)NS * Mt * Nt * PO), b_p = mk(64, 64);
    distributed::EnqueueWriteMeshBuffer(cq, b_a, av, true);
    distributed::EnqueueWriteMeshBuffer(cq, b_b, bv, true);
    {
        std::vector<uint32_t> z((size_t)NS * Mt * Nt * PO / 4, 0xDEADBEEFu);   // stale-data guard
        distributed::EnqueueWriteMeshBuffer(cq, b_o, z, true);
    }
    const char* home = std::getenv("PROBE_HOME");
    const std::string kdir = std::string(home ? home : ".") + "/kernels/";
    CoreCoord core{0, 0};
    Program program = CreateProgram();
    const uint32_t cb_a = 0, cb_b = 1, cb_s = 16, cb_prof = 17;
    auto cb = [&](uint32_t id, uint32_t pages, uint32_t page, DataFormat f) {
        CreateCircularBuffer(program, core, CircularBufferConfig((uint64_t)pages * page, {{id, f}}).set_page_size(id, page));
    };
    cb(cb_a, 2 * RT * KB, PA, IF);
    cb(cb_b, 2 * KB * CT, PB, IF);
    cb(cb_s, 2 * RT * CT, PO, OF);
    cb(cb_prof, 1, 64, DataFormat::Float32);
    const uint32_t nRB = Mt / RT, nCB = Nt / CT;
    std::vector<uint32_t> rct = {RT, CT, KB, Kd, nRB, nCB, Nt, cb_a, cb_b, PA, PB, nodram ? 1u : 0u};
    TensorAccessorArgs(*b_a->get_backing_buffer()).append_to(rct);
    TensorAccessorArgs(*b_b->get_backing_buffer()).append_to(rct);
    std::vector<uint32_t> wct = {RT, CT, nRB, nCB, NS, Mt, Nt, cb_s, drop ? 1u : 0u, cb_prof, PO};
    TensorAccessorArgs(*b_o->get_backing_buffer()).append_to(wct);
    TensorAccessorArgs(*b_p->get_backing_buffer()).append_to(wct);
    auto reader = CreateKernel(program, kdir + "reader.cpp", core, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = rct});
    auto writer = CreateKernel(program, kdir + "writer.cpp", core, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = wct});
    ComputeConfig cc;
    cc.math_fidelity = fid == 1 ? MathFidelity::LoFi : fid == 2 ? MathFidelity::HiFi2 : fid == 3 ? MathFidelity::HiFi3 : MathFidelity::HiFi4;
    cc.fp32_dest_acc_en = true;
    cc.dst_full_sync_en = true;
    cc.compile_args = {RT, CT, KB, Kd, nRB, nCB, Sd, cb_a, cb_b, cb_s, ovl ? 1u : 0u};
    CreateKernel(program, kdir + "compute.cpp", core, cc);
    SetRuntimeArgs(program, reader, core, {(uint32_t)b_a->address(), (uint32_t)b_b->address()});
    SetRuntimeArgs(program, writer, core, {(uint32_t)b_o->address(), (uint32_t)b_p->address()});
    distributed::MeshWorkload wl;
    wl.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    auto h0 = std::chrono::steady_clock::now();
    distributed::EnqueueMeshWorkload(cq, wl, false);
    distributed::Finish(cq);
    const double first_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count() * 1e6;
    std::vector<uint32_t> pv;
    distributed::EnqueueReadMeshBuffer(cq, pv, b_p, true);
    double host_us = 0;
    if (reps) {
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0; r < reps; r++) distributed::EnqueueMeshWorkload(cq, wl, false);
        distributed::Finish(cq);
        host_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps * 1e6;
        distributed::EnqueueReadMeshBuffer(cq, pv, b_p, true);
    }
    std::vector<uint32_t> ov;
    distributed::EnqueueReadMeshBuffer(cq, ov, b_o, true);
    mesh->close();
    // ticks: t0 writer start, t1 first snapshot seen, t2 last snapshot seen, t3 end
    const uint32_t tk_first = pv[1] - pv[0], tk_last = pv[2] - pv[0], tk_end = pv[3] - pv[0];
    const double tiles = (double)Mt * Nt * Kd;   // device tile-matmuls (32 x 32 x 32)
    printf("res,ovl=%d,fmt=%s,fid=%u,pattern=%s,range=%d,M=%u,N=%u,K=%u,split=%d,snap=%u,blk=%ux%u,kb=%u,nodram=%d,drop=%d,ticks_last=%u,ticks_end=%u,ticks_first=%u,"
           "ticks_per_tile=%.2f,first_launch_us=%.1f,host_us=%.1f\n",
           ovl ? 1 : 0, fmt.c_str(), fid, pattern.c_str(), range, M, N, K, split ? 1 : 0, S, RT, CT, KB, nodram ? 1 : 0, drop ? 1 : 0, tk_last, tk_end, tk_first,
           tk_last / tiles, first_us, host_us);
    if (!dump.empty()) {
        auto wr = [&](const std::string& name, const void* p, size_t n) { std::ofstream f(dump + "/" + name, std::ios::binary); f.write((const char*)p, n); };
        wr("A.bin", A.data(), A.size() * 4);
        wr("B.bin", B.data(), B.size() * 4);
        wr("C.bin", ov.data(), ov.size() * 4);
        std::ofstream m(dump + "/meta.txt");
        m << "M " << M << "\nN " << N << "\nK " << K << "\nS " << S << "\nNS " << NS << "\nout " << (fmt == "int8" ? "int32" : "fp32") << "\n";
    }
    return 0;
}
