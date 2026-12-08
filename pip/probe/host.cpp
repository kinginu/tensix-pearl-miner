// SPDX-License-Identifier: Apache-2.0
// pip probe: single-core matmul on raw BF16 bit patterns, FP32 Dst accumulation over all of K, raw FP32 output bits.
//   probe --in DIR [--fid 1..4] [--rt R --ct C] [--kb 4] [--out FILE] [--pin] [--cfg FILE]
// DIR/meta.txt "M N K"; DIR/A.bf16 (M x K uint16, row-major), DIR/B.bf16 (N x K uint16, row-major, i.e. B^T of the
// matmul). C[i][j] = sum_k A[i][k] B[j][k]; A -> in0 -> SrcB, B -> in1 -> SrcA. --out writes C as M x N uint32 row-major.
// Optional DIR/C0.f32 (M x N uint32): initial FP32 Dst values, unpacked straight to Dst; otherwise Dst starts at zero.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

using namespace tt;
using namespace tt::tt_metal;

static inline uint32_t face_pos(uint32_t i, uint32_t j) { return ((i / 16) * 2 + j / 16) * 256 + (i % 16) * 16 + j % 16; }

// element (r, c) of a logical R x C matrix, given by get(r, c), into tiles in page order tr * (C / 32) + tc, face order
template <class F>
static std::vector<uint32_t> tiles_bf16(uint32_t R, uint32_t C, F get) {
    std::vector<uint16_t> t((size_t)R * C);
    const uint32_t Ct = C / 32;
    for (uint32_t r = 0; r < R; r++)
        for (uint32_t c = 0; c < C; c++)
            t[((size_t)(r / 32) * Ct + c / 32) * 1024 + face_pos(r % 32, c % 32)] = get(r, c);
    std::vector<uint32_t> o(t.size() / 2);
    memcpy(o.data(), t.data(), o.size() * 4);
    return o;
}

int main(int argc, char** argv) {
    uint32_t fid = 1, KB = 4, RT = 0, CT = 0;
    std::string in, out, cfgout;
    bool pin = false;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (s == "--in") in = next(); else if (s == "--out") out = next(); else if (s == "--fid") fid = std::stoul(next());
        else if (s == "--pin") pin = true; else if (s == "--cfg") cfgout = next();
        else if (s == "--kb") KB = std::stoul(next()); else if (s == "--rt") RT = std::stoul(next()); else if (s == "--ct") CT = std::stoul(next());
        else { fprintf(stderr, "unknown arg %s\n", s.c_str()); return 2; }
    }
    uint32_t M = 0, N = 0, K = 0;
    {
        std::ifstream f(in + "/meta.txt");
        if (in.empty() || !(f >> M >> N >> K) || M % 32 || N % 32 || K % 32) { fprintf(stderr, "bad %s/meta.txt\n", in.c_str()); return 2; }
    }
    const uint32_t Mt = M / 32, Nt = N / 32, Kt = K / 32;
    if (KB > Kt) KB = Kt;
    if (CT == 0) CT = Nt < 8 ? Nt : 8;
    if (RT == 0) { RT = 8 / CT; if (RT > Mt) RT = Mt; }
    while (Mt % RT) RT--;
    if (Nt % CT || RT * CT > 8 || Kt % KB) { fprintf(stderr, "bad blocking\n"); return 2; }
    std::vector<uint16_t> A((size_t)M * K), B((size_t)N * K);
    auto rd = [&](const std::string& name, std::vector<uint16_t>& x) {
        std::ifstream f(in + "/" + name, std::ios::binary);
        f.read((char*)x.data(), x.size() * 2);
        return (size_t)f.gcount() == x.size() * 2;
    };
    if (!rd("A.bf16", A) || !rd("B.bf16", B)) { fprintf(stderr, "short read in %s\n", in.c_str()); return 2; }
    std::vector<uint32_t> C0, cv;
    {
        std::ifstream f(in + "/C0.f32", std::ios::binary);
        if (f) {
            C0.resize((size_t)M * N);
            f.read((char*)C0.data(), C0.size() * 4);
            if ((size_t)f.gcount() != C0.size() * 4) { fprintf(stderr, "short read C0.f32\n"); return 2; }
            cv.resize(C0.size());
            for (uint32_t i = 0; i < M; i++)
                for (uint32_t j = 0; j < N; j++) cv[((size_t)(i / 32) * Nt + j / 32) * 1024 + face_pos(i % 32, j % 32)] = C0[(size_t)i * N + j];
        }
    }
    const uint32_t RELOAD = cv.empty() ? 0u : 1u;
    auto av = tiles_bf16(M, K, [&](uint32_t r, uint32_t c) { return A[(size_t)r * K + c]; });
    auto bv = tiles_bf16(K, N, [&](uint32_t r, uint32_t c) { return B[(size_t)c * K + r]; });   // in1 is K x N
    const uint32_t PA = 2048, PB = 2048, PO = 4096;

    int dev_id = 0; if (const char* e = std::getenv("TT_DEV")) dev_id = atoi(e);
    auto mesh = distributed::MeshDevice::create_unit_mesh(dev_id);
    auto& cq = mesh->mesh_command_queue();
    auto mk = [&](uint32_t page, uint64_t bytes) {
        distributed::DeviceLocalBufferConfig local{.page_size = page, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig rep{.size = bytes};
        return distributed::MeshBuffer::create(rep, local, mesh.get());
    };
    auto b_a = mk(PA, (uint64_t)av.size() * 4), b_b = mk(PB, (uint64_t)bv.size() * 4);
    auto b_o = mk(PO, (uint64_t)Mt * Nt * PO), b_p = mk(64, 64), b_c = mk(PO, RELOAD ? (uint64_t)Mt * Nt * PO : PO);
    if (RELOAD) distributed::EnqueueWriteMeshBuffer(cq, b_c, cv, true);
    // 128 B on core {0,0} for the math thread's config dump
    distributed::DeviceLocalBufferConfig dl{.page_size = 128, .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(ShardSpecBuffer(CoreRangeSet(CoreRange({0, 0}, {0, 0})), {1, 32}, ShardOrientation::ROW_MAJOR, {1, 32}, {1, 1}),
                                            TensorMemoryLayout::HEIGHT_SHARDED)};
    auto b_dbg = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = 128}, dl, mesh.get());
    distributed::EnqueueWriteMeshBuffer(cq, b_dbg, std::vector<uint32_t>(32, 0xDEADBEEFu), true);
    distributed::EnqueueWriteMeshBuffer(cq, b_a, av, true);
    distributed::EnqueueWriteMeshBuffer(cq, b_b, bv, true);
    {
        std::vector<uint32_t> z((size_t)Mt * Nt * PO / 4, 0xDEADBEEFu);   // stale-data guard
        distributed::EnqueueWriteMeshBuffer(cq, b_o, z, true);
    }
    const char* home = std::getenv("PROBE_HOME");
    const std::string kdir = std::string(home ? home : ".") + "/kernels/";
    CoreCoord core{0, 0};
    Program program = CreateProgram();
    const uint32_t cb_a = 0, cb_b = 1, cb_c = 2, cb_s = 16, cb_prof = 17;
    auto cb = [&](uint32_t id, uint32_t pages, uint32_t page, DataFormat f) {
        CreateCircularBuffer(program, core, CircularBufferConfig((uint64_t)pages * page, {{id, f}}).set_page_size(id, page));
    };
    cb(cb_a, 2 * RT * KB, PA, DataFormat::Float16_b);
    cb(cb_b, 2 * KB * CT, PB, DataFormat::Float16_b);
    cb(cb_s, 2 * RT * CT, PO, DataFormat::Float32);
    cb(cb_prof, 1, 64, DataFormat::Float32);
    cb(cb_c, RT * CT, PO, DataFormat::Float32);
    const uint32_t nRB = Mt / RT, nCB = Nt / CT;
    std::vector<uint32_t> rct = {RT, CT, KB, Kt, nRB, nCB, Nt, cb_a, cb_b, PA, PB, RELOAD, cb_c, PO};
    TensorAccessorArgs(*b_a->get_backing_buffer()).append_to(rct);
    TensorAccessorArgs(*b_b->get_backing_buffer()).append_to(rct);
    TensorAccessorArgs(*b_c->get_backing_buffer()).append_to(rct);
    std::vector<uint32_t> wct = {RT, CT, nRB, nCB, 1u, Mt, Nt, cb_s, 0u, cb_prof, PO};
    TensorAccessorArgs(*b_o->get_backing_buffer()).append_to(wct);
    TensorAccessorArgs(*b_p->get_backing_buffer()).append_to(wct);
    auto reader = CreateKernel(program, kdir + "reader.cpp", core, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = rct});
    auto writer = CreateKernel(program, kdir + "writer.cpp", core, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = wct});
    ComputeConfig cc;
    cc.math_fidelity = fid == 1 ? MathFidelity::LoFi : fid == 2 ? MathFidelity::HiFi2 : fid == 3 ? MathFidelity::HiFi3 : MathFidelity::HiFi4;
    cc.fp32_dest_acc_en = true;
    cc.dst_full_sync_en = true;
    cc.compile_args = {RT, CT, KB, Kt, nRB, nCB, cb_a, cb_b, cb_s, RELOAD, cb_c, pin ? 1u : 0u, std::getenv("TT_METAL_SIMULATOR") ? 0u : 1u};
    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    cc.unpack_to_dest_mode[cb_c] = UnpackToDestMode::UnpackToDestFp32;
    auto compute = CreateKernel(program, kdir + "compute.cpp", core, cc);
    SetRuntimeArgs(program, compute, core, {(uint32_t)b_dbg->address()});
    SetRuntimeArgs(program, reader, core, {(uint32_t)b_a->address(), (uint32_t)b_b->address(), (uint32_t)b_c->address()});
    SetRuntimeArgs(program, writer, core, {(uint32_t)b_o->address(), (uint32_t)b_p->address()});
    distributed::MeshWorkload wl;
    wl.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    auto h0 = std::chrono::steady_clock::now();
    distributed::EnqueueMeshWorkload(cq, wl, false);
    distributed::Finish(cq);
    const double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();
    std::vector<uint32_t> pv, ov;
    distributed::EnqueueReadMeshBuffer(cq, pv, b_p, true);
    distributed::EnqueueReadMeshBuffer(cq, ov, b_o, true);
    std::vector<uint32_t> dv;
    distributed::EnqueueReadMeshBuffer(cq, dv, b_dbg, true);
    mesh->close();
    // per point (before the first MVMUL, after block 0): Config[0][0..2], Config[1][0..2], FIDELITY_BASE T0..T2, CFG_STATE_ID T1
    for (int p = 0; p < 2; p++) {
        printf("cfg,point=%s,magic=%08x", p ? "after_blk0" : "pre_mvmul", dv[16 * p + 15]);
        for (int w = 0; w < 10; w++) printf(",%08x", dv[16 * p + w]);
        printf("\n");
    }
    if (!cfgout.empty()) { std::ofstream f(cfgout, std::ios::binary); f.write((const char*)dv.data(), dv.size() * 4); }
    // ticks from writer start: t1 first output block seen, t2 last block seen, t3 end
    const uint32_t tk_first = pv[1] - pv[0], tk_last = pv[2] - pv[0], tk_end = pv[3] - pv[0];
    const double mvmuls = (double)Mt * Nt * Kt * 16;   // LoFi: 16 MVMUL per 32 x 32 x 32 tile product
    printf("res,M=%u,N=%u,K=%u,reload=%u,pin=%d,fid=%u,blk=%ux%u,kb=%u,ticks_first=%u,ticks_last=%u,ticks_end=%u,ticks_per_mvmul=%.3f,run_s=%.3f\n",
           M, N, K, RELOAD, pin ? 1 : 0, fid, RT, CT, KB, tk_first, tk_last, tk_end, tk_last / mvmuls, run_s);
    if (!out.empty()) {
        std::vector<uint32_t> C((size_t)M * N);
        for (uint32_t i = 0; i < M; i++)
            for (uint32_t j = 0; j < N; j++)
                C[(size_t)i * N + j] = ov[((size_t)(i / 32) * Nt + j / 32) * 1024 + face_pos(i % 32, j % 32)];
        std::ofstream f(out, std::ios::binary);
        f.write((const char*)C.data(), C.size() * 4);
    }
    return 0;
}
