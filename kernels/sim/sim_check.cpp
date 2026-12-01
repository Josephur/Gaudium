// sim_check: runs Gaudium TPC kernels on the Intel Gaudi SDK's TPC simulator (no card) and compares them with host references.
//
//   make -C kernels sim-run            builds the kernels, the glue and this program, then runs every case
//   build/kernels/sim_check <kernel dir> [case...]
//
// Each case instantiates its kernel through Gaudium's own glue library (InstantiateTpcKernel, as the graph compiler does:
// the same ELF, index space, access patterns and scalar parameters the engine gets), lays host buffers out as TPC tensor
// descriptors and runs the kernel with tpc_tests::RunSimulation (habanalabs-tools). The simulator checks the index-space
// access patterns too. It models the TPC's instructions and numerics, not its timing or its store queue: a store is visible
// to the next load at once, so a hazard that only shows on the card (add_norm_gaudi2.c, "stale zeros") is out of its reach.
//
// Exit status 0 when every selected case passed. Output: one line per case.
#include "tpc_test_core_api.h"

#include <dlfcn.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace tpc_lib_api;

namespace gsim {

// ---- host tensors ------------------------------------------------------------------------------------------------------
struct Buf {
    TensorDataType dt;
    std::vector<uint64_t> sizes;      // fastest dimension first
    std::vector<uint8_t> bytes;
    size_t esize() const { return dt == DATA_BF16 ? 2 : 4; }
    size_t count() const { size_t n = 1; for (uint64_t s : sizes) n *= s; return n; }
    Buf(TensorDataType t, std::vector<uint64_t> s) : dt(t), sizes(std::move(s)) { bytes.assign(count() * esize(), 0); }
    float* f32() { return reinterpret_cast<float*>(bytes.data()); }
    uint16_t* bf16() { return reinterpret_cast<uint16_t*>(bytes.data()); }
};

// Gaudi tensor descriptor configuration: data type in bits 2:0 (INT32 2, BF16 6, FP32 7), the valid-dimension mask in bits
// 12:8 and the last dimension in bits 18:16; strides in elements.
static uint32_t dtype_code(TensorDataType t) { return t == DATA_F32 ? 7 : t == DATA_BF16 ? 6 : 2; }

static tpc_tests::TensorDesc2 descriptor(Buf& b) {
    tpc_tests::TensorDesc2 d;
    memset(&d, 0, sizeof(d));
    d.baseAddrUnion.baseAddr = reinterpret_cast<uint64_t>(b.bytes.data());
    uint32_t mask = 0, stride = 1;
    for (size_t i = 0; i < b.sizes.size(); ++i) {
        d.dimDescriptors[i].size = static_cast<uint32_t>(b.sizes[i]);
        d.dimDescriptors[i].stride = stride;
        stride *= static_cast<uint32_t>(b.sizes[i]);
        mask |= 1u << i;
    }
    d.configuration = dtype_code(b.dt) | (mask << 8) | ((static_cast<uint32_t>(b.sizes.size()) - 1) << 16);
    return d;
}

static Tensor gc_tensor(const Buf& b) {
    Tensor t;
    memset(&t, 0, sizeof(t));
    t.geometry.dims = static_cast<uint32_t>(b.sizes.size());
    t.geometry.dataType = b.dt;
    for (size_t i = 0; i < b.sizes.size(); ++i) t.geometry.maxSizes[i] = t.geometry.minSizes[i] = b.sizes[i];
    return t;
}

// ---- bf16 -------------------------------------------------------------------------------------------------------------
static float bf16_to_f32(uint16_t h) { uint32_t u = static_cast<uint32_t>(h) << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f32_to_bf16(float f) {   // round to nearest even
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
static float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }
// distance in bf16 units of the last place between two finite values of the same sign class
static int32_t bf16_ulps(uint16_t a, uint16_t b) {
    auto key = [](uint16_t h) { return (h & 0x8000) ? -static_cast<int32_t>(h & 0x7fff) : static_cast<int32_t>(h); };
    return std::abs(key(a) - key(b));
}

// ---- the glue ---------------------------------------------------------------------------------------------------------
using InstantiateFn = GlueCodeReturn (*)(HabanaKernelParams*, HabanaKernelInstantiation*);

struct Glue {
    void* lib = nullptr;
    InstantiateFn instantiate = nullptr;
    bool open(const std::string& path) {
        lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "sim_check: %s\n", dlerror()); return false; }
        instantiate = reinterpret_cast<InstantiateFn>(dlsym(lib, "InstantiateTpcKernel"));
        return instantiate != nullptr;
    }
};

// Instantiates `guid` for these tensors through the glue and runs it on the simulator. Returns "" or what went wrong; the
// simulator's return value (the kernel's simulated cycle count) goes to `cycles`.
static unsigned int g_cycles = 0;
static std::string simulate(Glue& glue, const char* guid, std::vector<Buf*> ins, std::vector<Buf*> outs,
                            std::vector<uint32_t> node_params = {}) {
    std::vector<Tensor> in_t, out_t;
    for (Buf* b : ins) in_t.push_back(gc_tensor(*b));
    for (Buf* b : outs) out_t.push_back(gc_tensor(*b));
    HabanaKernelParams p;
    memset(&p, 0, sizeof(p));
    p.apiVersion = 1;
    p.deviceId = DEVICE_ID_GAUDI2;
    snprintf(p.guid.name, sizeof(p.guid.name), "%s", guid);
    p.nodeParams.nodeParams = node_params.empty() ? nullptr : node_params.data();
    p.nodeParams.nodeParamsSize = static_cast<uint32_t>(node_params.size() * 4);
    p.inputTensors = in_t.data();
    p.inputTensorNr = static_cast<uint32_t>(in_t.size());
    p.outputTensors = out_t.data();
    p.outputTensorNr = static_cast<uint32_t>(out_t.size());
    p.maxAvailableTpc = 24;
    std::vector<TensorAccessPattern> in_ap(in_t.size() + 1), out_ap(out_t.size() + 1);
    std::vector<uint8_t> elf(1 << 20);
    HabanaKernelInstantiation k;
    memset(&k, 0, sizeof(k));
    k.inputTensorAccessPattern = in_ap.data();
    k.outputTensorAccessPattern = out_ap.data();
    k.kernel.kernelElf = elf.data();
    k.kernel.elfSize = static_cast<uint32_t>(elf.size());
    GlueCodeReturn r = glue.instantiate(&p, &k);
    if (r != GLUE_SUCCESS) return "the glue refused the instantiation (GlueCodeReturn " + std::to_string(static_cast<int>(r)) + ")";
    std::vector<tpc_tests::TensorDesc2> desc;
    for (Buf* b : ins) desc.push_back(descriptor(*b));
    for (Buf* b : outs) desc.push_back(descriptor(*b));
    VPEStats stats;
    g_cycles = tpc_tests::RunSimulation(p, k, desc, stats);
    return "";
}

// ---- cases ------------------------------------------------------------------------------------------------------------
struct Case { const char* name; std::function<std::string(Glue&)> run; };

static std::string case_zero(Glue& g) {
    Buf out(DATA_F32, {64, 2048});
    for (size_t i = 0; i < out.count(); ++i) out.f32()[i] = 1.0f + static_cast<float>(i % 97);   // garbage the kernel must clear
    std::string e = simulate(g, "gaudium_zero", {}, {&out});
    if (!e.empty()) return e;
    for (size_t i = 0; i < out.count(); ++i)
        if (out.f32()[i] != 0.0f) return "element " + std::to_string(i) + " is " + std::to_string(out.f32()[i]) + ", not 0";
    return "";
}

// fused add + RMSNorm: sum = bf16(x + res); y = bf16(sum_r * rsqrt(mean(sum_r^2) + eps) * (1 + w)), or with plain weights
// y = bf16(bf16(sum_r * rsqrt(...)) * w). The sums must match bit for bit; y within one bf16 unit (the kernel sums the
// squares in another order than this reference).
static std::string case_add_norm(Glue& g, bool plain, bool ref_plain) {
    const uint64_t HID = 1024, T = 6;
    Buf x(DATA_BF16, {HID, T}), res(DATA_BF16, {HID, T}), w(DATA_BF16, {HID}), sum(DATA_BF16, {HID, T}), y(DATA_BF16, {HID, T});
    std::mt19937 rng(7);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    for (size_t i = 0; i < x.count(); ++i) { x.bf16()[i] = f32_to_bf16(n01(rng)); res.bf16()[i] = f32_to_bf16(4.0f * n01(rng)); }
    for (size_t i = 0; i < w.count(); ++i) w.bf16()[i] = f32_to_bf16(plain ? 1.0f + 0.1f * n01(rng) : 0.1f * n01(rng));
    std::string e = simulate(g, "gaudium_fused_add_norm", {&x, &res, &w}, {&sum, &y}, {static_cast<uint32_t>(T), plain ? 1u : 0u});
    if (!e.empty()) return e;
    const float eps = 1e-6f;
    int32_t worst = 0;
    for (uint64_t t = 0; t < T; ++t) {
        std::vector<float> s(HID);
        double sq = 0;
        for (uint64_t c = 0; c < HID; ++c) {
            size_t i = t * HID + c;
            s[c] = round_bf16(bf16_to_f32(x.bf16()[i]) + bf16_to_f32(res.bf16()[i]));
            if (f32_to_bf16(s[c]) != sum.bf16()[i])
                return "sum differs at row " + std::to_string(t) + " channel " + std::to_string(c);
            sq += static_cast<double>(s[c]) * s[c];
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / HID) + eps);
        for (uint64_t c = 0; c < HID; ++c) {
            const float wc = bf16_to_f32(w.bf16()[c]);
            const float ref = ref_plain ? round_bf16(s[c] * inv) * wc : s[c] * inv * (wc + 1.0f);
            const int32_t d = bf16_ulps(f32_to_bf16(ref), y.bf16()[t * HID + c]);
            if (d > worst) worst = d;
        }
    }
    if (worst > 1) return "y differs from the reference by " + std::to_string(worst) + " bf16 units (at most 1 allowed)";
    return "";
}

static const Case CASES[] = {
    {"zero", case_zero},
    {"add_norm", [](Glue& g) { return case_add_norm(g, false, false); }},
    {"add_norm_plain", [](Glue& g) { return case_add_norm(g, true, true); }},
    // the check itself: the zero-centred kernel compared with the plain-weight reference must fail, or the comparison is blind
    {"check_is_sharp", [](Glue& g) {
         std::string e = case_add_norm(g, false, true);
         return e.find("y differs") == 0 ? std::string()
                                         : "the add_norm check did not tell the two weight forms apart (" + e + ")";
     }},
};

}  // namespace gsim

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <kernel dir> [case...]\n", argv[0]); return 2; }
    const std::string kdir = argv[1];
    // the glue reads each kernel's ELF from its variable, as the engine sets them (gaudium/src/kernels.rs)
    const char* elfs[][2] = {{"GAUDIUM_ZERO_ELF", "zero_gaudi2.o"}, {"GAUDIUM_ANORM_ELF", "add_norm_gaudi2.o"},
                             {"GAUDIUM_ANORMP_ELF", "add_normp_gaudi2.o"}};
    for (auto& e : elfs) setenv(e[0], (kdir + "/" + e[1]).c_str(), 1);
    gsim::Glue glue;
    if (!glue.open(kdir + "/libgaudium_tpc.so")) return 2;
    int failed = 0, ran = 0;
    for (const gsim::Case& c : gsim::CASES) {
        bool want = argc == 2;
        for (int i = 2; i < argc; ++i) want |= c.name == std::string(argv[i]);
        if (!want) continue;
        ++ran;
        gsim::g_cycles = 0;
        std::string e = c.run(glue);
        if (e.empty()) printf("%-16s pass (%u simulated cycles)\n", c.name, gsim::g_cycles);
        else printf("%-16s FAIL: %s\n", c.name, e.c_str());
        failed += !e.empty();
    }
    printf("sim_check: %d of %d cases passed\n", ran - failed, ran);
    return failed || !ran ? 1 : 0;
}
