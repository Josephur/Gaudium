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
static std::string g_note;   // what a passing case measured, printed beside its result
static std::string simulate(Glue& glue, const char* guid, std::vector<Buf*> ins, std::vector<Buf*> outs,
                            std::vector<uint32_t> node_params = {}, const char* expected_elf = nullptr) {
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
    if (expected_elf) {
        using ElfGet = int (*)(const char*, const unsigned char**, uint64_t*);
        auto get = reinterpret_cast<ElfGet>(dlsym(glue.lib, "GaudiumElfGet"));
        const unsigned char* expected = nullptr;
        uint64_t size = 0;
        if (!get || !get(expected_elf, &expected, &size) || size != k.kernel.elfSize || memcmp(expected, elf.data(), size))
            return std::string("glue did not select ") + expected_elf;
    }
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
// squares in another order than this reference), and only a few elements may differ by that unit: a different order
// moves the scale by a few float units, which flips a bf16 rounding only near a tie. A kernel that drops one of the
// two roundings, or normalises the unrounded sum, is off by one unit in a large share of the elements.
enum class Ref { Centred, Plain, PlainOneRounding, CentredUnroundedSum };
static const size_t MAX_ONE_UNIT_PER_MILLE = 10;   // at most 1 % of the elements one unit off
static std::string case_add_norm(Glue& g, bool plain, Ref ref_kind) {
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
    size_t one_unit = 0;
    for (uint64_t t = 0; t < T; ++t) {
        std::vector<float> s(HID);
        double sq = 0;
        for (uint64_t c = 0; c < HID; ++c) {
            size_t i = t * HID + c;
            const float raw = bf16_to_f32(x.bf16()[i]) + bf16_to_f32(res.bf16()[i]);
            if (f32_to_bf16(raw) != sum.bf16()[i])
                return "sum differs at row " + std::to_string(t) + " channel " + std::to_string(c);
            s[c] = ref_kind == Ref::CentredUnroundedSum ? raw : round_bf16(raw);
            sq += static_cast<double>(s[c]) * s[c];
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / HID) + eps);
        for (uint64_t c = 0; c < HID; ++c) {
            const float wc = bf16_to_f32(w.bf16()[c]);
            const float ref = ref_kind == Ref::Plain              ? round_bf16(s[c] * inv) * wc
                              : ref_kind == Ref::PlainOneRounding ? s[c] * inv * wc
                                                                  : s[c] * inv * (wc + 1.0f);
            const int32_t d = bf16_ulps(f32_to_bf16(ref), y.bf16()[t * HID + c]);
            if (d > worst) worst = d;
            one_unit += d == 1;
        }
    }
    if (worst > 1) return "y differs from the reference by " + std::to_string(worst) + " bf16 units (at most 1 allowed)";
    const size_t n = static_cast<size_t>(HID * T);
    if (one_unit * 1000 > n * MAX_ONE_UNIT_PER_MILLE)
        return "y differs from the reference by one bf16 unit in " + std::to_string(one_unit) + " of " + std::to_string(n) +
               " elements (at most " + std::to_string(MAX_ONE_UNIT_PER_MILLE) + " per mille allowed)";
    g_note = std::to_string(one_unit) + " of " + std::to_string(n) + " one unit off";
    return "";
}

// The fused prefill prep must preserve the standalone scale's BF16 rounding and leave K/V intact.
static std::string case_attn_prepq(Glue& g) {
    constexpr uint64_t T = 3, C = 4096;
    for (uint64_t chunks : {1u, 2u}) {
        const uint64_t B = 4 * chunks;
        Buf qg(DATA_BF16, {12288, T}), k(DATA_BF16, {1024, T}), v(DATA_BF16, {1024, T});
        Buf qw(DATA_F32, {256}), kw(DATA_F32, {256}), rc(DATA_F32, {128, 16}), rs(DATA_F32, {128, 16}), cur(DATA_I32, {1});
        std::mt19937 rng(2026);
        for (Buf* z : {&qg, &k, &v})
            for (size_t i = 0; i < z->count(); ++i) z->bf16()[i] = f32_to_bf16(float(int(rng() % 20001) - 10000) / 10000.0f);
        for (size_t i = 0; i < qw.count(); ++i) qw.f32()[i] = kw.f32()[i] = 1.0f;
        for (size_t i = 0; i < rc.count(); ++i) rc.f32()[i] = 1.0f;
        Buf q(DATA_BF16, {256, 6*T, B}), qs(DATA_BF16, {256, 6*T, B}), fused(DATA_BF16, {256, 6*T, B});
        Buf kc(DATA_BF16, {256, C, B}), vc(DATA_BF16, {256, C, B}), kf(DATA_BF16, {256, C, B}), vf(DATA_BF16, {256, C, B});
        std::vector<Buf*> ins{&qg, &k, &v, &qw, &kw, &rc, &rs, &cur};
        std::string e = simulate(g, "gaudium_attn_prep", ins, {&q, &kc, &vc}, {0});
        if (!e.empty()) return "prep: " + e;
        e = simulate(g, "gaudium_attn_qs16", {&q}, {&qs});
        if (!e.empty()) return "qs16: " + e;
        e = simulate(g, "gaudium_attn_prepq", ins, {&fused, &kf, &vf}, {0});
        if (!e.empty()) return "fused prep: " + e;
        if (q.bytes == qs.bytes) return "test inputs did not exercise scaling";
        if (qs.bytes != fused.bytes || kc.bytes != kf.bytes || vc.bytes != vf.bytes)
            return "fused Q or K/V cache differs at " + std::to_string(chunks) + " chunks";
    }
    return "";
}

// The prefill combine must merge every row in the same FP32 order as the plain kernel.
static std::string case_attn_combine_pair(Glue& g) {
    constexpr uint64_t rows = 5, groups = 2;
    std::mt19937 rng(155);
    for (uint64_t head : {128u, 256u}) {
        const char* guid = head == 128 ? "gaudium_attn128_combine" : "gaudium_attn_combine";
        const char* plain_elf = head == 128 ? "GAUDIUM_A128COMB_ELF" : "GAUDIUM_ACOMB_ELF";
        const char* unrolled_elf = head == 128 ? "GAUDIUM_A128COMBX_ELF" : "GAUDIUM_ACOMBX_ELF";
        const char* paired_elf = head == 128 ? "GAUDIUM_A128COMB_PAIR_ELF" : "GAUDIUM_ACOMB_PAIR_ELF";
        for (uint32_t chunks : {7u, 64u}) {
            Buf part(DATA_F32, {head, rows, groups * chunks});
            Buf stats(DATA_F32, {64, 2, rows, groups * chunks});
            Buf plain(DATA_F32, {head, rows, groups}), unrolled(DATA_F32, plain.sizes), paired(DATA_F32, plain.sizes);
            // Different initial bytes detect an unwritten output, including the odd row at the end.
            memset(paired.bytes.data(), 0xff, paired.bytes.size());
            for (uint64_t batch = 0; batch < groups * chunks; ++batch) {
                for (uint64_t row = 0; row < rows; ++row) {
                    const uint64_t index = batch * rows + row;
                    const bool masked = batch >= groups && (batch + row) % 5 == 0;
                    const float m = masked ? -1e30f : float(int(rng() % 701) - 350) / 70.f;
                    const float s = masked ? 0.f : float(1 + rng() % 300) / 11.f;
                    for (uint64_t lane = 0; lane < 64; ++lane) {
                        stats.f32()[128 * index + lane] = m;
                        stats.f32()[128 * index + 64 + lane] =
                            lane % 3 == 0 && !masked ? std::nextafter(s, s + 1.f) : s;
                    }
                    for (uint64_t channel = 0; channel < head; ++channel)
                        part.f32()[head * index + channel] = masked ? 0.f : float(int(rng() % 4001) - 2000) / 31.f;
                }
            }
            std::string error = simulate(g, guid, {&part, &stats}, {&plain}, {chunks, 0}, plain_elf);
            if (!error.empty()) return "plain: " + error;
            error = simulate(g, guid, {&part, &stats}, {&unrolled}, {chunks, 1}, unrolled_elf);
            if (!error.empty()) return "unrolled: " + error;
            error = simulate(g, guid, {&part, &stats}, {&paired}, {chunks, 2}, paired_elf);
            if (!error.empty()) return "paired: " + error;
            if (paired.bytes != plain.bytes || unrolled.bytes != plain.bytes)
                return "outputs differ for head width " + std::to_string(head) + " and " + std::to_string(chunks) + " chunks";
        }
    }
    return "";
}

static const Case CASES[] = {
    {"zero", case_zero},
    {"attn_prepq", case_attn_prepq},
    {"attn_combine_pair", case_attn_combine_pair},
    {"add_norm", [](Glue& g) { return case_add_norm(g, false, Ref::Centred); }},
    {"add_norm_plain", [](Glue& g) { return case_add_norm(g, true, Ref::Plain); }},
    // the check itself: the kernel compared with a reference that has a known error must fail, or the comparison is blind
    // to that error (the other weight form; the plain form with one rounding dropped; the unrounded sum normalised)
    {"check_is_sharp", [](Glue& g) {
         const struct { bool plain; Ref ref; const char* what; } wrong[] = {
             {false, Ref::Plain, "the two weight forms"},
             {true, Ref::PlainOneRounding, "the plain form without its first rounding"},
             {false, Ref::CentredUnroundedSum, "a norm of the unrounded sum"},
         };
         for (const auto& w : wrong) {
             std::string e = case_add_norm(g, w.plain, w.ref);
             if (e.find("y differs") != 0)
                 return std::string("the add_norm check did not tell apart ") + w.what + " (" + (e.empty() ? "passed" : e) + ")";
         }
         return std::string();
     }},
};

}  // namespace gsim

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <kernel dir> [case...]\n", argv[0]); return 2; }
    const std::string kdir = argv[1];
    // the glue reads each kernel's ELF from its variable, as the engine sets them (gaudium/src/kernels.rs)
    const char* elfs[][2] = {{"GAUDIUM_ZERO_ELF", "zero_gaudi2.o"}, {"GAUDIUM_ANORM_ELF", "add_norm_gaudi2.o"},
                             {"GAUDIUM_ANORMP_ELF", "add_normp_gaudi2.o"},
                             {"GAUDIUM_APREP_ELF", "attn_prep_gaudi2.o"}, {"GAUDIUM_APREPQ_ELF", "attn_prepq_gaudi2.o"},
                             {"GAUDIUM_AQS16_ELF", "attn_qs16_gaudi2.o"},
                             {"GAUDIUM_ACOMB_ELF", "attn_combine_gaudi2.o"}, {"GAUDIUM_ACOMBX_ELF", "attn_combinex_gaudi2.o"},
                             {"GAUDIUM_ACOMB_PAIR_ELF", "attn_combine_pair_gaudi2.o"},
                             {"GAUDIUM_A128COMB_ELF", "attn128_combine_gaudi2.o"}, {"GAUDIUM_A128COMBX_ELF", "attn128_combinex_gaudi2.o"},
                             {"GAUDIUM_A128COMB_PAIR_ELF", "attn128_combine_pair_gaudi2.o"}};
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
        gsim::g_note.clear();
        std::string e = c.run(glue);
        if (e.empty())
            printf("%-16s pass (%u simulated cycles%s%s)\n", c.name, gsim::g_cycles, gsim::g_note.empty() ? "" : "; ",
                   gsim::g_note.c_str());
        else printf("%-16s FAIL: %s\n", c.name, e.c_str());
        failed += !e.empty();
    }
    printf("sim_check: %d of %d cases passed\n", ran - failed, ran);
    return failed || !ran ? 1 : 0;
}
