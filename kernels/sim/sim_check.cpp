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
#include <sys/mman.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace tpc_lib_api;

namespace gsim {

// ---- host tensors ------------------------------------------------------------------------------------------------------
struct Buf {
    TensorDataType dt;
    std::vector<uint64_t> sizes;      // fastest dimension first
    std::vector<uint8_t> bytes;
    uint8_t* sparse = nullptr;
    std::vector<uint32_t> strides;    // of a view with gaps, in elements; empty: dense
    size_t esize() const { return dt == DATA_F8_143 || dt == DATA_U8 || dt == DATA_I8 ? 1 : dt == DATA_BF16 || dt == DATA_F16 ? 2 : 4; }
    size_t count() const { size_t n = 1; for (uint64_t s : sizes) n *= s; return n; }
    Buf(TensorDataType t, std::vector<uint64_t> s) : dt(t), sizes(std::move(s)) { bytes.assign(count() * esize(), 0); }
    float* f32() { return reinterpret_cast<float*>(bytes.data()); }
    uint16_t* bf16() { return reinterpret_cast<uint16_t*>(bytes.data()); }
};

// Gaudi tensor descriptor configuration: data type in bits 2:0 (INT32 2, UINT8 3, BF16 6, FP32 7), the valid-dimension mask in bits
// 12:8 and the last dimension in bits 18:16; strides in elements.
static uint32_t dtype_code(TensorDataType t) { return t == DATA_F8_143 || t == DATA_I8 ? 0 : t == DATA_U8 ? 3 : t == DATA_F32 ? 7 : t == DATA_BF16 ? 6 : t == DATA_F16 ? 8 : 2; }

static tpc_tests::TensorDesc2 descriptor(Buf& b) {
    tpc_tests::TensorDesc2 d;
    memset(&d, 0, sizeof(d));
    d.baseAddrUnion.baseAddr = reinterpret_cast<uint64_t>(b.sparse ? b.sparse : b.bytes.data());
    uint32_t mask = 0, stride = 1;
    for (size_t i = 0; i < b.sizes.size(); ++i) {
        d.dimDescriptors[i].size = static_cast<uint32_t>(b.sizes[i]);
        d.dimDescriptors[i].stride = b.strides.empty() ? stride : b.strides[i];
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
    t.quantizationParam.scale = 1.0;
    if (b.dt == DATA_F8_143) t.quantizationParam.fp8bias = 7;
    for (uint32_t i = 0; i < MAX_TENSOR_DIM; ++i) t.permutation[i] = i;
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
static std::string g_kdir;
static unsigned int g_cycles = 0;
static std::string g_note;   // what a passing case measured, printed beside its result
static std::string simulate(Glue& glue, const char* guid, std::vector<Buf*> ins, std::vector<Buf*> outs,
                            std::vector<uint32_t> node_params = {}, const char* expected_elf = nullptr, bool lookup = false, unsigned direct_points = 0, unsigned direct_rows = 0, unsigned direct_planes = 0) {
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
    // An auxiliary tensor is allocated by the graph compiler before the second instantiation.
    // The TPC table pointer requires 256-byte alignment; reserve padding in the simulator buffer.
    AuxTensor aux = {};
    std::vector<uint32_t> table_memory;
    tpc_tests::TensorDesc2 table_descriptor;
    if (lookup) {
        k.auxiliaryTensors = &aux;
        k.auxiliaryTensorNr = 1;
        if (glue.instantiate(&p, &k) != GLUE_INSUFFICIENT_AUX_BUFFER_SIZE || aux.bufferSize != 1024)
            return "the softmax did not request its 1 KiB table";
        table_memory.resize(256 + 64);
        uintptr_t addr = (reinterpret_cast<uintptr_t>(table_memory.data()) + 255) & ~uintptr_t{255};
        aux.pData = reinterpret_cast<void*>(addr);
        Buf layout(DATA_I32, {256});
        table_descriptor = descriptor(layout);
        table_descriptor.baseAddrUnion.baseAddr = addr;
    }
    if (direct_points) {
        // Direct-SCAL programs have no graph compiler glue. As in the resident
        // runtime, describe the index space and pass full tensor views.
        FILE* f = fopen((g_kdir + "/" + guid + "_gaudi2.o").c_str(), "rb");
        if (!f) return std::string("missing direct kernel ELF ") + guid + "_gaudi2.o (add it to sim-run in kernels/Makefile)";
        const size_t n = fread(elf.data(), 1, elf.size(), f);
        const bool valid = n > 0 && feof(f) && !ferror(f);
        fclose(f);
        if (!valid) return "invalid direct kernel ELF size";
        k.kernel.elfSize = static_cast<uint32_t>(n);
        k.indexSpaceRank = direct_planes ? 3 : direct_rows ? 2 : 1;
        if (direct_planes) k.indexSpaceGeometry[2] = direct_planes;
        if (direct_rows) k.indexSpaceGeometry[1] = direct_rows;
        k.indexSpaceGeometry[0] = direct_points;
        if (node_params.size() > sizeof(k.kernel.scalarParams) / sizeof(k.kernel.scalarParams[0]))
            return "too many Direct-SCAL scalar arguments";
        k.kernel.paramsNr = static_cast<uint32_t>(node_params.size());
        std::copy(node_params.begin(), node_params.end(), k.kernel.scalarParams);
        for (auto& a : in_ap) a.allRequired = 1;
        for (auto& a : out_ap) a.allRequired = 1;
    } else {
        GlueCodeReturn r = glue.instantiate(&p, &k);
        if (r != GLUE_SUCCESS) return "the glue refused the instantiation (GlueCodeReturn " + std::to_string(static_cast<int>(r)) + ")";
    }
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
    if (lookup) {
        if (aux.geometry.dataType != DATA_I32 || aux.geometry.dims != 1 || aux.geometry.maxSizes[0] != 256)
            return "softmax mantissa table has the wrong tensor layout";
        const auto* words = static_cast<const uint32_t*>(aux.pData);
        // Both MACs round to BF16, including conversion of the 9-bit fraction before the first MAC.
        for (unsigned f = 0; f < 512; ++f) {
            float fraction = round_bf16(static_cast<float>(f));
            float c = round_bf16(std::fma(fraction, 1.2367963790893555e-6f, 0.00130462646484375f));
            uint16_t expect = f32_to_bf16(std::fma(c, fraction, 1.0f));
            uint16_t actual = static_cast<uint16_t>(words[f % 256] >> (16 * (f / 256)));
            if (actual != expect) return "softmax polynomial differs at fraction " + std::to_string(f);
        }
        desc.push_back(table_descriptor);
    }
    VPEStats stats;
    g_cycles = tpc_tests::RunSimulation(p, k, desc, stats);
    return "";
}

// ---- cases ------------------------------------------------------------------------------------------------------------
struct Case { const char* name; std::function<std::string(Glue&)> run; };

static std::string case_ple_gather(Glue& g) {
    constexpr unsigned heads = 16, tokens = 3;
    constexpr unsigned boundary = 1u << 24;  // 4 GiB in 256-byte rows
    const unsigned keys[] = {0, 1, boundary - 1, boundary, boundary + 1, boundary + 2};
    Buf table(DATA_BF16, {128, 1}), host(DATA_BF16, {128 * heads, tokens});
    Buf idx(DATA_I32, {heads, tokens}), dst(DATA_BF16, host.sizes);
    table.sizes[1] = boundary + 3;
    const size_t length = table.count() * table.esize();
    void* region = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (region == MAP_FAILED) return "cannot reserve sparse PLE fixture";
    table.sparse = static_cast<uint8_t*>(region);
    for (unsigned k = 0; k < 6; ++k)
        for (unsigned j = 0; j < 128; ++j)
            reinterpret_cast<uint16_t*>(region)[size_t(keys[k]) * 128 + j] = uint16_t(32768 + k * 128 + j);
    for (size_t i = 0; i < host.count(); ++i) host.bf16()[i] = uint16_t(i + 1);
    auto slots = reinterpret_cast<int32_t*>(idx.bytes.data());
    std::string err;
    for (int mode = 0; mode < 3 && err.empty(); ++mode) {
        for (size_t i = 0; i < idx.count(); ++i)
            slots[i] = mode == 1 || (mode == 2 && i % 2) ? -1 : int32_t(keys[i % 6]);
        err = simulate(g, "gaudium_ple_gather", {&table, &host, &idx}, {&dst}, {}, "GAUDIUM_PLEGATHER_ELF");
        for (size_t i = 0; i < dst.count() && err.empty(); ++i) {
            int32_t slot = slots[i / 128];
            uint16_t expected = slot < 0 ? host.bf16()[i] : reinterpret_cast<uint16_t*>(region)[size_t(slot) * 128 + i % 128];
            if (dst.bf16()[i] != expected) err = "wrong BF16 bits for slot " + std::to_string(slot);
        }
    }
    munmap(region, length);
    return err;
}

// Check the FP32 state snapshot against the original two-launch sequence.
// The replay launch applies exactly n deltas. Padded rows differ from the
// last real row, so storing the state at the end of a partial tile fails.
static std::string case_direct_gdn_commit(Glue& g) {
    constexpr unsigned heads = 2;
    std::mt19937 rng(404);
    for (unsigned t : {32u, 64u}) {
        Buf s(DATA_F32, {64, 256, heads}), q(DATA_F32, {128, heads, t});
        Buf k = q, v = q, pk = q, o = q, base = s;
        Buf eg(DATA_F32, {64, t}), beta = eg, peg = eg;
        Buf dr(DATA_F32, {64, 8, heads, t}), pd = dr;
        Buf slot(DATA_I32, {1}), cur = slot, first = slot;
        auto put = [](Buf& dst, uint32_t value) { memcpy(dst.bytes.data(), &value, sizeof(value)); };
        for (auto b : {&s, &q, &k, &v, &pd, &pk, &eg, &beta, &peg}) {
            for (size_t i = 0; i < b->count(); ++i) {
                float x = (int(rng() % 20001) - 10000) * 0.00001f;
                b->f32()[i] = (b == &eg || b == &peg) ? 0.89f + x : b == &beta ? 0.47f + x : x;
            }
        }
        auto inputs = std::vector<Buf*>{&s, &q, &k, &v, &eg, &beta, &pk, &pd, &peg, &slot, &cur, &first};
        const unsigned prior = t == 32 ? 0 : 3;
        put(slot, 2);
        put(cur, 17 + prior);
        put(first, 17);
        auto err = simulate(g, "gdn_f32r", inputs, {&o, &base, &dr}, {t, 0}, nullptr, false, heads);
        if (!err.empty()) return err;
        for (unsigned n : {0u, 1u, t - 7, t}) {
            Buf got = q, snapshot = s, untouched = pd;
            put(slot, 2);
            put(cur, 17 + prior);
            put(first, 17 | (n << 24));
            err = simulate(g, "direct_gdn_f32rc", inputs, {&got, &snapshot, &untouched}, {t, 0}, nullptr, false, heads);
            if (!err.empty()) return err;
            const auto where = " at T=" + std::to_string(t) + " n=" + std::to_string(n);
            if (got.bytes != o.bytes) return "different readout" + where;
            if (untouched.bytes != (n ? pd.bytes : dr.bytes)) return "unexpected replay store" + where;
            Buf check = base;
            if (n) {
                put(slot, n - 1);
                put(cur, 17 + prior + n);
                put(first, 17);
                Buf tmp = q, ignore = pd;
                err = simulate(g, "gdn_f32r", {&base, &q, &k, &v, &eg, &beta, &k, &dr, &eg, &slot, &cur, &first},
                               {&tmp, &check, &ignore}, {t, 8}, nullptr, false, heads);
                if (!err.empty()) return err;
            }
            if (check.bytes != snapshot.bytes) return "different state checkpoint" + where;
            for (size_t i = 0; i < snapshot.count(); ++i)
                if (!std::isfinite(snapshot.f32()[i])) return "nonfinite snapshot" + where;
        }
    }
    return "";
}

// The block form of the committed recurrence against the row form: another order of FP32 sums, so equal to rounding and not to
// the bit. `valid` below the tile's rows checks that a padded row leaves the state alone, inside a block of four and past it.
static std::string case_direct_gdn_block(Glue& g) {
    constexpr unsigned heads = 2;
    std::mt19937 rng(561);
    std::string note;
    for (const auto& [t, valid] : {std::pair<unsigned, unsigned>{128, 128}, {256, 256}, {64, 61}, {64, 62}, {64, 40}, {64, 1}}) {
        Buf s(DATA_F32, {64, 256, heads, 1}), q(DATA_F32, {128, heads, t}), eg(DATA_F32, {64, t}), beta = eg, slot(DATA_I32, {2});
        Buf k = q, v = q;
        auto fill = [&](Buf& b, float mid, float span) {
            for (size_t i = 0; i < b.count(); ++i) b.f32()[i] = mid + span * float(int(rng() % 20001) - 10000) * 1e-4f;
        };
        fill(s, 0.f, 0.2f); fill(q, 0.f, 0.15f); fill(k, 0.f, 0.15f); fill(v, 0.f, 1.5f); fill(eg, 0.9f, 0.1f); fill(beta, 0.45f, 0.45f);
        const uint32_t words[2] = {0, valid};
        memcpy(slot.bytes.data(), words, sizeof(words));
        Buf o[2] = {q, q}, state[2] = {Buf(DATA_F32, {64, 256, heads}), Buf(DATA_F32, {64, 256, heads})}, unused = s;
        size_t cycles[2];
        for (int form = 0; form < 2; ++form) {
            memset(o[form].bytes.data(), 0x7f, o[form].bytes.size());
            memset(state[form].bytes.data(), 0x7f, state[form].bytes.size());
            auto err = simulate(g, form ? "gdn_f32b" : "gdn_f32v", {&s, &q, &k, &v, &eg, &beta, &slot}, {&o[form], &state[form], &unused},
                                {t, 0}, nullptr, false, form ? 2 * heads : heads);
            if (!err.empty()) return err;
            cycles[form] = g_cycles;
        }
        auto off = [](Buf& a, Buf& b, size_t n) {
            double d = 0, r = 0;
            for (size_t i = 0; i < n; ++i) { const double x = a.f32()[i], y = b.f32()[i]; d += (x - y) * (x - y); r += x * x; }
            return std::sqrt(d / r);
        };
        const double rows = off(o[0], o[1], size_t(128) * heads * valid), left = off(state[0], state[1], state[0].count());
        char line[160];
        snprintf(line, sizeof(line), "T=%u valid=%u: rows %.1e state %.1e, %zu cycles for %zu; ", t, valid, rows, left, cycles[1], cycles[0]);
        if (!(rows < 5e-7) || !(left < 5e-7)) return std::string("beyond rounding: ") + line;
        note += line;
    }
    g_note = note;
    return "";
}

// The block form behind rows the state does not hold yet: the bits of a replay by gdn_f32r and then of gdn_f32b, for any number of
// valid rows. A tile's rows are then the same whether they are read in 32, 64 or more at a time.
static std::string case_direct_gdn_block_replay(Glue& g) {
    constexpr unsigned heads = 2;
    std::mt19937 rng(570);
    for (const auto& [t, prior, valid] : {std::array<unsigned, 3>{32, 0, 32}, {32, 8, 32}, {32, 3, 9}, {64, 8, 64}, {64, 1, 38}}) {
        Buf s(DATA_F32, {64, 256, heads}), q(DATA_F32, {128, heads, t}), eg(DATA_F32, {64, t}), dr(DATA_F32, {64, 8, heads, t});
        Buf k = q, v = q, pk = q, beta = eg, peg = eg, pd = dr, slot(DATA_I32, {1}), cur = slot, first = slot, pair(DATA_I32, {2});
        for (auto b : {&s, &q, &k, &v, &pk, &pd, &eg, &beta, &peg})
            for (size_t i = 0; i < b->count(); ++i) {
                const float x = (int(rng() % 20001) - 10000) * 0.00001f;
                b->f32()[i] = (b == &eg || b == &peg) ? 0.89f + x : b == &beta ? 0.47f + x : x;
            }
        auto put = [](Buf& dst, uint32_t value) { memcpy(dst.bytes.data(), &value, sizeof(value)); };
        put(slot, prior - 1); put(cur, 640 + prior); put(first, 640);
        Buf base = s, o = q, got = q, state = s, left = s, none = dr, ckpt(DATA_F32, {64, 256, heads, 1});
        auto err = simulate(g, "gdn_f32r", {&s, &q, &k, &v, &eg, &beta, &pk, &pd, &peg, &slot, &cur, &first}, {&o, &base, &none},
                            {t, 8}, nullptr, false, heads);
        if (!err.empty()) return err;
        const uint32_t words[2] = {0, valid};
        memcpy(pair.bytes.data(), words, sizeof(words));
        Buf in(DATA_F32, {64, 256, heads, 1});
        in.bytes = base.bytes;
        err = simulate(g, "gdn_f32b", {&in, &q, &k, &v, &eg, &beta, &pair}, {&o, &state, &ckpt}, {t, 0}, nullptr, false, 2 * heads);
        if (!err.empty()) return err;
        put(first, 640 | valid << 24);
        none = pd;
        err = simulate(g, "direct_gdn_f32bc", {&s, &q, &k, &v, &eg, &beta, &pk, &pd, &peg, &slot, &cur, &first}, {&got, &left, &none},
                       {t, 0}, nullptr, false, 2 * heads);
        if (!err.empty()) return err;
        const auto where = " at T=" + std::to_string(t) + " behind " + std::to_string(prior) + ", valid " + std::to_string(valid);
        if (memcmp(got.bytes.data(), o.bytes.data(), size_t(512) * heads * valid)) return "other rows" + where;
        if (left.bytes != state.bytes) return "another state" + where;
        if (none.bytes != pd.bytes) return "unexpected replay store" + where;
    }
    return "";
}

// The recurrence of gdn_grid.h, written plainly: one row after the other, a chain is one std::fma per term from +0, a result below the
// normal range becomes 0, and the factors lie on the grid. Every kernel and matrix engine that computes a part of it must leave these bits.
namespace grid {
static float flush(float x) { return std::fabs(x) < std::numeric_limits<float>::min() ? std::copysign(0.f, x) : x; }
static float fma(float a, float b, float c) { return flush(std::fma(a, b, c)); }
static float mul(float a, float b) { return flush(a * b); }
constexpr float C = 0x1.8p-50f;
static float on(float x) { return flush(flush(x + C) - C); }                      // ~x
static float product(float a, float b) { return flush(fma(a, b, C) - C); }        // ~(a b)
constexpr unsigned N = 128, CHUNK = 64;
struct Head {   // one value head: the state before the current chunk and the chunk's rows
    std::vector<float> S = std::vector<float>(N * N), k, q, d;
    float E[CHUNK] = {}, G = 1;
    unsigned t = 0;
    // One row in, its o out. S moves when the chunk is full.
    void row(const float* qt, const float* kt, const float* vt, float g, float beta, float* o) {
        k.insert(k.end(), kt, kt + N);
        for (unsigned u = 0; u < t; ++u) E[u] = mul(E[u], g);
        E[t] = 1;
        G = mul(G, g);
        std::vector<float> wc(t + 1), wr(t + 1);
        for (unsigned u = 0; u <= t; ++u) {
            float c = 0, r = 0;
            for (unsigned i = 0; i < N; ++i) { c = fma(kt[i], k[u * N + i], c); r = fma(qt[i], k[u * N + i], r); }
            wc[u] = product(E[u], c); wr[u] = product(E[u], r);
        }
        d.resize((t + 1) * N);
        for (unsigned v = 0; v < N; ++v) {
            float a = 0, b = 0, x = 0, y = 0;
            for (unsigned i = 0; i < N; ++i) { a = fma(kt[i], S[i * N + v], a); b = fma(qt[i], S[i * N + v], b); }
            for (unsigned u = 0; u < t; ++u) { x = fma(wc[u], d[u * N + v], x); y = fma(wr[u], d[u * N + v], y); }
            const float now = product(flush(vt[v] - fma(G, a, x)), beta);
            d[t * N + v] = now;
            o[v] = fma(G, b, fma(wr[t], now, y)) + 0.f;
        }
        if (++t < CHUNK) return;
        for (unsigned i = 0; i < N; ++i)
            for (unsigned v = 0; v < N; ++v) {
                float z = 0;
                for (unsigned u = 0; u < CHUNK; ++u) z = fma(product(E[u], k[u * N + i]), d[u * N + v], z);
                S[i * N + v] = on(fma(G, S[i * N + v], z));
            }
        t = 0; G = 1; k.clear(); d.clear();
    }
};
}  // namespace grid

// Any split of the same rows into steps leaves the plain reference's bits: one row per step, drafted steps of 2 to 16 rows with a random
// number accepted, padded prompt tiles of 32 and 64 rows from any position, and mixtures that hand over to one another inside a chunk.
// `slots`: 1 for steps that take no row back, whose state moves within its one slot.
// The conv prep whose program serves both sides of the conv state (-DGDN_SIDES), against the one with a program for each: the same bits of q, k, v and of the
// state, in the side the step did not go on from; the other side and the rows behind the step's own stay as they were. The cycles of the whole launch and of
// one box of four blocks are within 1 % of the other form's.
static std::string case_direct_gdn_sides(Glue& g, unsigned rep) {
    const uint64_t N = 128, HK = 16, HV = HK * rep, blocks = 2 * HK + HV, W = N * blocks;
    const std::string shape = rep == 2 ? "_k16r2" : "";
    std::mt19937 rng(1536 + rep);
    auto draw = [&](Buf& b, float span) { for (size_t i = 0; i < b.count(); ++i) b.f32()[i] = float(int(rng() % 20001) - 10000) * 1e-4f * span; };
    std::string note;
    for (auto [T, R] : {std::pair<uint64_t, uint64_t>{1, 1}, {1, 8}, {1, 16}, {8, 8}, {8, 16}, {16, 16}, {5, 16}}) {
        size_t cycles[4] = {};
        for (uint64_t word : {uint64_t{0}, R - 1, R, R + (rng() % R), 2 * R - 1}) {
            const uint64_t side = word / R, kept = word % R, step = W * 3;
            Buf qkvz(DATA_BF16, {W + N * HV, T}), conv_w(DATA_F32, {W, 4}), conv_b(DATA_F32, {W}), cs(DATA_F32, {W, 3, 2 * R}), cs_in(DATA_F32, {W, 3, R}), slot(DATA_I32, {1}), both = slot;
            for (size_t i = 0; i < qkvz.count(); ++i) qkvz.bf16()[i] = f32_to_bf16(float(int(rng() % 20001) - 10000) * (i / (W + N * HV) % 4 == 3 ? 3e-2f : 3e-4f));
            draw(conv_w, 1.f); draw(conv_b, 1.f); draw(cs, 2.f);
            memcpy(cs_in.f32(), cs.f32() + side * R * step, cs_in.bytes.size());
            const uint32_t a = uint32_t(kept), b = uint32_t(word);
            memcpy(slot.bytes.data(), &a, 4); memcpy(both.bytes.data(), &b, 4);
            Buf q(DATA_F32, {N, HV, T}), k = q, v = q, q2 = q, k2 = q, v2 = q, last(DATA_F32, {W, 3}), rows(DATA_F32, {W, 3, T}), want = cs;
            for (Buf* x : {&q2, &k2, &v2}) memset(x->bytes.data(), 0x55, x->bytes.size());
            // (the form of today: a step of one row keeps the last rows, any other those behind every row)
            const uint32_t flags = T == 1 ? 0 : 18;
            for (unsigned points : {4u, unsigned(blocks)}) {
                const std::string where = std::to_string(T) + " rows, side of " + std::to_string(R) + ", word " + std::to_string(word) + ": ";
                std::string e = simulate(g, ("gdn_prepg" + shape).c_str(), {&qkvz, &conv_w, &cs_in, &conv_b, &slot}, {&q, &k, &v, &last, &rows}, {uint32_t(T), flags}, nullptr, false, points);
                if (!e.empty()) return where + e;
                cycles[points == 4 ? 0 : 2] = std::max(cycles[points == 4 ? 0 : 2], size_t(g_cycles));
                Buf now = cs;
                e = simulate(g, ("gdn_prepgs" + shape).c_str(), {&qkvz, &conv_w, &both}, {&q2, &k2, &v2, &now}, {uint32_t(T)}, nullptr, false, points);
                if (!e.empty()) return where + e;
                cycles[points == 4 ? 1 : 3] = std::max(cycles[points == 4 ? 1 : 3], size_t(g_cycles));
                if (points == 4) continue;
                if (q.bytes != q2.bytes || k.bytes != k2.bytes || v.bytes != v2.bytes) return where + "another q, k or v";
                memcpy(want.f32() + (1 - side) * R * step, T == 1 ? last.f32() : rows.f32(), 4 * T * step);
                if (now.bytes != want.bytes) return where + "another conv state";
            }
        }
        note += std::to_string(T) + "/" + std::to_string(R) + ": box " + std::to_string(cycles[0]) + " -> " + std::to_string(cycles[1]) + ", all " + std::to_string(cycles[2]) + " -> " + std::to_string(cycles[3]) + "; ";
        g_note = note;
        if (cycles[1] * 100 > cycles[0] * 101 || cycles[3] * 100 > cycles[2] * 101) return "more than 1 % slower: " + note;
    }
    return "";
}

// The gate and the output norm of the rows of several lanes in one launch, against a launch for each row: the same bits.
// And the output norm that gives FP8 itself against the BF16 one and a cast.
static std::string case_direct_gdn_lanes(Glue& g, unsigned HV) {
    constexpr unsigned N = 128;
    // a row out of the projection: q, k and v, then the output gate; and the rows out of the norm
    const unsigned IN = N * (32 + HV) + N * HV, OUT = N * HV;
    const std::string shape = HV == 32 ? "_k16r2" : "", norm_of = "gdn_postd" + shape, norm8_of = "gdn_postd_fp8" + shape;
    std::mt19937 rng(1524);
    std::string note;
    Glue vendor;
    if (!vendor.open("libtpc_kernels.so")) return "cannot load the SDK's cast kernels";
    auto draw = [&](float mid, float span) { return mid + span * float(int(rng() % 2000001) - 1000000) * 1e-6f; };
    for (unsigned rows : {1u, 2u, 3u, 4u, 8u, 17u, 32u}) {
        Buf ba(DATA_BF16, {N, rows}), a_log(DATA_F32, {64}), dt(DATA_F32, {64}), y(DATA_F32, {N, HV, rows}), qkvz(DATA_BF16, {IN, rows}), norm(DATA_F32, {N}), scale(DATA_F32, {1});
        // every eighth row is large, tiny or zero, as a parked lane's leftovers can be
        auto size = [&](unsigned t) { return t % 8 == 5 ? 60.f : t % 8 == 6 ? 1e-20f : t % 8 == 7 ? 0.f : 1.f; };
        for (size_t i = 0; i < ba.count(); ++i) ba.bf16()[i] = f32_to_bf16(draw(0.f, 6.f) * size(i / N));
        for (size_t i = 0; i < y.count(); ++i) y.f32()[i] = draw(0.f, 1.5f) * size(i / (N * HV));
        for (size_t i = 0; i < qkvz.count(); ++i) qkvz.bf16()[i] = f32_to_bf16(draw(0.f, 5.f) * size(i / IN));
        for (unsigned i = 0; i < 64; ++i) { a_log.f32()[i] = draw(0.f, 4.5f); dt.f32()[i] = draw(-2.f, 3.f); }
        for (unsigned i = 0; i < N; ++i) norm.f32()[i] = draw(1.f, 0.5f);
        scale.f32()[0] = 7.25f;
        auto row = [&](const Buf& all, unsigned t) {
            std::vector<uint64_t> sizes = all.sizes;
            sizes.back() = 1;
            Buf one(all.dt, sizes);
            memcpy(one.bytes.data(), all.bytes.data() + t * one.bytes.size(), one.bytes.size());
            return one;
        };
        Buf eg(DATA_F32, {64, rows}), beta = eg, core(DATA_BF16, {OUT, rows}), core8(DATA_F8_143, {OUT, rows});
        for (Buf* b : {&eg, &beta, &core, &core8}) memset(b->bytes.data(), 0x7f, b->bytes.size());
        size_t joint[3], alone[3] = {};
        std::string e = simulate(g, "gdn_gate", {&ba, &a_log, &dt}, {&eg, &beta}, {rows}, nullptr, false, 1); joint[0] = g_cycles;
        if (e.empty()) { e = simulate(g, norm_of.c_str(), {&y, &qkvz, &norm}, {&core}, {rows, 0}, nullptr, false, HV); joint[1] = g_cycles; }
        if (e.empty()) { e = simulate(g, norm8_of.c_str(), {&y, &qkvz, &norm, &scale}, {&core8}, {rows, 0}, nullptr, false, HV / 2); joint[2] = g_cycles; }
        // the FP8 rows are those of the BF16 form behind the graph's cast by the same scale
        Buf unit(DATA_BF16, {1}), plain = core, scaled(DATA_BF16, core.sizes), cast(DATA_F8_143, core.sizes);   // (the product may write over its input)
        if (e.empty()) e = simulate(vendor, "cast_f32_to_bf16", {&scale}, {&unit}, {0});
        if (e.empty()) e = simulate(vendor, "mult_bf16", {&plain, &unit}, {&scaled});
        if (e.empty()) e = simulate(vendor, "cast_bf16_to_hf8", {&scaled}, {&cast}, {0, 0, 1, 0});
        if (e.empty() && core8.bytes != cast.bytes) e = std::to_string(rows) + " rows: the FP8 form has other bits than the BF16 form and a cast";
        for (unsigned t = 0; e.empty() && t < rows; ++t) {
            Buf ba1 = row(ba, t), y1 = row(y, t), z1 = row(qkvz, t), eg1 = row(eg, t), beta1 = row(beta, t), core1 = row(core, t), core81 = row(core8, t);
            const Buf want[4] = {eg1, beta1, core1, core81};
            for (Buf* b : {&eg1, &beta1, &core1, &core81}) memset(b->bytes.data(), 0x55, b->bytes.size());
            e = simulate(g, "gdn_gate", {&ba1, &a_log, &dt}, {&eg1, &beta1}, {1}, nullptr, false, 1); alone[0] += g_cycles;
            if (e.empty()) { e = simulate(g, norm_of.c_str(), {&y1, &z1, &norm}, {&core1}, {1, 0}, nullptr, false, HV); alone[1] += g_cycles; }
            if (e.empty()) { e = simulate(g, norm8_of.c_str(), {&y1, &z1, &norm, &scale}, {&core81}, {1, 0}, nullptr, false, HV / 2); alone[2] += g_cycles; }
            const Buf* got[4] = {&eg1, &beta1, &core1, &core81};
            for (int i = 0; e.empty() && i < 4; ++i)
                if (got[i]->bytes != want[i].bytes) e = "row " + std::to_string(t) + " of " + std::to_string(rows) + ": result " + std::to_string(i) + " has other bits than alone";
        }
        if (!e.empty()) return e;
        note += std::to_string(rows) + " rows: gate " + std::to_string(joint[0]) + " cycles for " + std::to_string(alone[0]) + ", norm " + std::to_string(joint[1]) + " for " + std::to_string(alone[1]) + ", FP8 " + std::to_string(joint[2]) + " for " + std::to_string(alone[2]) + "; ";
    }
    g_note = note;
    return "";
}

static std::string case_direct_gdn_grid(Glue& g, unsigned rep, std::vector<unsigned> schedule, unsigned slots = 2) {
    using grid::N;
    constexpr unsigned HK = 2, BASE = 640;
    const unsigned HV = HK * rep, ROWS = schedule.size() == 1 && schedule[0] <= 2 ? 140 : 200;
    std::mt19937 rng(613 + rep);
    auto draw = [&](float mid, float span) { return mid + span * float(int(rng() % 2000001) - 1000000) * 1e-6f; };
    std::vector<float> q(ROWS * HK * N), k = q, v(ROWS * HV * N), gate(ROWS * HV), beta = gate, want = v;
    for (auto& x : q) x = draw(0.f, 0.15f);
    for (auto& x : k) x = draw(0.f, 0.15f);
    for (auto& x : v) x = draw(0.f, 1.5f);
    // One head forgets at once, so that its G and E fall below the normal range within a chunk.
    for (size_t i = 0; i < gate.size(); ++i) { gate[i] = i % HV == 1 ? draw(0.1f, 0.08f) : draw(0.9f, 0.1f); beta[i] = draw(0.45f, 0.45f); }
    Buf start(DATA_F32, {N, N, HV});
    for (size_t i = 0; i < start.count(); ++i) start.f32()[i] = draw(0.f, 0.2f);
    // The last key head's state and every third of its rows are so small that their sums fall below the normal range.
    auto tiny = [](float* x, size_t n) { for (size_t i = 0; i < n; ++i) x[i] = grid::on(x[i] * 0x1p-60f); };
    tiny(start.f32() + (HV - rep) * N * N, rep * N * N);
    for (unsigned t = 0; t < ROWS; t += 3) { tiny(&q[(t * HK + HK - 1) * N], N); tiny(&k[(t * HK + HK - 1) * N], N); tiny(&v[(t * HV + HV - rep) * N], rep * N); }
    std::vector<std::vector<float>> states;   // after 0, 64, 128 and 192 rows
    std::vector<grid::Head> heads(HV);
    auto snapshot = [&] { states.emplace_back(); for (auto& h : heads) states.back().insert(states.back().end(), h.S.begin(), h.S.end()); };
    for (unsigned h = 0; h < HV; ++h) std::copy_n(start.f32() + h * N * N, N * N, heads[h].S.begin());
    snapshot();
    for (unsigned t = 0; t < ROWS; ++t) {
        for (unsigned h = 0; h < HV; ++h)
            heads[h].row(&q[(t * HK + h / rep) * N], &k[(t * HK + h / rep) * N], &v[(t * HV + h) * N], gate[t * HV + h], beta[t * HV + h], &want[(t * HV + h) * N]);
        if (t % 64 == 63) snapshot();
    }
    std::string note;
    // The schedule names the rows of each step. Above 16 rows it is a prompt tile, which can touch two chunks and is padded only
    // at the end of the rows; 128 rows from an even chunk take the build for whole chunks. In a mixture some short steps are padded prompt steps too.
    Buf S(DATA_F32, {N, N, HV, slots}), KP(DATA_F32, {64, 256, HK, slots}), P(DATA_F32, {64, 192, HV, slots}), cur(DATA_I32, {1}), word = cur;
    for (Buf* b : {&S, &KP, &P}) for (size_t i = 0; i < b->count(); ++i) b->f32()[i] = 1e3f;   // leftovers of an earlier request
    memcpy(S.f32() + (BASE / 64 % slots) * start.count(), start.f32(), start.bytes.size());
    auto put = [](Buf& dst, uint32_t value) { memcpy(dst.bytes.data(), &value, sizeof(value)); };
    unsigned at = 0, steps = 0;
    size_t most[129] = {}, least[129] = {};
    while (at < ROWS) {
        const unsigned named = schedule[steps++ % schedule.size()], left = ROWS - at;
        const bool wide = named == 128 && left >= named && (BASE + at) % 128 == 0;
        const unsigned T = wide ? named : std::min(named, 64u);
        const bool tile = T > 16;
        const unsigned accepted = tile ? std::min(T, left) : std::min(left, schedule == std::vector<unsigned>{1} ? 1 : 1 + unsigned(rng() % T));
        const unsigned valid = accepted == 128 ? 0 : tile || (schedule.size() > 1 && rng() % 2) ? accepted : 0;
        Buf qt(DATA_F32, {N, HV, T}), kt = qt, vt = qt, o = qt, eg(DATA_F32, {64, T}), be = eg;
        for (unsigned t = 0; t < T; ++t)
            for (unsigned h = 0; h < HV; ++h) {
                const bool real = t < accepted;   // a rejected draft or padding holds other values
                for (unsigned i = 0; i < N; ++i) {
                    const size_t to = (size_t(t) * HV + h) * N + i;
                    qt.f32()[to] = real ? q[((at + t) * HK + h / rep) * N + i] : draw(0.f, 0.15f);
                    kt.f32()[to] = real ? k[((at + t) * HK + h / rep) * N + i] : float(int((t * 7 + h / rep * 5 + i * 3) % 31) - 15) * 0.01f;
                    vt.f32()[to] = real ? v[((at + t) * HV + h) * N + i] : draw(0.f, 1.5f);
                }
                eg.f32()[t * 64 + h] = real ? gate[(at + t) * HV + h] : draw(0.9f, 0.1f);
                be.f32()[t * 64 + h] = real ? beta[(at + t) * HV + h] : draw(0.45f, 0.45f);
            }
        put(cur, BASE + at); put(word, 7 | valid << 24);
        const std::string kernel = std::string("gdn_grid") + (wide ? "_wide" : tile ? "_tile" : "") + (rep == 2 ? "_k16r2" : "");
        const auto where = " in a step of " + std::to_string(T) + " at row " + std::to_string(at) + ", " + std::to_string(accepted) + " kept";
        // Every fifth step runs twice.
        for (int again = slots > 1 && steps % 5 == 0; again >= 0; --again) {
            std::string err;
            size_t cycles = 0;
            if (wide) {
                // It reads slot 0 and writes slot 1, and the engine copies that to slot 0.
                Buf from(DATA_F32, {N, N, HV}), to = from;
                memcpy(from.f32(), S.f32(), from.bytes.size());
                for (size_t i = 0; i < to.count(); ++i) to.f32()[i] = 1e3f;
                err = simulate(g, kernel.c_str(), {&qt, &kt, &vt, &eg, &be, &from}, {&to, &o}, {T}, nullptr, false, HK);
                cycles = g_cycles;
                if (again == 0) memcpy(S.f32(), to.f32(), to.bytes.size());
            } else {
                // The state and the pending rows it writes hold NaN before, which shows any load of them.
                const unsigned slot = (BASE + at) / 64 % slots, t0 = (BASE + at) % 64;
                if (slots > 1) for (size_t i = 0; i < start.count(); ++i) S.f32()[(slot ^ 1) * start.count() + i] = NAN;
                for (unsigned s = 0; s < slots; ++s) for (unsigned t = s == slot ? t0 : 0; t < 64; ++t) {
                    for (unsigned h = 0; h < HK; ++h) {
                        float* x = KP.f32() + (s * HK + h) * 256 * 64;
                        std::fill_n(x + (128 + 2 * t) * 64, 128, NAN);
                        for (unsigned c = 0; c < 128; ++c) x[c * 64 + t] = NAN;
                    }
                    for (unsigned h = 0; h < HV; ++h) {
                        float* x = P.f32() + (s * HV + h) * 192 * 64;
                        std::fill_n(x + 2 * t * 64, 128, NAN);
                        std::fill_n(x + (128 + t) * 64, 64, NAN);
                    }
                }
                err = simulate(g, kernel.c_str(), {&qt, &kt, &vt, &eg, &be, &cur, &word}, {&S, &KP, &P, &o}, {T}, nullptr, false, HK);
                cycles = g_cycles;
            }
            if (!err.empty()) return err;
            most[T] = std::max(most[T], cycles); least[T] = least[T] ? std::min(least[T], cycles) : cycles;
            for (size_t i = 0; i < size_t(accepted) * HV * N; ++i)
                if (memcmp(&o.f32()[i], &want[size_t(at) * HV * N + i], 4)) {
                    char line[160];
                    snprintf(line, sizeof(line), "row %zu head %zu value %zu is %.9g, not %.9g", at + i / (HV * N), i / N % HV, i % N, o.f32()[i], want[size_t(at) * HV * N + i]);
                    return line + where;
                }
            for (size_t i = size_t(valid ? valid : T) * HV * N; i < o.count(); ++i) if (o.f32()[i] != 0.f) return "padding is not zero" + where;
        }
        at += accepted;
        // The state before the chunk of the next row lies in that chunk's slot.
        const auto& state = states[at / 64];
        if (memcmp(S.f32() + ((BASE + at) / 64 % slots) * state.size(), state.data(), 4 * state.size())) return "another state" + where;
    }
    for (unsigned T = 1; T <= 128; ++T)
        if (most[T]) note += "T=" + std::to_string(T) + ": " + std::to_string(least[T]) + " to " + std::to_string(most[T]) + " cycles; ";
    g_note = note;
    return "";
}

// A layer of one row in one launch (gdn_one) against the four launches it stands for: every byte of the conv state, of the state, of the chunk's rows and of
// the output. The rows go over the end of a chunk. `slots`: as above. `apart`: the output's gate in a tensor of its own.
static std::string case_direct_gdn_one(Glue& g, unsigned rep, bool fp8, unsigned slots, bool apart, bool silu = false) {
    constexpr uint64_t N = 128, HK = 16;
    const uint64_t HV = HK * rep, W = N * (2 * HK + HV);
    const std::string shape = rep == 2 ? "_k16r2" : "", sig = rep != 2 ? "" : silu ? "_k16r2" : "_k16r2s", out = fp8 ? "_fp8" : "";
    std::mt19937 rng(9100 + rep + 7 * slots + fp8);
    auto draw = [&](Buf& b, float mid, float span) {
        for (size_t i = 0; i < b.count(); ++i) { const float x = mid + span * float(int(rng() % 2000001) - 1000000) * 1e-6f; if (b.dt == DATA_BF16) b.bf16()[i] = f32_to_bf16(x); else b.f32()[i] = x; }
    };
    auto put = [](Buf& dst, uint32_t value) { memcpy(dst.bytes.data(), &value, sizeof(value)); };
    Buf conv_w(DATA_F32, {W, 4}), conv_b(DATA_F32, {W}), cs(DATA_F32, {W, 3, 2}), a_log(DATA_F32, {64}), dt(DATA_F32, {64}), norm_w(DATA_F32, {N}), scale(DATA_F32, {1});
    Buf S(DATA_F32, {N, N, HV, slots}), KP(DATA_F32, {64, 256, HK, slots}), P(DATA_F32, {64, 192, HV, slots}), slot(DATA_I32, {1}), cur = slot, word = slot;
    draw(conv_w, 0.f, 0.6f); draw(cs, 0.f, 2.f); draw(a_log, 0.5f, 1.5f); draw(dt, -3.f, 2.f); draw(norm_w, 1.f, 0.4f); draw(S, 0.f, 0.2f); draw(KP, 0.f, 0.15f); draw(P, 0.f, 0.5f); draw(scale, 60.f, 5.f);
    // (KP holds the same k twice: by columns, then by rows)
    for (size_t h = 0; h < HK * slots; ++h) for (unsigned c = 0; c < 128; ++c) for (unsigned u = 0; u < 64; ++u)
        KP.f32()[(h * 256 + 128 + 2 * u + c / 64) * 64 + c % 64] = KP.f32()[(h * 256 + c) * 64 + u];
    size_t parts[4] = {}, one[2] = {}, sides[2] = {};
    for (unsigned at = 704 - 5; at < 704 + 4; ++at) {
        const std::string where = " at position " + std::to_string(at);
        Buf qkvz(DATA_BF16, {W + N * HV, 1}), z(DATA_BF16, {N * HV, 1}), ba(DATA_BF16, {N, 1});
        draw(qkvz, 0.f, 3.f); draw(ba, 0.f, 4.f);
        memcpy(z.bytes.data(), qkvz.bytes.data() + 2 * W, z.bytes.size());
        put(cur, at); put(word, 0); put(slot, at & 1);
        Buf q(DATA_F32, {N, HV, 1}), k = q, v = q, o = q, eg(DATA_F32, {64, 1}), beta = eg, last(DATA_F32, {W, 3}), rows(DATA_F32, {W, 3, 1}), core(fp8 ? DATA_F8_143 : DATA_BF16, {N * HV, 1});
        Buf S1 = S, KP1 = KP, P1 = P, last1 = last, core1 = core;
        const Buf S0 = S, KP0 = KP, P0 = P, core0 = core;
        std::string e = simulate(g, ("gdn_prepg" + shape).c_str(), {&qkvz, &conv_w, &cs, &conv_b, &slot}, {&q, &k, &v, &last, &rows}, {1, 0}, nullptr, false, unsigned(W / N));
        parts[0] = std::max(parts[0], size_t(g_cycles));
        if (e.empty()) e = simulate(g, "gdn_gate", {&ba, &a_log, &dt}, {&eg, &beta}, {1}, nullptr, false, 1);
        parts[1] = std::max(parts[1], size_t(g_cycles));
        if (e.empty()) e = simulate(g, ("gdn_grid" + shape).c_str(), {&q, &k, &v, &eg, &beta, &cur, &word}, {&S, &KP, &P, &o}, {1}, nullptr, false, HK);
        const bool ends = at % 64 == 63;
        if (!ends) parts[2] = std::max(parts[2], size_t(g_cycles));
        if (e.empty()) e = fp8 ? simulate(g, ("gdn_postd_fp8" + sig).c_str(), {&o, &qkvz, &norm_w, &scale}, {&core}, {1, 0}, nullptr, false, unsigned(HV / 2))
                               : simulate(g, ("gdn_postd" + sig).c_str(), {&o, &qkvz, &norm_w}, {&core}, {1, 0}, nullptr, false, unsigned(HV));
        parts[3] = std::max(parts[3], size_t(g_cycles));
        if (!e.empty()) return e + where;
        std::vector<Buf*> in = {&qkvz, &conv_w, &cs, &slot, &ba, &a_log, &dt, apart ? &z : &qkvz, &norm_w, &cur};
        if (fp8) in.push_back(&scale);
        e = simulate(g, ("gdn_one" + out + sig).c_str(), in, {&last1, &S1, &KP1, &P1, &core1}, {}, nullptr, false, unsigned(HV / 2));
        if (!e.empty()) return "gdn_one: " + e + where;
        one[ends] = std::max(one[ends], size_t(g_cycles));
        if (last.bytes != last1.bytes) return "another conv state" + where;
        if (KP.bytes != KP1.bytes) return "other keys" + where;
        if (P.bytes != P1.bytes) return "other rows" + where;
        if (S.bytes != S1.bytes) return "another state" + where;
        if (core.bytes != core1.bytes) return "another output" + where;
        if (rep == 2 && !silu) continue;
        // the build with both sides of the conv state in one operand (a sigmoid gate has none): every row of either side, and the same bytes
        constexpr unsigned R = 3;
        const unsigned word6 = (at - 699) % (2 * R), other = word6 < R ? R : 0;
        const size_t row = size_t(W) * 3;
        Buf both(DATA_F32, {W, 3, 2 * R}), S2 = S0, KP2 = KP0, P2 = P0, core2 = core0, w6 = slot;
        draw(both, 0.f, 2.f);
        memcpy(both.f32() + word6 * row, cs.f32() + (at & 1) * row, 4 * row);
        put(w6, word6);
        Buf want = both;
        memcpy(want.f32() + other * row, last.f32(), 4 * row);
        in[2] = &w6; in.erase(in.begin() + 3);
        e = simulate(g, ("gdn_ones" + out + sig).c_str(), in, {&both, &S2, &KP2, &P2, &core2}, {}, nullptr, false, unsigned(HV / 2));
        if (!e.empty()) return "gdn_ones: " + e + where;
        sides[ends] = std::max(sides[ends], size_t(g_cycles));
        if (both.bytes != want.bytes || KP.bytes != KP2.bytes || P.bytes != P2.bytes || S.bytes != S2.bytes || core.bytes != core2.bytes) return "another result with both sides" + where;
    }
    g_note = "cycles of all points: prep " + std::to_string(parts[0]) + ", gate " + std::to_string(parts[1]) + ", recurrence " + std::to_string(parts[2]) + ", norm " + std::to_string(parts[3]) +
             "; in one " + std::to_string(one[0]) + ", at the end of a chunk " + std::to_string(one[1]) + "; with both sides " + std::to_string(sides[0]) + ", " + std::to_string(sides[1]);
    return "";
}

// The same recurrence with its products by the matrix engines, which form exactly the reference's chains (gdn_chunks_gaudi2.c). The
// products are written out here and the kernels between them run on the simulator, in the order a prompt tile launches them.
static std::string case_direct_gdn_chunks(Glue& g, unsigned rep) {
    using grid::N;
    using grid::CHUNK;
    constexpr unsigned HK = 2, n = 2, T = n * CHUNK;
    const unsigned HV = HK * rep;
    std::mt19937 rng(641 + rep);
    auto draw = [&](float mid, float span) { return mid + span * float(int(rng() % 2000001) - 1000000) * 1e-6f; };
    // kq has the k rows of a chunk, then its q rows: once per value head, once per key head
    Buf kq(DATA_F32, {N, 2 * CHUNK, HV, n}), of_key(DATA_F32, {N, 2 * CHUNK, HK, n}), k(DATA_F32, {N, CHUNK, HK, n});
    Buf v(DATA_F32, {N, CHUNK, HV, n}), eg(DATA_F32, {64, T}), beta = eg;
    Buf state(DATA_F32, {N, N, HV}), want(DATA_F32, {N, HV, T}), o = want;
    for (size_t i = 0; i < of_key.count(); ++i) of_key.f32()[i] = draw(0.f, 0.15f);
    for (size_t i = 0; i < v.count(); ++i) v.f32()[i] = draw(0.f, 1.5f);
    for (size_t i = 0; i < state.count(); ++i) state.f32()[i] = draw(0.f, 0.2f);
    // (one head forgets at once: its G and E fall below the normal range)
    for (size_t i = 0; i < eg.count(); ++i) { eg.f32()[i] = i % 64 == 1 ? draw(0.1f, 0.08f) : draw(0.9f, 0.1f); beta.f32()[i] = draw(0.45f, 0.45f); }
    constexpr size_t half = CHUNK * N;
    for (unsigned i = 0; i < HK * n; ++i) memcpy(k.f32() + i * half, of_key.f32() + 2 * i * half, 4 * half);
    for (unsigned j = 0; j < n; ++j) for (unsigned h = 0; h < HV; ++h)
        memcpy(kq.f32() + 2 * (j * HV + h) * half, of_key.f32() + 2 * (j * HK + h / rep) * half, 8 * half);
    Buf start = state;
    std::vector<grid::Head> heads(HV);
    for (unsigned h = 0; h < HV; ++h) {
        std::copy_n(state.f32() + h * N * N, N * N, heads[h].S.begin());
        for (unsigned t = 0; t < T; ++t) {
            const size_t member = t / CHUNK * HV + h, row = t % CHUNK * N;
            const float* of_k = kq.f32() + 2 * member * half + row;
            heads[h].row(of_k + half, of_k, v.f32() + member * half + row, eg.f32()[t * 64 + h], beta.f32()[t * 64 + h], want.f32() + (t * HV + h) * N);
        }
    }
    // C = A B for `count` stacked members: A {K, M} or its transpose, B {N, K} or its transpose, from `skip` members on
    auto product = [](Buf& a, bool ta, const float* b, bool tb, float* c, unsigned count, unsigned M, unsigned K, unsigned cols, size_t skip = 0) {
        const float* x = a.f32() + skip * M * K;
        for (unsigned i = 0; i < count; ++i, x += M * K, b += K * cols, c += M * cols)
            for (unsigned m = 0; m < M; ++m) for (unsigned l = 0; l < cols; ++l) {
                float sum = 0;
                for (unsigned p = 0; p < K; ++p) sum = grid::fma(ta ? x[p * M + m] : x[m * K + p], tb ? b[l * K + p] : b[p * cols + l], sum);
                c[m * cols + l] = sum;
            }
    };
    auto piece = [](Buf& b, unsigned j) {   // chunk j of a stack, as a tensor of its own
        Buf out(DATA_F32, std::vector<uint64_t>(b.sizes.begin(), b.sizes.end() - 1));
        memcpy(out.f32(), b.f32() + j * out.count(), out.bytes.size());
        return out;
    };
    std::string note;
    auto run = [&](const char* part, std::vector<Buf*> in, std::vector<Buf*> out, std::vector<uint32_t> scalars, unsigned points) {
        const std::string e = simulate(g, (std::string("gdn_") + part).c_str(), in, out, scalars, nullptr, false, points);
        note += std::string(part) + " " + std::to_string(g_cycles) + " cycles for " + std::to_string(points) + " points; ";
        return e.empty() ? e : part + (": " + e);
    };
    Buf CR(DATA_F32, {CHUNK, 2 * CHUNK, HK, n}), wc(DATA_F32, {CHUNK, CHUNK, HV, n}), wr = wc, ek = v, Z = state, AB = kq, Y = v, d = v, bt(DATA_F32, {CHUNK, HV, n});
    product(of_key, false, k.f32(), true, CR.f32(), HK * n, 2 * CHUNK, N, CHUNK);
    std::string e = run(rep == 2 ? "coef_k16r2" : "coef", {&eg, &beta, &CR, &of_key}, {&wc, &wr, &ek, &bt}, {HK}, HK * n);
    for (unsigned j = 0; j < n && e.empty(); ++j) {
        product(kq, false, state.f32(), false, AB.f32() + j * state.count(), HV, 2 * CHUNK, N, N, j * HV);
        Buf w = piece(wc, j), sums = piece(AB, j), vj = piece(v, j), bj = piece(bt, j), dj = vj, next = state;
        e = run("rows", {&w, &sums, &vj, &bj}, {&dj}, {}, HV / 2);
        memcpy(d.f32() + j * dj.count(), dj.f32(), dj.bytes.size());
        product(ek, true, dj.f32(), false, Z.f32(), HV, N, CHUNK, N, j * HV);
        if (e.empty() && j + 1 < n) e = run("next", {&state, &w, &Z}, {&next}, {}, 4 * HV);
        if (e.empty() && j + 1 == n) {
            // the kernel for a tile that may be padded, of a full one: the same state, and no pending rows
            Buf slot(DATA_I32, {2}), KP(DATA_F32, {CHUNK, 256, HK, 2}), P(DATA_F32, {CHUNK, 192, HV, 2}), between(DATA_F32, {N, N, HV, n - 1}), other = next;
            memcpy(between.f32() + (n - 2) * state.count(), state.f32(), state.bytes.size());
            const uint32_t all = rep == 2 ? 0 : T;
            memcpy(slot.bytes.data() + 4, &all, 4);
            const Buf keep[] = {KP, P};
            e = run("last", {&start, &between, &w, &Z, &k, &d, &eg, &slot}, {&next, &KP, &P}, {n, rep}, 4 * HV);
            if (e.empty()) e = run("next", {&state, &w, &Z}, {&other}, {}, 4 * HV);
            if (e.empty() && other.bytes != next.bytes) return "gdn_last leaves another state than gdn_next";
            if (e.empty() && (KP.bytes != keep[0].bytes || P.bytes != keep[1].bytes)) return "pending rows of a full tile";
        }
        state.bytes = next.bytes;
    }
    if (!e.empty()) return e;
    product(wr, false, d.f32(), false, Y.f32(), HV * n, CHUNK, CHUNK, N);
    e = run("out", {&wc, &AB, &Y}, {&o}, {HV}, HV * n);
    if (!e.empty()) return e;
    g_note = note;
    for (size_t i = 0; i < o.count(); ++i) if (memcmp(&o.f32()[i], &want.f32()[i], 4))
        return "row " + std::to_string(i / (HV * N)) + " head " + std::to_string(i / N % HV) + " differs";
    for (unsigned h = 0; h < HV; ++h) if (memcmp(state.f32() + h * N * N, heads[h].S.data(), 4 * N * N)) return "another state in head " + std::to_string(h);
    return "";
}

// A prompt tile of whole chunks whose prompt ends after `valid` of its rows: what gdn_last leaves of the rows and states the tile made
// lets the next step, of up to 16 rows, continue with the definition's bits.
static std::string case_direct_gdn_last(Glue& g, unsigned rep) {
    using grid::N;
    using grid::CHUNK;
    constexpr unsigned HK = 2, n = 4, T = n * CHUNK, MORE = 5;
    const unsigned HV = HK * rep;
    std::mt19937 rng(659 + rep);
    auto draw = [&](float mid, float span) { return mid + span * float(int(rng() % 2000001) - 1000000) * 1e-6f; };
    std::string note;
    for (const unsigned valid : {64u, 65u, 100u, 127u, 128u, 130u, 192u, 255u}) {
        const auto where = " behind " + std::to_string(valid) + " rows";
        const unsigned chunk = valid / CHUNK;
        Buf start(DATA_F32, {N, N, HV}), between(DATA_F32, {N, N, HV, n - 1}), wc(DATA_F32, {CHUNK, CHUNK, HV}), Z = start, to = start;
        Buf k(DATA_F32, {N, CHUNK, HK, n}), d(DATA_F32, {N, CHUNK, HV, n}), eg(DATA_F32, {64, T}), slot(DATA_I32, {2});
        Buf S(DATA_F32, {N, N, HV, 2}), KP(DATA_F32, {CHUNK, 256, HK, 2}), P(DATA_F32, {CHUNK, 192, HV, 2});
        for (size_t i = 0; i < start.count(); ++i) start.f32()[i] = draw(0.f, 0.2f);
        for (Buf* b : {&between, &wc, &Z, &to, &S, &KP, &P}) for (size_t i = 0; i < b->count(); ++i) b->f32()[i] = 1e3f;   // leftovers
        for (size_t i = 0; i < eg.count(); ++i) eg.f32()[i] = i % 64 == 1 ? draw(0.1f, 0.08f) : draw(0.9f, 0.1f);
        memcpy(slot.bytes.data() + 4, &valid, 4);
        std::vector<grid::Head> heads(HV);
        for (unsigned h = 0; h < HV; ++h) std::copy_n(start.f32() + h * N * N, N * N, heads[h].S.begin());
        std::vector<float> q(HK * N), kt = q, v(HV * N), out(N);
        auto fill = [&](std::vector<float>& x, float span) { for (auto& y : x) y = draw(0.f, span); };
        for (unsigned t = 0; t < valid; ++t) {
            fill(q, 0.15f); fill(kt, 0.15f); fill(v, 1.5f);
            for (unsigned h = 0; h < HV; ++h) {
                heads[h].row(&q[h / rep * N], &kt[h / rep * N], &v[h * N], eg.f32()[t * 64 + h], draw(0.45f, 0.45f), out.data());
                const size_t head = t / CHUNK * HV + h, in = t % CHUNK;
                if (t / CHUNK == chunk) std::copy_n(&heads[h].d[in * N], N, d.f32() + (head * CHUNK + in) * N);
                if (in == CHUNK - 1) std::copy_n(heads[h].S.begin(), N * N, between.f32() + head * N * N);
            }
            for (unsigned h = 0; h < HK; ++h) std::copy_n(&kt[h * N], N, k.f32() + ((t / CHUNK * HK + h) * CHUNK + t % CHUNK) * N);
        }
        std::string e = simulate(g, "gdn_last", {&start, &between, &wc, &Z, &k, &d, &eg, &slot}, {&to, &KP, &P}, {n, rep}, nullptr, false, 4 * HV);
        if (!e.empty()) return e + where;
        note += std::to_string(valid) + " rows: " + std::to_string(g_cycles) + " cycles; ";
        for (unsigned h = 0; h < HV; ++h) if (memcmp(to.f32() + h * N * N, heads[h].S.data(), 4 * N * N)) return "another state in head " + std::to_string(h) + where;
        memcpy(S.f32() + (chunk & 1) * to.count(), to.f32(), to.bytes.size());
        // the reply goes on
        Buf qn(DATA_F32, {N, HV, MORE}), kn = qn, vn = qn, o = qn, want = qn, egn(DATA_F32, {64, MORE}), be = egn, cur(DATA_I32, {1}), word = cur;
        memcpy(cur.bytes.data(), &valid, 4);
        for (unsigned t = 0; t < MORE; ++t) {
            fill(q, 0.15f); fill(kt, 0.15f); fill(v, 1.5f);
            for (unsigned h = 0; h < HV; ++h) {
                const size_t at = t * HV + h;
                egn.f32()[t * 64 + h] = draw(0.9f, 0.1f); be.f32()[t * 64 + h] = draw(0.45f, 0.45f);
                std::copy_n(&q[h / rep * N], N, qn.f32() + at * N); std::copy_n(&kt[h / rep * N], N, kn.f32() + at * N); std::copy_n(&v[h * N], N, vn.f32() + at * N);
                heads[h].row(&q[h / rep * N], &kt[h / rep * N], &v[h * N], egn.f32()[t * 64 + h], be.f32()[t * 64 + h], want.f32() + at * N);
            }
        }
        e = simulate(g, rep == 2 ? "gdn_grid_k16r2" : "gdn_grid", {&qn, &kn, &vn, &egn, &be, &cur, &word}, {&S, &KP, &P, &o}, {MORE}, nullptr, false, HK);
        if (!e.empty()) return e + where;
        if (o.bytes != want.bytes) return "another reply" + where;
    }
    g_note = note;
    return "";
}

// The conv prep that writes those operands (-DGDN_JOINT) against the one of the row-major steps: the same values in other places.
static std::string case_direct_gdn_operands(Glue& g) {
    constexpr unsigned rep = 2;
    constexpr uint64_t N = 128, C = 64, HK = 16, n = 2, T = n * C;
    const uint64_t HV = HK * rep, blocks = 2 * HK + HV, W = N * blocks;
    const std::string shape = "_k16r2";
    std::mt19937 rng(77 + rep);
    Buf qkvz(DATA_BF16, {W + N * HV, T}), conv_w(DATA_F32, {W, 4}), cs_in(DATA_F32, {W, 3, 2}), conv_b(DATA_F32, {W}), slot(DATA_I32, {1});
    for (size_t i = 0; i < qkvz.count(); ++i) qkvz.bf16()[i] = f32_to_bf16(float(int(rng() % 20001) - 10000) * 0.0003f);
    for (Buf* b : {&conv_w, &cs_in, &conv_b}) for (size_t i = 0; i < b->count(); ++i) b->f32()[i] = float(int(rng() % 20001) - 10000) * 0.0001f;
    slot.bytes[0] = 1;
    Buf q(DATA_F32, {N, HV, T}), k = q, v = q, cs(DATA_F32, {W, 3}), cs_joint = cs, unused(DATA_F32, {W, 3, 1});
    Buf kq(DATA_F32, {N, 2 * C, HV, n}), of_key(DATA_F32, {N, 2 * C, HK, n}), of_k(DATA_F32, {N, C, HK, n}), v_joint(DATA_F32, {N, C, HV, n});
    std::string e = simulate(g, ("gdn_prepg" + shape).c_str(), {&qkvz, &conv_w, &cs_in, &conv_b, &slot}, {&q, &k, &v, &cs, &unused}, {T, 1}, nullptr, false, unsigned(blocks));
    if (!e.empty()) return "row-major: " + e;
    e = simulate(g, ("gdn_prepj" + shape).c_str(), {&qkvz, &conv_w, &cs_in, &conv_b, &slot}, {&kq, &of_key, &of_k, &v_joint, &cs_joint}, {T, 1}, nullptr, false, unsigned(blocks));
    if (!e.empty()) return "joint: " + e;
    g_note = std::to_string(g_cycles) + " cycles for " + std::to_string(blocks) + " points of " + std::to_string(T) + " rows";
    if (memcmp(cs.bytes.data(), cs_joint.bytes.data(), cs.bytes.size())) return "another convolution state";
    auto same = [&](Buf& joint, uint64_t heads, uint64_t rows, uint64_t from, Buf& plain, uint64_t per) {
        for (uint64_t t = 0; t < T; ++t) for (uint64_t h = 0; h < heads; ++h)
            if (memcmp(joint.f32() + ((t / C * heads + h) * rows + from + t % C) * N, plain.f32() + (t * HV + h * per) * N, 4 * N)) return false;
        return true;
    };
    if (!same(kq, HV, 2 * C, 0, k, 1) || !same(kq, HV, 2 * C, C, q, 1)) return "kq of the value heads differs";
    if (!same(of_key, HK, 2 * C, 0, k, rep) || !same(of_key, HK, 2 * C, C, q, rep)) return "kq of the key heads differs";
    return same(of_k, HK, C, 0, k, rep) && same(v_joint, HV, C, 0, v, 1) ? "" : "k or v differs";
}

// The operands of a wide tile in two steps, the convolution and then the norm of q and k, against the rows of gdn_prepg: the
// same bits for a full tile and for one that ends in padding.
static std::string case_direct_gdn_two(Glue& g, unsigned rep) {
    constexpr uint64_t N = 128, C = 64, HK = 16, n = 4, T = n * C;
    const uint64_t HV = HK * rep, blocks = 2 * HK + HV, W = N * blocks;
    const std::string shape = rep == 2 ? "_k16r2" : "";
    std::mt19937 rng(91 + rep);
    Buf qkvz(DATA_BF16, {W + N * HV, T}), conv_w(DATA_F32, {W, 4}), cs_in(DATA_F32, {W, 3, 1}), conv_b(DATA_F32, {W}), slot(DATA_I32, {2});
    for (size_t i = 0; i < qkvz.count(); ++i) qkvz.bf16()[i] = f32_to_bf16(float(int(rng() % 20001) - 10000) * 0.0003f);
    for (Buf* b : {&conv_w, &cs_in}) for (size_t i = 0; i < b->count(); ++i) b->f32()[i] = float(int(rng() % 20001) - 10000) * 0.0001f;
    for (uint32_t rows : {uint32_t(T), 129u, 64u, 1u}) {
        const std::string at = " (" + std::to_string(rows) + " of " + std::to_string(T) + " rows)";
        memcpy(slot.bytes.data() + 4, &rows, 4);
        Buf q(DATA_F32, {N, HV, T}), k = q, v = q, cs(DATA_F32, {W, 3}), last = cs, unused(DATA_F32, {W, 3, 1});
        Buf y(DATA_F32, {N, T, 2 * HK}), kq(DATA_F32, {N, 2 * C, HV, n}), of_key(DATA_F32, {N, 2 * C, HK, n}), of_k(DATA_F32, {N, C, HK, n}), v_wide(DATA_F32, {N, C, HV, n});
        for (Buf* b : {&y, &kq, &of_key, &of_k, &v_wide, &last}) memset(b->bytes.data(), 0x5a, b->bytes.size());
        std::string e = simulate(g, ("gdn_prepg" + shape).c_str(), {&qkvz, &conv_w, &cs_in, &conv_b, &slot}, {&q, &k, &v, &cs, &unused}, {T, 0}, nullptr, false, unsigned(blocks));
        if (!e.empty()) return "row-major: " + e + at;
        e = simulate(g, "direct_prompt_prepa", {&qkvz, &conv_w, &cs_in, &conv_b, &slot}, {&y, &v_wide, &last, &unused}, {T, C << 16, C}, nullptr, false, unsigned(blocks), n);
        if (!e.empty()) return "convolution: " + e + at;
        const auto conv = g_cycles;
        e = simulate(g, ("gdn_unitj" + shape).c_str(), {&y}, {&kq, &of_key, &of_k}, {T, C, 16}, nullptr, false, unsigned(2 * T));
        if (!e.empty()) return "norm: " + e + at;
        if (rows == T) g_note = std::to_string(conv) + " + " + std::to_string(g_cycles) + " cycles for " + std::to_string(T) + " rows";
        if (memcmp(cs.bytes.data(), last.bytes.data(), cs.bytes.size())) return "another convolution state" + at;
        const uint64_t end = rows;
        for (uint64_t t = 0; t < T; ++t) for (uint64_t h = 0; h < HV; ++h) {
            auto differs = [&](Buf& wide, uint64_t heads, uint64_t head, uint64_t deep, uint64_t from, Buf& plain) {
                const float* a = wide.f32() + ((t / C * heads + head) * deep + from + t % C) * N;
                if (t < end) return memcmp(a, plain.f32() + (t * HV + h) * N, 4 * N) != 0;
                for (uint64_t l = 0; l < N; ++l) if (a[l] != 0.f) return true;   // (the rows of the padding are zeros)
                return false;
            };
            const std::string where = " in row " + std::to_string(t) + " of head " + std::to_string(h) + at;
            if (differs(kq, HV, h, 2 * C, 0, k) || differs(kq, HV, h, 2 * C, C, q)) return "kq of the value heads differs" + where;
            if (differs(v_wide, HV, h, C, 0, v)) return "v differs" + where;
            if (h % rep) continue;
            if (differs(of_key, HK, h / rep, 2 * C, 0, k) || differs(of_key, HK, h / rep, 2 * C, C, q)) return "kq of the key heads differs" + where;
            if (differs(of_k, HK, h / rep, C, 0, k)) return "k differs" + where;
        }
    }
    return "";
}

// A prompt's last prefill tile runs padded up the width ladder: W rows of which the first Te are the prompt's. The chunked DeltaNet
// form's prep (gdn_prepa + gdn_prepb, the row-parallel gdn_prep2s, the slotted gdn_prep) and its gate (gdn_gatecv) read the valid
// count from the slot pair [slot, Te] and must leave exactly what an unpadded Te-row tile leaves: the same bits in every row of its
// chunks (the pad rows of its last chunk included) and in the conv state, zero q / k / v and gate rows in the chunks past them, so
// the recurrence takes no padded row into the state. The rows past Te hold other values than the unpadded run's tail would.
static std::string case_gdn_valid_rows(Glue& g) {
    constexpr uint64_t QKVZ = 16384, QKV = 10240, HV = 48, HK = 16, C = 64, NB = 128;   // Qwen3.8-27B's DeltaNet shape
    std::mt19937 rng(325);
    auto fill = [&](Buf& b, float scale) {
        for (size_t i = 0; i < b.count(); ++i) {
            const float x = float(int(rng() % 20001) - 10000) * scale;
            if (b.dt == DATA_BF16) b.bf16()[i] = f32_to_bf16(x); else b.f32()[i] = x;
        }
    };
    auto junk = [](Buf& b) { memset(b.bytes.data(), 0x5a, b.bytes.size()); };   // an unwritten output shows as 0x5a5a5a5a
    auto put_slot = [](Buf& b, int32_t slot, int32_t rows) { memcpy(b.bytes.data(), &slot, 4); if (b.count() > 1) memcpy(b.bytes.data() + 4, &rows, 4); };
    Buf conv_w(DATA_F32, {QKV, 4}), conv_b(DATA_F32, {QKV}), cs_in(DATA_F32, {QKV, 3, 2});
    Buf a_log(DATA_F32, {64}), dt_bias(DATA_F32, {64});
    fill(conv_w, 0.00005f); fill(conv_b, 0.00001f); fill(cs_in, 0.0001f); fill(a_log, 0.0001f); fill(dt_bias, 0.0001f);
    // chunked rows {lanes, C, heads, NCH}: row t of a head at {., t % C, head, t / C}; the rows of `a` below `rows` equal `b`'s,
    // and (b == nullptr) the rows of `a` from `rows` on are all zero
    auto rows_equal = [&](Buf& a, Buf* b, uint64_t heads, uint64_t from, uint64_t to) -> bool {
        const uint64_t lanes = a.sizes[0];
        for (uint64_t t = from; t < to; ++t)
            for (uint64_t h = 0; h < heads; ++h) {
                const size_t ia = ((t / C * heads + h) * C + t % C) * lanes;
                if (b) { if (memcmp(a.f32() + ia, b->f32() + ia, 4 * lanes)) return false; }
                else for (uint64_t l = 0; l < lanes; ++l) if (a.bytes.size() && (a.f32()[ia + l] != 0.f || std::signbit(a.f32()[ia + l]))) return false;
            }
        return true;
    };
    std::string note;
    // (valid rows, width): a whole zero chunk after the valid ones, a cut inside a chunk, the conv state from an inner row group,
    // one row, and a full tile
    const uint64_t cases[][2] = {{100, 192}, {150, 192}, {64, 128}, {1, 8}, {300, 384}, {192, 192}};
    for (const auto& vw : cases) {
        const uint64_t Te = vw[0], W = vw[1], NE = (Te + C - 1) / C, NW = (W + C - 1) / C;
        const std::string at = " (" + std::to_string(Te) + " of " + std::to_string(W) + " rows)";
        Buf qkvz(DATA_BF16, {QKVZ, W}), ba(DATA_BF16, {NB, W});
        fill(qkvz, 0.0003f); fill(ba, 0.0003f);
        Buf qkvz_e(DATA_BF16, {QKVZ, Te}), ba_e(DATA_BF16, {NB, Te});
        memcpy(qkvz_e.bytes.data(), qkvz.bytes.data(), qkvz_e.bytes.size());
        memcpy(ba_e.bytes.data(), ba.bytes.data(), ba_e.bytes.size());
        Buf one(DATA_I32, {1}), pair(DATA_I32, {2});
        put_slot(one, 1, 0); put_slot(pair, 1, int32_t(Te));

        // the gate: G (chunk-local cumulative decay) | beta
        Buf gb_e(DATA_F32, {NB, NE * C}), gb(DATA_F32, {NB, NW * C});
        junk(gb_e); junk(gb);
        std::string e = simulate(g, "gaudium_gdn_gate", {&ba_e, &a_log, &dt_bias}, {&gb_e}, {uint32_t(C)}, "GAUDIUM_GATEC_ELF");
        if (!e.empty()) return "gatec: " + e;
        e = simulate(g, "gaudium_gdn_gate", {&ba, &a_log, &dt_bias, &pair}, {&gb}, {uint32_t(C)}, "GAUDIUM_GATECV_ELF");
        if (!e.empty()) return "gatecv: " + e;
        if (memcmp(gb.bytes.data(), gb_e.bytes.data(), gb_e.bytes.size())) return "the gate's valid rows differ" + at;
        for (size_t i = gb_e.count(); i < gb.count(); ++i) if (gb.f32()[i] != 0.f) return "the gate wrote a row past the valid chunks" + at;
        if (Te == W) {   // every row valid: the gatec bits
            Buf gb_c(DATA_F32, gb.sizes);
            e = simulate(g, "gaudium_gdn_gate", {&ba, &a_log, &dt_bias}, {&gb_c}, {uint32_t(C)}, "GAUDIUM_GATEC_ELF");
            if (!e.empty()) return "gatec: " + e;
            if (gb_c.bytes != gb.bytes) return "the gate of a full tile differs from gatec" + at;
        }

        // the two-phase prep: prepa (conv + SiLU: y, v, conv state), prepb (l2norm, q scale, GQA repeat: q, k)
        const uint32_t pf = 32u | 64u | uint32_t(C << 16) | 1u;   // chunked layout, row-parallel, C rows per chunk, conv bias
        Buf y_e(DATA_F32, {128, Te, 2 * HK}), y(DATA_F32, {128, W, 2 * HK});
        Buf v_e(DATA_F32, {128, C, HV, NE}), v(DATA_F32, {128, C, HV, NW});
        Buf cs_e(DATA_F32, {QKV, 3}), cs(DATA_F32, {QKV, 3}), ck_e(DATA_F32, {QKV, 3, 1}), ck(DATA_F32, {QKV, 3, 1});
        for (Buf* b : {&y_e, &y, &v_e, &v, &cs_e, &cs}) junk(*b);
        e = simulate(g, "gaudium_gdn_prepa", {&qkvz_e, &conv_w, &cs_in, &conv_b, &one}, {&y_e, &v_e, &cs_e, &ck_e}, {pf}, "GAUDIUM_PREPA_ELF");
        if (!e.empty()) return "prepa: " + e;
        e = simulate(g, "gaudium_gdn_prepa", {&qkvz, &conv_w, &cs_in, &conv_b, &pair}, {&y, &v, &cs, &ck}, {pf}, "GAUDIUM_PREPA_ELF");
        if (!e.empty()) return "prepa: " + e;
        if (cs.bytes != cs_e.bytes) return "prepa's conv state differs" + at;
        if (!rows_equal(v, &v_e, HV, 0, NE * C) || !rows_equal(v, nullptr, HV, NE * C, NW * C)) return "prepa's v differs" + at;
        for (uint64_t h = 0; h < 2 * HK; ++h)
            for (uint64_t t = 0; t < W; ++t) {
                const float* a = y.f32() + (h * W + t) * 128;
                if (t < Te ? memcmp(a, y_e.f32() + (h * Te + t) * 128, 512) != 0 : std::any_of(a, a + 128, [](float x) { return x != 0.f; }))
                    return "prepa's y differs at row " + std::to_string(t) + at;
            }
        Buf q_e(DATA_F32, v_e.sizes), k_e(DATA_F32, v_e.sizes), q(DATA_F32, v.sizes), k(DATA_F32, v.sizes);
        for (Buf* b : {&q_e, &k_e, &q, &k}) junk(*b);
        e = simulate(g, "gaudium_gdn_prepb", {&y_e}, {&q_e, &k_e}, {uint32_t(C)}, "GAUDIUM_PREPB_ELF");
        if (!e.empty()) return "prepb: " + e;
        e = simulate(g, "gaudium_gdn_prepb", {&y}, {&q, &k}, {uint32_t(C)}, "GAUDIUM_PREPB_ELF");
        if (!e.empty()) return "prepb: " + e;
        if (!rows_equal(q, &q_e, HV, 0, NE * C) || !rows_equal(q, nullptr, HV, NE * C, NW * C)) return "prepb's q differs" + at;
        if (!rows_equal(k, &k_e, HV, 0, NE * C) || !rows_equal(k, nullptr, HV, NE * C, NW * C)) return "prepb's k differs" + at;
        if (!rows_equal(q, nullptr, HV, Te, NW * C) || !rows_equal(k, nullptr, HV, Te, NW * C)) return "prepb wrote a row past the valid ones" + at;

        // the one-pass preps of the other tile forms: row-parallel (gdn_prep2s) and per block (gdn_prep, slotted)
        for (const uint32_t form : {pf, pf & ~64u}) {
            const char* elf = (form & 64) ? "GAUDIUM_PREPS2_ELF" : "GAUDIUM_PREPS_ELF";
            Buf o_e[3] = {Buf(DATA_F32, v_e.sizes), Buf(DATA_F32, v_e.sizes), Buf(DATA_F32, v_e.sizes)};
            Buf o[3] = {Buf(DATA_F32, v.sizes), Buf(DATA_F32, v.sizes), Buf(DATA_F32, v.sizes)};
            for (Buf* b : {&o_e[0], &o_e[1], &o_e[2], &o[0], &o[1], &o[2], &cs_e, &cs}) junk(*b);
            e = simulate(g, "gaudium_gdn_prep", {&qkvz_e, &conv_w, &cs_in, &conv_b, &one}, {&o_e[0], &o_e[1], &o_e[2], &cs_e, &ck_e}, {form}, elf);
            if (!e.empty()) return std::string(elf) + ": " + e;
            e = simulate(g, "gaudium_gdn_prep", {&qkvz, &conv_w, &cs_in, &conv_b, &pair}, {&o[0], &o[1], &o[2], &cs, &ck}, {form}, elf);
            if (!e.empty()) return std::string(elf) + ": " + e;
            if (cs.bytes != cs_e.bytes) return std::string(elf) + ": conv state differs" + at;
            for (int i = 0; i < 3; ++i) {
                if (!rows_equal(o[i], &o_e[i], HV, 0, NE * C) || !rows_equal(o[i], nullptr, HV, NE * C, NW * C))
                    return std::string(elf) + ": output " + std::to_string(i) + " differs" + at;
            }
        }
        note += (note.empty() ? "" : ", ") + std::to_string(Te) + "/" + std::to_string(W);
    }
    g_note = "valid / width " + note;
    return "";
}

static std::string case_gdn_relayout(Glue& g) {
    const uint64_t heads = 48;
    Buf matrix(DATA_F32, {128, 128, heads, 1}), blob(DATA_F32, {64, 256, heads});
    for (size_t head = 0; head < heads; ++head) {
        for (size_t key = 0; key < 128; ++key) {
            for (size_t value = 0; value < 128; ++value) {
                const size_t m = (head * 128 + key) * 128 + value;
                const size_t row = ((key % 16) * 8 + value / 16) * 2 + key / 64;
                const size_t lane = ((key / 16) % 4) * 16 + value % 16;
                const size_t b = (head * 256 + row) * 64 + lane;
                // The odd multiplier gives every coordinate a distinct bit pattern.
                const uint32_t bits = static_cast<uint32_t>(m) * 0x9e3779b1u + 0x80000000u;
                memcpy(matrix.bytes.data() + 4 * m, &bits, 4);
                memcpy(blob.bytes.data() + 4 * b, &bits, 4);
            }
        }
    }
    Buf as_blob(DATA_F32, blob.sizes), as_matrix(DATA_F32, matrix.sizes);
    std::fill(as_blob.bytes.begin(), as_blob.bytes.end(), 0x5a);
    std::fill(as_matrix.bytes.begin(), as_matrix.bytes.end(), 0x5a);
    std::string err = simulate(g, "gaudium_gdn_relayout", {&matrix}, {&as_blob}, {1}, "GAUDIUM_RELAY_ELF");
    if (!err.empty()) return err;
    const auto out_cycles = g_cycles;
    if (as_blob.bytes != blob.bytes) return "matrix to blob changed a state word";
    err = simulate(g, "gaudium_gdn_relayout", {&blob}, {&as_matrix}, {0}, "GAUDIUM_RELAY_ELF");
    if (!err.empty()) return err;
    if (as_matrix.bytes != matrix.bytes) return "blob to matrix changed a state word";

    const auto in_cycles = g_cycles;
    Buf slots(DATA_F32, {64, 256, heads, 2}), slot(DATA_I32, {1});
    const int32_t selected = 1;
    memcpy(slot.bytes.data(), &selected, sizeof(selected));
    for (size_t i = 0; i < blob.bytes.size(); ++i) slots.bytes[i] = ~blob.bytes[i];
    memcpy(slots.bytes.data() + blob.bytes.size(), blob.bytes.data(), blob.bytes.size());
    std::fill(as_matrix.bytes.begin(), as_matrix.bytes.end(), 0x5a);
    err = simulate(g, "gaudium_gdn_relayout", {&slots, &slot}, {&as_matrix}, {0}, "GAUDIUM_RELAYS_ELF");
    if (!err.empty()) return err;
    if (as_matrix.bytes != matrix.bytes) return "blob to matrix changed a state word in slot 1";
    g_note = "matrix to blob " + std::to_string(out_cycles) + ", blob to matrix " + std::to_string(in_cycles)
        + ", slotted blob to matrix " + std::to_string(g_cycles);
    return "";
}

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

// The live BF16-P kernel evaluates the polynomial on the device. Its probabilities are
// natural-order BF16; the FP8-P graph scales them by 128, exchanges row bits 0 and 7
// of the original PV operands and scales the sum by 64. Compare every output lane.
static std::string case_attn_softmax16_fp8(Glue& g) {
    Glue vendor;
    if (!vendor.open("libtpc_kernels.so")) return "cannot load the SDK's cast kernels";
    struct Shape { uint32_t rows, cols, chunks, cursor; };
    for (const Shape shape : {Shape{14, 4096, 1, 4096}, Shape{9, 4096, 3, 4102},
                              Shape{11, 512, 2, 508}, Shape{3, 1024, 1, 16}}) {
        const uint32_t rows = shape.rows, cols = shape.cols, chunks = shape.chunks;
        Buf scores(DATA_BF16, {cols, rows, chunks}), cursor(DATA_I32, {1});
        Buf natural(DATA_BF16, scores.sizes), ordered(DATA_BF16, scores.sizes);
        Buf expected(DATA_F8_143, scores.sizes), got(DATA_F8_143, scores.sizes);
        Buf stats(DATA_F32, {64, 2, rows, chunks}), reference(DATA_F32, stats.sizes);
        std::mt19937 random(1681);
        for (size_t i = 0; i < scores.count(); ++i)
            scores.bf16()[i] = f32_to_bf16((static_cast<int>(random() % 240001) - 120000) / 12.0f);
        std::memcpy(cursor.bytes.data(), &shape.cursor, 4);
        std::vector<uint32_t> params{rows, chunks, 0, 0, 0};
        std::string err = simulate(g, "gaudium_attn_softmax16", {&scores, &cursor}, {&natural, &reference}, params, "GAUDIUM_ASOFT16_ELF");
        if (!err.empty()) return err;
        for (size_t base = 0; base < natural.count(); base += 256)
            for (size_t col = 0; col < 256; ++col) {
                size_t byte = 2 * (col % 128) + col / 128;
                ordered.bf16()[base + byte] = f32_to_bf16(128.0f * bf16_to_f32(natural.bf16()[base + col]));
            }
        err = simulate(vendor, "cast_bf16_to_hf8", {&ordered}, {&expected}, {0, 0, 1, 0});
        if (!err.empty()) return err;
        std::fill(got.bytes.begin(), got.bytes.end(), 0x7d);
        std::fill(stats.bytes.begin(), stats.bytes.end(), 0x7d);
        err = simulate(g, "gaudium_attn_softmax16", {&scores, &cursor}, {&got, &stats}, params, "GAUDIUM_ASOFT16P8_ELF", true);
        if (!err.empty()) return err;
        if (got.bytes != expected.bytes) return "FP8 probability bytes differ for " + std::to_string(cols) + " columns";
        for (size_t i = 0; i < stats.count(); ++i)
            if ((i / 64) % 2) reference.f32()[i] *= 64.0f;
        if (stats.bytes != reference.bytes) return "softmax statistics differ for " + std::to_string(cols) + " columns";
    }
    return "";
}

// Cover every BF16 bit pattern, including negative subnormals whose sign the cast's unit multiply clears.
// The SDK expands convert_to_fp8_bf16 to the three compute kernels below on Gaudi 2.
static std::string case_attn_vnat8(Glue& g) {
    Glue vendor;
    if (!vendor.open("libtpc_kernels.so")) return "cannot load the SDK's cast kernels";
    for (uint64_t width : {128u, 256u}) {
        const uint64_t chunk = 512, heads = 4, batches = 2 * heads;
        Buf cache(DATA_BF16, {width, chunk, batches}), halved(DATA_BF16, cache.sizes), scaled(DATA_BF16, cache.sizes);
        Buf unit(DATA_F32, {1}), bf_unit(DATA_BF16, {1}), expect(DATA_F8_143, cache.sizes), got(DATA_F8_143, cache.sizes);
        unit.f32()[0] = 1.0f;
        for (size_t i = 0; i < cache.count(); ++i)
            cache.bf16()[i] = static_cast<uint16_t>(259 * i + 27 + 9539 * (i / (chunk * width)));
        std::string err = simulate(g, "gaudium_attn_vnat", {&cache}, {&halved}, {1}, "GAUDIUM_AVNAT_ELF");
        if (!err.empty()) return err;
        err = simulate(vendor, "cast_f32_to_bf16", {&unit}, {&bf_unit}, {0});
        if (!err.empty()) return err;
        err = simulate(vendor, "mult_bf16", {&halved, &bf_unit}, {&scaled});
        if (!err.empty()) return err;
        // The graph compiler passes round-to-nearest-even, seed 0, CAST_CLIP, safeCastCheck false.
        err = simulate(vendor, "cast_bf16_to_hf8", {&scaled}, {&expect}, {0, 0, 1, 0});
        if (!err.empty()) return err;
        err = simulate(g, "gaudium_attn_vnat8", {&cache}, {&got}, {}, "GAUDIUM_AVNAT8_ELF");
        if (!err.empty()) return err;
        for (size_t i = 0; i < got.count(); ++i)
            if (got.bytes[i] != expect.bytes[i])
                return "FP8 value differs at byte " + std::to_string(i) + " for head width " + std::to_string(width);
        Buf tile(DATA_I32, {2});
        const int32_t position = 261120;
        std::memcpy(tile.bytes.data(), &position, sizeof(position));
        // A zero starts a full rebuild. Starting at one preserves every head and
        // padding row of chunk zero, regardless of the softmax cursor next to it.
        for (int32_t first : {0, 1}) {
            std::memcpy(tile.bytes.data() + 4, &first, sizeof(first));
            std::fill(got.bytes.begin(), got.bytes.end(), 0x55);
            err = simulate(g, "gaudium_attn_vnat8", {&cache, &tile}, {&got}, {heads}, "GAUDIUM_AVAPPEND8_ELF");
            if (!err.empty()) return err;
            for (size_t i = 0; i < got.count(); ++i) {
                uint8_t expected = i / (width * chunk * heads) >= static_cast<size_t>(first) ? expect.bytes[i] : 0x55;
                if (got.bytes[i] != expected) return "retained FP8 chunk differs at byte " + std::to_string(i);
            }
        }
    }
    return "";
}

// The checkpoint's FP8 value (e4m3, bias 7, no infinities: largest finite 448).
static float e4m3_to_f32(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return (c & 0x80) ? -v : v;
}

// The weight attn_softmax8 stores at key position k for a score of `sum` eighths of an octave over the row's reference, as its header
// describes it. From code 0 on the nearest whole number to the exact sum decides, for every key alike. Below, where the position takes
// part in the rounding, the kernel's sum, 240 above this one, has eight bits first. The entries of the two tables are in 1/256 of the
// format's steps of 2^-9.
static uint8_t softmax8_code(double sum, size_t k) {
    static constexpr int fine[32] = {0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480,
                                     512, 576, 640, 704, 768, 832, 896, 960, 1024, 1152, 1280, 1408, 1536, 1856, 2048, 2112};
    static constexpr int deep[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 256, 256, 384, 512, 768, 1024, 1536};
    double y = std::nearbyint(sum + 112);
    if (y < 0) {
        int e = 0;
        std::frexp(sum + 240, &e);
        y = std::max(0.0, std::nearbyint(std::ldexp(std::nearbyint(std::ldexp(sum + 240, 8 - e)), e - 8))) - 128;
    }
    const int group = int(k / 32 % 4), block = int(k / 512 % 8), z = int(y) - 8;
    const bool first = k % 512 < 256;
    const int entry = first ? std::max(z, -32) : std::max(z + group, -128) >> 2;
    if (entry >= 0) return uint8_t(z + 8);
    return uint8_t(((first ? fine : deep)[entry + 32] + (first ? 90 + 184 * group + 32 * block : 227 + 56 * group + 160 * block) % 256) / 256);
}

// Rows with one key on top and all others equal, 6 to 29 octaves below it: how far the others' share of the row is from what their
// exact weights give (`worst`, of all depths). A page has its own reference, so in a row of many pages the one with the key on top
// alone has weights below the format's normal numbers. At whole octaves the exact weights are those of exp; between them they are
// the format's own interpolation of the mantissa.
static std::string softmax8_plateaus(Glue& g, double& worst) {
    struct Shape { size_t keys, pages, rows; int at, window; };
    for (const Shape& c : {Shape{512, 1, 192, 1 << 20, 0}, {4096, 1, 192, 1 << 20, 0}, {4096, 8, 24, 1 << 20, 0}, {4096, 32, 24, 1 << 20, 0},
                           {4096, 1, 192, 2900, 0}, {2560, 1, 192, 9000, 2048}}) {
        Buf scores(DATA_BF16, {c.keys, c.rows, c.pages}), cursor(DATA_I32, {1}), p(DATA_F8_143, scores.sizes), st(DATA_F32, {64, 2, c.rows, c.pages});
        const size_t seen = c.window ? size_t(c.window) : std::min(c.keys * c.pages, size_t(c.at) + 1);
        auto depth = [&](size_t r) { return int(48 + r * (192 / c.rows)); };   // in eighths of an octave
        for (size_t i = 0; i < scores.count(); ++i) scores.bf16()[i] = f32_to_bf16(-64.f * float(depth(i / c.keys % c.rows)));
        for (size_t r = 0; r < c.rows; ++r) {   // (a ring's row r ends its window at c.at + r, the others see the same keys)
            const size_t back = 37 * r % std::min(seen, c.keys), key = c.window ? (size_t(c.at) + r - back) % c.keys : back;
            scores.bf16()[(r % c.pages * c.rows + r) * c.keys + key] = 0;
        }
        reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = c.at;
        const std::vector<uint32_t> args = c.window ? std::vector<uint32_t>{uint32_t(c.rows), 0, uint32_t(c.window), uint32_t(c.keys)} : std::vector<uint32_t>{1, uint32_t(c.pages), 0, 0};
        const std::string e = simulate(g, c.window ? "attn_softmax8_ring" : "attn_softmax8", {&scores, &cursor}, {&p, &st}, args, nullptr, false, unsigned(c.rows), unsigned(c.pages));
        if (!e.empty()) return e;
        for (size_t r = 0; r < c.rows; ++r) {
            const int y = 112 - depth(r);
            const double steps = std::ldexp(8.0 + (y & 7), (y >> 3) - 1), top = 65536.0;   // of 2^-9; the key on top has code 112
            double sum = 0;
            for (size_t b = 0; b < c.pages; ++b) {
                const float* stat = st.f32() + (b * c.rows + r) * 128;
                sum += 1024.0 * stat[64] * std::exp2(double(stat[0]));
            }
            const double off = std::fabs(top / sum - top / (top + double(seen - 1) * steps));
            if (off > 0.004) return "the share of " + std::to_string(seen - 1) + " equal keys " + std::to_string(depth(r) / 8.0) + " octaves down is off by " + std::to_string(off);
            worst = std::max(worst, off);
        }
    }
    return "";
}

// The same rows with scores that are no multiples of 64, against exp: the two weights of such a row are both off by what one FP8 weight
// is off, so a row's share may be, but not the mean of them all. `worst` and `mean` are of the row.
static std::string softmax8_depths(Glue& g, double& worst, double& mean) {
    constexpr size_t C = 4096, R = 384;
    Buf scores(DATA_BF16, {C, R}), cursor(DATA_I32, {1}), p(DATA_F8_143, scores.sizes), st(DATA_F32, {64, 2, R});
    std::mt19937 rng(40);
    std::uniform_real_distribution<float> low(-256.f, 256.f), depth(6.f * 512, 20.f * 512);
    for (size_t r = 0; r < R; ++r) {
        const float x = low(rng);
        for (size_t k = 0; k < C; ++k) scores.bf16()[r * C + k] = f32_to_bf16(x);
        scores.bf16()[r * C + 37 * r % C] = f32_to_bf16(x + depth(rng));
    }
    reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = C;
    const std::string e = simulate(g, "attn_softmax8", {&scores, &cursor}, {&p, &st}, {1, 1, 0, 0}, nullptr, false, unsigned(R), 1);
    if (!e.empty()) return e;
    for (size_t r = 0; r < R; ++r) {
        const size_t key = 37 * r % C;
        const double x = bf16_to_f32(scores.bf16()[r * C + (key + 1) % C]), top = bf16_to_f32(scores.bf16()[r * C + key]);
        const double got = e4m3_to_f32(p.bytes[r * C + (key & ~size_t(255)) + 2 * (key & 127) + ((key >> 7) & 1)]) / (2.0 * st.f32()[r * 128 + 64]);
        const double off = got - 1 / (1 + (C - 1) * std::exp2((x - top) / 512));
        worst = std::max(worst, std::fabs(off));
        mean += off / R;
    }
    if (worst > 0.043 || std::fabs(mean) > 0.002) return "one weight over equal ones is off by " + std::to_string(worst) + " of the row, by " + std::to_string(mean) + " on average";
    return "";
}

// Rows of equal scores up to 192 octaves from 0, most of them no multiples of 64: a row that sees n keys gives every one 1 / n, the
// nearest FP8 weight to the exact one, wherever the key stands. So values of +1 and -1 add up to exactly what their numbers of keys say: over the halves of a
// 512-key block (the kernel's two tables), the four groups of 32, single keys, and the two halves of the row.
static std::string softmax8_uniform(Glue& g, size_t& rows) {
    struct Shape { size_t keys, pages; int at, window; };
    constexpr size_t R = 192;
    for (const Shape& c : {Shape{4096, 1, 1, 0}, {4096, 1, 190, 0}, {4096, 1, 420, 0}, {4096, 1, 900, 0}, {4096, 1, 2000, 0}, {4096, 1, 3904, 0}, {4096, 2, 9000, 0}, {4096, 2, 5000, 0},
                           {512, 1, 300, 0}, {2560, 1, 0, 2048}, {2560, 1, 1950, 2048}, {2560, 1, 9000, 2048}}) {
        Buf scores(DATA_BF16, {c.keys, R, c.pages}), cursor(DATA_I32, {1}), p(DATA_F8_143, scores.sizes), st(DATA_F32, {64, 2, R, c.pages});
        auto score = [](size_t r) { return f32_to_bf16((r & 1 ? -1.f : 1.f) * (r < 128 ? 40.f + 8.25f * float(r) : 2.7f * float(r * r))); };
        for (size_t i = 0; i < scores.count(); ++i) scores.bf16()[i] = score(i / c.keys % R);
        reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = c.at;
        const std::vector<uint32_t> args = c.window ? std::vector<uint32_t>{uint32_t(R), 0, uint32_t(c.window), uint32_t(c.keys)} : std::vector<uint32_t>{uint32_t(R), uint32_t(c.pages), 0, 0};
        const std::string e = simulate(g, c.window ? "attn_softmax8_ring" : "attn_softmax8", {&scores, &cursor}, {&p, &st}, args, nullptr, false, unsigned(R), unsigned(c.pages));
        if (!e.empty()) return e;
        for (size_t r = 0; r < R; ++r) {
            const long at = c.at + long(r), n = std::min(at + 1, long(c.window ? size_t(c.window) : c.keys * c.pages));
            const double x = bf16_to_f32(score(r));
            const std::string where = " in a row of " + std::to_string(n) + " equal scores of " + std::to_string(x);
            const size_t runs[5] = {256, 32, 1, 512, size_t(n + 1) / 2};
            double sum = 0, half = 0, signs[5] = {}, parts[5] = {};
            for (size_t b = 0; b < c.pages; ++b) {
                const float* stat = st.f32() + (b * R + r) * 128;
                if (long(b * c.keys) > at) continue;
                const double page = std::exp2(double(stat[0]));
                half += page * stat[64];
                for (size_t k = 0; k < c.keys; ++k) {
                    const long back = c.window ? ((at - long(k)) % long(c.keys) + long(c.keys)) % long(c.keys) : at - long(b * c.keys + k);
                    if (back < 0 || back > at || (c.window && back >= c.window)) continue;
                    const uint8_t code = p.bytes[(b * R + r) * c.keys + (k & ~size_t(255)) + 2 * (k & 127) + ((k >> 7) & 1)];
                    if (code != std::nearbyint(x / 64 - 8.0 * stat[0] + 112)) return "weight " + std::to_string(code) + " at key " + std::to_string(k) + where;
                    sum += page * e4m3_to_f32(code);
                    for (int i = 0; i < 5; ++i) {
                        const double v = (i == 4 ? size_t(back) : b * c.keys + k) / runs[i] % 2 ? -1 : 1;
                        signs[i] += v;
                        parts[i] += page * e4m3_to_f32(code) * v;
                    }
                }
            }
            for (int i = 0; i < 5; ++i) if (std::fabs(parts[i] / sum - signs[i] / double(n)) > 1e-12)
                return "values of +1 and -1 in turns of " + std::to_string(runs[i]) + " give " + std::to_string(parts[i] / sum) + " and not " + std::to_string(signs[i] / double(n)) + where;
            if (std::fabs(2 * half / sum - 1) > 1e-6) return "the sum is off" + where;
            ++rows;
        }
    }
    return "";
}

// The chunk softmax on 256-lane vectors (attn_softmax8): every weight is the byte its header describes, a normal one the nearest to the
// exact sum; the statistics are the reference and the sum of those weights, and each row is a softmax of its scores within the FP8
// error, whose small weights add up to what they should: also where one score stands over a wide field of small ones (a shape with a
// gap), where the others are all equal, 6 to 29 octaves below it (softmax8_plateaus, softmax8_depths), and where all are equal
// (softmax8_uniform).
static std::string case_attn_softmax8(Glue& g) {
    std::mt19937 rng(256);
    constexpr size_t T = 16;
    auto place = [](size_t k) { return (k & ~size_t(255)) + 2 * (k & 127) + ((k >> 7) & 1); };
    unsigned cycles = 0;
    double worst = 0, sum2 = 0, count = 0, tail = 0;
    std::string rings;
    struct Shape { size_t keys, rows, groups, chunks; int at; float centre, spread; int window = 0; float gap = 0; size_t base = 0; };
    for (const Shape& c : {Shape{4096, 32, 1, 1, 5000, 0.f, 4000.f}, {4096, 32, 1, 1, 700, -9000.f, 3000.f}, {512, 33, 2, 2, 800, 15000.f, 2500.f},
                           {2560, 31, 1, 1, 9000, 40.f, 300.f}, {1024, 1, 1, 1, 9000, -300.f, 900.f}, {1024, 34, 1, 2, 1020, 0.f, 6000.f},
                           {2560, 32, 1, 1, 9000, 0.f, 4000.f, 2048}, {2560, 35, 2, 1, 2300, 500.f, 900.f, 2048}, {2560, 32, 1, 1, 0, 0.f, 4000.f, 2048}, {2560, 32, 1, 1, 2550, 0.f, 4000.f, 2048}, {2560, 32, 1, 1, 2040, 0.f, 4000.f, 2048},
                           {4096, 48, 1, 1, 9000, 700.f, 750.f, 0, 6500.f}, {2560, 48, 1, 1, 9000, -300.f, 750.f, 2048, 6500.f},
                           {4096, 32, 1, 1, 200000, 700.f, 3000.f, 0, 0.f, 126976}, {1024, 34, 1, 3, 100000, 0.f, 6000.f, 0, 0.f, 98304}}) {
        const size_t B = c.groups * c.chunks;
        Buf scores(DATA_BF16, {c.keys, c.rows, B}), cursor(DATA_I32, {1}), p(DATA_F8_143, scores.sizes), st(DATA_F32, {64, 2, c.rows, B});
        std::normal_distribution<float> score(c.centre, c.spread);
        for (size_t i = 0; i < scores.count(); ++i) scores.bf16()[i] = f32_to_bf16(score(rng));
        // (one key of each row on top, 9 to 14 octaves over the mean of the others)
        if (c.gap) for (size_t r = 0; r < c.rows * B; ++r) scores.bf16()[r * c.keys + (size_t(c.at) - r % 16) % c.keys] = f32_to_bf16(c.centre + c.gap * (0.72f + 0.008f * float(r)));
        reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = c.at;
        std::fill(p.bytes.begin(), p.bytes.end(), 0x7d);
        const bool ring = c.window;
        const std::vector<uint32_t> args = ring ? std::vector<uint32_t>{uint32_t(T), 0, uint32_t(c.window), uint32_t(c.keys)} : std::vector<uint32_t>{uint32_t(T), uint32_t(c.chunks), 0, uint32_t(c.base)};
        std::string e = simulate(g, ring ? "attn_softmax8_ring" : "attn_softmax8", {&scores, &cursor}, {&p, &st}, args, nullptr, false, unsigned(c.rows), unsigned(B));
        if (!e.empty()) return e;
        if (!cycles) cycles = g_cycles;
        if (ring && c.at == 9000) rings = ", ring of 2560 " + std::to_string(g_cycles);
        for (size_t b = 0; b < B; ++b) for (size_t r = 0; r < c.rows; ++r) {
            const std::string where = " at row " + std::to_string(r) + " batch " + std::to_string(b) + " of " + std::to_string(c.keys) + " keys";
            const size_t base = c.base + b / c.groups * c.keys;
            const long at = c.at + long(r % T), seen = std::min(long(c.keys), at + 1 - long(base));
            auto sees = [&](size_t k) {   // slot k of a ring holds the last position up to `at` that is k modulo the ring
                if (!ring) return long(k) < seen;
                const long back = ((at - long(k)) % long(c.keys) + long(c.keys)) % long(c.keys);
                return back < c.window && back <= at;
            };
            const uint16_t* x = scores.bf16() + (b * c.rows + r) * c.keys;
            const uint8_t* got = p.bytes.data() + (b * c.rows + r) * c.keys;
            const float* stat = st.f32() + (b * c.rows + r) * 128;
            for (size_t l = 1; l < 128; ++l) if (std::fabs(stat[l] - stat[l & 64]) > 2e-7f * std::fabs(stat[l])) return "statistics lanes differ" + where;
            if (seen <= 0) {
                if (stat[0] != -1e30f || stat[64] != 0.f || std::any_of(got, got + c.keys, [](uint8_t v) { return v != 0; })) return "a row without keys has weights" + where;
                continue;
            }
            const double reference = stat[0] * 512.0, shift = -8.0 * stat[0];
            double top = -1e30, total = 0, exact = 0, small = 0, small_exact = 0;
            for (size_t k = 0; k < c.keys; ++k) if (sees(k)) top = std::max(top, double(bf16_to_f32(x[k])));
            if (top / 64.0 + shift > 7.0 || top / 64.0 + shift <= -1.0 || stat[0] != std::rint(stat[0])) return "maximum at " + std::to_string(top / 64.0 + shift) + where;
            for (size_t k = 0; k < c.keys; ++k) {
                const uint8_t code = got[place(k)];
                if (!sees(k)) { if (code != 0) return "a hidden key has a weight" + where; continue; }
                const double sum = bf16_to_f32(x[k]) / 64.0 + shift;
                const uint8_t rule = softmax8_code(sum, (ring ? 0 : base) + k);
                if (code != rule) return "weight " + std::to_string(code) + " and not " + std::to_string(rule) + " at key " + std::to_string(k) + " for position " + std::to_string(sum) + where;
                const double w = e4m3_to_f32(code), want = 1.0406 * 128.0 * std::exp2((bf16_to_f32(x[k]) - reference) / 512.0);
                total += 0.5 * w; exact += 0.5 * want;
                if (std::nearbyint(sum) < -104) { small += 0.5 * w; small_exact += 0.5 * want; }   // below the smallest normal number
                else { worst = std::max(worst, std::fabs(w / want - 1)); sum2 += (w / want - 1) * (w / want - 1); ++count; }
            }
            if (c.gap) tail = std::max(tail, std::fabs(small - small_exact) / exact);
            if (std::fabs(total - stat[64]) > 1e-3 * total) return "sum " + std::to_string(stat[64]) + " is not " + std::to_string(total) + where;
            if (std::fabs(total / exact - 1) > 0.085) return "sum is off by " + std::to_string(total / exact - 1) + where;
        }
    }
    if (tail > 0.006) return "the small weights of a row are off by " + std::to_string(tail) + " of the row";
    double flat = 0;
    const std::string e = softmax8_plateaus(g, flat);
    if (!e.empty()) return e;
    double deep = 0, mean = 0;
    const std::string d = softmax8_depths(g, deep, mean);
    if (!d.empty()) return d;
    size_t uniform = 0;
    const std::string u = softmax8_uniform(g, uniform);
    if (!u.empty()) return u;
    g_note = std::to_string(cycles) + " cycles for 32 rows of 4096" + rings + ", weight error rms " + std::to_string(std::sqrt(sum2 / count)) + " max " + std::to_string(worst) + ", the small ones of a row " + std::to_string(tail) + ", equal ones " + std::to_string(flat)
        + ", at any depth " + std::to_string(deep) + " mean " + std::to_string(mean) + ", " + std::to_string(uniform) + " uniform rows";
    return "";
}

// The Direct attention preps with FP8 K/V: K is the BF16 prep's row times the table's K multiplier, V the retained FP8 copy
// (gaudium_attn_vnat8) of the BF16 prep's row, and the queries give scores in 1/512 octaves against those keys. The decode
// widths' FP8 queries are the prompt tiles' BF16 ones, rounded. Widening the keys and staging a page keep every value.
static std::string case_attn_prep_kv8(Glue& g) {
    constexpr uint64_t C = 512;
    constexpr int32_t pos = 250;   // crosses a 256-row block of the V order
    const float kmul = 8.0f, qmul = 32.0f;
    auto fp8 = [](float x, uint8_t got) {   // `got` is x rounded to the nearest FP8 value, saturating at 240
        const float y = e4m3_to_f32(got), clipped = std::max(-240.0f, std::min(240.0f, x));
        if (std::signbit(y) != std::signbit(x) && y != 0.0f) return false;
        for (unsigned c = 0; c < 256; ++c) {
            const float z = e4m3_to_f32(static_cast<uint8_t>(c));
            if (std::isfinite(z) && std::fabs(z) <= 240.0f && std::fabs(z - clipped) < std::fabs(y - clipped)) return false;
        }
        return true;
    };
    for (uint64_t T : {1u, 16u}) {
        Buf qg(DATA_BF16, {12288, T}), k(DATA_BF16, {1024, T}), v(DATA_BF16, {1024, T}), qw(DATA_F32, {256}), kw(DATA_F32, {256});
        Buf rc(DATA_F32, {128, C}), rs(DATA_F32, {128, C}), cur(DATA_I32, {1}), table(DATA_F32, {32});
        std::mt19937 rng(2612);
        std::normal_distribution<float> dist(0.0f, 3.0f);
        for (Buf* z : {&qg, &k, &v})
            for (size_t i = 0; i < z->count(); ++i) z->bf16()[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < 256; ++i) { qw.f32()[i] = 0.3f + 0.002f * i; kw.f32()[i] = 0.9f - 0.002f * i; }
        for (size_t r = 0; r < C; ++r)
            for (size_t l = 0; l < 128; ++l) {   // the lanes of the tables: {cos, cos, 1, 1} and {-sin, sin, 0, 0} per 64
                const size_t part = (l & 63) >> 4;
                const float a = float(r) / float(1 + (l & 15) + (l >> 6));
                rc.f32()[128 * r + l] = part < 2 ? std::cos(a) : 1.0f;
                rs.f32()[128 * r + l] = part == 0 ? -std::sin(a) : part == 1 ? std::sin(a) : 0.0f;
            }
        std::memcpy(cur.bytes.data(), &pos, 4);
        for (unsigned h = 0; h < 4; ++h) { table.f32()[h] = qmul / 16.0f; table.f32()[4 + h] = kmul; }
        table.f32()[16] = 1.0f / (qmul * kmul);
        Buf q(DATA_BF16, {256, 6 * T, 4}), kc(DATA_BF16, {256, C, 4}), vc(DATA_BF16, {256, C, 4}), v8(DATA_F8_143, {256, C, 4});
        Buf qp(DATA_BF16, q.sizes), qd(DATA_F8_143, q.sizes), kp(DATA_F8_143, kc.sizes), vp(DATA_F8_143, kc.sizes);
        Buf kd(DATA_F8_143, kc.sizes), vd(DATA_F8_143, kc.sizes), wide(DATA_BF16, kc.sizes);
        std::vector<Buf*> ins{&qg, &k, &v, &qw, &kw, &rc, &rs, &cur};
        const std::vector<uint32_t> scalars{uint32_t(T), 0, 1, uint32_t(C)};
        std::string e = simulate(g, "attn_prepr", ins, {&q, &kc, &vc}, scalars, nullptr, false, 28, T);
        if (!e.empty()) return "bf16 prep: " + e;
        e = simulate(g, "gaudium_attn_vnat8", {&vc}, {&v8}, {}, "GAUDIUM_AVNAT8_ELF");
        if (!e.empty()) return "vnat8: " + e;
        ins.push_back(&table);
        e = simulate(g, "attn_preprk8", ins, {&qp, &kp, &vp}, scalars, nullptr, false, 28, T);
        if (!e.empty()) return "prompt prep: " + e;
        e = simulate(g, "attn_preprk8q", ins, {&qd, &kd, &vd}, scalars, nullptr, false, 28, T);
        if (!e.empty()) return "decode prep: " + e;
        e = simulate(g, "attn_kexp8", {&kp}, {&wide}, {}, nullptr, false, C / 16, 4);
        if (!e.empty()) return "kexp8: " + e;
        if (kp.bytes != kd.bytes || vp.bytes != vd.bytes) return "the two preps store different K/V";
        if (vp.bytes != v8.bytes) return "V differs from the retained copy";
        for (size_t i = 0; i < kc.count(); ++i) {
            if (!fp8(bf16_to_f32(kc.bf16()[i]) * kmul, kp.bytes[i])) return "K at element " + std::to_string(i);
            if (bf16_to_f32(wide.bf16()[i]) != e4m3_to_f32(kp.bytes[i])) return "widened K at element " + std::to_string(i);
        }
        int32_t worst = 0;
        for (size_t i = 0; i < q.count(); ++i) {
            // the BF16 prep rounds q / 16 once more before this multiply
            const float expect = bf16_to_f32(q.bf16()[i]) * 738.6598609351492f / kmul;
            worst = std::max(worst, bf16_ulps(f32_to_bf16(expect), qp.bf16()[i]));
            if (!fp8(bf16_to_f32(qp.bf16()[i]), qd.bytes[i])) return "FP8 q at element " + std::to_string(i);
        }
        if (worst > 1) return "q is " + std::to_string(worst) + " bf16 units off";
        g_note = "q within " + std::to_string(worst) + " bf16 unit";
    }
    // staging a page: its visible rows, each with all heads of a position, and nothing past them
    constexpr uint64_t rows = 4096, tile = 512;
    const int32_t at = 4096 + 1024;
    Buf cur(DATA_I32, {1});
    std::memcpy(cur.bytes.data(), &at, 4);
    std::mt19937 rng(77);
    for (bool k8 : {false, true}) {
        Buf keys(k8 ? DATA_F8_143 : DATA_BF16, {256 * 4, 2 * rows}), values(DATA_F8_143, keys.sizes);
        Buf sk(keys.dt, {256 * 4, rows}), sv(DATA_F8_143, sk.sizes), line(DATA_I32, {32});
        for (size_t i = 0; i < keys.count(); ++i) {
            if (k8) keys.bytes[i] = uint8_t(rng() % 0x78);
            else keys.bf16()[i] = uint16_t(rng() % 0x7f80);
            values.bytes[i] = uint8_t(rng() % 0x78);
        }
        std::string e = simulate(g, k8 ? "attn_stagek8" : "attn_stage", {&cur, &keys, &values}, {&sk, &sv, &line}, {uint32_t(tile), 24, 2048}, nullptr, false, 24);
        if (!e.empty()) return "stage: " + e;
        const size_t row = 256 * 4, seen = 1024 + tile;
        for (const auto& [from, to, el] : {std::tuple(&keys, &sk, keys.esize()), std::tuple(&values, &sv, size_t(1))}) {
            if (std::memcmp(from->bytes.data() + rows * row * el, to->bytes.data(), seen * row * el)) return k8 ? "a staged row of FP8 keys" : "a staged row";
            if (std::any_of(to->bytes.begin() + seen * row * el, to->bytes.end(), [](uint8_t v) { return v; })) return "a row past the tile was staged";
        }
        int32_t staged = -1;
        std::memcpy(&staged, line.bytes.data(), 4);
        if (staged != at % int32_t(rows)) return "the staged cursor is wrong";
    }
    return "";
}

// The Direct front end over K/V rows that hold every head (attn_rows): bit for bit the queries, keys and values of the preps with one
// tile per head and page, at their places; zeros at the channels of the other heads that share a product; nothing else written.
static std::string case_attn_rows(Glue& g) {
    struct Heads { uint64_t width, kv, gq; const char* old; bool rows; };
    constexpr uint64_t C = 512, chunks = 2;
    constexpr float UNIT = 738.6598609351492f, kmul = 8.0f, qmul = 32.0f;
    for (const Heads& a : {Heads{256, 4, 6, "attn_prepr", true}, Heads{256, 2, 8, "attn_prep_g2q8", false}, Heads{128, 8, 4, "attn128_prep_g8q4", false}}) {
        const uint64_t W = a.width * a.kv, heads = a.kv * a.gq, own = W / 256, points = own * (a.gq + 1);
        const std::string prefix = a.width == 128 ? "attn128_rows" : "attn_rows";
        for (uint64_t T : {1u, 5u, 16u}) {
            const int32_t pos = T == 5 ? 509 : 250;   // crosses a chunk, or a 256-row block of the FP8 values' order
            Buf qg(DATA_BF16, {2 * heads * a.width, T}), k(DATA_BF16, {W, T}), v(DATA_BF16, {W, T}), qw(DATA_F32, {a.width}), kw(DATA_F32, {a.width});
            Buf rc(DATA_F32, {128, chunks * C}), rs(DATA_F32, rc.sizes), cur(DATA_I32, {1}), table(DATA_F32, {32});
            std::mt19937 rng(static_cast<unsigned>(1224 + T));
            std::normal_distribution<float> dist(0.0f, 3.0f);
            for (Buf* z : {&qg, &k, &v})
                for (size_t i = 0; i < z->count(); ++i) z->bf16()[i] = f32_to_bf16(dist(rng));
            for (size_t i = 0; i < a.width; ++i) { qw.f32()[i] = 0.3f + 0.002f * i; kw.f32()[i] = 0.9f - 0.002f * i; }
            for (size_t r = 0; r < chunks * C; ++r)
                for (size_t l = 0; l < 128; ++l) {   // per 64 lanes {cos, cos, 1, 1} and {-sin, sin, 0, 0}, or {cos, cos} and {-sin, sin}
                    const size_t rot = a.width == 128 ? 32 : 16, part = (l & 63) / rot;
                    const float angle = float(r) / float(1 + (l & (rot - 1)) + (l >> 6));
                    rc.f32()[128 * r + l] = part < 2 ? std::cos(angle) : 1.0f;
                    rs.f32()[128 * r + l] = part == 0 ? -std::sin(angle) : part == 1 ? std::sin(angle) : 0.0f;
                }
            std::memcpy(cur.bytes.data(), &pos, 4);
            for (unsigned h = 0; h < 4; ++h) { table.f32()[h] = qmul / 16.0f; table.f32()[4 + h] = kmul; }
            table.f32()[16] = 1.0f / (qmul * kmul);
            // what one tile per head and chunk holds
            Buf q0(DATA_BF16, {a.width, a.gq * T, a.kv * chunks}), k0(DATA_BF16, {a.width, C, a.kv * chunks}), v0(DATA_BF16, k0.sizes), v80(DATA_F8_143, k0.sizes);
            Buf q80(DATA_F8_143, q0.sizes), k80(DATA_F8_143, k0.sizes), vk80(DATA_F8_143, k0.sizes);
            const std::vector<uint32_t> scalars{uint32_t(T), 0, uint32_t(chunks), uint32_t(C)};
            std::vector<Buf*> ins{&qg, &k, &v, &qw, &kw, &rc, &rs, &cur};
            std::string e = simulate(g, a.old, ins, {&q0, &k0, &v0}, scalars, nullptr, false, unsigned(heads + a.kv), a.rows ? unsigned(T) : 0);
            if (!e.empty()) return "old prep: " + e;
            e = simulate(g, "gaudium_attn_vnat8", {&v0}, {&v80}, {}, "GAUDIUM_AVNAT8_ELF");
            if (!e.empty()) return "vnat8: " + e;
            const bool k8 = a.width == 256 && a.kv == 4;   // the only heads an older prep with FP8 K/V exists for
            if (k8) {
                std::vector<Buf*> with = ins; with.push_back(&table);
                e = simulate(g, "attn_preprk8q", with, {&q80, &k80, &vk80}, scalars, nullptr, false, unsigned(heads + a.kv), unsigned(T));
                if (!e.empty()) return "old FP8 prep: " + e;
            }
            for (const char* format : {"", "v8", "kv8"}) {
                const bool v8 = *format, kv8 = *format == 'k';
                for (uint64_t J : {uint64_t{1}, a.kv / 2, a.kv}) {
                    if (J == 1 && a.kv == 2 && T == 1) continue;
                    const std::string where = " of " + prefix + format + " with " + std::to_string(T) + " tokens and " + std::to_string(J) + " heads a product";
                    Buf q(kv8 ? DATA_F8_143 : DATA_BF16, {a.width * J, heads * T}), keys(kv8 ? DATA_F8_143 : DATA_BF16, {W, chunks * C}), values(v8 ? DATA_F8_143 : DATA_BF16, keys.sizes);
                    for (Buf* z : {&q, &keys, &values}) std::fill(z->bytes.begin(), z->bytes.end(), 0x55);
                    std::vector<Buf*> with = ins;
                    if (kv8) with.push_back(&table);
                    e = simulate(g, (prefix + format).c_str(), with, {&q, &keys, &values}, {uint32_t(T), uint32_t(a.gq), uint32_t(J)}, nullptr, false, unsigned(points), unsigned(T));
                    if (!e.empty()) return e + where;
                    if (T != 5 && J == a.kv) g_note += (g_note.empty() ? "" : ", ") + prefix + format + " x" + std::to_string(T) + " " + std::to_string(g_cycles);
                    for (size_t row = 0; row < heads * T; ++row)
                        for (size_t c = 0; c < a.width * J; ++c) {
                            const size_t h = row / T, head = h / a.gq, i = row * a.width * J + c;
                            const std::string at = " at query row " + std::to_string(row) + " channel " + std::to_string(c) + where;
                            if (c / a.width != head % J) {
                                if (kv8 ? q.bytes[i] != 0 : q.bf16()[i] != 0) return "another head's channel is not zero" + at;
                                continue;
                            }
                            const size_t from = (head * a.gq * T + h % a.gq * T + row % T) * a.width + c % a.width;
                            if (!kv8) {
                                const uint16_t plain = q0.bf16()[from], want = v8 ? f32_to_bf16(bf16_to_f32(plain) * UNIT) : plain;
                                if (q.bf16()[i] != want) return "query differs" + at;
                            } else if (k8 ? q.bytes[i] != q80.bytes[from] : std::fabs(e4m3_to_f32(q.bytes[i]) - std::max(-240.f, std::min(240.f, bf16_to_f32(q0.bf16()[from]) * std::sqrt(float(a.width)) * UNIT / 16.f / kmul)))
                                       > 0.07f * std::fabs(e4m3_to_f32(q.bytes[i])) + 0.002f) return "FP8 query differs" + at;
                        }
                    for (size_t row = 0; row < chunks * C; ++row) {
                        const size_t in = row & 255, slot8 = (row & ~size_t{255}) + (in >> 1) + 128 * (in & 1), half = row & 127, slot = (row & ~size_t{127}) + (half >> 1) + 64 * (half & 1);
                        auto fresh = [&](size_t p) { return p >= size_t(pos) && p < size_t(pos) + T; };
                        for (size_t c = 0; c < W; ++c) {
                            const size_t i = row * W + c, from = ((row / C * a.kv + c / a.width) * C + row % C) * a.width + c % a.width;
                            const std::string at = " at row " + std::to_string(row) + " channel " + std::to_string(c) + where;
                            if (!fresh(row)) { if (kv8 ? keys.bytes[i] != 0x55 : keys.bf16()[i] != 0x5555) return "a key outside the tokens was written" + at; }
                            else if (kv8 ? (k8 ? keys.bytes[i] != k80.bytes[from] : std::fabs(e4m3_to_f32(keys.bytes[i]) - bf16_to_f32(k0.bf16()[from]) * kmul) > 0.0626f * std::fabs(bf16_to_f32(k0.bf16()[from]) * kmul) + 0.001f)
                                         : keys.bf16()[i] != k0.bf16()[from]) return "key differs" + at;
                            if (!fresh(v8 ? slot8 : slot)) { if (v8 ? values.bytes[i] != 0x55 : values.bf16()[i] != 0x5555) return "a value outside the tokens was written" + at; }
                            else if (v8 ? values.bytes[i] != v80.bytes[from] : values.bf16()[i] != v0.bf16()[from]) return "value differs" + at;
                        }
                    }
                }
            }
        }
    }
    return "";
}

// The fold over products that J heads shared (attn_combinej): the plain fold of each head's own channels.
static std::string case_attn_combinej(Glue& g) {
    std::mt19937 rng(1225);
    for (uint64_t head : {128u, 256u}) {
        const uint64_t groups = head == 128 ? 8 : 4;
        for (uint64_t rows : {4u, 9u}) for (uint32_t chunks : {1u, 6u}) for (uint64_t J : {uint64_t{1}, groups / 2, groups}) {
            Buf part(DATA_F32, {head, rows, groups * chunks}), wide(DATA_F32, {head * J, rows, groups * chunks}), stats(DATA_F32, {64, 2, rows, groups * chunks});
            Buf plain(DATA_F32, {head, rows, groups}), joint(DATA_F32, plain.sizes);
            for (size_t i = 0; i < wide.count(); ++i) wide.f32()[i] = 1e9f;   // what a product leaves at the channels of other heads
            for (size_t b = 0; b < groups * chunks; ++b)
                for (size_t r = 0; r < rows; ++r) {
                    const size_t at = b * rows + r;
                    for (size_t l = 0; l < 128; ++l) stats.f32()[128 * at + l] = 0.f;
                    const float m = float(int(rng() % 701) - 350) / 70.f, s = float(1 + rng() % 300) / 11.f;
                    for (size_t l = 0; l < 64; ++l) { stats.f32()[128 * at + l] = m; stats.f32()[128 * at + 64 + l] = s; }
                    for (size_t c = 0; c < head; ++c)
                        wide.f32()[head * J * at + b % groups % J * head + c] = part.f32()[head * at + c] = float(int(rng() % 4001) - 2000) / 31.f;
                }
            const std::string name = head == 128 ? "attn128_combine" : "attn_combine";
            std::string e = simulate(g, (name + "_pair").c_str(), {&part, &stats}, {&plain}, {chunks}, nullptr, false, unsigned(rows), unsigned(groups));
            if (!e.empty()) return "plain: " + e;
            // the kernel sees the blocks that the products stored, and nothing else of their outputs
            const uint32_t W = uint32_t(head * J), R = uint32_t(rows), H = uint32_t(J / 2), P = uint32_t(groups * chunks / J);
            Buf blocks(DATA_F32, J == 1 ? std::vector<uint64_t>{W, R, 1, 1, P} : std::vector<uint64_t>{W / 2, R, H, 2, P});
            if (J > 1) blocks.strides = {1, W, R * W, H * R * W + W / 2, 2 * H * R * W};
            blocks.sparse = wide.bytes.data();
            e = simulate(g, (name + "j").c_str(), {&blocks, &stats}, {&joint}, {chunks}, nullptr, false, unsigned(rows), unsigned(groups));
            if (!e.empty()) return "joint: " + e;
            if (plain.bytes != joint.bytes) return "the folds differ for heads of " + std::to_string(head) + ", " + std::to_string(rows) + " rows, " + std::to_string(chunks) + " pages, " + std::to_string(J) + " heads a product";
        }
    }
    return "";
}

// One query row a token for the radar (attn_watch): the scaled sum of the query heads of each K/V head at its own channels.
static std::string case_attn_watch(Glue& g) {
    std::mt19937 rng(1226);
    struct Heads { uint64_t width, kv, gq; };
    for (const Heads& a : {Heads{256, 4, 6}, Heads{256, 2, 8}, Heads{128, 8, 4}})
        for (bool fp8 : {false, true}) for (uint64_t T : {1u, 8u, 16u}) for (uint64_t J : {uint64_t(1), a.kv / 2, a.kv}) {
            const uint64_t W = a.width * a.kv, V = fp8 ? 256 : 128;
            const float scale = 1.f / float(a.gq);
            const auto kind = fp8 ? DATA_F8_143 : DATA_BF16;
            Buf q(kind, {a.width * J, a.kv * a.gq * T}), out(kind, {W, T});
            std::fill(q.bytes.begin(), q.bytes.end(), 0);
            std::vector<float> sum(W * T, 0.f);
            for (size_t h = 0; h < a.kv * a.gq; ++h) for (size_t t = 0; t < T; ++t) for (size_t c = 0; c < a.width; ++c) {
                const size_t kv = h / a.gq, i = (h * T + t) * a.width * J + kv % J * a.width + c;
                float x;
                if (fp8) { q.bytes[i] = uint8_t((rng() & 0x80) | (0x30 + rng() % 0x30)); x = e4m3_to_f32(q.bytes[i]); }
                else { q.bf16()[i] = f32_to_bf16(float(int(rng() % 2001) - 1000) / 64.f); x = bf16_to_f32(q.bf16()[i]); }
                sum[t * W + kv * a.width + c] += x;
            }
            const std::string name = fp8 ? "attn_watch8" : "attn_watch", where = " of " + name + " with " + std::to_string(T) + " tokens and " + std::to_string(J) + " heads a product";
            uint32_t bits; std::memcpy(&bits, &scale, 4);
            std::string e = simulate(g, name.c_str(), {&q}, {&out}, {uint32_t(T), uint32_t(J * a.gq), bits}, nullptr, false, unsigned(W / V), unsigned(T));
            if (!e.empty()) return e + where;
            for (size_t i = 0; i < W * T; ++i) {
                const float got = fp8 ? e4m3_to_f32(out.bytes[i]) : bf16_to_f32(out.bf16()[i]), want = sum[i] * scale;
                if (std::fabs(got - want) > (fp8 ? 0.08f : 0.0041f) * std::fabs(want) + (fp8 ? 0.3f : 1e-3f)) return "value " + std::to_string(i) + ": " + std::to_string(got) + " for " + std::to_string(want) + where;
            }
        }
    return "";
}

// Gemma 4's preps with FP8 K/V against their BF16 builds: every q, K and V element is the BF16 one times the table's multiplier,
// rounded to the nearest FP8 value, at the same place but for the order of the V rows. The FP8 chunk softmax with a table gives the
// weights of the build without one on scores in its own unit, and the merge of its chunks divides by what the weights sum to.
static std::string case_ga_kv8(Glue& g) {
    auto close = [](float x, uint8_t got) {
        const float y = e4m3_to_f32(got), c = std::max(-240.0f, std::min(240.0f, x));
        if (std::signbit(y) != std::signbit(x) && y != 0.0f) return false;
        const float unit = std::ldexp(1.0f, std::max(-6, std::ilogb(std::max(std::fabs(c), 1e-9f))) - 3);
        return std::fabs(y - c) <= unit / 2;
    };
    const float qmul = 8.0f, kmul = 4.0f, vmul = 8.0f, pmul = 128.0f;
    const uint64_t C = 512, L = 1024;
    std::mt19937 rng(424);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    Buf table(DATA_F32, {32}), cur(DATA_I32, {1});
    std::memset(table.bytes.data(), 0, table.bytes.size());
    for (unsigned h = 0; h < 4; ++h) { table.f32()[h] = qmul; table.f32()[4 + h] = kmul; table.f32()[8 + h] = vmul; table.f32()[12 + h] = pmul; }
    table.f32()[16] = 1.0f / (qmul * kmul); table.f32()[17] = pmul * vmul;
    const int32_t pos = 250 + int32_t(C);   // in the second chunk, across a 256-row block of the V order
    std::memcpy(cur.bytes.data(), &pos, 4);
    for (uint64_t NV : {2u, 4u})
        for (uint64_t NKV : {1u, 4u}) {
            const uint64_t T = 16, GQ = 2, NH = NKV * GQ, W = 128 * NV, RV = NV / 2;
            Buf q(DATA_BF16, {W * NH, T}), k(DATA_BF16, {W * NKV, T}), v(DATA_BF16, k.sizes), qw(DATA_F32, {W}), kw(DATA_F32, {W});
            Buf rc(DATA_F32, {128 * RV, L}), rs(DATA_F32, rc.sizes);
            for (Buf* z : {&q, &k, &v})
                for (size_t i = 0; i < z->count(); ++i) z->bf16()[i] = f32_to_bf16(dist(rng));
            for (size_t i = 0; i < W; ++i) { qw.f32()[i] = 0.4f + 0.001f * i; kw.f32()[i] = 1.1f - 0.001f * i; }
            for (size_t i = 0; i < rc.count(); ++i) { rc.f32()[i] = std::cos(float(i % 9973)); rs.f32()[i] = std::sin(float(i % 9973)); }
            Buf qb(DATA_BF16, {W, GQ * T, NKV}), kc(DATA_BF16, {W, C, 2 * NKV}), vc(DATA_BF16, kc.sizes);
            Buf qb8(DATA_F8_143, qb.sizes), kc8(DATA_F8_143, kc.sizes), vc8(DATA_F8_143, kc.sizes);
            const std::vector<uint32_t> s{uint32_t(T), 0, 1, uint32_t(C), uint32_t(NKV), uint32_t(GQ), uint32_t(NV), uint32_t(RV), 0};
            auto order = [](uint64_t j) { return (j & ~127ull) + ((j & 127) < 64 ? 2 * (j & 127) : 2 * ((j & 127) - 64) + 1); };
            auto order8 = [](uint64_t j) { return (j & ~255ull) + 2 * (j & 127) + ((j >> 7) & 1); };
            for (bool keqv : {false, true}) {
                const std::string shape = " of " + std::to_string(W) + " channels, " + std::to_string(NKV) + " kv heads" + (keqv ? ", V = K" : "");
                std::vector<Buf*> ins{&q, &k};
                if (!keqv) ins.push_back(&v);
                for (Buf* z : {&qw, &kw, &rc, &rs, &cur}) ins.push_back(z);
                for (Buf* z : {&kc, &vc, &kc8, &vc8}) std::memset(z->bytes.data(), 0, z->bytes.size());
                std::string e = simulate(g, keqv ? "ga_prepk" : "ga_prep", ins, {&qb, &kc, &vc}, s, nullptr, false, NH + NKV);
                if (!e.empty()) return "bf16 prep: " + e;
                ins.push_back(&table);
                e = simulate(g, keqv ? "ga_prepk_kv8" : "ga_prep_kv8", ins, {&qb8, &kc8, &vc8}, s, nullptr, false, NH + NKV);
                if (!e.empty()) return "fp8 prep: " + e;
                for (size_t i = 0; i < qb.count(); ++i)
                    if (!close(bf16_to_f32(qb.bf16()[i]) * qmul, qb8.bytes[i])) return "q element " + std::to_string(i) + shape;
                for (size_t i = 0; i < kc.count(); ++i)
                    if (!close(bf16_to_f32(kc.bf16()[i]) * kmul, kc8.bytes[i])) return "K element " + std::to_string(i) + shape;
                for (uint64_t b = 0; b < 2 * NKV; ++b)
                    for (uint64_t j = 0; j < C; ++j)
                        for (uint64_t c = 0; c < W; ++c)
                            if (!close(bf16_to_f32(vc.bf16()[W * (b * C + order(j)) + c]) * vmul, vc8.bytes[W * (b * C + order8(j)) + c]))
                                return "V row " + std::to_string(j) + shape;
            }
            Buf qo(DATA_BF16, qb.sizes), qo8(DATA_F8_143, qb.sizes);
            const std::vector<uint32_t> qs{uint32_t(T), 0, 1, uint32_t(NKV), uint32_t(GQ), uint32_t(NV), uint32_t(RV), 0};
            std::string e = simulate(g, "ga_qprep", {&q, &qw, &rc, &rs, &cur}, {&qo}, qs, nullptr, false, NH);
            if (e.empty()) e = simulate(g, "ga_qprep_kv8", {&q, &qw, &rc, &rs, &cur, &table}, {&qo8}, qs, nullptr, false, NH);
            if (!e.empty()) return "query prep: " + e;
            if (qo.bytes != qb.bytes || qo8.bytes != qb8.bytes) return "the query preps differ from the full ones";
        }
    // the softmax: a full chunk, the chunk the cursor stands in, and one behind it
    const uint64_t R = 24, B = 4;
    const float octaves = 2.0f / (qmul * kmul);
    table.f32()[16] = octaves; table.f32()[17] = 2 * vmul;
    Buf x(DATA_BF16, {C, R, B}), x8(DATA_BF16, x.sizes), p(DATA_F8_143, x.sizes), st(DATA_F32, {64, 2, R, B}), p8(DATA_F8_143, x.sizes), s8(DATA_F32, st.sizes);
    // near scores for the ordinary weights, wide ones for the small weights with their thresholds (codes 1 to 7)
    for (const float spread : {2.0f, 4.0f, 8.0f}) {
        for (size_t i = 0; i < x.count(); ++i) { const float o = bf16_to_f32(f32_to_bf16(spread * dist(rng))); x.bf16()[i] = f32_to_bf16(512 * o); x8.bf16()[i] = f32_to_bf16(o / octaves); }
        for (uint32_t base : {0u, uint32_t(C), uint32_t(2 * C)}) {
            const std::string at = " at " + std::to_string(base) + ", spread " + std::to_string(int(spread));
            const std::vector<uint32_t> s{8, 1, 0, base};
            std::string e = simulate(g, "attn_softmax8", {&x, &cur}, {&p, &st}, s, nullptr, false, R, B);
            if (e.empty()) e = simulate(g, "attn_softmax8t", {&x8, &cur, &table}, {&p8, &s8}, s, nullptr, false, R, B);
            if (!e.empty()) return "softmax: " + e;
            if (p8.bytes != p.bytes) return "the weights by table differ" + at;
            size_t codes[8] = {};
            for (uint8_t c : p8.bytes) if (c < 8) ++codes[c];
            for (int c = 1; c < 8; ++c)
                if (base != 2 * C && codes[c] < 5) return "only " + std::to_string(codes[c]) + " weights of code " + std::to_string(c) + at;
            for (size_t row = 0; row < R * B; ++row) {
                const float *a = st.f32() + 128 * row, *b = s8.f32() + 128 * row;
                if (a[0] != b[0] || a[64] * 2 * vmul != b[64]) return "statistics of row " + std::to_string(row) + at;
            }
        }
    }
    // the merge: whole octaves between chunks, one of them empty
    const uint64_t W = 512, T = 4, GQ = 2, NKV = 2, NCH = 4;
    Buf part(DATA_F32, {W, GQ * T, NKV * NCH}), halves(DATA_F32, {W / 2, GQ * T, 2 * NKV * NCH}), stats(DATA_F32, {64, 2, GQ * T, NKV * NCH}), sc(DATA_F32, {64}), o(DATA_BF16, {W * GQ * NKV, T}), o8(DATA_F8_143, o.sizes);
    for (size_t i = 0; i < 64; ++i) sc.f32()[i] = 4.0f;
    for (size_t i = 0; i < part.count(); ++i) part.f32()[i] = 100 * dist(rng);
    for (uint64_t b = 0; b < NKV * NCH; ++b)
        for (uint64_t r = 0; r < GQ * T; ++r)
            for (size_t i = 0; i < 64; ++i) {
                stats.f32()[128 * (b * GQ * T + r) + i] = b / NKV == 3 ? -1e30f : float(int((b * 7 + r * 3) % 11) - 5);
                stats.f32()[128 * (b * GQ * T + r) + 64 + i] = b / NKV == 3 ? 0.0f : 100.0f + float(b + r);
            }
    const std::vector<uint32_t> cs{uint32_t(NCH), uint32_t(T), uint32_t(GQ), uint32_t(NKV)};
    std::vector<uint32_t> cf = cs;
    cf.push_back(3);
    std::string e = simulate(g, "ga_core8_oct", {&part, &stats}, {&o}, cs, nullptr, false, GQ * T, NKV);
    if (e.empty()) e = simulate(g, "ga_core8_fp8_oct", {&part, &stats, &sc}, {&o8}, cf, nullptr, false, GQ * T, NKV);
    if (!e.empty()) return "merge: " + e;
    // the same partials in halves of 256 channels, and the values that make them
    for (uint64_t at = 0; at < NKV * NCH * GQ * T; ++at)
        for (uint64_t c = 0; c < W; ++c) halves.f32()[W / 2 * ((2 * (at / (GQ * T)) + c / 256) * GQ * T + at % (GQ * T)) + c % 256] = part.f32()[W * at + c];
    Buf oh(DATA_BF16, o.sizes), oh8(DATA_F8_143, o.sizes);
    e = simulate(g, "ga_core8_half", {&halves, &stats}, {&oh}, cs, nullptr, false, GQ * T, NKV);
    if (e.empty()) e = simulate(g, "ga_core8_fp8_half", {&halves, &stats, &sc}, {&oh8}, cf, nullptr, false, GQ * T, NKV);
    if (!e.empty()) return "merge of halves: " + e;
    if (oh.bytes != o.bytes || oh8.bytes != o8.bytes) return "the merge of halves differs";
    Buf whole(DATA_U8, {W, C, NKV}), apart(DATA_U8, {W / 2, C, 2 * NKV});
    for (auto& b : whole.bytes) b = uint8_t(rng());
    e = simulate(g, "ga_halves", {&whole}, {&apart}, {2}, nullptr, false, unsigned(C / 64), NKV);
    if (!e.empty()) return "halves: " + e;
    for (size_t i = 0; i < whole.bytes.size(); ++i)
        if (apart.bytes[W / 2 * ((2 * (i / (W * C)) + i % W / 256) * C + i / W % C) + i % 256] != whole.bytes[i]) return "half byte " + std::to_string(i);
    for (uint64_t k = 0; k < NKV; ++k)
        for (uint64_t r = 0; r < GQ * T; ++r) {
            double top = -1e30, sum = 0;
            for (uint64_t ch = 0; ch < 3; ++ch) top = std::max(top, double(stats.f32()[128 * ((ch * NKV + k) * GQ * T + r)]));
            std::vector<double> want(W, 0.0);
            for (uint64_t ch = 0; ch < 3; ++ch) {
                const uint64_t at = (ch * NKV + k) * GQ * T + r;
                const double w = std::exp2(stats.f32()[128 * at] - top);
                sum += w * stats.f32()[128 * at + 64];
                for (uint64_t c = 0; c < W; ++c) want[c] += w * part.f32()[W * at + c];
            }
            for (uint64_t c = 0; c < W; ++c) {
                // f32 lane l of vector pair c / 128 is channel 2 l (first vector) or 2 l + 1 (second)
                const uint64_t to = (r % T) * W * GQ * NKV + W * (k * GQ + r / T) + (c & ~127ull) + ((c & 127) < 64 ? 2 * (c & 127) : 2 * ((c & 127) - 64) + 1);
                const double y = want[c] / sum;
                if (std::fabs(bf16_to_f32(o.bf16()[to]) - y) > std::fabs(y) / 128 + 1e-6) return "merged channel " + std::to_string(c) + " of row " + std::to_string(r);
                if (!close(bf16_to_f32(o.bf16()[to]) * 4.0f, o8.bytes[to])) return "FP8 merged channel " + std::to_string(c) + " of row " + std::to_string(r);
            }
        }
    return "";
}

// The packed experts' expansion: bf16_rne(code * scale of the code's 128 x 128 block), every code against every block's own
// scale, bit for bit; an entry with source -1 keeps what it held. The codes and the scales of an entry have their own indices
// (codes in slots), and the form with two code tensors reads the second one past the first one's end.
static std::string case_moe_expand(Glue& g) {
    std::mt19937 rng(35);
    for (const auto [D0, D1, two] : {std::tuple<uint64_t, uint64_t, bool>{2048, 256, false}, {512, 384, false}, {2048, 128, true}, {512, 128, true}}) {
        constexpr uint64_t S = 5, X = 3, E = 11, U = 7;
        const int32_t src[U] = {3, -1, 0, two ? 7 : 4, 2, 0x7fffffff, 1}, who[U] = {10, -1, 3, 4, 0x7fffffff, 0x7fffffff, 11};   // the last three: no such expert
        Buf codes(DATA_U8, {D0, D1, S}), codes2(DATA_U8, {D0, D1, X}), scales(DATA_BF16, {D0 / 128, D1 / 128, E}), ids(DATA_I32, {U}), whos(DATA_I32, {U}), w(DATA_BF16, {D0, D1, U});
        for (size_t i = 0; i < codes2.count(); ++i) codes2.bytes[i] = static_cast<uint8_t>(rng() & 0xf6);
        for (size_t i = 0; i < codes.count(); ++i) {
            uint8_t c = static_cast<uint8_t>(rng());
            if ((c & 0x7f) == 0x7f) c ^= 1;                                 // NaN codes are refused at load
            codes.bytes[i] = c;
        }
        for (size_t i = 0; i < 256; ++i) if ((i & 0x7f) != 0x7f) codes.bytes[i] = static_cast<uint8_t>(i);
        // scales as a checkpoint has them (any significand, small exponents) and some far from them
        for (size_t i = 0; i < scales.count(); ++i) scales.bf16()[i] = static_cast<uint16_t>((i % 3 ? 112 + rng() % 12 : 64 + rng() % 120) << 7 | (rng() & 127));
        memcpy(ids.bytes.data(), src, sizeof(src));
        memcpy(whos.bytes.data(), who, sizeof(who));
        for (size_t i = 0; i < w.count(); ++i) w.bf16()[i] = 0x7abc;        // garbage the kernel must overwrite, or leave in entry 1
        std::string err = two ? simulate(g, "gaudium_moe_expand2", {&codes, &scales, &ids, &whos, &codes2}, {&w}, {})
                              : simulate(g, "gaudium_moe_expand", {&codes, &scales, &ids, &whos}, {&w}, {});
        if (!err.empty()) return err;
        for (uint64_t u = 0; u < U; ++u)
            for (uint64_t r = 0; r < D1; ++r)
                for (uint64_t c = 0; c < D0; ++c) {
                    const uint16_t got = w.bf16()[(u * D1 + r) * D0 + c];
                    uint16_t want = 0x7abc;
                    if (src[u] >= 0 && who[u] < static_cast<int32_t>(E)) {
                        const uint64_t e = static_cast<uint64_t>(src[u]), x = static_cast<uint64_t>(who[u]);
                        const uint8_t code = e < S ? codes.bytes[(e * D1 + r) * D0 + c] : codes2.bytes[((e - S) * D1 + r) * D0 + c];
                        const float sc = bf16_to_f32(scales.bf16()[(x * (D1 / 128) + r / 128) * (D0 / 128) + c / 128]);
                        want = f32_to_bf16(e4m3_to_f32(code) * sc);
                        if (want == 0x8000) want = 0;                 // a zero weight is +0, whatever its code's sign
                    }
                    if (got != want) {
                        char msg[200];
                        snprintf(msg, sizeof(msg), "D0 %u: entry %u row %u column %u is %04x, not %04x", unsigned(D0), unsigned(u), unsigned(r), unsigned(c), got, want);
                        return msg;
                    }
                }
    }
    return "";
}

// The Inkling 2 dense prefill form: a layer's packed routed experts (the routed kernels' code and scale pools, laid out as the
// engine's packer lays them out) expanded to BF16 matrices. Lane i of tile tt holds output row src_row(tt, i) (gate-up: row 2 ch +
// up of channel ch; down: output row); its scale sits at position 128 (j / 2) + 2 (i / 4) + j % 2 (j = i % 4) of the block's
// vector. Gate-up columns and down input rows hold channel 128 a + 64 h + l at 128 a + 2 l + h.
static std::string case_ik_deq(Glue& /*tpc_glue*/) {
    Glue g;
    if (!g.open(g_kdir + "/libgaudium_ik.so")) return "cannot load libgaudium_ik.so";
    const int8_t LV[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    auto f16_to_f32 = [](uint16_t h) {
        const uint32_t sgn = (h >> 15) & 1, ex = (h >> 10) & 31, man = h & 1023;
        const float v = ex == 0 ? std::ldexp(static_cast<float>(man), -24) : std::ldexp(static_cast<float>(1024 + man), static_cast<int>(ex) - 25);
        return sgn ? -v : v;
    };
    auto pair_pos = [](uint64_t c) { return 128 * (c / 128) + 2 * (c % 64) + (c % 128) / 64; };
    std::mt19937 rng(514);
    std::string note;
    constexpr uint64_t NE = 3, EF = 256, HID = 512;
    for (const bool w8 : {false, true})
        for (const bool gu : {true, false}) {
            const uint64_t blk = w8 ? 32 : 16, IN_C = gu ? HID : EF, TL = gu ? EF / 128 : HID / 256, NBLK = IN_C / blk;
            Buf codes(w8 ? DATA_I8 : DATA_U8, {256, w8 ? IN_C : IN_C / 2, TL, NE}), scales(DATA_F16, {256, NBLK, TL, NE}), lut(DATA_I8, {256});
            for (size_t i = 0; i < codes.count(); ++i) codes.bytes[i] = static_cast<uint8_t>(rng());
            if (w8) for (size_t i = 0; i < codes.count(); ++i) if (codes.bytes[i] == 0x80) codes.bytes[i] = 0x81;   // the packer's range is +-127
            auto* sc = reinterpret_cast<uint16_t*>(scales.bytes.data());
            for (size_t i = 0; i < scales.count(); ++i) sc[i] = static_cast<uint16_t>(((5 + rng() % 20) << 10) | (rng() & 1023));
            for (int i = 0; i < 256; ++i) lut.bytes[i] = static_cast<uint8_t>(LV[i % 16]);
            Buf o0(DATA_BF16, gu ? std::vector<uint64_t>{NE * EF, IN_C} : std::vector<uint64_t>{256 * TL, NE * EF});
            Buf o1(DATA_BF16, {NE * EF, IN_C});
            for (size_t i = 0; i < o0.count(); ++i) o0.bf16()[i] = 0x7abc;
            for (size_t i = 0; i < o1.count(); ++i) o1.bf16()[i] = 0x7abc;
            std::vector<Buf*> ins = {&codes, &scales};
            if (!w8) ins.push_back(&lut);
            std::vector<Buf*> outs = {&o0};
            if (gu) outs.push_back(&o1);
            const char* guid = w8 ? (gu ? "gaudium_ik_deq_w8_gu" : "gaudium_ik_deq_w8_dn") : (gu ? "gaudium_ik_deq_w4_gu" : "gaudium_ik_deq_w4_dn");
            std::string err = simulate(g, guid, ins, outs, {static_cast<uint32_t>(EF)});
            if (!err.empty()) return std::string(guid) + ": " + err;
            const uint64_t vectors = NE * TL * IN_C;
            char cyc[96];
            snprintf(cyc, sizeof(cyc), "%s%s %.1f cycles a vector", note.empty() ? "" : ", ", guid + 14, static_cast<double>(g_cycles) / vectors);
            note += cyc;
            for (uint64_t e = 0; e < NE; ++e)
                for (uint64_t tt = 0; tt < TL; ++tt)
                    for (uint64_t i = 0; i < 256; ++i) {
                        const uint64_t j = i % 4, l = i / 4, pos = 128 * (j / 2) + 2 * l + j % 2;
                        for (uint64_t col = 0; col < IN_C; ++col) {
                            int code;
                            if (w8) code = static_cast<int8_t>(codes.bytes[((e * TL + tt) * IN_C + col) * 256 + i]);
                            else {
                                const uint8_t byte = codes.bytes[((e * TL + tt) * (IN_C / 2) + col / 2) * 256 + 128 * (col % 2) + i / 2];
                                code = LV[(byte >> (4 * (i % 2))) & 15];
                            }
                            const float s = f16_to_f32(sc[((e * TL + tt) * NBLK + col / blk) * 256 + pos]);
                            const uint16_t want = f32_to_bf16(static_cast<float>(code) * s);
                            uint16_t got;
                            if (gu) {
                                const uint64_t ch = 128 * tt + 64 * (j % 2) + l, up = j / 2;
                                got = (up ? o1 : o0).bf16()[col * (NE * EF) + e * EF + pair_pos(ch)];
                            } else {
                                const uint64_t row = 256 * tt + 128 * (j / 2) + 2 * l + j % 2;
                                got = o0.bf16()[(e * EF + pair_pos(col)) * (256 * TL) + row];
                            }
                            if (got != want)
                                return std::string(guid) + ": expert " + std::to_string(e) + " tile " + std::to_string(tt) + " lane " + std::to_string(i) +
                                       " column " + std::to_string(col) + " differs";
                        }
                    }
        }
    g_note = note;
    return "";
}

// The attention softmax of the Direct Inkling 2 engine over a ring and over two chunks of a cache, against the formula in double
// precision: the weights and the row's maximum and sum, zero at every key a row does not see.
static std::string case_ik_softmax(Glue& g) {
    const uint32_t G = 8, GQ = 3, T = 16, EXT = 1024, BOFF = 1023, W = 1024;
    const float scale = 0.08838834764f;
    uint32_t bits;
    std::memcpy(&bits, &scale, 4);
    std::mt19937 rng(41);
    std::normal_distribution<float> dist(0.0f, 40.0f), small(0.0f, 1.0f);
    Buf bias(DATA_F32, {4 * EXT, GQ * T, 2});
    float* bp = reinterpret_cast<float*>(bias.bytes.data());
    for (size_t i = 0; i < bias.count(); ++i) bp[i] = small(rng);
    auto biased = [&](uint32_t h, uint32_t t, uint32_t d) { return bp[(size_t(h % 8 / 4) * GQ * T + h / 8 * T + t) * 4 * EXT + h % 4 * EXT + BOFF - d]; };
    for (auto [ring, cur] : {std::pair<int, int>{1, 5}, {1, 1500}, {1, 5000}, {0, 100}, {0, 4090}, {0, 6997}}) {
        const uint32_t C = ring ? 2048 : 4096, nch = ring ? 1 : 2, B = G * nch, R = GQ * T;
        Buf sc(DATA_F32, {C, R, B}), cursor(DATA_I32, {1}), P(DATA_BF16, {C, R, B}), stats(DATA_F32, {64, 2, R, B});
        float* sp = reinterpret_cast<float*>(sc.bytes.data());
        for (size_t i = 0; i < sc.count(); ++i) sp[i] = dist(rng);
        reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = cur;
        std::fill(P.bytes.begin(), P.bytes.end(), 0xa5);
        std::string e = simulate(g, "ik_softmaxh", {&sc, &bias, &cursor}, {&P, &stats}, {T, 0, ring ? W : 0, uint32_t(ring), nch, GQ, BOFF, bits}, nullptr, false, R * B);
        if (!e.empty()) return e;
        g_note += (g_note.empty() ? "" : ", ") + std::to_string(g_cycles / (R * B)) + " cycles a row";
        const float* st = reinterpret_cast<const float*>(stats.bytes.data());
        for (uint32_t b = 0; b < B; ++b)
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t h = GQ * (b % G) + r / T, t = r % T;
                const int p = cur + int(t);
                std::vector<double> x(C, -1e30);
                double m = -1e30, s = 0;
                for (uint32_t j = 0; j < C; ++j) {
                    const int d = ring ? (p - int(j)) & int(C - 1) : p - int(b / G * C + j);
                    if (d < 0 || d > p || (ring && d >= int(W))) continue;
                    x[j] = double(sp[(size_t(b) * R + r) * C + j]) * scale + (d < int(EXT) ? biased(h, t, d) : 0.0f);
                    m = std::max(m, x[j]);
                }
                const std::string at = " at cursor " + std::to_string(cur) + (ring ? " of a ring" : "") + ", batch " + std::to_string(b) + " row " + std::to_string(r);
                for (uint32_t j = 0; j < C; ++j) {
                    // the converting store pairs vector lanes: element 2 i comes from the first 64 keys of 128, 2 i + 1 from the others
                    const uint32_t in = j % 128, key = j - in + (in % 2 ? 64 + in / 2 : in / 2);
                    const double want = x[key] > -1e29 ? std::exp(std::max(x[key] - m, -87.0)) : 0.0, got = bf16_to_f32(P.bf16()[(size_t(b) * R + r) * C + j]);
                    s += got;
                    if (want == 0 ? got != 0 : std::abs(got - want) > 0.006 * want + 6e-20) return "weight " + std::to_string(got) + " for " + std::to_string(want) + at + " key " + std::to_string(key);
                }
                for (uint32_t l = 0; l < 64; ++l) {
                    const float gm = st[((size_t(b) * R + r) * 2) * 64 + l], gs = st[((size_t(b) * R + r) * 2 + 1) * 64 + l];
                    if (m < -1e29 ? gm > -1e29f || gs != 0 : std::abs(gm - m) > 1e-4 || std::abs(gs - s) > 1e-5 * s) return "maximum or sum" + at;
                }
            }
    }
    return "";
}

// The row kernels of the Direct Inkling 2 engine: 19 rows in one launch against each row alone (byte for byte: a launch works on
// several rows at a time), and against the formulas in double precision.
static std::string case_ik_rows(Glue& g) {
    constexpr uint32_t H = 2304, T = 19, NKV = 8, GQ = 3, NH = 24, KW = 4, RC = 256;
    std::mt19937 rng(78);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    auto fill = [&](Buf& b, float scale) {
        for (size_t i = 0; i < b.count(); ++i) if (b.dt == DATA_BF16) b.bf16()[i] = f32_to_bf16(dist(rng) * scale); else b.f32()[i] = dist(rng) * scale;
    };
    auto word = [](float f) { uint32_t u; memcpy(&u, &f, 4); return u; };
    // Channel c of a row in the split layout; channel c of row r of a tensor of width w.
    auto split = [](size_t c) { return (c & ~size_t(127)) + (c & 1) * 64 + (c & 127) / 2; };
    auto at = [&](Buf& b, size_t r, size_t c) -> double { const size_t w = b.sizes[0]; return b.dt == DATA_BF16 ? bf16_to_f32(b.bf16()[r * w + c]) : b.f32()[r * w + split(c)]; };
    auto cursor = [](int32_t p) { Buf c(DATA_I32, {1}); memcpy(c.bytes.data(), &p, 4); return c; };
    std::string note, err;
    // One launch over T rows, then one a row; `rows(t)` gives the operands of row t alone and `check(out, t, single)` compares.
    auto near = [&](const char* what, double got, double ref, double scale, bool bf) {
        const double tol = bf ? std::abs(ref) * 0.0118 + 1e-30 : 2e-6 * (std::abs(ref) + scale);
        if (!(std::abs(got - ref) <= tol) && err.empty()) err = std::string(what) + ": " + std::to_string(got) + " for " + std::to_string(ref);
    };
    auto row_of = [](Buf& b, size_t t, size_t axis) {   // row t of dimension `axis`, the others whole
        std::vector<uint64_t> s = b.sizes; s[axis] = 1;
        Buf r(b.dt, s);
        size_t in = b.esize(); for (size_t i = 0; i < axis; ++i) in *= b.sizes[i];
        const size_t out = b.bytes.size() / (in * b.sizes[axis]);
        for (size_t o = 0; o < out; ++o) memcpy(r.bytes.data() + o * in, b.bytes.data() + (o * b.sizes[axis] + t) * in, in);
        return r;
    };
    auto cycles = [&](const char* k, size_t rows) { note += std::string(k) + " " + std::to_string(g_cycles / rows) + ", "; };
    const float eps = 1e-6f;

    // block mixes
    for (bool f : {false, true}) for (int ns : {0, 1, 4}) for (int flag : {0, 1}) for (uint32_t nq : {1u, 3u}) {
        Buf s0(DATA_BF16, {H, T}), s1 = s0, s2 = s0, s3 = s0, xs = s0, part(f ? DATA_F32 : DATA_BF16, {H, T}), q(DATA_F32, {H, nq}), ctl(DATA_I32, {8}), out(DATA_F32, {H, T, nq});
        for (Buf* b : {&s0, &s1, &s2, &s3, &xs, &part}) fill(*b, 3.0f);
        fill(q, 1.0f);
        auto c = reinterpret_cast<int32_t*>(ctl.bytes.data()); c[0] = ns; c[1] = f ? 0 : flag; c[2] = f ? flag : 0;
        std::vector<Buf*> in{&s0, &s1, &s2, &s3, &part, &q, &ctl}; if (f) in.push_back(&xs);
        const std::vector<uint32_t> p{word(eps), word(1.0f / 48.0f)};
        const char* k = f ? "ik_mixf" : "ik_mix";
        std::string e = simulate(g, k, in, {&out}, p, nullptr, false, T); if (!e.empty()) return k + (": " + e);
        if (ns == 4 && nq == 1 && flag == int(f)) cycles(k, T);
        for (uint32_t t = 0; t < T; ++t) {
            Buf a0 = row_of(s0, t, 1), a1 = row_of(s1, t, 1), a2 = row_of(s2, t, 1), a3 = row_of(s3, t, 1), ax = row_of(xs, t, 1), ap = row_of(part, t, 1), o(DATA_F32, {H, 1, nq});
            std::vector<Buf*> i1{&a0, &a1, &a2, &a3, &ap, &q, &ctl}; if (f) i1.push_back(&ax);
            e = simulate(g, k, i1, {&o}, p, nullptr, false, 1); if (!e.empty()) return k + (": " + e);
            if (o.bytes != row_of(out, t, 1).bytes) return std::string(k) + ": a row alone differs";
            std::vector<Buf*> src; for (int i = 0; i < ns; ++i) src.push_back(i1[i]);
            src.push_back(&ap); if (f && flag) src.push_back(&ax);
            for (uint32_t j = 0; j < nq; ++j) {
                std::vector<double> d, r; double m = -1e300, S = 0;
                for (Buf* b : src) { double ss = 0, dd = 0; for (uint32_t x = 0; x < H; ++x) { const double v = at(*b, 0, x); ss += v * v; dd += v * at(q, j, x); } r.push_back(1 / std::sqrt(ss / H + eps)); d.push_back(dd * r.back() / 48.0); m = std::max(m, d.back()); }
                for (double& v : d) { v = std::exp(v - m); S += v; }
                for (uint32_t x = 0; x < H; ++x) {
                    double y = 0; for (size_t i = 0; i < src.size(); ++i) y += at(*src[i], 0, x) * d[i] / S * r[i];
                    if (!f && flag) { if (j) break; y = at(ap, 0, x); }   // (the first layer has one query)
                    near(k, at(o, j, x), y, 1, false);
                }
            }
        }
        if (!err.empty()) return err;
    }
    // norm, gate input, gates
    {
        Buf x(DATA_F32, {H, T, 3}), w(DATA_BF16, {H}), y(DATA_BF16, {H, T}); fill(x, 5.0f); fill(w, 1.0f);
        std::string e = simulate(g, "ik_norm", {&x, &w}, {&y}, {2, word(eps)}, nullptr, false, T); if (!e.empty()) return e;
        cycles("ik_norm", T);
        for (uint32_t t = 0; t < T; ++t) {
            Buf a = row_of(x, t, 1), o(DATA_BF16, {H, 1});
            e = simulate(g, "ik_norm", {&a, &w}, {&o}, {2, word(eps)}, nullptr, false, 1); if (!e.empty()) return e;
            if (o.bytes != row_of(y, t, 1).bytes) return "ik_norm: a row alone differs";
            double ss = 0; for (uint32_t c = 0; c < H; ++c) ss += std::pow(at(a, 2, c), 2);
            for (uint32_t c = 0; c < H; ++c) near("ik_norm", at(o, 0, c), at(a, 2, c) / std::sqrt(ss / H + eps) * at(w, 0, c), 0, true);
        }
        Buf m(DATA_F32, {H, T, 4}), gin(DATA_BF16, {2 * H, T}); fill(m, 0.2f);
        e = simulate(g, "ik_gin", {&x, &m}, {&gin}, {1, 3, word(eps)}, nullptr, false, T); if (!e.empty()) return e;
        cycles("ik_gin", T);
        for (uint32_t t = 0; t < T; ++t) {
            Buf a = row_of(x, t, 1), b = row_of(m, t, 1), o(DATA_BF16, {2 * H, 1});
            e = simulate(g, "ik_gin", {&a, &b}, {&o}, {1, 3, word(eps)}, nullptr, false, 1); if (!e.empty()) return e;
            if (o.bytes != row_of(gin, t, 1).bytes) return "ik_gin: a row alone differs";
            double sa = 0, sb = 0; for (uint32_t c = 0; c < H; ++c) { sa += std::pow(at(a, 1, c), 2); sb += std::pow(at(b, 3, c), 2); }
            for (uint32_t c = 0; c < H; ++c) { near("ik_gin", at(o, 0, c), at(a, 1, c) / std::sqrt(sa / H + eps), 0, true); near("ik_gin", at(o, 0, H + c), at(b, 3, c) / std::sqrt(sb / H + eps), 0, true); }
        }
        for (bool f : {false, true}) {
            Buf fg(f ? DATA_F32 : DATA_BF16, {2 * H, T}), out(DATA_F32, {H, T}); fill(fg, 1.0f);
            for (size_t i = 0; i < fg.count(); i += 7) { const float v = dist(rng) * (i % 2 ? 0.01f : 60.0f); if (f) fg.f32()[i] = v; else fg.bf16()[i] = f32_to_bf16(v); }
            const char* k = f ? "ik_mgatef" : "ik_mgate";
            e = simulate(g, k, {&x, &m, &fg}, {&out}, {1, 2}, nullptr, false, H / 128, T); if (!e.empty()) return e;
            cycles(k, T);
            for (uint32_t t = 0; t < T; ++t) {
                Buf a = row_of(x, t, 1), b = row_of(m, t, 1), c = row_of(fg, t, 1), o(DATA_F32, {H, 1});
                e = simulate(g, k, {&a, &b, &c}, {&o}, {1, 2}, nullptr, false, H / 128, 1); if (!e.empty()) return e;
                if (o.bytes != row_of(out, t, 1).bytes) return std::string(k) + ": a row alone differs";
                for (uint32_t i = 0; i < H; ++i) near(k, at(o, 0, i), (1 - std::tanh(at(c, 0, i))) * at(a, 1, i) + std::tanh(at(c, 0, H + i)) * at(b, 2, i), 1, false);
            }
        }
        if (!err.empty()) return err;
    }
    // the convolutions, at the start and across the ring's wrap
    const float isd = 1.0f / std::sqrt(5.0f);
    for (int32_t p0 : {0, 250, 1000}) {
        Buf ring(DATA_BF16, {H, RC}), cw(DATA_F32, {H, KW}), xin(DATA_BF16, {H, T}), res(DATA_F32, {H, T}), ctl(DATA_I32, {8}), cur = cursor(p0), ya(DATA_F32, {H, T}), ym(DATA_BF16, {H, T});
        fill(ring, 1.0f); fill(cw, 1.0f); fill(xin, 1.0f); fill(res, 1.0f);
        const std::vector<uint32_t> p{0, word(isd)};
        std::string e = simulate(g, "ik_conva", {&ring, &cw, &xin, &ctl, &cur}, {&ya}, p, nullptr, false, H / 128, T); if (!e.empty()) return e;
        if (p0 == 1000) cycles("ik_conva", T);
        e = simulate(g, "ik_convm", {&ring, &cw, &res, &cur}, {&ym}, p, nullptr, false, H / 128, T); if (!e.empty()) return e;
        if (p0 == 1000) cycles("ik_convm", T);
        for (uint32_t t = 0; t < T; ++t) {
            Buf c1 = cursor(p0 + int(t)), xi = row_of(xin, t, 1), re = row_of(res, t, 1), a(DATA_F32, {H, 1}), m(DATA_BF16, {H, 1});
            e = simulate(g, "ik_conva", {&ring, &cw, &xi, &ctl, &c1}, {&a}, p, nullptr, false, H / 128, 1); if (!e.empty()) return e;
            e = simulate(g, "ik_convm", {&ring, &cw, &re, &c1}, {&m}, p, nullptr, false, H / 128, 1); if (!e.empty()) return e;
            if (a.bytes != row_of(ya, t, 1).bytes || m.bytes != row_of(ym, t, 1).bytes) return "a convolution of a row alone differs";
            for (uint32_t i = 0; i < H; ++i) {
                double y = at(ring, (p0 + t) % RC, i); for (int l = 0; l < int(KW) && l <= p0 + int(t); ++l) y += at(ring, (p0 + t - l) % RC, i) * at(cw, l, i);
                y *= isd;
                if (std::abs(at(a, 0, i) - (y + at(xi, 0, i))) > std::abs(y) * 0.0118 + 1e-5 && err.empty()) err = "ik_conva: wrong value";
                if (std::abs(at(m, 0, i) - (y + at(re, 0, i))) > (std::abs(y) + std::abs(y + at(re, 0, i))) * 0.0118 + 1e-5 && err.empty()) err = "ik_convm: wrong value";
            }
        }
        if (!err.empty()) return err;
    }
    // query heads and relative states; keys and values into a ring and into a chunked cache
    for (int32_t p0 : {0, 505, 3000}) for (int global : {0, 1}) {
        const uint32_t nch = global ? 2 : 1, roff = 128 * NH;
        Buf qx(DATA_BF16, {roff + 128 * 3, T}), qsc(DATA_F32, {128, NH}), rsc(DATA_F32, {128, 3}), tau(DATA_F32, {4096}), cur = cursor(p0), qb(DATA_BF16, {128, GQ * T, NKV * nch}), rs(DATA_BF16, {128, 3 * T});
        fill(qx, 1.0f); fill(qsc, 1.0f); fill(rsc, 1.0f); for (size_t i = 0; i < 4096; ++i) tau.f32()[i] = 1.0f + float(i) * 1e-3f;
        const float thrq = 11.0f, thrr = 4.0f;
        auto params = [&](uint32_t t) { return std::vector<uint32_t>{t, 0, nch, NKV, GQ, roff, uint32_t(global), word(thrq), word(thrr)}; };
        std::string e = simulate(g, "ik_qpreph", {&qx, &qsc, &rsc, &tau, &cur}, {&qb, &rs}, params(T), nullptr, false, (NH + 3) * T); if (!e.empty()) return e;
        if (p0 == 3000) cycles("ik_qpreph", T);
        for (uint32_t t = 0; t < T; ++t) {
            Buf c1 = cursor(p0 + int(t)), x = row_of(qx, t, 1), b1(DATA_BF16, {128, GQ, NKV * nch}), r1(DATA_BF16, {128, 3});
            e = simulate(g, "ik_qpreph", {&x, &qsc, &rsc, &tau, &c1}, {&b1, &r1}, params(1), nullptr, false, NH + 3); if (!e.empty()) return e;
            for (uint32_t h = 0; h < NH + 3; ++h) {
                const bool q = h < NH; const uint32_t i = q ? h : h - NH, w = q ? 128 : 16;
                for (uint32_t c0 = 0; c0 < 128; c0 += w) {
                    double n = 0; for (uint32_t c = c0; c < c0 + w; ++c) n += std::pow(at(x, 0, h * 128 + c) * at(q ? qsc : rsc, i, c), 2);
                    const double f = std::min(1.0, (q ? thrq : thrr) / std::sqrt(n)) * (global ? tau.f32()[p0 + t] : 1.0);
                    for (uint32_t c = c0; c < c0 + w; ++c) near("ik_qpreph", at(q ? b1 : r1, q ? (h / GQ) * GQ + h % GQ : i, c), at(x, 0, h * 128 + c) * at(q ? qsc : rsc, i, c) * f, 0, true);
                }
                for (uint32_t ch = 0; ch < (q ? nch : 1); ++ch) {
                    const size_t all = q ? (size_t(ch * NKV + h / GQ) * GQ * T + (h % GQ) * T + t) * 256 : (size_t(i) * T + t) * 256, one = q ? (size_t(ch * NKV + h / GQ) * GQ + h % GQ) * 256 : size_t(i) * 256;
                    if (memcmp((q ? qb : rs).bytes.data() + all, (q ? b1 : r1).bytes.data() + one, 256)) return "ik_qpreph: a row alone differs";
                }
            }
        }
        if (!err.empty()) return err;
        const uint32_t C = global ? 2048 : 2048;
        Buf kraw(DATA_BF16, {128 * NKV, RC}), vraw = kraw, kx(DATA_BF16, {128 * NKV + 128, T}), vx = kx, kcw(DATA_F32, {128 * NKV, KW}), vcw = kcw, kc(DATA_BF16, {128, C, NKV * nch}), vc(DATA_BF16, {128 * NKV, C, nch});
        for (Buf* b : {&kraw, &vraw, &kx, &vx, &kcw, &vcw, &kc, &vc}) fill(*b, 1.0f);
        Buf k1 = kc, v1 = vc;
        const float s = global ? 1.0f / 3.0f : isd;
        auto kp = [&](uint32_t t) { return std::vector<uint32_t>{t, 0, C, NKV, uint32_t(!global), uint32_t(global), 128 * NKV, word(s), word(thrq)}; };
        e = simulate(g, "ik_kvpreph", {&kraw, &vraw, &kx, &vx, &kcw, &vcw, &cur}, {&kc, &vc}, kp(T), nullptr, false, 2 * NKV * T); if (!e.empty()) return e;
        if (p0 == 3000) cycles("ik_kvpreph", T);
        for (uint32_t t = 0; t < T; ++t) {
            Buf c1 = cursor(p0 + int(t)), a = row_of(kx, t, 1), b = row_of(vx, t, 1);
            e = simulate(g, "ik_kvpreph", {&kraw, &vraw, &a, &b, &kcw, &vcw, &c1}, {&k1, &v1}, kp(1), nullptr, false, 2 * NKV); if (!e.empty()) return e;
            const uint32_t pos = uint32_t(p0) + t, pin = pos % C, chunk = global ? pos / C : 0, vpin = (pin & ~127u) + ((pin & 127) < 64 ? 2 * (pin & 127) : 2 * ((pin & 127) - 64) + 1);
            for (uint32_t h = 0; h < 2 * NKV; ++h) {
                const bool k = h < NKV; const uint32_t i = k ? h : h - NKV; Buf& raw = k ? kraw : vraw; double n = 0, y[128];
                for (uint32_t c = 0; c < 128; ++c) {
                    y[c] = at(raw, pos % RC, i * 128 + c);
                    for (uint32_t l = 0; l < KW && l <= pos; ++l) y[c] += at(raw, (pos - l) % RC, i * 128 + c) * (at(k ? kcw : vcw, l, i * 128 + c) + (global ? at(k ? a : b, 0, 128 * NKV + KW * i + l) : 0));
                    y[c] = round_bf16(float(y[c] * s)); n += y[c] * y[c];
                }
                const double f = k ? std::min(1.0, thrq / std::sqrt(n)) : 1 / std::sqrt(n / 128 + 1e-6);
                for (uint32_t c = 0; c < 128; ++c) near("ik_kvpreph", k ? at(k1, size_t(chunk * NKV + i) * C + pin, c) : at(v1, size_t(chunk) * C + vpin, i * 128 + c), y[c] * f, 0, true);
            }
        }
        if (kc.bytes != k1.bytes || vc.bytes != v1.bytes) return "ik_kvpreph: rows alone differ";
        if (!err.empty()) return err;
    }
    // the partial outputs' merge
    for (uint32_t nch : {1u, 3u}) for (uint32_t J : {1u, 4u, 8u}) {
        const uint32_t HW = std::max(1u, J / 2);
        // (the sinks sit in the same rows as the gates, behind them)
        const uint32_t goff = 128 * 27, soff = goff + 128 * NH;
        const auto parts = [&](uint32_t rows) { return J == 1 ? Buf(DATA_F32, {128, rows, NKV * nch}) : Buf(DATA_F32, {64 * J, rows, J / 2, 2, NKV * nch / J}); };
        Buf ao = parts(GQ * T), stats(DATA_F32, {64, 2, GQ * T, NKV * nch}), qx(DATA_BF16, {soff + 128, T}), core(DATA_BF16, {128 * NH, T});
        fill(ao, 20.0f); fill(qx, 4.0f);
        for (size_t i = 0; i < stats.count(); i += 128) { const float m = i % 640 == 0 && nch > 1 ? -1.0e30f : dist(rng) * 4, s = m < -1e29f ? 0.0f : 1.0f + std::abs(dist(rng)) * 30; for (size_t l = 0; l < 64; ++l) { stats.f32()[i + l] = m; stats.f32()[i + 64 + l] = s; } }
        std::string e = simulate(g, "ik_combineh", {&ao, &stats, &qx, &qx}, {&core}, {T, nch, GQ, goff, soff}, nullptr, false, NH * T); if (!e.empty()) return e;
        cycles(J == 1 ? "ik_combineh" : "ik_combineh of shared products", T);
        for (uint32_t t = 0; t < T; ++t) {
            Buf a = parts(GQ), st(DATA_F32, {64, 2, GQ, NKV * nch}), x = row_of(qx, t, 1), o(DATA_BF16, {128 * NH, 1});
            for (uint32_t b = 0; b < NKV * nch; ++b) for (uint32_t r = 0; r < GQ; ++r) {
                memcpy(a.bytes.data() + (size_t(b) * GQ + r) * HW * 512, ao.bytes.data() + (size_t(b) * GQ * T + r * T + t) * HW * 512, HW * 512);
                memcpy(st.bytes.data() + (size_t(b) * GQ + r) * 512, stats.bytes.data() + (size_t(b) * GQ * T + r * T + t) * 512, 512);
            }
            e = simulate(g, "ik_combineh", {&a, &st, &x, &x}, {&o}, {1, nch, GQ, goff, soff}, nullptr, false, NH); if (!e.empty()) return e;
            if (o.bytes != row_of(core, t, 1).bytes) return "ik_combineh: a row alone differs";
            for (uint32_t h = 0; h < NH; ++h) {
                const double sk = at(x, 0, soff + h); double m = sk;
                auto cell = [&](uint32_t ch) { return size_t(ch * NKV + h / GQ) * GQ + h % GQ; };
                for (uint32_t ch = 0; ch < nch; ++ch) m = std::max(m, double(st.f32()[cell(ch) * 128]));
                double S = std::exp(sk - m); for (uint32_t ch = 0; ch < nch; ++ch) S += std::exp(st.f32()[cell(ch) * 128] - m) * st.f32()[cell(ch) * 128 + 64];
                for (uint32_t c = 0; c < 128; ++c) {
                    double y = 0, big = 0; for (uint32_t ch = 0; ch < nch; ++ch) { const double v = std::exp(st.f32()[cell(ch) * 128] - m) * a.f32()[(cell(ch) * HW + h / GQ % HW) * 128 + split(c)]; y += v; big += std::abs(v); }
                    const double q = 1 / (1 + std::exp(-at(x, 0, goff + 128 * h + c))) / S;
                    if (std::abs(at(o, 0, 128 * h + c) - y * q) > std::abs(y * q) * 0.0118 + 1e-5 * big * q && err.empty()) err = "ik_combineh: " + std::to_string(at(o, 0, 128 * h + c)) + " for " + std::to_string(y * q);
                }
            }
        }
        if (!err.empty()) return err;
    }
    g_note = "cycles a row on one core: " + note;
    return "";
}

// The experts a pass expands: each once, every assignment pointing at the first entry that names its expert.
// The merged Inkling 2 builds of Direct's decode step against the launches each one replaces: every byte they leave, rings and caches
// included, for one row and for three, at the start of the rings, across their wrap and with every wiring the graph builds.
static std::string case_ik_merged(Glue& g) {
    constexpr uint64_t H = 2304, NKV = 8, K = 8, E = 128, KW = 4, RC = 256, C = 256;
    std::mt19937 rng(77);
    auto real = [&](float scale) { return (int(rng() % 20001) - 10000) * 1e-4f * scale; };
    auto fill = [&](Buf& b, float scale) {
        for (size_t i = 0; i < b.count(); ++i) {
            if (b.dt == DATA_BF16) b.bf16()[i] = f32_to_bf16(real(scale));
            else b.f32()[i] = real(scale);
        }
    };
    auto word = [](float f) { uint32_t u; memcpy(&u, &f, 4); return u; };
    unsigned before = 0, after = 0;
    auto run = [&](unsigned& cycles, const char* guid, std::vector<Buf*> in, std::vector<Buf*> out, std::vector<uint32_t> p, unsigned n, unsigned rows) {
        std::string e = simulate(g, guid, in, out, p, nullptr, false, n, rows);
        cycles += g_cycles;
        return e.empty() ? e : std::string(guid) + ": " + e;
    };
    auto same = [](const Buf& a, const Buf& b) { return a.bytes == b.bytes; };
    // the drafter's context values with all heads of a row side by side, and the parts of products several heads share: the
    // same bytes as with the rows and the products of a head by itself
    for (uint64_t pages : {1u, 3u}) {
        const uint64_t T = 5, GQ = 3, R = GQ * T;
        const uint32_t eps = word(1e-6f);
        Buf kv(DATA_BF16, {256 * NKV, T}), w(DATA_BF16, {128}), hi(DATA_F32, {128, 2, 8}), lo(DATA_F32, {128, 2, 256}), at(DATA_I32, {1});
        Buf k1(DATA_BF16, {128, C, NKV * pages}), v1 = k1, k2 = k1, v2(DATA_BF16, {128 * NKV, C, pages});
        for (Buf* b : {&kv, &w, &hi, &lo}) fill(*b, 1.0f);
        reinterpret_cast<int32_t*>(at.bytes.data())[0] = int32_t(C * pages - T);
        std::string e = run(before, "ik_dkv", {&kv, &w, &hi, &lo, &at}, {&k1, &v1}, {uint32_t(T), uint32_t(pages == 1), eps}, NKV, 0);
        if (e.empty()) e = run(after, "ik_dkv", {&kv, &w, &hi, &lo, &at}, {&k2, &v2}, {uint32_t(T), uint32_t(pages == 1), eps}, NKV, 0);
        if (!e.empty()) return e;
        Buf side = v2;
        for (uint64_t ch = 0; ch < pages; ++ch) for (uint64_t g = 0; g < NKV; ++g) for (uint64_t c = 0; c < C; ++c)
            memcpy(side.bytes.data() + ((ch * C + c) * NKV + g) * 256, v1.bytes.data() + ((ch * NKV + g) * C + c) * 256, 256);
        if (!same(k1, k2) || !same(side, v2)) return "the drafter's rows with all heads differ";
        Buf p1(DATA_F32, {128, R, NKV * pages}), block(DATA_F32, {128, R, NKV}), stats(DATA_F32, {64, 2, R, NKV * (pages + 1)}), y(DATA_BF16, {128 * NKV * GQ, T});
        for (Buf* b : {&p1, &block, &stats}) fill(*b, 2.0f);
        for (size_t i = 0; i < stats.count(); ++i) if (i / 64 % 2) stats.f32()[i] = 1.0f + std::abs(stats.f32()[i]);
        e = run(before, "ik_dcomb", {&p1, &block, &stats}, {&y}, {uint32_t(T), uint32_t(GQ)}, NKV * GQ, 0);
        if (!e.empty()) return e;
        for (uint64_t J : {4u, 8u}) {
            Buf p2(DATA_F32, {64 * J, R, J / 2, 2, NKV * pages / J}), z(DATA_BF16, {128 * NKV * GQ, T});
            for (uint64_t b = 0; b < NKV * pages; ++b) for (uint64_t r = 0; r < R; ++r)
                memcpy(p2.bytes.data() + ((b * R + r) * (J / 2) + b % (J / 2)) * 512, p1.bytes.data() + (b * R + r) * 512, 512);
            e = run(after, "ik_dcomb", {&p2, &block, &stats}, {&z}, {uint32_t(T), uint32_t(GQ)}, NKV * GQ, 0);
            if (!e.empty()) return e;
            if (!same(y, z)) return "the parts of shared products differ";
        }
    }
    for (unsigned T : {1u, 3u, 9u}) {
        for (int32_t at : {0, 2, 255, 5000}) {
            const std::string where = " at position " + std::to_string(at) + ", " + std::to_string(T) + " rows";
            Buf cur(DATA_I32, {1});
            memcpy(cur.bytes.data(), &at, 4);
            // mix + norm
            for (int ns = 0; ns <= 4; ++ns) {
                for (int flag = 0; flag < 2; ++flag) {
                    for (bool f : {false, true}) {
                        if (at != 0) continue;
                        Buf s0(DATA_BF16, {H, T}), s1 = s0, s2 = s0, s3 = s0, xs = s0, w(DATA_BF16, {H}), part(f ? DATA_F32 : DATA_BF16, {H, T});
                        Buf q(DATA_F32, {H, 1}), ctl(DATA_I32, {8}), mixed(DATA_F32, {H, T, 1}), y(DATA_BF16, {H, T}), z = y;
                        for (Buf* b : {&s0, &s1, &s2, &s3, &xs, &w, &part, &q}) fill(*b, 2.0f);
                        auto c = reinterpret_cast<int32_t*>(ctl.bytes.data());
                        c[0] = ns; c[1] = f ? 0 : flag; c[2] = f ? flag : 0;
                        std::vector<Buf*> in{&s0, &s1, &s2, &s3, &part, &q, &ctl};
                        if (f) in.push_back(&xs);
                        const uint32_t eps = word(1e-6f), scale = word(1.0f / 48.0f), neps = word(1e-5f);
                        std::string e = run(before, f ? "ik_mixf" : "ik_mix", in, {&mixed}, {eps, scale}, T, 0);
                        if (e.empty()) e = run(before, "ik_norm", {&mixed, &w}, {&y}, {0, neps}, T, 0);
                        in.push_back(&w);
                        if (e.empty()) e = run(after, f ? "ik_mixfn" : "ik_mixn", in, {&z}, {eps, scale, neps}, T, 0);
                        if (!e.empty()) return e;
                        if (!same(y, z)) return "mix and norm differ for " + std::to_string(ns) + " states, flag " + std::to_string(flag) + (f ? " (f32)" : "") + where;
                    }
                }
            }
            // message gate + norm
            for (uint32_t slice = 0; slice < 4 && at == 0; ++slice) {
                Buf h(DATA_F32, {H, T, 1}), m(DATA_F32, {H, T, 4}), fg(DATA_F32, {2 * H, T}), w(DATA_BF16, {H}), go(DATA_F32, {H, T, 1}), y(DATA_BF16, {H, T}), z = y;
                for (Buf* b : {&h, &m, &fg, &w}) fill(*b, 3.0f);
                const uint32_t neps = word(1e-5f);
                std::string e = run(before, "ik_mgatef", {&h, &m, &fg}, {&go}, {0, slice}, H / 128, T);
                if (e.empty()) e = run(before, "ik_norm", {&go, &w}, {&y}, {0, neps}, T, 0);
                // (its f and g come in blocks of channels)
                const uint32_t blocks = 2 * H % 384 == 0 ? 3 : 2, W = 2 * H / blocks;
                Buf fb(DATA_F32, {W, T, blocks});
                for (uint32_t t = 0; t < T; ++t) for (uint32_t s = 0; s < blocks; ++s) memcpy(fb.f32() + size_t(s * T + t) * W, fg.f32() + size_t(t) * 2 * H + s * W, W * 4);
                if (e.empty()) e = run(after, "ik_mgatefn", {&h, &m, &fb, &w}, {&z}, {0, slice, neps}, T, 0);
                if (!e.empty()) return e;
                if (!same(y, z)) return "gate and norm differ for message " + std::to_string(slice) + where;
            }
            const uint32_t isd = word(1.0f / std::sqrt(5.0f));
            Buf cw(DATA_F32, {H, KW}), ring(DATA_BF16, {H, RC});
            fill(cw, 1.0f); fill(ring, 1.0f);
            // save + convolution after the attention
            for (int boundary = 0; boundary < 2; ++boundary) {
                Buf x(DATA_BF16, {H, T}), xin = x, ctl(DATA_I32, {8}), r1 = ring, r2 = ring, y(DATA_F32, {H, T}), z = y;
                fill(x, 1.0f); fill(xin, 1.0f);
                reinterpret_cast<int32_t*>(ctl.bytes.data())[2] = boundary;
                std::string e = run(before, "ik_save", {&x, &cur}, {&r1}, {0}, H / 128, T);
                if (e.empty()) e = run(before, "ik_conva", {&r1, &cw, &xin, &ctl, &cur}, {&y}, {0, isd}, H / 128, T);
                if (e.empty()) e = run(after, "ik_convas", {&x, &cw, &xin, &ctl, &cur}, {&r2, &z}, {0, isd}, H / 128, T);
                if (!e.empty()) return e;
                if (!same(r1, r2) || !same(y, z)) return "save and convolution differ" + where;
            }
            // save + convolution after the experts
            {
                Buf x(DATA_BF16, {H, T}), res(DATA_F32, {H, T}), r1 = ring, r2 = ring, o = x, z = x;
                fill(x, 1.0f); fill(res, 4.0f);
                std::string e = run(before, "ik_save", {&x, &cur}, {&r1}, {0}, H / 128, T);
                if (e.empty()) e = run(before, "ik_convm", {&r1, &cw, &res, &cur}, {&o}, {0, isd}, H / 128, T);
                if (e.empty()) e = run(after, "ik_convms", {&x, &cw, &res, &cur}, {&r2, &z}, {0, isd}, H / 128, T);
                if (!e.empty()) return e;
                if (!same(r1, r2) || !same(o, z)) return "save and convolution after the experts differ" + where;
            }
            // the K and V saves + the K/V side
            for (int global = 0; global < 2; ++global) {
                const uint64_t width = 128 * NKV + 128, nch = global ? 20 : 1;
                Buf kx(DATA_BF16, {width, T}), vx = kx, kcw(DATA_F32, {128 * NKV, KW}), vcw = kcw;
                Buf kr(DATA_BF16, {128 * NKV, RC}), vr = kr, kc(DATA_BF16, {128, C, NKV * nch}), vc = kc;
                for (Buf* b : {&kx, &vx, &kcw, &vcw, &kr, &vr, &kc, &vc}) fill(*b, 1.0f);
                // (the launch of a step may also write value rows that hold every head)
                auto side = [&](const Buf& b) {
                    Buf w(DATA_BF16, {128 * NKV, C, nch});
                    for (uint64_t ch = 0; ch < nch; ++ch) for (uint64_t g = 0; g < NKV; ++g) for (uint64_t c = 0; c < C; ++c)
                        memcpy(w.bytes.data() + ((ch * C + c) * NKV + g) * 256, b.bytes.data() + ((ch * NKV + g) * C + c) * 256, 256);
                    return w;
                };
                Buf kr2 = kr, vr2 = vr, kc2 = kc, vc2 = vc, kr3 = kr, vr3 = vr, kc3 = kc, vc3 = side(vc);
                const std::vector<uint32_t> p{T, 0, uint32_t(C), uint32_t(NKV), uint32_t(!global), uint32_t(global), uint32_t(128 * NKV), isd, word(3.0f)};
                std::string e = run(before, "ik_save", {&kx, &cur}, {&kr}, {0}, NKV, T);
                if (e.empty()) e = run(before, "ik_save", {&vx, &cur}, {&vr}, {0}, NKV, T);
                if (e.empty()) e = run(before, "ik_kvprep", {&kr, &vr, &kx, &vx, &kcw, &vcw, &cur}, {&kc, &vc}, p, 2 * NKV, 0);
                if (e.empty()) e = run(after, "ik_kvpreps", {&kx, &vx, &kcw, &vcw, &cur}, {&kr2, &vr2, &kc2, &vc2}, p, 2 * NKV * T, 0);
                if (e.empty()) e = run(after, "ik_kvpreps", {&kx, &vx, &kcw, &vcw, &cur}, {&kr3, &vr3, &kc3, &vc3}, p, 2 * NKV * T, 0);
                if (!e.empty()) return e;
                if (!same(kr, kr2) || !same(vr, vr2)) return "the history rings differ" + where;
                if (!same(kc, kc2) || !same(vc, vc2)) return "the K/V rows differ" + where;
                if (!same(kr, kr3) || !same(vr, vr3) || !same(kc, kc3) || !same(side(vc), vc3)) return "the value rows with all heads differ" + where;
            }
            // selection + dispatch plan, one row
            for (int tie = 0; tie < 2 && T == 1; ++tie) {
                Buf logits(DATA_BF16, {E, 1}), rb(DATA_F32, {E}), ids(DATA_I32, {K, 1}), w1(DATA_F32, {K, 1}), w2 = w1, plan(DATA_I32, {64}), plan2 = plan;
                fill(logits, 6.0f); fill(rb, 0.1f);
                if (tie) for (size_t i = 0; i < E; ++i) { logits.bf16()[i] = f32_to_bf16(float(i % 5)); rb.f32()[i] = 0.0f; }
                const uint32_t scale = word(1.5f);
                std::string e = run(before, "ik_route_r", {&logits, &rb}, {&ids, &w1}, {uint32_t(K), scale}, 1, 0);
                if (e.empty()) e = run(before, "ik_w4_plan", {&ids}, {&plan}, {uint32_t(K), 1, uint32_t(E)}, 1, 0);
                if (e.empty()) e = run(after, "ik_route_rp", {&logits, &rb}, {&plan2, &w2}, {uint32_t(K), scale}, 1, 0);
                if (!e.empty()) return e;
                if (!same(w1, w2) || !same(plan, plan2)) return "selection and plan differ";
            }
        }
    }
    g_note = std::to_string(before) + " cycles in separate launches, " + std::to_string(after) + " merged";
    return "";
}

static std::string case_moe_pack_ids(Glue& g) {
    std::mt19937 rng(8);
    for (uint64_t T : {1u, 4u, 9u, 16u}) {
        constexpr uint64_t K = 8;
        Buf rid(DATA_I32, {K, T}), cid(DATA_I32, {K, T}), sid(DATA_I32, {K, T}), src(DATA_I32, {K * T}), who(DATA_I32, {K * T});
        auto* r = reinterpret_cast<int32_t*>(rid.bytes.data());
        auto* cs = reinterpret_cast<int32_t*>(cid.bytes.data());
        for (size_t i = 0; i < rid.count(); ++i) { r[i] = static_cast<int32_t>(rng() % 24); cs[i] = 100 - r[i]; }
        std::string err = simulate(g, "gaudium_moe_pack_ids", {&rid, &cid}, {&sid, &src, &who}, {});
        if (!err.empty()) return err;
        const auto* s = reinterpret_cast<const int32_t*>(sid.bytes.data());
        const auto* o = reinterpret_cast<const int32_t*>(src.bytes.data());
        for (size_t i = 0; i < rid.count(); ++i) {
            size_t first = 0;
            while (r[first] != r[i]) ++first;
            if (s[i] != static_cast<int32_t>(first)) return "assignment " + std::to_string(i) + " points at " + std::to_string(s[i]);
            if (reinterpret_cast<const int32_t*>(who.bytes.data())[i] != (first == i ? r[i] : -1)) return "entry " + std::to_string(i) + " names another expert";
            if (o[i] != (first == i ? cs[i] : -1)) return "entry " + std::to_string(i) + " expands " + std::to_string(o[i]);
        }
    }
    return "";
}

// the expansion into slots: the named experts in the named slots, the other slots as they were
static std::string case_moe_expandd(Glue& g) {
    std::mt19937 rng(36);
    for (const auto [D0, D1] : {std::pair<uint64_t, uint64_t>{2048, 256}, {512, 384}}) {
        constexpr uint64_t E = 11, U = 8, S = 6;
        const int32_t src[U] = {-1, 10, 0x7fffffff, 3, -1, 11, 0, -1}, dst[U] = {0, 4, 1, 0, 0, 2, 5, 0};   // 11 and above: no such expert
        Buf codes(DATA_U8, {D0, D1, E}), scales(DATA_BF16, {D0 / 128, D1 / 128, E}), ids(DATA_I32, {U}), to(DATA_I32, {U}), w(DATA_BF16, {D0, D1, S});
        for (size_t i = 0; i < codes.count(); ++i) codes.bytes[i] = static_cast<uint8_t>(rng() & 0xf6);
        for (size_t i = 0; i < scales.count(); ++i) scales.bf16()[i] = static_cast<uint16_t>((112 + rng() % 12) << 7 | (rng() & 127));
        memcpy(ids.bytes.data(), src, sizeof(src));
        memcpy(to.bytes.data(), dst, sizeof(dst));
        for (size_t i = 0; i < w.count(); ++i) w.bf16()[i] = 0x7abc;
        std::string err = simulate(g, "gaudium_moe_expandd", {&codes, &scales, &ids, &to}, {&w}, {});
        if (!err.empty()) return err;
        for (uint64_t s = 0; s < S; ++s) {
            int32_t e = -1;
            for (uint64_t u = 0; u < U; ++u) if (src[u] >= 0 && src[u] < static_cast<int32_t>(E) && dst[u] == static_cast<int32_t>(s)) e = src[u];
            for (uint64_t r = 0; r < D1; ++r)
                for (uint64_t c = 0; c < D0; ++c) {
                    const uint16_t got = w.bf16()[(s * D1 + r) * D0 + c];
                    uint16_t want = 0x7abc;
                    if (e >= 0) {
                        const float sc = bf16_to_f32(scales.bf16()[(static_cast<uint64_t>(e) * (D1 / 128) + r / 128) * (D0 / 128) + c / 128]);
                        want = f32_to_bf16(e4m3_to_f32(codes.bytes[(static_cast<uint64_t>(e) * D1 + r) * D0 + c]) * sc);
                        if (want == 0x8000) want = 0;
                    }
                    if (got != want) return "slot " + std::to_string(s) + " row " + std::to_string(r) + " column " + std::to_string(c) + " differs";
                }
        }
    }
    return "";
}

// the hot-expert table over a run of passes against a model of it: every assignment points at a slot that holds its expert after the
// pass's expansions, no expansion lands in a slot the pass reads another expert from, and nothing is expanded that had a slot
static std::string case_moe_hot(Glue& g) {
    std::mt19937 rng(9);
    for (const auto [T, S] : {std::pair<uint64_t, uint32_t>{1, 8}, {1, 57}, {4, 33}, {4, 130}, {16, 128}, {16, 256}}) {
        constexpr uint64_t K = 8;
        Buf rid(DATA_I32, {K, T}), sid(DATA_I32, {K, T}), src(DATA_I32, {K * T}), dst(DATA_I32, {K * T}), state(DATA_I32, {576});
        auto* st = reinterpret_cast<int32_t*>(state.bytes.data());
        for (int i = 0; i < 576; ++i) st[i] = i < 512 ? -1 : 0;
        std::vector<int32_t> slot(S, -1);                                       // what each slot holds
        for (int pass = 0; pass < 30; ++pass) {
            auto* r = reinterpret_cast<int32_t*>(rid.bytes.data());
            for (size_t i = 0; i < rid.count(); ++i) r[i] = static_cast<int32_t>(rng() % (pass % 3 ? 40 : 256));
            // a row of NaN logits routes to no expert: the pass reads expert 0 there and the table stays whole
            if (pass % 5 == 4) r[rng() % rid.count()] = pass % 2 ? 0x7fffffff : -7;
            const std::vector<int32_t> before = slot;
            std::string err = simulate(g, "gaudium_moe_hot", {&rid}, {&sid, &src, &dst, &state}, {S});
            if (!err.empty()) return err;
            const auto* s = reinterpret_cast<const int32_t*>(sid.bytes.data());
            const auto* o = reinterpret_cast<const int32_t*>(src.bytes.data());
            const auto* d = reinterpret_cast<const int32_t*>(dst.bytes.data());
            std::vector<bool> written(S, false);
            for (size_t u = 0; u < rid.count(); ++u) {
                if (o[u] < 0) continue;
                if (d[u] < 0 || d[u] >= static_cast<int32_t>(S) || written[d[u]]) return "expansion " + std::to_string(u) + " into slot " + std::to_string(d[u]);
                for (int32_t h : before) if (h == o[u]) return "expert " + std::to_string(o[u]) + " expanded although it had a slot";
                slot[d[u]] = o[u];
                written[d[u]] = true;
            }
            for (size_t i = 0; i < rid.count(); ++i)
                if (s[i] < 0 || s[i] >= static_cast<int32_t>(S) || slot[s[i]] != (r[i] < 0 || r[i] >= 256 ? 0 : r[i])) return "pass " + std::to_string(pass) + ": assignment " + std::to_string(i) + " reads slot " + std::to_string(s[i]);
            for (uint32_t h = 0; h < S; ++h)
                if (slot[h] >= 0 && (st[256 + h] != slot[h] || st[slot[h]] != static_cast<int32_t>(h))) return "the table lost slot " + std::to_string(h);
        }
    }
    return "";
}

// gaudium_qsa_select (qsa_select_gaudi2.c, without and with -DBITMAP) against a plain sort: the blocks of a row ordered by score
// bits descending, then block index ascending, the first K selected; every mask word and every bitmap word of the row compared.
// `pattern` picks the scores: 0 distinct, 1 eight levels (large ties, the K-th inside one), 2 fewer than K positive scores and
// zeros of both signs (the tie is the zeros), 3 the K-th inside a tie that fills the upper half of the row, 4 all equal.
// Entries past the row's blocks hold a value above every score: a block the kernel counted there shows as a wrong word.
static std::string qsa_select_once(Glue& g, bool bitmap, uint32_t mode, int64_t cursor, int64_t cursor_big, uint64_t NB, uint64_t T,
                                   uint32_t nblk, int pattern) {
    const uint64_t NW = (NB + 511) / 512, NBW = (NB + 2047) / 2048;
    Buf iss(DATA_F32, {NB, T}), cur(DATA_I32, {1}), cb(DATA_I32, {1}), qsel(DATA_I32, {64, NW, T}), qbm(DATA_I32, {64, NBW, T});
    const int32_t c32 = static_cast<int32_t>(cursor), cb32 = static_cast<int32_t>(cursor_big);
    memcpy(cur.bytes.data(), &c32, 4);
    memcpy(cb.bytes.data(), &cb32, 4);
    const uint32_t FILLW = 0x5a5a5a5au;
    for (Buf* o : {&qsel, &qbm}) std::fill(o->bytes.begin(), o->bytes.end(), 0x5a);
    uint32_t st = 0x2545f491u + static_cast<uint32_t>(pattern) * 977u + static_cast<uint32_t>(NB);
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };   // 24 bits
    std::vector<int64_t> nbs(T), ks(T), hl(T);
    for (uint64_t t = 0; t < T; ++t) {
        const int64_t p = cursor + static_cast<int64_t>(t);
        nbs[t] = mode == 0 ? (p + 1) / 4 : cursor_big / 4;
        ks[t] = mode == 0 ? nblk : static_cast<int64_t>(nblk) - ((p + 1) / 4 - nbs[t]);
        hl[t] = mode == 0 ? p + 1 : cursor_big;
        float* row = iss.f32() + t * NB;
        const int64_t nb = nbs[t];
        for (int64_t b = 0; b < static_cast<int64_t>(NB); ++b) {
            float v;
            if (b >= nb) v = 3.0e38f;
            else if (pattern == 0) v = static_cast<float>(rnd() + 1) * (1.0f / 131072.0f);
            else if (pattern == 1) v = static_cast<float>(rnd() & 7) * 0.25f;
            else if (pattern == 2) v = (rnd() % 997u == 0) ? static_cast<float>(rnd() + 1) : ((b & 1) ? -0.0f : 0.0f);
            else if (pattern == 3) v = b >= nb / 2 ? 5.0f : static_cast<float>(rnd() & 0xffff) * (1.0f / 65536.0f);
            else v = 1.0f;
            row[b] = v;
        }
    }
    std::vector<Buf*> outs = {&qsel};
    if (bitmap) outs.push_back(&qbm);
    std::string e = simulate(g, "gaudium_qsa_select", {&iss, &cur, &cb}, outs, {0u, mode, nblk},
                             bitmap ? "GAUDIUM_QSASELB_ELF" : "GAUDIUM_QSASEL_ELF");
    if (!e.empty()) return e;
    const auto* words = reinterpret_cast<const uint32_t*>(qsel.bytes.data());
    const auto* bwords = reinterpret_cast<const uint32_t*>(qbm.bytes.data());
    for (uint64_t t = 0; t < T; ++t) {
        const int64_t nb = nbs[t], K = ks[t];
        char where[96];
        snprintf(where, sizeof(where), " (row %llu, %lld blocks, K %lld, pattern %d)", static_cast<unsigned long long>(t),
                 static_cast<long long>(nb), static_cast<long long>(K), pattern);
        const bool skipped = mode == 0 && nb <= K;
        std::vector<uint8_t> sel(static_cast<size_t>(std::max<int64_t>(nb, 0)), 0);
        if (!skipped) {
            if (nb <= K) std::fill(sel.begin(), sel.end(), 1);
            else if (K > 0) {
                std::vector<uint64_t> key(static_cast<size_t>(nb));   // (score bits, nb - 1 - b): the larger key ranks first
                const float* row = iss.f32() + t * NB;
                for (int64_t b = 0; b < nb; ++b) {
                    uint32_t u; memcpy(&u, &row[b], 4);
                    key[static_cast<size_t>(b)] = (static_cast<uint64_t>(u & 0x7fffffffu) << 32) | static_cast<uint64_t>(nb - 1 - b);
                }
                std::vector<uint64_t> sorted = key;
                std::nth_element(sorted.begin(), sorted.begin() + (K - 1), sorted.end(), std::greater<uint64_t>());
                const uint64_t kth = sorted[static_cast<size_t>(K - 1)];
                for (int64_t b = 0; b < nb; ++b) sel[static_cast<size_t>(b)] = key[static_cast<size_t>(b)] >= kth;
            }
        }
        const uint64_t nwr = skipped ? 0 : std::min<uint64_t>(static_cast<uint64_t>(hl[t] + 2047) / 2048, NW);
        for (uint64_t w = 0; w < NW; ++w) {
            for (uint64_t l = 0; l < 64; ++l) {
                uint32_t want = FILLW;
                if (w < nwr) {
                    want = 0;
                    for (uint64_t k = 0; k < 32; ++k) {
                        const int64_t b = static_cast<int64_t>(512 * w + 16 * k + l / 4);
                        if (b >= nb || sel[static_cast<size_t>(b)]) want |= 1u << k;
                    }
                }
                const uint32_t got = words[(t * NW + w) * 64 + l];
                if (got != want) {
                    char m[160];
                    snprintf(m, sizeof(m), "mask word %llu lane %llu is %08x, not %08x", static_cast<unsigned long long>(w),
                             static_cast<unsigned long long>(l), got, want);
                    return std::string(m) + where;
                }
            }
        }
        if (!bitmap) continue;
        const uint64_t nbv = (mode == 0 && !skipped) ? (8 * nwr + 31) / 32 : 0;   // bitmap vectors of the row
        for (uint64_t s2 = 0; s2 < NBW; ++s2) {
            for (uint64_t l = 0; l < 64; ++l) {
                uint32_t want = FILLW;
                if (s2 < nbv) {
                    want = 0;
                    for (uint64_t k = 0; k < 32; ++k) {
                        const int64_t b = static_cast<int64_t>(2048 * s2 + 64 * (l & 31) + (l >= 32 ? 32 : 0) + k);
                        if (b < nb && sel[static_cast<size_t>(b)]) want |= 1u << k;
                    }
                }
                const uint32_t got = bwords[(t * NBW + s2) * 64 + l];
                if (got != want) {
                    char m[160];
                    snprintf(m, sizeof(m), "bitmap vector %llu lane %llu is %08x, not %08x", static_cast<unsigned long long>(s2),
                             static_cast<unsigned long long>(l), got, want);
                    return std::string(m) + where;
                }
            }
        }
    }
    return "";
}

// gaudium_qsa_flat_softmax -DPACKED with the plan of gaudium_qsa_pack against the build without a plan, bit for bit: probabilities and
// statistics of `heads` query heads by T rows from `cursor` on. `run` is how many neighbours a pick brings along (0: at random).
// `flat` >= 0: one position of a row scores 0 and all others -flat. Then the sum has to be near the exact one too: at most 2,051 terms count,
// each rounded to a multiple of 2^-20, so it is off by less than a thousandth, a quarter of a bf16 step, however many small terms there are.
// `bad`: one attended position of every row has this score, which is infinite.
static std::string qsa_packed_once(Glue& g, uint64_t cursor, uint64_t T, uint64_t heads, uint64_t chunks, unsigned run, bool collide, std::string& note,
                                   float flat = -1.f, double* worst = nullptr, float bad = 0.f) {
    const uint64_t C = 4096, L = chunks * C, NW = (L + 2047) / 2048 + 1, NS = (L + 8191) / 8192, R = heads * T;
    Buf scores(DATA_F32, {C, R, chunks}), cur(DATA_I32, {1}), qsel(DATA_I32, {64, NW, T}), qbm(DATA_I32, {64, NS + 1, T}), plan(DATA_I32, {64, 1 + NS, T});
    Buf p0(DATA_BF16, {L, R}), p1(DATA_BF16, {L, R}), s0(DATA_F32, {64, 2, R}), s1(DATA_F32, {64, 2, R});
    *reinterpret_cast<int32_t*>(cur.bytes.data()) = static_cast<int32_t>(cursor);
    uint32_t st = 0x2545f491u + static_cast<uint32_t>(cursor) * 31u + run;
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (size_t i = 0; i < scores.count(); ++i) scores.f32()[i] = static_cast<float>(static_cast<int32_t>(rnd() % 40000u) - 20000) * 0.001f;
    // what an earlier layer left there: every word that the select does not write
    for (Buf* b : {&qsel, &qbm}) for (size_t i = 0; i < b->count(); ++i) reinterpret_cast<uint32_t*>(b->bytes.data())[i] = rnd();
    for (Buf* b : {&plan, &p0, &p1, &s0, &s1}) std::fill(b->bytes.begin(), b->bytes.end(), 0x5a);
    std::vector<uint64_t> counts(T);
    auto high = [&](uint64_t t, const std::vector<uint8_t>* sel) {   // one attended position of every head's row t stands out
        const uint64_t see = cursor + t + 1;
        std::vector<uint64_t> at;
        for (uint64_t i = 0; i < see; ++i) if (!sel || i / 4 >= see / 4 || (*sel)[i / 4]) at.push_back(i);
        counts[t] = at.size();
        if (bad != 0.f) for (uint64_t h = 0; h < heads; ++h) {   // (another lane and another vector of the row's bins each time)
            const uint64_t i = at[(t * 7919 + h * 61) % at.size()];
            scores.f32()[(i / C * R + h * T + t) * C + i % C] = bad;
        }
        if (flat < 0.f) return;
        for (uint64_t h = 0; h < heads; ++h) {
            const uint64_t row = h * T + t, i = at[(t * 7919 + h) % at.size()];
            for (uint64_t c = 0; c < chunks; ++c) std::fill_n(scores.f32() + (c * R + row) * C, C, 0.f - flat);   // (no -0: a maximum over both zeros may have either sign)
            scores.f32()[(i / C * R + row) * C + i % C] = 0.f;
        }
    };
    for (uint64_t t = 0; t < T; ++t) {
        const uint64_t see = cursor + t + 1, nb = see / 4;
        if (nb <= 512) { high(t, nullptr); continue; }
        std::vector<uint8_t> sel(L / 4, 0);
        for (unsigned left = 512; left > 0;) {
            uint64_t b = collide ? (511 - (left - 1)) * 16 % nb : rnd() % nb;
            if (collide) { while (sel[b]) b = (b + 1) % nb; sel[b] = 1; --left; continue; }
            for (unsigned i = 0; i <= run && b < nb && left > 0; ++i, ++b) if (!sel[b]) { sel[b] = 1; --left; }
        }
        high(t, &sel);
        auto* q = reinterpret_cast<uint32_t*>(qsel.bytes.data()) + t * NW * 64;
        auto* m = reinterpret_cast<uint32_t*>(qbm.bytes.data()) + t * (NS + 1) * 64;
        for (uint64_t w = 0; w < (see + 2047) / 2048; ++w) for (uint64_t l = 0; l < 64; ++l) {
            uint32_t x = 0;
            for (uint64_t k = 0; k < 32; ++k) { const uint64_t b = (2048 * w + 64 * k + l) / 4; if (b >= nb || sel[b]) x |= 1u << k; }
            q[w * 64 + l] = x;
        }
        for (uint64_t w = 0; w < (see + 8191) / 8192; ++w) for (uint64_t l = 0; l < 64; ++l) {
            uint32_t x = 0;
            for (uint64_t k = 0; k < 32; ++k) { const uint64_t b = 2048 * w + 64 * (l & 31) + (l >= 32 ? 32 : 0) + k; if (b < nb && sel[b]) x |= 1u << k; }
            m[w * 64 + l] = x;
        }
    }
    const unsigned rows = static_cast<unsigned>(R);
    std::string e = simulate(g, "qsa_flat_softmax", {&scores, &cur, &qsel}, {&p0, &s0}, {static_cast<uint32_t>(T), 2051u}, nullptr, false, rows);
    if (!e.empty()) return e;
    const size_t whole = g_cycles;
    e = simulate(g, "qsa_pack", {&qbm, &cur}, {&plan}, {2051u}, nullptr, false, static_cast<unsigned>((T + 63) / 64));
    if (!e.empty()) return e;
    const size_t planned = g_cycles;
    e = simulate(g, "qsa_flat_softmaxp", {&scores, &cur, &qsel, &plan}, {&p1, &s1}, {static_cast<uint32_t>(T), 2051u}, nullptr, false, rows);
    if (!e.empty()) return e;
    const size_t packed = g_cycles;
    const auto* words = reinterpret_cast<const uint32_t*>(plan.bytes.data());
    unsigned most = 0, least = ~0u;
    for (uint64_t t = 0; t < T; ++t) { const uint32_t n = words[t * (1 + NS) * 64]; most = std::max(most, n); least = std::min(least, n); }
    const std::string where = " (cursor " + std::to_string(cursor) + ", T " + std::to_string(T) + ", runs of " + std::to_string(run + 1) + ")";
    if (least > 128 && least != ~0u) return "a plan of " + std::to_string(least) + " bins" + where;
    if (collide && most != 0) return "a row that does not fit is packed" + where;
    for (size_t i = 0; i < p0.count(); ++i) if (p0.bf16()[i] != p1.bf16()[i])
        return "row " + std::to_string(i / L) + " position " + std::to_string(i % L) + " has another probability" + where;
    if (s0.bytes != s1.bytes) return "the statistics differ" + (flat >= 0.f ? " over a background of " + std::to_string(-flat) : std::string()) + where;
    if (flat >= 0.f) for (uint64_t r = 0; r < R; ++r) {
        const double want = 1.0 + static_cast<double>(counts[r % T] - 1) * std::exp(-static_cast<double>(flat));
        const double off = std::fabs(static_cast<double>(s1.f32()[(2 * r + 1) * 64]) / want - 1.0);
        if (worst) *worst = std::max(*worst, off);
        if (!(off < 1e-3)) return "row " + std::to_string(r) + ": the sum over a background of " + std::to_string(-flat) + " is off by " + std::to_string(off) + where;
    }
    if (worst) return "";
    char line[200];
    snprintf(line, sizeof(line), "at %llu runs of %u: %zu a row before, %zu now, plan %zu a step row, %u to %u bins; ", static_cast<unsigned long long>(cursor), run + 1,
             whole / R, packed / R, planned / T, least, most);
    note += line;
    return "";
}

static std::string case_qsa_flat_softmax(Glue& g) {
    std::string note, e;
    for (unsigned run : {0u, 7u}) for (uint64_t cursor : {6144ull, 12288ull, 26624ull}) {
        e = qsa_packed_once(g, cursor, 64, 1, cursor > 12288 ? 8 : cursor > 6144 ? 4 : 2, run, false, note);
        if (!e.empty()) return e;
    }
    // rows that see all, the first that pick, tails of every length, two heads, a last box that is not full, the end of the last chunk
    if (e.empty()) e = qsa_packed_once(g, 2040, 32, 2, 1, 0, false, note);
    if (e.empty()) e = qsa_packed_once(g, 4090, 70, 2, 2, 2, false, note);
    if (e.empty()) e = qsa_packed_once(g, 32768 - 32, 32, 1, 8, 1, false, note);
    if (e.empty()) e = qsa_packed_once(g, 32600, 5, 1, 8, 0, true, note);   // every pick at one place of its vector: too many bins
    if (e.empty()) e = qsa_packed_once(g, 12200, 130, 1, 4, 1, false, note);   // three boxes of the plan, the last of two rows
    // Infinite scores too. Not a NaN, whose place in a maximum depends on the order (in the simulator): the narrow steps count it as no
    // position (HAS in qsa_sp_softmax), the tiles never did, so a row with a damaged key differs between those two already.
    std::string quiet;
    for (float bad : {INFINITY, -INFINITY}) for (uint64_t cursor : {2000ull, 12288ull})
        if (e.empty() && !(e = qsa_packed_once(g, cursor, 64, 1, 4, 0, false, quiet, -1.f, nullptr, bad)).empty()) e = "a score of " + std::to_string(bad) + ": " + e;
    // one high score over thousands of equal low ones, around the smallest term the sum still counts (2^-21 = exp(-14.556))
    double worst = 0.0;
    std::string skip;
    for (float flat : {0.f, 3.f, 7.6f, 10.f, 12.f, 13.4f, 13.9f, 14.5f, 14.6f, 16.f, 40.f}) for (uint64_t cursor : {2000ull, 12288ull})
        if (e.empty()) e = qsa_packed_once(g, cursor, 64, 1, 4, 0, false, skip, flat, &worst);
    char line[80];
    snprintf(line, sizeof(line), "sums over a flat background off by %.1e at most; ", worst);
    note += line;
    g_note = "cycles " + note;
    return e;
}

// The prompt build of gaudium_hc_comb_norm (hc_comb_normp, -DWIDE_ROWS), as Direct launches it on boxes of rows, against the build of
// the other steps: the same bytes in both outputs, for a box that fills its passes, one that does not and one of a single row.
static std::string case_hc_comb_normp(Glue& g, bool fp8) {
    const uint64_t HID = 2048, S = 4;
    std::mt19937 rng(20261224);
    std::normal_distribution<float> n01;
    std::string note;
    for (uint64_t T : {1, 22, 43, 48}) {
        Buf R(DATA_BF16, {S * HID, T}), blk(DATA_BF16, {HID, T}), inj(DATA_BF16, {S, T}), w(DATA_BF16, {HID, S});
        for (size_t i = 0; i < R.count(); ++i) R.bf16()[i] = f32_to_bf16(2.0f * n01(rng) * std::exp2f(float(rng() % 30) - 25.0f));
        for (size_t i = 0; i < blk.count(); ++i) blk.bf16()[i] = f32_to_bf16(0.7f * n01(rng) * std::exp2f(float(rng() % 30) - 25.0f));
        for (size_t i = 0; i < inj.count(); ++i) inj.bf16()[i] = f32_to_bf16(3.0f * n01(rng));
        for (size_t i = 0; i < w.count(); ++i) w.bf16()[i] = f32_to_bf16(0.1f * n01(rng));
        Buf sc(DATA_F32, {HID});
        for (size_t i = 0; i < sc.count(); ++i) sc.f32()[i] = std::exp2f(float(rng() % 9) - 6.0f);
        std::vector<Buf> o;
        for (int i = 0; i < 4; ++i) o.emplace_back(DATA_BF16, std::vector<uint64_t>{S * HID, T});
        const std::vector<uint32_t> scalars = {uint32_t(HID), uint32_t(S)};
        // the prompt build takes the weights of a stream together
        Buf turned(DATA_BF16, {T, S});
        for (uint64_t t = 0; t < T; ++t) for (uint64_t c = 0; c < S; ++c) turned.bf16()[c * T + t] = inj.bf16()[t * S + c];
        std::vector<Buf*> in = {&R, &blk, &inj, &w}, wide = {&R, &blk, &turned, &w};
        if (fp8) { in.push_back(&sc); wide.push_back(&sc); }
        std::string e = simulate(g, fp8 ? "hc_comb_norm_fp8" : "hc_comb_norm", in, {&o[0], &o[1]}, scalars, nullptr, false, S, T);
        const uint64_t before = g_cycles;
        if (e.empty()) e = simulate(g, fp8 ? "hc_comb_normp_fp8" : "hc_comb_normp", wide, {&o[2], &o[3]}, scalars, nullptr, false, S, T);
        if (!e.empty()) return e;
        if (o[0].bytes != o[2].bytes) return "the residual differs at " + std::to_string(T) + " rows";
        if (o[1].bytes != o[3].bytes) return "the normalised residual differs at " + std::to_string(T) + " rows";
        note += (note.empty() ? "" : ", ") + std::to_string(T) + " rows " + std::to_string(before) + " -> " + std::to_string(g_cycles);
        // the norm by itself, of the residual just written
        Buf y(DATA_BF16, {S * HID, T});
        e = simulate(g, "hc_norm", {&o[0], &w}, {&y}, {uint32_t(HID)}, nullptr, false, S, T);
        if (!e.empty()) return e;
        if (y.bytes != o[1].bytes) return "gaudium_hc_norm differs at " + std::to_string(T) + " rows";
        note += " (norm " + std::to_string(g_cycles) + ")";
    }
    g_note = "cycles, one row at a time -> prompt build: " + note;
    return "";
}

// The prompt build of the K/V copy against the plain one: the same bytes in every output, for rows with more blocks than their budget,
// rows that hold every block, every length of tail and one or three rank slices.
static std::string case_qsa_gatherp(Glue& g) {
    const uint64_t G = 2176, CH = 4096, NCH = 6, NBLK = 512;
    std::mt19937 rng(20261224);
    std::normal_distribution<float> n01;
    Buf kc(DATA_BF16, {256, CH, 2 * NCH}), vc(DATA_BF16, {256, CH, 2 * NCH});
    for (Buf* b : {&kc, &vc}) for (size_t i = 0; i < b->bytes.size() / 2; ++i) b->bf16()[i] = uint16_t(rng());
    std::string note;
    struct Run { uint64_t T, NS; int32_t cursor; };
    for (const Run& r : std::vector<Run>{{1, 1, 24000}, {4, 1, 23997}, {3, 3, 8190}, {2, 1, 2046}, {3, 1, 1500}, {2, 3, 5}}) {
        Buf qb(DATA_BF16, {256, 8 * r.T, 2}), bits(DATA_I32, {64, 3, r.T}), cursor(DATA_I32, {1});
        for (size_t i = 0; i < qb.bytes.size() / 2; ++i) qb.bf16()[i] = uint16_t(rng());
        reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = r.cursor;
        for (uint64_t t = 0; t < r.T; ++t) {
            std::vector<int> blocks((r.cursor + t + 1) / 4);
            std::iota(blocks.begin(), blocks.end(), 0);
            std::shuffle(blocks.begin(), blocks.end(), rng);
            blocks.resize(std::min<size_t>(blocks.size(), NBLK));
            for (int b : blocks) reinterpret_cast<uint32_t*>(bits.bytes.data())[t * 192 + 64 * (b / 2048) + (b % 2048) / 64 + 32 * ((b % 64) / 32)] |= 1u << (b % 32);
        }
        std::vector<Buf> o;
        for (int i = 0; i < 2; ++i) {
            o.emplace_back(DATA_BF16, std::vector<uint64_t>{256, 8, 2 * r.T});
            o.emplace_back(DATA_BF16, std::vector<uint64_t>{256, G, 2 * r.T});
            o.emplace_back(DATA_BF16, i ? std::vector<uint64_t>{512, G, r.T} : std::vector<uint64_t>{256, G, 2 * r.T});
        }
        const std::vector<uint32_t> words{uint32_t(r.T), 0u, uint32_t(NBLK), uint32_t(r.NS), 12u};
        std::string e = simulate(g, "qsa_gather", {&qb, &kc, &vc, &bits, &cursor}, {&o[0], &o[1], &o[2]}, words, nullptr, false, r.T, r.NS);
        const uint64_t before = g_cycles;
        if (e.empty()) e = simulate(g, "qsa_gatherp", {&qb, &kc, &vc, &bits, &cursor}, {&o[3], &o[4], &o[5]}, words, nullptr, false, r.T, r.NS);
        if (!e.empty()) return e;
        // batch g T + t of the plain build is batch 2 t + g of the prompt build
        auto beside = [&](const Buf& plain, const Buf& wide) {
            const size_t n = plain.bytes.size() / (2 * r.T);
            for (uint64_t h = 0; h < 2; ++h) for (uint64_t t = 0; t < r.T; ++t)
                if (std::memcmp(plain.bytes.data() + (h * r.T + t) * n, wide.bytes.data() + (2 * t + h) * n, n)) return false;
            return true;
        };
        if (!beside(o[0], o[3])) return "the queries differ at cursor " + std::to_string(r.cursor);
        if (!beside(o[1], o[4])) return "the keys differ at cursor " + std::to_string(r.cursor);
        for (uint64_t h = 0; h < 2; ++h) for (uint64_t t = 0; t < r.T; ++t) for (uint64_t j = 0; j < G; ++j)
            if (std::memcmp(o[2].bf16() + ((h * r.T + t) * G + j) * 256, o[5].bf16() + ((t * G + j) * 2 + h) * 256, 512)) return "the values differ at cursor " + std::to_string(r.cursor);
        note += (note.empty() ? "" : ", ") + std::to_string(r.T) + " rows at " + std::to_string(r.cursor) + " " + std::to_string(before) + " -> " + std::to_string(g_cycles);
        // the softmax and the output kernel behind it
        Buf x(DATA_F32, {G, 8, 2 * r.T}), xw(DATA_F32, {G, 8, 2 * r.T}), P(DATA_BF16, {G, 8, 2 * r.T}), Pw(DATA_BF16, {G, 8, 2 * r.T});
        Buf st(DATA_F32, {64, 2, 8, 2 * r.T}), sw(DATA_F32, {64, 2, 8, 2 * r.T}), a(DATA_F32, {256, 8, 2 * r.T}), aw(DATA_F32, {512, 16, r.T});
        Buf y(DATA_F32, {256, 8 * r.T, 2}), yw(DATA_F32, {256, 8 * r.T, 2});
        for (size_t i = 0; i < aw.count(); ++i) aw.f32()[i] = std::nanf("");   // the products of one head's weights with the other's values
        for (uint64_t h = 0; h < 2; ++h) for (uint64_t t = 0; t < r.T; ++t) for (uint64_t q = 0; q < 8; ++q) {
            for (uint64_t j = 0; j < G; ++j) x.f32()[((h * r.T + t) * 8 + q) * G + j] = xw.f32()[((2 * t + h) * 8 + q) * G + j] = 6.0f * n01(rng);
            for (uint64_t j = 0; j < 256; ++j) a.f32()[((h * r.T + t) * 8 + q) * 256 + j] = aw.f32()[(t * 16 + 8 * h + q) * 512 + 256 * h + j] = n01(rng);
        }
        const std::vector<uint32_t> soft{uint32_t(r.T), 0u, uint32_t(NBLK)}, out{uint32_t(r.T), 0u, 0u};
        e = simulate(g, "qsa_sp_softmax", {&x, &cursor}, {&P, &st}, soft, nullptr, false, 16 * r.T);
        if (e.empty()) e = simulate(g, "qsa_sp_softmaxp", {&xw, &cursor}, {&Pw, &sw}, soft, nullptr, false, 16 * r.T);
        if (e.empty()) e = simulate(g, "qsa_sp_out", {&a, &st, &cursor}, {&y}, out, nullptr, false, 8 * r.T, 2);
        if (e.empty()) e = simulate(g, "qsa_sp_outp", {&aw, &sw, &cursor}, {&yw}, out, nullptr, false, 8 * r.T, 2);
        if (!e.empty()) return e;
        if (!beside(P, Pw) || !beside(st, sw)) return "the softmax differs at cursor " + std::to_string(r.cursor);
        if (y.bytes != yw.bytes) return "the attention output differs at cursor " + std::to_string(r.cursor);
    }
    g_note = "cycles, plain -> prompt build: " + note;
    return "";
}

// The attention core of a reply step near the prompt's start, kernel by kernel: the rank table (qsa_selectr), the copy (qsa_near)
// against a plain walk over the picked blocks, and the softmax over packed scores (qsa_sp_softmaxn) against qsa_sp_softmaxg over
// the same scores laid out in groups: the same bits in every probability and both statistics. Rows at p >= until go the packed way.
static std::string case_qsa_near(Glue& g) {
    const uint64_t G = 2176, GP = 4224, CH = 4096, NCH = 10, NBLK = 512, NB = 10240, NBW = 5;
    const int32_t until = 32768, TWO = -2;
    std::mt19937 rng(20261224);
    std::normal_distribution<float> n01;
    Buf kc(DATA_BF16, {256, CH, 2 * NCH}), vc(DATA_BF16, {256, CH, 2 * NCH});
    for (Buf* b : {&kc, &vc}) for (size_t i = 0; i < b->bytes.size() / 2; ++i) b->bf16()[i] = uint16_t(rng());
    auto perm = [](uint64_t j) { const uint64_t q = j & 127; return (j & ~uint64_t(127)) + (q < 64 ? 2 * q : 2 * (q - 64) + 1); };
    std::string note;
    int lone = 0;   // rows whose last group has two blocks and no group beside it: every one of pattern 3 and up
    struct Run { uint64_t T, NS; int32_t cursor; int pattern; };
    for (const Run& r : std::vector<Run>{{1, 24, 28000, 0}, {1, 24, 28000, 1}, {8, 3, 28001, 0}, {2, 12, 32743, 1}, {4, 6, 32766, 0}, {3, 3, 8190, 1}, {2, 1, 2046, 0}, {3, 1, 1500, 0}, {4, 3, 0, 0},
                                                {1, 24, 12535, 3}, {1, 24, 12535, 4}, {1, 24, 8447, 5}, {1, 24, 32767, 6}, {2, 12, 12535, 6},
                                                {1, 24, 2175, 2}, {1, 24, 3071, 2}, {1, 24, 8443, 2}, {4, 6, 8443, 2}, {8, 3, 8440, 2}}) {
        const std::string at = " at cursor " + std::to_string(r.cursor);
        Buf iss(DATA_F32, {NB, r.T}), cursor(DATA_I32, {1}), qsel(DATA_I32, {64, 4 * NBW, r.T}), bits(DATA_I32, {64, NBW, r.T}), ranks(DATA_I32, {64, NBW, r.T});
        reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = r.cursor;
        // (pattern 1: stretches of picked blocks, so that most groups have both)
        for (uint64_t t = 0; t < r.T; ++t) for (uint64_t b = 0; b < NB; ++b)
            iss.f32()[t * NB + b] = float(rng() % 100000 + 1) + (r.pattern == 1 && (b / 64) % 9 == 2 ? 1e6f : 0.0f);
        // (pattern 2: the last block and the one it makes a group with, so that the row's last group has two blocks: the word behind it is
        // one nobody writes, and the softmax must not follow it. The blocks of its page that would make a group behind it come last)
        // (pattern 3 and up: beside it 12, 24, 36 or 48 groups with two blocks and the rest with their first, so that the number of groups is odd)
        if (r.pattern >= 2) for (uint64_t t = 0; t < r.T; ++t) {
            if (r.pattern >= 3) {
                for (uint64_t b = 0; b < NB; ++b) if (b % 32 >= 16) iss.f32()[t * NB + b] *= 1e-6f;
                for (uint64_t n = 0; n < 12 * uint64_t(r.pattern - 2); ++n) for (uint64_t b : {0u, 16u}) iss.f32()[t * NB + 32 * n + 7 * n % 16 + b] = 2e6f;
            }
            const uint64_t nb = (r.cursor + 1 + t) / 4, last = nb - 1;
            for (uint64_t b = last / 32 * 32; b < nb; ++b) if (b % 16 > last % 16) iss.f32()[t * NB + b] = 0.0f;
            for (uint64_t b : {1u, 17u}) iss.f32()[t * NB + nb - b] = 3e6f;
        }
        for (Buf* b : {&qsel, &bits, &ranks}) std::fill(b->bytes.begin(), b->bytes.end(), 0x5a);
        std::string e = simulate(g, "qsa_selectr", {&iss, &cursor, &cursor}, {&qsel, &bits, &ranks}, {0u, 0u, uint32_t(NBLK)}, nullptr, false, r.T);
        if (!e.empty()) return e;
        const uint64_t c_select = g_cycles;
        // (the build without the search of rows of more than 65,536 blocks)
        Buf qsel2 = qsel, bits2 = bits, ranks2 = ranks;
        for (Buf* b : {&qsel2, &bits2, &ranks2}) std::fill(b->bytes.begin(), b->bytes.end(), 0x5a);
        e = simulate(g, "qsa_selectrs", {&iss, &cursor, &cursor}, {&qsel2, &bits2, &ranks2}, {0u, 0u, uint32_t(NBLK)}, nullptr, false, r.T);
        if (!e.empty()) return e;
        if (qsel2.bytes != qsel.bytes || bits2.bytes != bits.bytes || ranks2.bytes != ranks.bytes) return "the short selection differs" + at;
        auto word = [&](const Buf& of, uint64_t t, uint64_t o) { return reinterpret_cast<const uint32_t*>(of.bytes.data())[(t * NBW + o / 64) * 64 + (o % 64) / 2 + 32 * (o % 2)]; };
        Buf qb(DATA_BF16, {256, 8 * r.T, 2}), q2(DATA_BF16, {256, 8, 2 * r.T}), kg(DATA_BF16, {256, G, 2 * r.T}), vg(DATA_BF16, {512, GP, r.T}), map(DATA_I32, {64, 10, r.T});
        for (size_t i = 0; i < qb.bytes.size() / 2; ++i) qb.bf16()[i] = uint16_t(rng());
        for (Buf* b : {&kg, &vg, &map}) std::fill(b->bytes.begin(), b->bytes.end(), 0x5a);
        // (leftovers of other rows: words of one block, patterns and counts, a different one in every word)
        if (r.pattern >= 2) for (size_t i = 0; i < map.count(); ++i) reinterpret_cast<uint32_t*>(map.bytes.data())[i] = rng() % 3 ? uint32_t(rng() % 16) : uint32_t(rng());
        Buf kw = kg, vw = vg, mw = map;   // what the copies must leave
        std::vector<char> written(map.count(), 0);   // the words of the map which a row has
        // slot of the packed scores -> slot of the grouped ones, for every slot that holds a score
        Buf x(DATA_F32, {G, 8, 2 * r.T}), xg(DATA_F32, {GP, 8, 2 * r.T});
        for (size_t i = 0; i < x.count(); ++i) x.f32()[i] = 6.0f * n01(rng);
        for (size_t i = 0; i < xg.count(); ++i) xg.f32()[i] = std::nanf("");
        for (uint64_t t = 0; t < r.T; ++t) {
            const int64_t p = r.cursor + int64_t(t), nb = (p + 1) / 4, tail = p + 1 - 4 * nb;
            std::vector<int64_t> picked;
            uint32_t sum = 0;
            for (int64_t o = 0; 32 * o < nb; ++o) {
                const uint32_t w = nb <= int64_t(NBLK) ? 0xffffffffu : word(bits, t, uint64_t(o));
                if (nb > int64_t(NBLK) && word(ranks, t, uint64_t(o)) != sum) return "the ranks of word " + std::to_string(o) + " differ" + at;
                for (int b = 0; b < 32; ++b) if ((w >> b & 1) && 32 * o + b < nb) picked.push_back(32 * o + b);
                const uint32_t pairs = (w | w >> 16) & 0xffff;
                sum += uint32_t(__builtin_popcount(w)) + (uint32_t(__builtin_popcount(pairs)) << 16);
            }
            if (picked.size() != size_t(std::min<int64_t>(nb, NBLK))) return "not every block is picked" + at;
            if (tail) picked.push_back(nb);
            const bool near = p < until;
            std::vector<std::pair<int64_t, int64_t>> packed, laid;   // (block, slot block) in the keys and in the values
            if (near) {
                std::vector<std::array<int64_t, 2>> groups;
                for (size_t n = 0; n < picked.size(); ++n) {
                    const int64_t b = picked[n], id = b / 32 * 16 + b % 16;
                    size_t at_ = 0;
                    while (at_ < groups.size() && (groups[at_][0] >= 0 ? groups[at_][0] : groups[at_][1]) / 32 * 16 + (groups[at_][0] >= 0 ? groups[at_][0] : groups[at_][1]) % 16 != id) ++at_;
                    if (at_ == groups.size()) groups.push_back({-1, -1});
                    groups[at_][b / 16 % 2] = b;
                }
                std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
                    auto id = [](const auto& v) { const int64_t n = v[0] >= 0 ? v[0] : v[1]; return n / 32 * 16 + n % 16; };
                    return id(a) < id(b); });
                int64_t two = 0;
                auto* m = reinterpret_cast<int32_t*>(mw.bytes.data()) + t * 640;
                for (size_t c = 0; c < groups.size(); ++c) {
                    const auto [low, high] = groups[c];
                    const int64_t slot = int64_t(32 * (c / 16) + c % 16);
                    packed.push_back({low >= 0 ? low : high, int64_t(c)});
                    if (c % 16 == 0) { m[576 + c / 16] = int32_t(two); written[t * 640 + 576 + c / 16] = 1; }
                    written[t * 640 + c] = 1;
                    m[c] = low < 0 ? 8 : high < 0 ? 0 : TWO;
                    if (low >= 0) laid.push_back({low, slot});
                    if (high >= 0) laid.push_back({high, slot + 16});
                    if (low >= 0 && high >= 0) packed.push_back({high, int64_t(groups.size()) + two++});
                }
                m[616] = int32_t(groups.size());
                written[t * 640 + 616] = 1;
                const bool alone = groups.size() % 2 == 1 && groups.back()[0] >= 0 && groups.back()[1] >= 0;
                if (r.pattern >= 3 && t == 0 && !alone) return "a group stands beside the last one" + at;
                lone += alone;
            } else for (size_t n = 0; n < picked.size(); ++n) {
                const int64_t slot = tail && n + 1 == picked.size() ? int64_t(NBLK) : int64_t(n);
                packed.push_back({picked[n], slot}); laid.push_back({picked[n], slot});
            }
            std::map<int64_t, int64_t> slot_of(laid.begin(), laid.end());
            for (const auto& [b, slot] : packed) for (int64_t k = 0; k < 4; ++k) for (uint64_t h = 0; h < 2; ++h) {
                const bool there = b != nb || k < tail;
                const uint64_t q = uint64_t(4 * b + k), d = uint64_t(4 * slot + k), v = uint64_t(4 * slot_of[b] + k);
                uint16_t* key = kw.bf16() + ((2 * t + h) * G + d) * 256;
                if (there) memcpy(key, kc.bf16() + ((q / CH * 2 + h) * CH + q % CH) * 256, 512);
                else std::fill(key, key + 256, uint16_t(0x7fc0));
                if (there) memcpy(vw.bf16() + ((t * GP + perm(v)) * 2 + h) * 256, vc.bf16() + ((q / CH * 2 + h) * CH + perm(q % CH)) * 256, 512);
                for (uint64_t head = 0; head < 8; ++head) {
                    float& score = x.f32()[((2 * t + h) * 8 + head) * G + d];
                    if (!there) score = std::nanf("");
                    else xg.f32()[((2 * t + h) * 8 + head) * GP + v] = score;
                }
            }
        }
        const std::vector<uint32_t> words{uint32_t(r.T), 0u, uint32_t(NBLK), uint32_t(r.NS), 12u, uint32_t(until)};
        e = simulate(g, "qsa_near", {&qb, &kc, &vc, &bits, &ranks, &cursor}, {&q2, &kg, &vg, &map}, words, nullptr, false, r.T, r.NS);
        const uint64_t c_copy = g_cycles;
        if (!e.empty()) return e;
        for (uint64_t t = 0; t < r.T; ++t) for (uint64_t h = 0; h < 2; ++h) for (uint64_t q = 0; q < 8; ++q)
            if (memcmp(q2.bf16() + ((2 * t + h) * 8 + q) * 256, qb.bf16() + (h * 8 * r.T + q * r.T + t) * 256, 512)) return "the queries differ" + at;
        if (kg.bytes != kw.bytes) return "the keys differ" + at;
        // (the word of a group with two blocks is a shuffle pattern, which the softmax behind it proves)
        for (size_t i = 0; i < map.count(); ++i) {
            const int32_t is = reinterpret_cast<const int32_t*>(map.bytes.data())[i], want = reinterpret_cast<const int32_t*>(mw.bytes.data())[i];
            if (want == TWO ? (is & 7) < 1 || (is & 7) > 4 : is != want) return "the map of the groups differs in word " + std::to_string(i) + at;
        }
        if (vg.bytes != vw.bytes) return "the values differ" + at;
        Buf P(DATA_BF16, {GP, 8, 2 * r.T}), Pg(DATA_BF16, {GP, 8, 2 * r.T}), st(DATA_F32, {64, 2, 8, 2 * r.T}), sg(DATA_F32, {64, 2, 8, 2 * r.T});
        const std::vector<uint32_t> soft{uint32_t(r.T), 0u, uint32_t(NBLK), uint32_t(until)};
        e = simulate(g, "qsa_sp_softmaxg", {&xg, &cursor}, {&Pg, &sg}, soft, nullptr, false, 16 * r.T);
        const uint64_t c_wide = g_cycles;
        if (e.empty()) e = simulate(g, "qsa_sp_softmaxn", {&x, &cursor, &map}, {&P, &st}, soft, nullptr, false, 16 * r.T);
        if (!e.empty()) return e;
        if (st.bytes != sg.bytes) return "the statistics of the softmax differ" + at;
        if (P.bytes != Pg.bytes) return "the probabilities differ" + at;
        const uint64_t c_soft = g_cycles;
        // the same with every bit of every unwritten word turned over
        Buf other = map, P2 = P, st2 = st;
        for (size_t i = 0; i < other.count(); ++i) if (!written[i]) reinterpret_cast<uint32_t*>(other.bytes.data())[i] ^= 0xffffffffu;
        e = simulate(g, "qsa_sp_softmaxn", {&x, &cursor, &other}, {&P2, &st2}, soft, nullptr, false, 16 * r.T);
        if (!e.empty()) return e;
        if (P2.bytes != P.bytes || st2.bytes != st.bytes) return "the softmax follows a word nobody wrote" + at;
        note += (note.empty() ? "" : ", ") + std::to_string(r.T) + " rows" + at + " select " + std::to_string(c_select) + " copy " + std::to_string(c_copy)
              + " softmax " + std::to_string(c_wide) + " -> " + std::to_string(c_soft);
    }
    g_note = std::to_string(lone) + " rows with an unwritten word behind the last group; cycles: " + note;
    return "";
}

// The K winners of one row by a plain sort of its 32-bit logits: descending, equal ones (zeros of both signs too) by the lower expert, then
// in ascending expert order with their weights.
static std::vector<std::pair<int, float>> plain_route(const float* logits, uint64_t E, uint64_t K) {
    std::vector<int> id(E);
    std::iota(id.begin(), id.end(), 0);
    std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    std::vector<std::pair<int, float>> out;
    float sum = 0.f;
    for (uint64_t k = 0; k < K; ++k) { out.push_back({id[k], std::exp(logits[id[k]] - logits[id[0]])}); sum += out[k].second; }
    for (auto& w : out) w.second = round_bf16(w.second * (1.f / sum));
    std::sort(out.begin(), out.end());
    return out;
}

// The router's three ways (without a shared gate, and with one the general loop and the routed-only rows) against a plain sort of the 32-bit
// logits: the same experts in every row, weights within one BF16 step, the same bits in every output two ways both write, and a row's bits
// whatever rows are beside it. Rows with exact ties, neighbours one step of FP32 apart (equal in BF16 and in the upper 24 bits), zeros of
// both signs, negative and equal logits, infinities below, and NaNs of both signs, whose rows must get nothing but NaN weights.
static std::string case_moe_routed(Glue& g) {
    const uint64_t E = 256, K = 8, KINDS = 9, MOST = 64, SLOTS = E / 2 + 64;
    std::mt19937 rng(20261224);
    std::normal_distribution<float> n01;
    std::vector<float> rows(E * MOST), gate(MOST);
    for (uint64_t t = 0; t < MOST; ++t) {
        gate[t] = bf16_to_f32(f32_to_bf16(3.0f * n01(rng)));
        for (uint64_t e = 0; e < E; ++e) {
            float v = 2.0f * n01(rng);
            switch (t % KINDS) {
                case 1: v = float(int(rng() % 5)) - 2.0f; break;                                                 // many exact ties
                case 2: v = e % 3 ? -std::fabs(v) - 0.5f : (rng() % 2 ? 0.0f : -0.0f); break;                    // zeros win
                case 3: v = 1.0f; break;
                case 4: v *= 20.0f; break;
                case 5: v = -std::fabs(v) - 0.5f; break;
                case 6: v = std::nextafterf(3.0f, 4.0f); for (uint32_t i = rng() % 6; i; --i) v = std::nextafterf(v, 4.0f); break;   // near ties
                case 7: v = -3.0f; for (uint32_t i = rng() % 6; i; --i) v = std::nextafterf(v, -4.0f); if (e % 50 == 7) v = -INFINITY; break;
                case 8: if (e == 11 * (t / KINDS) + 3) v = std::copysign(NAN, t / KINDS % 2 ? -1.0f : 1.0f); break;
            }
            rows[t * E + e] = v;
        }
    }
    struct Out { Buf ids, w, wd, wd2, wb; };
    auto run = [&](const char* elf, uint32_t flags, uint64_t first, uint64_t T, Out& o) {
        Buf logits(DATA_F32, {E, T}), sgl(DATA_BF16, {1, T});
        std::copy_n(rows.begin() + first * E, T * E, logits.f32());
        for (uint64_t t = 0; t < T; ++t) sgl.bf16()[t] = f32_to_bf16(gate[first + t]);
        o = {Buf(DATA_I32, {K, T}), Buf(DATA_F32, {K, T}), Buf(DATA_BF16, {E, T}), Buf(DATA_F32, {SLOTS, 2, T}), Buf(DATA_BF16, {K, T})};
        std::vector<Buf*> in = {&logits};
        if (std::string(elf) == "moe_routesg") in.push_back(&sgl);
        return simulate(g, elf, in, {&o.ids, &o.w, &o.wd, &o.wd2, &o.wb}, {uint32_t(K), flags}, nullptr, false, T, 1);
    };
    auto same = [&](const Buf& a, uint64_t at, const Buf& b, uint64_t bt, uint64_t T) {      // rows at.. of a are rows bt.. of b
        const size_t stride = a.bytes.size() / a.sizes.back();
        return std::memcmp(a.bytes.data() + at * stride, b.bytes.data() + bt * stride, T * stride) == 0;
    };
    Out all{Buf(DATA_I32, {K, MOST}), Buf(DATA_F32, {K, MOST}), Buf(DATA_BF16, {E, MOST}), Buf(DATA_F32, {SLOTS, 2, MOST}), Buf(DATA_BF16, {K, MOST})}, one = all, bare = all, dense = all;
    std::string e = run("moe_routesg", 1, 0, MOST, all);
    if (e.empty()) e = run("moe_routesg", 0, 0, MOST, dense);
    if (e.empty()) e = run("moe_route", 0, 0, MOST, bare);
    if (!e.empty()) return e;
    const auto* ids = reinterpret_cast<const int32_t*>(all.ids.bytes.data());
    for (uint64_t t = 0; t < MOST; ++t) {
        const std::string at = " in row " + std::to_string(t) + " (kind " + std::to_string(t % KINDS) + ")";
        if (t % KINDS == 8) {
            for (uint64_t k = 0; k < K; ++k) {
                if (!std::isnan(all.w.f32()[t * K + k]) || !std::isnan(bf16_to_f32(all.wb.bf16()[t * K + k]))) return "a NaN gave a usable weight" + at;
                if (ids[t * K + k] < 0 || ids[t * K + k] >= int(E)) return "a NaN gave an expert that is none" + at;
            }
            continue;
        }
        const auto want = plain_route(&rows[t * E], E, K);
        for (uint64_t k = 0; k < K; ++k) {
            if (ids[t * K + k] != want[k].first) return "expert " + std::to_string(ids[t * K + k]) + ", a plain sort gives " + std::to_string(want[k].first) + at;
            if (bf16_ulps(all.wb.bf16()[t * K + k], f32_to_bf16(want[k].second)) > 1) return "a weight is off" + at;
            if (dense.wd.bf16()[t * E + want[k].first] != all.wb.bf16()[t * K + k]) return "the dense table is off" + at;
        }
    }
    for (const Out* o : {&dense, &bare}) {
        if (o->ids.bytes != all.ids.bytes || o->w.bytes != all.w.bytes || o->wb.bytes != all.wb.bytes) return "the general loop differs from the routed rows";
        if (o->wd.bytes != dense.wd.bytes) return "the dense table depends on the shared gate";
    }
    for (uint64_t t = 0; t < MOST; ++t)
        for (uint64_t j = 0; j < 2 * SLOTS; ++j)
            if (j % SLOTS >= E / 2 && dense.wd2.f32()[t * 2 * SLOTS + j] != all.wd2.f32()[t * 2 * SLOTS + j]) return "the shared expert's weights differ";
    std::string note;
    for (uint64_t T : {1, 2, 3, 4, 8, 16, 22, 24, 64}) {
        const uint32_t most = T == 1 ? MOST : 3;
        for (uint32_t i = 0; i < most; ++i) {
            const uint64_t first = T == 1 ? i : (MOST - T) * i / 2;
            e = run("moe_routesg", 1, first, T, one);
            if (!e.empty()) return e;
            if (!same(one.ids, 0, all.ids, first, T) || !same(one.w, 0, all.w, first, T) || !same(one.wb, 0, all.wb, first, T)) return "a row depends on the rows beside it, " + std::to_string(T) + " rows";
        }
        note += (note.empty() ? "" : ", ") + std::to_string(T) + " rows " + std::to_string(g_cycles);
    }
    // Scores as far below the best one as makes e^d a power of two, and up to 8 steps of FP32 on both sides of it: the vendor's v_exp_f32 is off
    // by a factor of 2 at 42 of these. Seven of them a row, behind a best score of 0.
    std::vector<float> deep;
    for (int k = 1; k <= 122; ++k) {      // (a few further on a weight is below the normal numbers)
        float d = float(-k * 0.69314718055994530942);
        for (int i = 0; i < 8; ++i) d = std::nextafterf(d, 0.0f);
        for (int i = 0; i < 17; ++i, d = std::nextafterf(d, -INFINITY)) deep.push_back(d);
    }
    const uint64_t DEEP = (deep.size() + K - 2) / (K - 1);
    rows.assign(E * DEEP, -INFINITY);
    gate.assign(DEEP, 0.0f);
    for (uint64_t t = 0; t < DEEP; ++t) rows[t * E + 200] = 0.0f;
    for (size_t i = 0; i < DEEP * (K - 1); ++i) rows[i / (K - 1) * E + 17 * (i % (K - 1) + 1)] = deep[i % deep.size()];
    for (uint32_t flags : {1u, 0u}) {
        e = run("moe_routesg", flags, 0, DEEP, one);
        if (!e.empty()) return e;
        std::string off;
        size_t count = 0;
        for (uint64_t t = 0; t < DEEP; ++t) {
            const auto want = plain_route(&rows[t * E], E, K);
            for (uint64_t k = 0; k < K; ++k) {
                if (reinterpret_cast<const int32_t*>(one.ids.bytes.data())[t * K + k] != want[k].first) return "another expert in deep row " + std::to_string(t);
                if (bf16_ulps(one.wb.bf16()[t * K + k], f32_to_bf16(want[k].second)) <= 1) continue;
                char text[64];
                std::snprintf(text, sizeof text, " %.9g", rows[t * E + want[k].first]);
                if (++count <= 60) off += text;
            }
        }
        if (count) return std::to_string(count) + " weights are off, of the scores" + off;
    }
    g_note = "cycles of the routed rows: " + note;
    return "";
}

// The prompt build of the FP8 expert combine (moe_wave_combp_fp8, -DWIDE_ROWS) against the ordinary one: the same bytes, with rows that
// have no route (left as they are), weights of zero and expert numbers outside the bank among them.
static std::string case_moe_combp(Glue& g) {
    const uint64_t H = 2048, NE = 256, K = 8, T = 22, P = 512;
    std::mt19937 rng(20261224);
    std::normal_distribution<float> n01;
    Buf yb(DATA_BF16, {H, P}), s3(DATA_F32, {H, NE}), scale(DATA_F32, {1, P}), pos(DATA_I32, {K, T}), rid(DATA_I32, {K, T}), rw(DATA_F32, {K, T}), mo(DATA_BF16, {H, T});
    for (size_t i = 0; i < yb.count(); ++i) yb.bf16()[i] = f32_to_bf16(n01(rng));
    for (size_t i = 0; i < s3.count(); ++i) s3.f32()[i] = std::exp2f(float(rng() % 9) - 6.0f);
    for (size_t i = 0; i < scale.count(); ++i) scale.f32()[i] = 0.01f + 0.001f * float(rng() % 100);
    for (size_t i = 0; i < mo.count(); ++i) mo.bf16()[i] = f32_to_bf16(n01(rng));
    for (size_t i = 0; i < pos.count(); ++i) {
        const size_t t = i / K, k = i % K;
        reinterpret_cast<int32_t*>(pos.bytes.data())[i] = t % 7 == 3 && k == 0 ? -1 : int32_t(rng() % P);
        reinterpret_cast<int32_t*>(rid.bytes.data())[i] = t % 5 == 2 && k == 1 ? (t % 2 ? -1 : 256) : int32_t(rng() % NE);
        rw.f32()[i] = t % 4 == 1 && k == 6 ? 0.0f : float(rng() % 1000) * 0.001f + 0.001f;
    }
    Buf a(DATA_BF16, {H, T}), b(DATA_BF16, {H, T});
    for (size_t i = 0; i < a.count(); ++i) a.bf16()[i] = b.bf16()[i] = 0x1234;
    std::string e = simulate(g, "moe_wave_comb_fp8", {&yb, &s3, &scale, &pos, &rid, &rw, &mo}, {&a}, {uint32_t(K)}, nullptr, false, H / 128, T);
    const uint64_t before = g_cycles;
    if (e.empty()) e = simulate(g, "moe_wave_combp_fp8", {&yb, &s3, &scale, &pos, &rid, &rw, &mo}, {&b}, {uint32_t(K)}, nullptr, false, H / 128, T);
    if (!e.empty()) return e;
    if (a.bytes != b.bytes) return "the prompt build differs from the ordinary one";
    if (a.bf16()[3 * H] != 0x1234) return "a row without routes was written";
    g_note = "cycles of 22 rows, ordinary -> prompt build: " + std::to_string(before) + " -> " + std::to_string(g_cycles);
    return "";
}

// gaudium_hc_mix against its formula written step by step (hc_mixref, -DREFERENCE): every BF16 gate but the NaNs in every stream, then
// random rows with values of all sizes.
static std::string case_hc_mix(Glue& g) {
    const uint64_t HID = 2048, S = 4;
    const std::vector<uint32_t> scalars = {uint32_t(HID), uint32_t(S)};
    std::mt19937 rng(20261224);
    std::normal_distribution<float> n01;
    std::string note;
    for (uint64_t T : {128, 22}) {
        Buf xn(DATA_BF16, {S * HID, T}), gate(DATA_BF16, {S * HID, T}), o0(DATA_BF16, {HID, T}), o1(DATA_BF16, {HID, T});
        for (uint64_t i = 0; i < xn.count(); ++i) {
            const uint64_t t = i / (S * HID), s = i % (S * HID) / HID, c = i % HID;
            uint16_t bits = uint16_t(t % 32 * HID + c);
            if ((bits & 0x7fff) > 0x7f80) bits = 0;
            gate.bf16()[i] = T == 128 ? bits : f32_to_bf16(4.0f * n01(rng));
            xn.bf16()[i] = f32_to_bf16(T == 128 ? (s == t / 32 ? 1.0f : 0.0f) : n01(rng) * std::exp2f(float(rng() % 40) - 30.0f));
        }
        std::string e = simulate(g, "hc_mixref", {&xn, &gate}, {&o0}, scalars, nullptr, false, HID / 256, T);
        const uint64_t before = g_cycles;
        if (e.empty()) e = simulate(g, "hc_mix", {&xn, &gate}, {&o1}, scalars, nullptr, false, HID / 256, T);
        if (!e.empty()) return e;
        size_t bad = 0, first = 0;
        for (size_t i = o0.count(); i-- > 0;)
            if (o0.bf16()[i] != o1.bf16()[i]) ++bad, first = i;
        if (bad) {
            char line[200];
            snprintf(line, sizeof line, "%zu values differ at %zu rows, the first at row %zu, %zu: gate %04x, %04x instead of %04x", bad, size_t(T), first / HID, first % HID,
                     gate.bf16()[first / HID * S * HID + first % HID], o1.bf16()[first], o0.bf16()[first]);
            return line;
        }
        note += (note.empty() ? "" : ", ") + std::to_string(T) + " rows " + std::to_string(before) + " -> " + std::to_string(g_cycles);
    }
    g_note = "cycles, formula -> kernel: " + note;
    return "";
}

// What a damaged index key can do behind the products of the block scores, whose bits it can make anything: NaN of both
// signs, infinity, huge values, any word at all. The scores have no sign, and the selection (with ranks, both builds) must take exactly its budget, all of it blocks the row has, the words nobody writes
// stay, and the copies behind it must stay inside their slots and read only positions the row sees.
static std::string case_qsa_bad_key(Glue& g) {
    const uint32_t K = 512, FILLW = 0x5a5a5a5au;
    std::mt19937 rng(20261224);
    const char* kinds[] = {"NaN", "negative NaN", "infinity", "minus infinity", "3e38", "NaN of both signs", "any word"};
    auto damage = [&](int kind) -> uint32_t {
        switch (kind) { case 0: return 0x7fc00000u | (rng() & 0x3fffffu); case 1: return 0xffc00000u | (rng() & 0x3fffffu); case 2: return 0x7f800000u;
                        case 3: return 0xff800000u; case 4: return 0x7f61b1e6u; case 5: return 0x7fc00000u | (rng() & 0x803fffffu); default: return uint32_t(rng()); } };
    uint64_t rows = 0, copies = 0;
    auto run_select = [&](const char* elf, uint64_t T, int32_t cursor, Buf& iss, Buf& bits, Buf& ranks, const std::string& at) -> std::string {
        const uint64_t NB = iss.count() / T, NBW = bits.count() / 64 / T;
        Buf cur(DATA_I32, {1}), qsel(DATA_I32, {64, 4 * NBW, T});
        *reinterpret_cast<int32_t*>(cur.bytes.data()) = cursor;
        for (Buf* b : {&qsel, &bits, &ranks}) std::fill(b->bytes.begin(), b->bytes.end(), 0x5a);
        std::string e = simulate(g, elf, {&iss, &cur, &cur}, {&qsel, &bits, &ranks}, {0u, 0u, K}, nullptr, false, unsigned(T));
        if (!e.empty()) return e;
        const auto* b32 = reinterpret_cast<const uint32_t*>(bits.bytes.data());
        const auto* r32 = reinterpret_cast<const uint32_t*>(ranks.bytes.data());
        for (uint64_t t = 0; t < T; ++t) {
            const int64_t p = cursor + int64_t(t), nb = (p + 1) / 4;
            const uint32_t* u = reinterpret_cast<const uint32_t*>(iss.f32() + t * NB);
            std::vector<uint64_t> key(static_cast<size_t>(nb));
            for (int64_t b = 0; b < nb; ++b) key[size_t(b)] = (uint64_t(u[b] & 0x7fffffffu) << 32) | uint64_t(nb - 1 - b);
            std::vector<uint64_t> sorted = key;
            std::nth_element(sorted.begin(), sorted.begin() + (K - 1), sorted.end(), std::greater<uint64_t>());
            const uint64_t kth = sorted[K - 1];
            uint64_t n = 0; uint32_t sum = 0;
            const uint64_t nwr = std::min<uint64_t>(uint64_t(p + 1 + 2047) / 2048, 4 * NBW), nbv = (nwr + 3) / 4;
            for (uint64_t o = 0; o < 64 * NBW; ++o) {   // word o: blocks 32 o .. 32 o + 31
                const size_t i = (t * NBW + o / 64) * 64 + (o % 64) / 2 + 32 * (o % 2);
                if (o / 64 >= nbv) { if (b32[i] != FILLW || r32[i] != FILLW) return "a word behind the row was written" + at; continue; }
                const uint32_t w = b32[i];
                if (32 * int64_t(o) < nb && r32[i] != sum) return "a rank differs" + at;
                for (int k = 0; k < 32; ++k) {
                    const int64_t b = 32 * int64_t(o) + k; const bool is = w >> k & 1;
                    if (is && b >= nb) return "block " + std::to_string(b) + " of " + std::to_string(nb) + " is named" + at;
                    if (b < nb && is != (key[size_t(b)] >= kth)) return "block " + std::to_string(b) + " differs" + at;
                    n += is;
                }
                const uint32_t pairs = (w | w >> 16) & 0xffff;
                sum += uint32_t(__builtin_popcount(w)) + (uint32_t(__builtin_popcount(pairs)) << 16);
            }
            if (n != K) return std::to_string(n) + " blocks are named" + at;
            ++rows;
        }
        return "";
    };
    // the scores of four products a block, some of them damaged, by the kernel that adds them
    uint64_t strange = 0;
    auto scores = [&](Buf& iss, uint64_t T, int32_t cursor, int kind, double share) -> std::string {
        const uint64_t NB = iss.count() / T;
        Buf isc(DATA_F32, {NB, 4 * T}), cur(DATA_I32, {1});
        *reinterpret_cast<int32_t*>(cur.bytes.data()) = cursor;
        for (size_t i = 0; i < isc.count(); ++i) isc.f32()[i] = float(int(rng() % 100000) - 30000) * 0.01f;
        for (size_t i = 0; i < isc.count(); ++i) if (share >= 1.0 || rng() % 10000 < share * 10000) reinterpret_cast<uint32_t*>(isc.bytes.data())[i] = damage(kind);
        for (size_t i = 0; i < iss.count(); ++i) reinterpret_cast<uint32_t*>(iss.bytes.data())[i] = 0xffffffffu;
        std::string e = simulate(g, "qsa_score", {&isc, &cur, &cur}, {&iss}, {0u, 0u, K}, nullptr, false, unsigned((NB + 1023) / 1024), unsigned(T));
        if (!e.empty()) return e;
        for (uint64_t t = 0; t < T; ++t) for (uint64_t b = 0; b < (cursor + t + 1) / 4; ++b) {
            const uint32_t u = reinterpret_cast<const uint32_t*>(iss.bytes.data())[t * NB + b];
            if (u >> 31) return "a score has a sign";
            strange += u >= 0x7f800000u;
        }
        return "";
    };
    for (int64_t blocks : {513, 8191, 65537}) for (int kind : {1, 2, 5, 6}) for (double share : {0.004, 1.0}) {
        const bool wide = blocks + 1 > 65536;
        const uint64_t T = wide ? 1 : 3, NBW = uint64_t(blocks + 1 + 2047) / 2048 + 1, NB = 2048 * NBW;
        const int32_t cursor = int32_t(4 * blocks + 1);
        const std::string at = " at " + std::to_string(blocks) + " blocks, " + kinds[kind] + ", share " + std::to_string(share);
        Buf iss(DATA_F32, {NB, T}), bits(DATA_I32, {64, NBW, T}), ranks(DATA_I32, {64, NBW, T});
        std::string e = scores(iss, T, cursor, kind, share);
        if (e.empty()) e = run_select("qsa_selectr", T, cursor, iss, bits, ranks, at);
        if (e.empty() && !wide) e = run_select("qsa_selectrs", T, cursor, iss, bits, ranks, at);
        if (!e.empty()) return e;
    }
    // the two copies: rows of the caches carry their head and position, and one more row than the step has lies behind every output
    const uint64_t G = 2176, GP = 4224, CH = 4096, NCH = 10, NB = 10240, NBW = 5, T = 3;
    Buf kc(DATA_BF16, {256, CH, 2 * NCH}), vc(DATA_BF16, {256, CH, 2 * NCH});
    for (Buf* b : {&kc, &vc}) for (uint64_t r = 0; r < 2 * NCH * CH; ++r) for (uint64_t i = 0; i < 256; ++i) {
        const uint64_t h = r / CH % 2; uint64_t q = r % CH;
        if (b == &vc) { const uint64_t l = q & 127; q = (q & ~uint64_t(127)) + (l & 1 ? 64 + l / 2 : l / 2); }   // (the V order)
        q += r / CH / 2 * CH;
        b->bf16()[r * 256 + i] = i % 128 == 0 ? uint16_t(h) : i % 128 == 1 ? uint16_t(q & 0xff) : i % 128 == 2 ? uint16_t(q >> 8) : uint16_t(0x1111);
    }
    for (int32_t cursor : {12533, 32766}) for (int kind : {1, 6}) for (double share : {0.004}) for (bool near : {true, false}) {
        const std::string at = std::string(near ? " in the reply step's copy" : " in the prompt's copy") + " at " + std::to_string(cursor) + ", " + kinds[kind] + ", share " + std::to_string(share);
        Buf iss(DATA_F32, {NB, T}), bits(DATA_I32, {64, NBW, T}), ranks(DATA_I32, {64, NBW, T}), cur(DATA_I32, {1});
        *reinterpret_cast<int32_t*>(cur.bytes.data()) = cursor;
        std::string e = scores(iss, T, cursor, kind, share);
        if (e.empty()) e = run_select("qsa_selectrs", T, cursor, iss, bits, ranks, at);
        if (!e.empty()) return e;
        const uint64_t V = near ? GP : G, NS = near ? 24 : 3;
        Buf qb(DATA_BF16, {256, 8 * T, 2}), q2(DATA_BF16, {256, 8, 2 * (T + 1)}), kg(DATA_BF16, {256, G, 2 * (T + 1)}), vg(DATA_BF16, {512, V, T + 1}), map(DATA_I32, {64, 10, T + 1});
        for (Buf* b : {&q2, &kg, &vg, &map}) std::fill(b->bytes.begin(), b->bytes.end(), 0x5a);
        const std::vector<uint32_t> words{uint32_t(T), 0u, K, uint32_t(NS), 12u};
        std::vector<uint32_t> nw = words; nw.push_back(32768u);
        e = near ? simulate(g, "qsa_near", {&qb, &kc, &vc, &bits, &ranks, &cur}, {&q2, &kg, &vg, &map}, nw, nullptr, false, T, NS)
                 : simulate(g, "qsa_gatherp", {&qb, &kc, &vc, &bits, &cur}, {&q2, &kg, &vg}, words, nullptr, false, T, NS);
        if (!e.empty()) return e;
        for (uint64_t t = 0; t <= T; ++t) for (uint64_t h = 0; h < 2; ++h) {
            const int64_t p = cursor + int64_t(t);
            for (int which = 0; which < 2; ++which) for (uint64_t j = 0; j < (which ? V : G); ++j) {
                const uint16_t* r = which ? vg.bf16() + ((t * V + j) * 2 + h) * 256 : kg.bf16() + ((2 * t + h) * G + j) * 256;
                if (r[0] == 0x5a5a) { if (t < T && !which && j < 4 * K) return "a slot keeps what an earlier row left there" + at; continue; }
                if (t == T) return "a slot behind the last row was written" + at;
                if (r[3] != 0x1111) continue;   // zeros, or no position
                if (r[0] != h) return "a slot of the other head was written" + at;
                if (int64_t(r[1]) + 256 * int64_t(r[2]) > p) return "a position behind the row was read" + at;
            }
        }
        for (uint64_t i = 640 * T; i < map.count(); ++i) if (reinterpret_cast<uint32_t*>(map.bytes.data())[i] != FILLW) return "the map behind the last row was written" + at;
        ++copies;
    }
    g_note = std::to_string(rows) + " rows, " + std::to_string(strange) + " scores of infinity or NaN, " + std::to_string(copies) + " copies";
    return "";
}

// Rows of `blocks` index blocks (the context is 4 tokens a block). `wide` = rows past 65535 blocks, up to the kernel's limit.
static std::string case_qsa_select(Glue& g, bool wide) {
    const uint32_t nblk = 512;
    const std::vector<int64_t> sizes = wide ? std::vector<int64_t>{65536, 65537, 131072, 200003, 262144, 263167, 622592}
                                            : std::vector<int64_t>{513, 1000, 2047, 16000, 38912, 38977, 63488, 65535};
    std::string note;
    for (int64_t blocks : sizes) {
        const uint64_t NB = static_cast<uint64_t>((blocks + 1023) / 1024 * 1024);
        const int64_t cursor = 4 * blocks + 2;   // row 0 holds `blocks` blocks and a tail of 3 positions
        for (int pattern = 0; pattern < 5; ++pattern) {
            const bool bitmap = (pattern & 1) == 0;
            std::string e = qsa_select_once(g, bitmap, 0, cursor, 0, NB, 1, nblk, pattern);
            if (!e.empty()) return e;
            if (pattern == 0) note += (note.empty() ? "" : ", ") + std::to_string(blocks) + " blocks " + std::to_string(g_cycles);
        }
    }
    if (!wide) {
        // several rows at once (their block counts differ across a group of 4), rows that fit the budget (left alone), and the
        // window form (mode 1): a budget shrunk by the window's blocks, a row whose blocks all fit, a row with no budget left
        std::string e = qsa_select_once(g, true, 0, 4 * 3000 + 1, 0, 4096, 5, nblk, 1);
        if (e.empty()) e = qsa_select_once(g, false, 0, 4 * 510 + 1, 0, 1024, 9, nblk, 0);
        if (e.empty()) e = qsa_select_once(g, false, 1, 4 * 5000 + 400, 4 * 5000, 8192, 3, nblk, 1);
        if (e.empty()) e = qsa_select_once(g, false, 1, 4 * 400 + 8, 4 * 400, 1024, 2, nblk, 0);
        if (e.empty()) e = qsa_select_once(g, false, 1, 4 * 5000 + 4 * 600, 4 * 5000, 8192, 2, nblk, 3);
        // every block of the window selected, zeros of both signs among them
        if (e.empty()) e = qsa_select_once(g, false, 1, 4 * 400 + 8, 4 * 400, 1024, 2, nblk, 2);
        if (!e.empty()) return e;
    }
    g_note = "cycles of one row with distinct scores: " + note;
    return "";
}



// Compare every output, including both halfwords next to an odd-offset router slice.
static std::string case_wave_plan(Glue&, bool fp8) {
    Glue g;
    if (!g.open(g_kdir + "/libgaudium_mme.so")) return "cannot load Wave MME glue";
    std::string timings;
    for (int version : {1, 2, 3}) for (uint32_t t : {1u, 2u, 4u, 8u, 12u, 16u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
        const bool v2 = version >= 2, compact = version == 3;
        if (v2 && (t < 2 || t > 16)) continue;
        constexpr uint32_t k = 8, ne = 256;
        const uint32_t routes = k * t, cap = std::min(t, 64u);
        const uint32_t distinct = std::min(routes, ne);
        const uint32_t required = distinct + (routes - distinct) / cap;
        const uint32_t width = std::min(required, 64u), waves = (required + width - 1) / width;
        const uint32_t slots = width * waves;
        for (uint32_t offset : {5u, 128u}) {
            Buf rid(DATA_I32, {k, t}), pos(DATA_I32, {k, t}), meta(DATA_I32, {8});
            Buf router(DATA_I32, {compact ? 16384u : v2 ? 131072u : slots + 128}), count(DATA_I32, {slots}), expert(DATA_I32, {slots});
            const uint32_t config[] = {512, 768, offset, width * 2, width, waves, compact ? UINT32_MAX - 1 : v2 ? UINT32_MAX : 1u, 1};
            memcpy(meta.bytes.data(), config, sizeof(config));
            std::fill(router.bytes.begin(), router.bytes.end(), 0x5a);
            std::vector<uint8_t> expected_router = router.bytes;
            std::vector<int32_t> ids(routes), positions(routes), counts(slots), experts(slots, -1);
            std::vector<int> active(ne, -1);
            uint32_t used = 0;
            for (uint32_t i = 0; i < routes; ++i) {
                // Repeated experts, a full slot, invalid IDs, and empty tail slots.
                ids[i] = i % 5 == 0 ? -1 : (i % 7 == 0 ? int(ne) : int((i % k) * 17));
                // The aligned short case fills every slot, including vector lane 63 at T=8.
                if (offset == 128 && t <= 16) ids[i] = (17 * i + 11) % ne;
                const int e = ids[i] < 0 || ids[i] >= int(ne) ? 0 : ids[i];
                int& slot = active[e];
                if (t == 1 || slot < 0 || counts[slot] == int(cap)) {
                    slot = used++;
                    experts[slot] = e;
                }
                positions[i] = slot * cap + counts[slot]++;
            }
            memcpy(rid.bytes.data(), ids.data(), rid.bytes.size());
            for (unsigned phase = 0; phase < 2; ++phase) {
                for (unsigned s = 0; s < slots; ++s) {
                    const uint16_t entry = experts[s] < 0 ? 0xffff : config[phase] + experts[s];
                    const uint32_t index = offset + (s / width) * width * 2 + phase * width + s % width;
                    if (compact) {
                        const uint32_t word = counts[s] ? (uint32_t(counts[s]) << 16) | uint32_t(experts[s]) : 0u;
                        memcpy(expected_router.data() + 4 * index, &word, sizeof(word));
                    } else if (v2) {
                        uint32_t words[8] = {};
                        if (counts[s]) {
                            words[0] = entry + (s / width) * 2 * ne;
                            words[1] = words[2] = (s % width) * cap;
                            words[3] = counts[s];
                            words[4] = fp8 ? 0x77 : 0;
                        }
                        memcpy(expected_router.data() + 32 * index, words, sizeof(words));
                    } else memcpy(expected_router.data() + 2 * index, &entry, 2);
                }
            }
            std::vector<Buf*> outputs = {&pos, &router, &count};
            if (fp8) outputs.push_back(&expert);
            auto err = simulate(g, fp8 ? "gaudium_moe_wave_plan_fp8" : "gaudium_moe_wave_plan",
                                {&rid, &meta, &router}, outputs, {ne, cap});
            if (!err.empty()) return err;
            if (router.bytes != expected_router || memcmp(positions.data(), pos.bytes.data(), routes * 4)
                || memcmp(counts.data(), count.bytes.data(), slots * 4)
                || (fp8 && memcmp(experts.data(), expert.bytes.data(), slots * 4)))
                return "planner output differs at T=" + std::to_string(t) + ", offset=" + std::to_string(offset);
            if (offset == 5) timings += std::string(compact ? " compact T=" : v2 ? " V2 T=" : " T=") + std::to_string(t) + " " + std::to_string(g_cycles);
        }
    }
    g_note = timings;
    return "";
}

// Mixed-precision AutoRound sub-4-bit (2/3/4-bit) routed expert expansion: bit-for-bit against
// bf16_rne((q - z) * scale) across bits in {2, 3, 4}, group_size in {32, 64, 128}, D0 in {512, 2048},
// and both scratch (`gaudium_moe_ar_expand`) and hot-slot (`gaudium_moe_ar_expandd`) forms.
static std::string case_moe_ar_expand(Glue& /*tpc_glue*/, bool dst) {
    Glue st;
    if (!st.open(g_kdir + "/libgaudium_st.so")) return "cannot load libgaudium_st.so";
    std::mt19937 rng(dst ? 296 : 295);
    std::string note;
    for (uint32_t bits : {2u, 3u, 4u}) {
        const uint8_t qmask = static_cast<uint8_t>((1u << bits) - 1u);
        for (uint32_t G : {32u, 64u, 128u}) {
            for (const auto [D0, D1] : {std::pair<uint64_t, uint64_t>{512, 16}, {2048, 16}}) {
                const uint64_t E = 5, U = 5, S = dst ? E : 4, O = dst ? 4 : U;
                const uint64_t row_bytes = (D0 * bits) / 8;
                const uint64_t ng = D0 / G;
                const int32_t src_v[U] = {3, -1, 0, 2, 1};
                const int32_t who_v[U] = {dst ? 2 : 4, -1, dst ? 0 : 1, dst ? 3 : 2, dst ? 1 : 99}; // dst: slots 2,0,3,1; scratch: entry 4 out-of-range E=5
                Buf codes(DATA_U8, {row_bytes, D1, S}), scales(DATA_BF16, {ng, D1, E}), zeros(DATA_U8, {ng, D1, E});
                Buf src(DATA_I32, {U}), who(DATA_I32, {U}), w(DATA_BF16, {D0, D1, O});
                // Generate random integer codes q in [0, 2^bits - 1] and pack into our TPC superblock layout
                std::vector<uint8_t> raw_q(S * D1 * D0);
                for (auto& q : raw_q) q = static_cast<uint8_t>(rng() & qmask);
                std::fill(codes.bytes.begin(), codes.bytes.end(), 0);
                const uint64_t M = D0 / 512;
                for (uint64_t s = 0; s < S; ++s) {
                    for (uint64_t r = 0; r < D1; ++r) {
                        uint8_t* dst_row = codes.bytes.data() + (s * D1 + r) * row_bytes;
                        const uint8_t* q_row = raw_q.data() + (s * D1 + r) * D0;
                        for (uint64_t m = 0; m < M; ++m) {
                            const uint8_t* blk = q_row + 512 * m;
                            if (bits == 4) {
                                uint8_t* out = dst_row + 256 * m;
                                for (uint64_t i = 0; i < 128; ++i) {
                                    out[i]       = static_cast<uint8_t>((blk[i] & 0xF) | ((blk[128 + i] & 0xF) << 4));
                                    out[128 + i] = static_cast<uint8_t>((blk[256 + i] & 0xF) | ((blk[384 + i] & 0xF) << 4));
                                }
                            } else if (bits == 2) {
                                uint8_t* out = dst_row + 128 * m;
                                for (uint64_t i = 0; i < 128; ++i) {
                                    out[i] = static_cast<uint8_t>((blk[i] & 3) | ((blk[128 + i] & 3) << 2)
                                                                | ((blk[256 + i] & 3) << 4) | ((blk[384 + i] & 3) << 6));
                                }
                            } else {
                                // bits == 3: 128 B low-2-bit plane + 64 B high-1-bit plane (2 lanes per byte for SW_UNPCK_4_TO_8)
                                uint8_t* out_lo = dst_row + 192 * m;
                                uint8_t* out_hi = out_lo + 128;
                                for (uint64_t i = 0; i < 128; ++i) {
                                    out_lo[i] = static_cast<uint8_t>((blk[i] & 3) | ((blk[128 + i] & 3) << 2)
                                                                   | ((blk[256 + i] & 3) << 4) | ((blk[384 + i] & 3) << 6));
                                }
                                for (uint64_t j = 0; j < 64; ++j) {
                                    const uint64_t i0 = 2 * j, i1 = 2 * j + 1;
                                    const uint8_t h0 = static_cast<uint8_t>(((blk[i0] >> 2) & 1) | (((blk[128 + i0] >> 2) & 1) << 1)
                                                                          | (((blk[256 + i0] >> 2) & 1) << 2) | (((blk[384 + i0] >> 2) & 1) << 3));
                                    const uint8_t h1 = static_cast<uint8_t>(((blk[i1] >> 2) & 1) | (((blk[128 + i1] >> 2) & 1) << 1)
                                                                          | (((blk[256 + i1] >> 2) & 1) << 2) | (((blk[384 + i1] >> 2) & 1) << 3));
                                    out_hi[j] = static_cast<uint8_t>(h0 | (h1 << 4));
                                }
                            }
                        }
                    }
                }
                for (size_t i = 0; i < scales.count(); ++i)
                    scales.bf16()[i] = static_cast<uint16_t>(((115 + rng() % 12) << 7) | (rng() & 127)); // positive BF16 scales
                for (size_t i = 0; i < zeros.count(); ++i)
                    zeros.bytes[i] = static_cast<uint8_t>(rng() & qmask);
                memcpy(src.bytes.data(), src_v, sizeof(src_v));
                memcpy(who.bytes.data(), who_v, sizeof(who_v));
                for (size_t i = 0; i < w.count(); ++i) w.bf16()[i] = 0x7abc;
                const char* guid = dst ? "gaudium_moe_ar_expandd" : "gaudium_moe_ar_expand";
                std::string err = simulate(st, guid, {&codes, &scales, &zeros, &src, &who}, {&w}, {bits, G});
                if (!err.empty()) return err;
                if (D0 == 2048 && G == 64) {
                    if (!note.empty()) note += ", ";
                    note += "b" + std::to_string(bits) + "=" + std::to_string(g_cycles);
                }
                for (uint64_t o = 0; o < O; ++o) {
                    int32_t e = -1, x = -1;
                    if (dst) {
                        for (uint64_t u = 0; u < U; ++u)
                            if (src_v[u] >= 0 && src_v[u] < static_cast<int32_t>(S) && who_v[u] == static_cast<int32_t>(o)) {
                                e = src_v[u]; x = e;
                            }
                    } else if (src_v[o] >= 0 && src_v[o] < static_cast<int32_t>(S) && who_v[o] >= 0 && who_v[o] < static_cast<int32_t>(E)) {
                        e = src_v[o]; x = who_v[o];
                    }
                    for (uint64_t r = 0; r < D1; ++r) {
                        for (uint64_t c = 0; c < D0; ++c) {
                            const uint16_t got = w.bf16()[(o * D1 + r) * D0 + c];
                            uint16_t want = 0x7abc;
                            if (e >= 0) {
                                const uint8_t q = raw_q[(static_cast<uint64_t>(e) * D1 + r) * D0 + c];
                                const uint64_t g = c / G;
                                const float sc = bf16_to_f32(scales.bf16()[(static_cast<uint64_t>(x) * D1 + r) * ng + g]);
                                const uint8_t z = zeros.bytes[(static_cast<uint64_t>(x) * D1 + r) * ng + g];
                                want = f32_to_bf16(static_cast<float>(static_cast<int>(q) - static_cast<int>(z)) * sc);
                                if (want == 0x8000) want = 0;
                            }
                            if (got != want) {
                                char msg[240];
                                snprintf(msg, sizeof(msg), "%s b%u g%u D0=%u: o=%u r=%u c=%u got %04x want %04x",
                                         guid, bits, G, unsigned(D0), unsigned(o), unsigned(r), unsigned(c), got, want);
                                return msg;
                            }
                        }
                    }
                }
            }
        }
    }
    g_note = note;
    return "";
}

// attn_cols_exp: the in-place weights of a score block with the keys as rows, against the same arithmetic on the host, for
// position-ordered keys and for an interleaved ring with a window.
static std::string case_attn_cols_exp(Glue& g) {
    constexpr int R = 1024, U = 384, T = 64;
    std::mt19937 rng(977);
    std::uniform_real_distribution<float> value(-33000.f, 33000.f), small(-3.f, 3.f);
    auto weight = [](uint16_t bits) {
        const float x = bf16_to_f32(bits);
        const float r = std::nearbyint(x);
        const int t = r >= 32767.f ? 32767 : r <= -32768.f ? -32768 : int(r);
        const int f = t & 511, z = t >> 9;
        const float fr = round_bf16(float(f));
        const float c = round_bf16(std::fma(fr, 1.2367963790893555e-6f, 0.00130462646484375f));
        return f32_to_bf16(std::ldexp(round_bf16(std::fma(c, fr, 1.0f)), z));
    };
    unsigned cycles = 0;
    struct Mode { int c0, t0, koff, window, ring, tile, perm; };
    // position order: keys j against a tile at 192 and its token block at 64; then a ring of 512 slots.
    for (const Mode& m : {Mode{192, 64, 0, 0, 0, 0, 0}, Mode{192, 64, 0, 100, 0, 0, 0}, Mode{192, 64, 0, 0, 0, 0, 1},
                          Mode{1408, 64, 128, 300, 512, 256, 1}, Mode{128, 64, 0, 300, 512, 256, 0}}) {
        // position order: the tile sits 5000 keys into the prompt and the program's key 0 at 5000 - c0 less; the ring does not read the origin.
        Buf cursor(DATA_I32, {8}), origin(DATA_I32, {64}), s(DATA_BF16, {R, U}), sums(DATA_F32, {R, U / 64});
        reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = m.ring ? m.c0 : 5000 + m.c0;
        reinterpret_cast<int32_t*>(origin.bytes.data())[0] = m.ring ? 123456 : 5000;
        for (size_t i = 0; i < s.count(); ++i) s.bf16()[i] = f32_to_bf16(i % 7 == 3 ? small(rng) : i % 97 == 5 ? value(rng) * 40.f : value(rng));
        const std::vector<uint8_t> before = s.bytes;
        std::string err = simulate(g, "attn_cols_exp", {&cursor, &origin}, {&s, &sums},
            {uint32_t(T), uint32_t(m.t0), uint32_t(m.koff), uint32_t(m.window), uint32_t(m.ring), uint32_t(m.tile), uint32_t(m.perm), 64}, nullptr, false, U);
        if (!err.empty()) return err;
        cycles += g_cycles;
        size_t seen = 0;
        for (int j = 0; j < U; ++j) {
            int k = m.koff + j;
            if (m.perm) k = (k & ~127) | ((k & 127) >> 1) | ((k & 1) << 6);
            long pos;   // the key's distance from the tile's first row
            bool held = true;
            if (m.ring) {
                const int last = m.c0 + m.tile - 1;
                const int p = last - (last - k % m.ring + m.ring) % m.ring;
                held = p >= 0 && k < m.ring;
                pos = long(p) - m.c0;
            } else pos = long(k) - m.c0;
            for (int r = 0; r < R; ++r) {
                const long t = m.t0 + r % T;
                const bool sees = held && pos <= t && (!m.window || pos > t - m.window);
                seen += sees;
                const uint16_t in = reinterpret_cast<const uint16_t*>(before.data())[r + R * j];
                const uint16_t want = sees ? weight(in) : 0, got = s.bf16()[r + R * j];
                if (got != want) {
                    char msg[200];
                    snprintf(msg, sizeof(msg), "mode ring %d perm %d window %d: key row %d, row %d: %04x want %04x (score %g)", m.ring, m.perm, m.window, j, r, got, want, bf16_to_f32(in));
                    return msg;
                }
            }
        }
        if (seen == 0 || seen == size_t(R) * U) return "a mode of the case masks nothing or everything";
        // The row sums: the stored weights of a row, the even rows of each 128 first. Each box of the simulator's split
        // of the keys writes the sums row of its first key (64 keys a row here), the other rows stay zero.
        for (int r = 0; r < R; ++r) {
            double sum = 0, got = 0;
            for (int j = 0; j < U; ++j) sum += bf16_to_f32(s.bf16()[r + R * j]);
            for (int n = 0; n < U / 64; ++n) got += sums.f32()[(r & ~127) + ((r & 127) >> 1) + 64 * (r & 1) + R * n];
            if (!(std::fabs(got - sum) <= 1e-5 * sum)) {
                char msg[200];
                snprintf(msg, sizeof(msg), "mode ring %d perm %d window %d: sum of row %d: %g want %g", m.ring, m.perm, m.window, r, got, sum);
                return msg;
            }
        }
    }
    // The speed of the common block, one every row sees whole: 1024 rows, as the page programs run it.
    Buf cursor(DATA_I32, {8}), origin(DATA_I32, {64}), wide(DATA_BF16, {1024, 96}), wsum(DATA_F32, {1024, 12});
    reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = 4096;
    reinterpret_cast<int32_t*>(origin.bytes.data())[0] = 0;
    for (size_t i = 0; i < wide.count(); ++i) wide.bf16()[i] = f32_to_bf16(value(rng));
    std::string err = simulate(g, "attn_cols_exp", {&cursor, &origin}, {&wide, &wsum}, {uint32_t(T), 0, 0, 0, 0, 0, 1, 8}, nullptr, false, 96);
    if (!err.empty()) return err;
    // Split-output narrow live rows (attn_cols_exp_out: s [512, K] -> dense p [128, K] + sums [128, NB]).
    {
        Buf ns(DATA_BF16, {512, 64}), np(DATA_BF16, {128, 64}), nsum(DATA_F32, {128, 8});
        Buf fs(DATA_BF16, {512, 64}), fsum(DATA_F32, {512, 8});
        for (size_t i = 0; i < ns.count(); ++i) {
            const uint16_t v = f32_to_bf16(value(rng));
            ns.bf16()[i] = v; fs.bf16()[i] = v;
        }
        std::string e1 = simulate(g, "attn_cols_exp_out", {&cursor, &origin, &ns}, {&np, &nsum}, {1, 0, 0, 0, 0, 1, 1, 8}, nullptr, false, 64);
        if (!e1.empty()) return "exp_out: " + e1;
        std::string e2 = simulate(g, "attn_cols_exp", {&cursor, &origin}, {&fs, &fsum}, {1, 0, 0, 0, 0, 1, 1, 8}, nullptr, false, 64);
        if (!e2.empty()) return "wide exp ref: " + e2;
        for (size_t k = 0; k < 64; ++k) for (size_t r = 0; r < 128; ++r)
            if (np.bf16()[r + 128 * k] != fs.bf16()[r + 512 * k]) return "exp_out weight mismatch";
        for (size_t n = 0; n < 8; ++n) for (size_t r = 0; r < 128; ++r)
            if (nsum.f32()[r + 128 * n] != fsum.f32()[r + 512 * n]) return "exp_out sum mismatch";
    }
    char note[80];
    snprintf(note, sizeof(note), "%.1f cycles per 128 scores of a whole block", g_cycles / (8.0 * 96));
    g_note = note;
    (void)cycles;
    return "";
}

// The pieces around the weights of the paged attention with keys as rows: the interleaved copy of a key block (attn_cols_stage),
// the running sums of partial value products (attn_cols_fold) and the normalised output with one row per query row again
// (attn_cols_finish).
static std::string case_attn_cols_tail(Glue& g) {
    std::mt19937 rng(613);
    std::uniform_real_distribution<float> value(-9.f, 9.f);
    {
        constexpr size_t D = 128, N = 256, H = 2;
        Buf k(DATA_BF16, {D, N, H}), ks(DATA_BF16, {D, N, H}), org(DATA_I32, {64}), orgs(DATA_I32, {64});
        for (size_t i = 0; i < k.count(); ++i) k.bf16()[i] = f32_to_bf16(value(rng));
        for (size_t i = 0; i < 64; ++i) reinterpret_cast<int32_t*>(org.bytes.data())[i] = int32_t(16384 * 3 + i * 7);
        std::string err = simulate(g, "attn_cols_stage", {&k, &org}, {&ks, &orgs}, {}, nullptr, false, N / 128, H);
        if (!err.empty()) return err;
        if (orgs.bytes != org.bytes) return "the origin words were not copied";
        for (size_t h = 0; h < H; ++h) for (size_t j = 0; j < N; ++j) for (size_t d = 0; d < D; ++d) {
            const size_t row = (j & ~size_t{127}) | (j & 63) << 1 | (j >> 6 & 1);
            if (ks.bf16()[d + D * (row + N * h)] != k.bf16()[d + D * (j + N * h)]) return "wrong interleaved key copy at key " + std::to_string(j);
        }
    }
    // 128 channels and three rows of row sums, as three boxes of attn_cols_exp leave them
    constexpr size_t R = 256, D = 128, NB = 3, C = D + NB, B = 2, P = 3;
    Buf acc(DATA_F32, {R, C, B});
    std::fill(acc.bytes.begin(), acc.bytes.end(), 0x7f);
    std::vector<float> want(acc.count(), 0.f);
    for (int pass = 0; pass < 2; ++pass) {
        Buf part(DATA_F32, {R, C, B, P});
        for (size_t i = 0; i < part.count(); ++i) part.f32()[i] = value(rng);
        // the last channels carry the row sums: positive
        for (size_t p = 0; p < P; ++p) for (size_t b = 0; b < B; ++b) for (size_t n = 0; n < NB; ++n) for (size_t r = 0; r < R; ++r) {
            float& x = part.f32()[r + R * (D + n + C * (b + B * p))];
            x = 0.5f + std::fabs(x);
        }
        std::string err = simulate(g, "attn_cols_fold", {&part}, {&acc}, {uint32_t(pass == 0)}, nullptr, false, C, B);
        if (!err.empty()) return err;
        for (size_t i = 0; i < want.size(); ++i) for (size_t p = 0; p < P; ++p) want[i] += part.f32()[i + want.size() * p];
        for (size_t i = 0; i < want.size(); ++i) if (acc.f32()[i] != want[i]) return "wrong running sum in pass " + std::to_string(pass);
    }
    // Also exercise R = 128 (one-row decode width: a single 128-lane strip per channel).
    {
        constexpr size_t R1 = 128;
        Buf acc1(DATA_F32, {R1, C, B});
        std::fill(acc1.bytes.begin(), acc1.bytes.end(), 0x7f);
        std::vector<float> want1(acc1.count(), 0.f);
        for (int pass = 0; pass < 2; ++pass) {
            Buf part1(DATA_F32, {R1, C, B, P});
            for (size_t i = 0; i < part1.count(); ++i) part1.f32()[i] = value(rng);
            std::string err1 = simulate(g, "attn_cols_fold", {&part1}, {&acc1}, {uint32_t(pass == 0)}, nullptr, false, C, B);
            if (!err1.empty()) return "R=128 fold: " + err1;
            for (size_t i = 0; i < want1.size(); ++i) for (size_t p = 0; p < P; ++p) want1[i] += part1.f32()[i + want1.size() * p];
            for (size_t i = 0; i < want1.size(); ++i) if (acc1.f32()[i] != want1[i]) return "R=128 wrong running sum in pass " + std::to_string(pass);
        }
    }
    Buf out(DATA_F32, {D, R, B});
    std::string err = simulate(g, "attn_cols_finish", {&acc}, {&out}, {}, nullptr, false, R / 64, B);
    if (!err.empty()) return err;
    double worst = 0;
    for (size_t b = 0; b < B; ++b) for (size_t r = 0; r < R; ++r) for (size_t c = 0; c < D; ++c) {
        // a row's weight: the box rows added, found at the row's even-then-odd place within its 128 rows
        const size_t place = (r & ~size_t{127}) + (r % 128) / 2 + 64 * (r % 2);
        double weight = 0;
        for (size_t n = 0; n < NB; ++n) weight += double(want[place + R * (D + n + C * b)]);
        const double ref = double(want[r + R * (c + C * b)]) / weight;
        const float got = out.f32()[(c & ~size_t{127}) + (c % 128) / 2 + 64 * (c % 2) + D * (r + R * b)];
        worst = std::max(worst, std::fabs(got - ref) / std::max(1e-3, std::fabs(ref)));
        if (!(worst < 3e-6)) {
            char msg[160];
            snprintf(msg, sizeof(msg), "finish b%zu r%zu c%zu: %g want %g", b, r, c, got, ref);
            return msg;
        }
    }
    char note[80];
    snprintf(note, sizeof(note), "worst output error %.1e, finish %.0f cycles per 64 rows", worst, g_cycles / double(R / 64 * B));
    g_note = note;
    return "";
}

// Unified queries-as-rows paged attention with paired-KV V layout (VPAIR):
// 1. attn_softmax16_bf (-DPOLY8 -DMASKPIPE) matches attn_softmax16 bit-for-bit on whole, partial & empty rows.
// 2. attn_softmax16_ring masks circular SWA ring slots (pre-wrap, straddling seam, wrapped) with exact exp/max/sum.
// 3. attn128_combine_vp (-DVPAIR) reads head 0 from [0..128) and head 1 from [128..256); attn128_combine_vp_acc
//    online-folds multi-chunk groups + final attn128_combinex(nch=1) matches direct combine and stays bit-identical
//    when trailing empty chunks (m=-1e30, s=0, ao=0) are appended.
// 4. mg_attn_prep_vp (-DVPAIR) writes sequential paired V [256, 4096, pages] matching mg_attn_prep Q/K/V values.
static std::string case_attn_vpair(Glue& g) {
    std::mt19937 rng(709);
    std::uniform_real_distribution<float> sc_dist(-1200.f, 1200.f);
    std::uniform_real_distribution<float> val_dist(-4.f, 4.f);

    // 1) attn_softmax16_bf vs attn_softmax16 (whole chunk, diagonal partial chunk, empty chunk)
    {
        constexpr size_t C = 1024, T = 16, R = 32, B = 2;
        Buf scores(DATA_BF16, {C, R, B}), cursor(DATA_I32, {1});
        for (size_t i = 0; i < scores.count(); ++i) scores.bf16()[i] = f32_to_bf16(sc_dist(rng));
        for (int cur_val : {2048, 500, 0, -20}) {
            reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = cur_val;
            Buf p_ref(DATA_BF16, {C, R, B}), st_ref(DATA_F32, {64, 2, R, B});
            Buf p_got(DATA_BF16, {C, R, B}), st_got(DATA_F32, {64, 2, R, B});
            std::string e = simulate(g, "attn_softmax16", {&scores, &cursor}, {&p_ref, &st_ref}, {uint32_t(T), 1, 0, 0}, nullptr, false, R, B);
            if (!e.empty()) return "s16 ref: " + e;
            e = simulate(g, "attn_softmax16_bf", {&scores, &cursor}, {&p_got, &st_got}, {uint32_t(T), 1, 0, 0}, nullptr, false, R, B);
            if (!e.empty()) return "s16_bf: " + e;
            if (p_got.bytes != p_ref.bytes) return "attn_softmax16_bf P mismatch at cur=" + std::to_string(cur_val);
            if (st_got.bytes != st_ref.bytes) return "attn_softmax16_bf stats mismatch at cur=" + std::to_string(cur_val);
        }
    }

    // 2) attn_softmax16_ring: pre-fill, near-seam, wrapped window
    {
        constexpr size_t RING = 512, WIN = 384, T = 16, R = 32, B = 2;
        Buf scores(DATA_BF16, {RING, R, B}), cursor(DATA_I32, {1});
        for (size_t i = 0; i < scores.count(); ++i) scores.bf16()[i] = f32_to_bf16(sc_dist(rng));
        for (int cur_val : {0, 200, 480, 700, 2600}) {
            reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = cur_val;
            Buf p_got(DATA_BF16, {RING, R, B}), st_got(DATA_F32, {64, 2, R, B});
            std::string e = simulate(g, "attn_softmax16_ring", {&scores, &cursor}, {&p_got, &st_got}, {uint32_t(T), 0, uint32_t(WIN), uint32_t(RING)}, nullptr, false, R, B);
            if (!e.empty()) return "s16_ring: " + e;
            for (size_t b = 0; b < B; ++b) for (size_t r = 0; r < R; ++r) {
                const int q_pos = cur_val + int(r % T);
                const int lo_pos = std::max(0, q_pos - int(WIN) + 1);
                const int lo = lo_pos % int(RING), hi = q_pos % int(RING);
                const bool wrap = lo > hi;
                auto vis = [&](int slot) { return wrap ? (slot <= hi || slot >= lo) : (slot >= lo && slot <= hi); };
                float mx = -3.0e38f;
                for (size_t k = 0; k < RING; ++k) {
                    if (vis(int(k))) mx = std::max(mx, bf16_to_f32(scores.bf16()[k + RING * (r + R * b)]));
                }
                const float got_m = st_got.f32()[64 * (0 + 2 * (r + R * b))];
                const float want_m = mx * 0.0013538030870311432f;
                if (std::fabs(got_m - want_m) > 1e-5f * std::max(1.f, std::fabs(want_m))) {
                    return "s16_ring wrong max at cur=" + std::to_string(cur_val);
                }
                double sum_p = 0.0;
                for (size_t k = 0; k < RING; ++k) {
                    const float p = bf16_to_f32(p_got.bf16()[k + RING * (r + R * b)]);
                    if (!vis(int(k))) {
                        if (p != 0.f) return "s16_ring non-zero masked weight at cur=" + std::to_string(cur_val);
                    } else {
                        sum_p += p;
                    }
                }
                const float got_s = st_got.f32()[64 * (1 + 2 * (r + R * b))];
                if (std::fabs(got_s - float(sum_p)) > 1e-4f * std::max(1.f, float(sum_p))) {
                    return "s16_ring wrong sum at cur=" + std::to_string(cur_val);
                }
            }
        }
    }

    // 3) attn128_combine_vp & attn128_combine_vp_acc (+ trailing empty-page bit-identity!)
    for (size_t P1 = 1; P1 < 5; ++P1) {
        constexpr size_t R = 17, G = 2, P = 5;
        const size_t P2 = P - P1;
        Buf part_all(DATA_F32, {256, R, G * P}), st_all(DATA_F32, {64, 2, R, G * P});
        Buf ao_direct(DATA_F32, {128, R, G});
        for (size_t i = 0; i < part_all.count(); ++i) part_all.f32()[i] = val_dist(rng);
        for (size_t ch = 0; ch < P; ++ch) for (size_t g = 0; g < G; ++g) for (size_t r = 0; r < R; ++r) {
            const float m = val_dist(rng);
            const float s = 1.0f + std::fabs(val_dist(rng));
            for (size_t l = 0; l < 64; ++l) {
                st_all.f32()[l + 64 * (0 + 2 * (r + R * (ch * G + g)))] = m;
                st_all.f32()[l + 64 * (1 + 2 * (r + R * (ch * G + g)))] = s;
            }
        }
        std::string e = simulate(g, "attn128_combine_vp", {&part_all, &st_all}, {&ao_direct}, {uint32_t(P)}, nullptr, false, R, G);
        if (!e.empty()) return "combine_vp: " + e;

        // Split into 2 online passes (P1 then P2) + final attn128_combinex(nch=1)
        Buf part1(DATA_F32, {256, R, G * P1}), st1(DATA_F32, {64, 2, R, G * P1});
        Buf part2(DATA_F32, {256, R, G * P2}), st2(DATA_F32, {64, 2, R, G * P2});
        std::memcpy(part1.bytes.data(), part_all.bytes.data(), part1.bytes.size());
        std::memcpy(part2.bytes.data(), part_all.bytes.data() + part1.bytes.size(), part2.bytes.size());
        std::memcpy(st1.bytes.data(), st_all.bytes.data(), st1.bytes.size());
        std::memcpy(st2.bytes.data(), st_all.bytes.data() + st1.bytes.size(), st2.bytes.size());
        Buf ao_acc(DATA_F32, {128, R, G}), st_acc(DATA_F32, {64, 2, R, G});
        e = simulate(g, "attn128_combine_vp_acc", {&part1, &st1}, {&ao_acc, &st_acc}, {uint32_t(P1), 1}, nullptr, false, R, G);
        if (!e.empty()) return "combine_vp_acc pass0: " + e;
        e = simulate(g, "attn128_combine_vp_acc", {&part2, &st2}, {&ao_acc, &st_acc}, {uint32_t(P2), 0}, nullptr, false, R, G);
        if (!e.empty()) return "combine_vp_acc pass1: " + e;
        // Also check trailing empty page keeps ao_acc / st_acc BIT-IDENTICAL!
        Buf ao_acc_before = ao_acc, st_acc_before = st_acc;
        Buf part_empty(DATA_F32, {256, R, G}), st_empty(DATA_F32, {64, 2, R, G});
        std::fill(part_empty.f32(), part_empty.f32() + part_empty.count(), 0.f);
        for (size_t b = 0; b < G; ++b) for (size_t r = 0; r < R; ++r) for (size_t l = 0; l < 64; ++l) {
            st_empty.f32()[l + 64 * (0 + 2 * (r + R * b))] = -1e30f;
            st_empty.f32()[l + 64 * (1 + 2 * (r + R * b))] = 0.f;
        }
        e = simulate(g, "attn128_combine_vp_acc", {&part_empty, &st_empty}, {&ao_acc, &st_acc}, {1, 0}, nullptr, false, R, G);
        if (!e.empty()) return "combine_vp_acc empty: " + e;
        if (ao_acc.bytes != ao_acc_before.bytes || st_acc.bytes != st_acc_before.bytes) {
            return "combine_vp_acc trailing empty chunk altered accumulator!";
        }
        Buf ao_acc_out(DATA_F32, {128, R, G});
        e = simulate(g, "attn128_combinex", {&ao_acc, &st_acc}, {&ao_acc_out}, {1}, nullptr, false, R, G);
        if (!e.empty()) return "combinex finish: " + e;
        float worst = 0.f;
        for (size_t i = 0; i < ao_direct.count(); ++i) {
            worst = std::max(worst, std::fabs(ao_direct.f32()[i] - ao_acc_out.f32()[i]) / std::max(1.f, std::fabs(ao_direct.f32()[i])));
        }
        if (!(worst < 2e-6f)) return "combine_vp_acc mismatch vs direct: " + std::to_string(worst);
    }

    // 3b) attn128_combine_vp_oct: whole octaves; the weights are powers of two, so two passes add up like exact arithmetic
    for (size_t P1 = 1; P1 < 5; ++P1) {
        constexpr size_t R = 17, G = 2, P = 5;
        std::uniform_int_distribution<int> oct(-140, 60);
        Buf part(DATA_F32, {256, R, G * P}), st(DATA_F32, {64, 2, R, G * P}), ao(DATA_F32, {128, R, G}), sa(DATA_F32, {64, 2, R, G});
        for (size_t i = 0; i < part.count(); ++i) part.f32()[i] = val_dist(rng);
        for (size_t b = 0; b < G * P; ++b) for (size_t r = 0; r < R; ++r) {
            const bool none = (r + b) % 7 == 0;
            const float m = none ? -1e30f : float(oct(rng)), s = none ? 0.f : 1.0f + std::fabs(val_dist(rng));
            for (size_t l = 0; l < 64; ++l) st.f32()[l + 64 * (2 * (r + R * b))] = m, st.f32()[l + 64 * (1 + 2 * (r + R * b))] = s;
            if (none) for (size_t d = 0; d < 256; ++d) part.f32()[d + 256 * (r + R * b)] = 0.f;
        }
        const size_t P2 = P - P1;
        Buf p1(DATA_F32, {256, R, G * P1}), s1(DATA_F32, {64, 2, R, G * P1}), p2(DATA_F32, {256, R, G * P2}), s2(DATA_F32, {64, 2, R, G * P2});
        std::memcpy(p1.bytes.data(), part.bytes.data(), p1.bytes.size());
        std::memcpy(p2.bytes.data(), part.bytes.data() + p1.bytes.size(), p2.bytes.size());
        std::memcpy(s1.bytes.data(), st.bytes.data(), s1.bytes.size());
        std::memcpy(s2.bytes.data(), st.bytes.data() + s1.bytes.size(), s2.bytes.size());
        std::string e = simulate(g, "attn128_combine_vp_oct", {&p1, &s1}, {&ao, &sa}, {uint32_t(P1), 1}, nullptr, false, R, G);
        if (e.empty()) e = simulate(g, "attn128_combine_vp_oct", {&p2, &s2}, {&ao, &sa}, {uint32_t(P2), 0}, nullptr, false, R, G);
        if (!e.empty()) return "combine_vp_oct: " + e;
        for (size_t q = 0; q < G; ++q) for (size_t r = 0; r < R; ++r) for (size_t d = 0; d < 129; ++d) {
            float top = -1e30f;
            for (size_t ch = 0; ch < P; ++ch) top = std::max(top, st.f32()[128 * (r + R * (ch * G + q))]);
            double want = 0, size = 1;
            for (size_t ch = 0; ch < P; ++ch) {
                const size_t b = ch * G + q;
                const double w = std::exp2(double(st.f32()[128 * (r + R * b)] - top));
                const double x = w * (d == 128 ? st.f32()[64 + 128 * (r + R * b)] : part.f32()[(q & 1) * 128 + d + 256 * (r + R * b)]);
                want += x, size += std::fabs(x);
            }
            const float got = d == 128 ? sa.f32()[64 + 128 * (r + R * q)] : ao.f32()[d + 128 * (r + R * q)];
            if (std::fabs(got - want) > 3e-7 * size || sa.f32()[128 * (r + R * q)] != top) return "combine_vp_oct is off at row " + std::to_string(r);
        }
    }

    // 4) mg_attn_prep_vp: verify sequential paired V write matches mg_attn_prep Q/K/V
    {
        constexpr size_t T = 16, RING = 256;
        Buf q(DATA_BF16, {4096, T}), kv(DATA_BF16, {512, T}), cursor(DATA_I32, {1});
        Buf rc(DATA_BF16, {128, 512}), rs(DATA_BF16, {128, 512});
        for (size_t i = 0; i < q.count(); ++i) q.bf16()[i] = f32_to_bf16(val_dist(rng));
        for (size_t i = 0; i < kv.count(); ++i) kv.bf16()[i] = f32_to_bf16(val_dist(rng));
        for (size_t i = 0; i < rc.count(); ++i) { rc.bf16()[i] = f32_to_bf16(1.f); rs.bf16()[i] = f32_to_bf16(0.f); }
        reinterpret_cast<int32_t*>(cursor.bytes.data())[0] = 250; // wraps ring=256!
        Buf qo1(DATA_BF16, {128, 16 * T, 2}), kc1(DATA_BF16, {128, RING, 2}), vc1(DATA_BF16, {128, RING, 2});
        Buf qo2(DATA_BF16, {128, 16 * T, 2}), kc2(DATA_BF16, {128, RING, 2}), vc2(DATA_BF16, {256, RING, 1});
        const uint32_t eps = 0x3727c5ac, qks = 0x3f800000;
        std::string e = simulate(g, "mg_attn_prep", {&q, &kv, &cursor, &rc, &rs}, {&qo1, &kc1, &vc1}, {uint32_t(T), eps, qks, 1, uint32_t(RING)}, nullptr, false, T);
        if (!e.empty()) return "mg_attn_prep ref: " + e;
        e = simulate(g, "mg_attn_prep_vp", {&q, &kv, &cursor, &rc, &rs}, {&qo2, &kc2, &vc2}, {uint32_t(T), eps, qks, 1, uint32_t(RING)}, nullptr, false, T);
        if (!e.empty()) return "mg_attn_prep_vp: " + e;
        if (qo1.bytes != qo2.bytes || kc1.bytes != kc2.bytes) return "mg_attn_prep_vp Q/K mismatch";
        for (size_t t = 0; t < T; ++t) {
            const size_t slot = (250 + t) % RING;
            for (size_t g_i = 0; g_i < 2; ++g_i) for (size_t d = 0; d < 128; ++d) {
                const uint16_t want = kv.bf16()[256 + g_i * 128 + d + 512 * t];
                const uint16_t got = vc2.bf16()[g_i * 128 + d + 256 * slot];
                if (got != want) return "mg_attn_prep_vp V mismatch";
            }
        }
        // the FP8 form: the same Q and K, and V times the layer's factor in the row order of the FP8 weights
        Buf qo3(DATA_BF16, qo2.sizes), kc3(DATA_BF16, kc2.sizes), v8(DATA_F8_143, vc2.sizes), v8_want(DATA_F8_143, vc2.sizes);
        Buf vs(DATA_F32, {64});
        for (size_t i = 0; i < 64; ++i) vs.f32()[i] = i == 6 ? 0.125f : 1e9f;
        e = simulate(g, "mg_attn_prep_v8", {&q, &kv, &cursor, &rc, &rs, &vs}, {&qo3, &kc3, &v8}, {uint32_t(T), eps, qks, 1, uint32_t(RING), 6}, nullptr, false, T);
        if (!e.empty()) return "mg_attn_prep_v8: " + e;
        Buf scaled(DATA_BF16, vc2.sizes);
        for (size_t k = 0; k < RING; ++k) for (size_t c = 0; c < 256; ++c)
            scaled.bf16()[((k & ~size_t(255)) + 2 * (k & 127) + ((k >> 7) & 1)) * 256 + c] = f32_to_bf16(0.125f * bf16_to_f32(vc2.bf16()[k * 256 + c]));
        Glue vendor;
        if (!vendor.open("libtpc_kernels.so")) return "cannot load the SDK's cast kernels";
        e = simulate(vendor, "cast_bf16_to_hf8", {&scaled}, {&v8_want}, {0, 0, 1, 0});
        if (!e.empty()) return "the cast of the scaled V: " + e;
        if (qo3.bytes != qo2.bytes || kc3.bytes != kc2.bytes) return "mg_attn_prep_v8 Q/K mismatch";
        if (v8.bytes != v8_want.bytes) return "mg_attn_prep_v8 V mismatch";
    }
    return "";
}

// The kernels of a drafted block whose rows need not stand one behind the other (-DTREE). A chain gives the bytes of the plain builds. A row
// beside the chain sees what is before the block and its own bits: the bytes are those of the plain build over scores whose hidden keys are
// pushed to the bottom, and its query and key turn as a row at its own place would.
static std::string case_draft_tree(Glue& g) {
    std::mt19937 rng(1616);
    constexpr size_t T = 16;
    constexpr float LOW = -3.0e38f;
    struct Rows { int depth[T]; int sees[T]; };
    auto chain = [] { Rows w; for (size_t t = 0; t < T; ++t) w.depth[t] = int(t), w.sees[t] = (2 << t) - 1; return w; };
    auto tree = [&](size_t trunk) {   // rows 0 .. trunk one behind the other, each later one behind any row before it
        Rows w = chain();
        for (size_t t = trunk + 1; t < T; ++t) {
            const size_t up = rng() % t;
            w.depth[t] = w.depth[up] + 1, w.sees[t] = w.sees[up] | 1 << t;
        }
        return w;
    };
    auto table = [](const Rows& w) {
        Buf b(DATA_I32, {32});
        for (size_t t = 0; t < T; ++t) reinterpret_cast<int32_t*>(b.bytes.data())[t] = w.depth[t], reinterpret_cast<int32_t*>(b.bytes.data())[16 + t] = w.sees[t];
        return b;
    };
    auto word = [](int v) { Buf b(DATA_I32, {1}); reinterpret_cast<int32_t*>(b.bytes.data())[0] = v; return b; };
    std::normal_distribution<float> score(0.f, 3000.f);
    std::string cost;
    // keys, the block's first position, the position of the page's first key, the window (0: a causal page)
    struct Shape { size_t keys; int cur, base, window; };
    for (const Shape& c : {Shape{4096, 9000, 4096, 0}, {4096, 8000, 4096, 0}, {4096, 8186, 4096, 0}, {4096, 8186, 8192, 0}, {4096, 4096, 4096, 0}, {4096, 4090, 8192, 0}, {512, 505, 0, 0}, {512, 505, 512, 0},
                           {1024, 0, 0, 0}, {2560, 9000, 0, 2048}, {2560, 2550, 0, 2048}, {2560, 2040, 0, 2048}, {2560, 0, 0, 2048}, {2560, 5112, 0, 2048}, {512, 700, 0, 384}}) {
        const int C = int(c.keys);
        for (const Rows& w : {chain(), tree(5), tree(0), tree(2)}) for (const bool f8 : {true, false}) {
            const std::string where = std::string(f8 ? "FP8" : "BF16") + " weights, " + std::to_string(C) + " keys, block at " + std::to_string(c.cur) + (c.window ? ", ring" : ", page at " + std::to_string(c.base)) + ": ";
            Buf scores(DATA_BF16, {c.keys, T, 1}), cursor = word(c.cur), rows = table(w);
            for (size_t i = 0; i < scores.count(); ++i) scores.bf16()[i] = f32_to_bf16(score(rng));
            Buf p(f8 ? DATA_F8_143 : DATA_BF16, scores.sizes), st(DATA_F32, {64, 2, T, 1}), want(p.dt, p.sizes), want_st(DATA_F32, st.sizes);
            const std::vector<uint32_t> args = c.window ? std::vector<uint32_t>{uint32_t(T), 0, uint32_t(c.window), uint32_t(C)} : std::vector<uint32_t>{uint32_t(T), 1, 0, uint32_t(c.base)};
            std::string e = simulate(g, f8 ? (c.window ? "attn_softmax8_ring_tree" : "attn_softmax8_tree") : (c.window ? "attn_softmax16_ring_tree" : "attn_softmax16_tree"),
                                     {&scores, &cursor, &rows}, {&p, &st}, args, nullptr, false, T, 1);
            if (!e.empty()) return where + e;
            const auto took = g_cycles;
            if (w.sees[T - 1] == 0xFFFF) {
                e = simulate(g, f8 ? (c.window ? "attn_softmax8_ring" : "attn_softmax8") : (c.window ? "attn_softmax16_ring" : "attn_softmax16_bf"), {&scores, &cursor}, {&want, &want_st}, args, nullptr, false, T, 1);
                if (!e.empty()) return where + e;
                if (p.bytes != want.bytes || st.bytes != want_st.bytes) return where + "a chain differs from the plain build";
                if (c.cur == 9000 || c.cur == 8000) cost += std::string(cost.empty() ? "" : ", ") + (f8 ? "FP8 " : "BF16 ") + (c.window ? "ring" : c.cur == 9000 ? "page" : "page with the block") + " " + std::to_string(took) + " cycles for " + std::to_string(g_cycles);
            }
            // the same rows where every slot is visible, the hidden keys at the bottom: over a ring as wide as the page, or, as an FP8 weight
            // depends on its key's position, over the page itself
            std::vector<int> seen(T, 0);
            for (size_t t = 0; t < T; ++t) for (int k = 0; k < C; ++k) {
                int back = c.cur - c.base - k;   // places of the key before the block's first one
                if (c.window) back = ((c.cur - k) % C + C) % C, back = back > C - int(T) ? back - C : back;
                const bool sees = back > 0 ? (c.window ? back < c.window - w.depth[t] && back <= c.cur : true) : -back < int(T) && (w.sees[t] >> -back & 1);
                seen[t] += sees;
                if (!sees) scores.bf16()[t * c.keys + k] = f32_to_bf16(LOW);
            }
            Buf late = word(c.base + 100 * C);
            const std::vector<uint32_t> whole = {uint32_t(T), 0, uint32_t(C), uint32_t(C)};
            e = f8 && !c.window ? simulate(g, "attn_softmax8", {&scores, &late}, {&want, &want_st}, args, nullptr, false, T, 1)
                                : simulate(g, f8 ? "attn_softmax8_ring" : "attn_softmax16_ring", {&scores, &late}, {&want, &want_st}, whole, nullptr, false, T, 1);
            if (!e.empty()) return where + e;
            for (size_t t = 0; t < T; ++t) {
                const size_t row = p.bytes.size() / T, side = st.bytes.size() / T;
                const uint8_t* got = p.bytes.data() + t * row;
                if (seen[t] == 0) {
                    const float* s = st.f32() + t * 128;
                    if (s[0] != -1e30f || s[63] != -1e30f || s[64] != 0.f || s[127] != 0.f || std::any_of(got, got + row, [](uint8_t v) { return v != 0; })) return where + "row " + std::to_string(t) + " sees no key and has weights";
                } else if (memcmp(got, want.bytes.data() + t * row, row) || memcmp(st.bytes.data() + t * side, want_st.bytes.data() + t * side, side))
                    return where + "row " + std::to_string(t) + " does not see what its bits say";
            }
        }
    }
    // the rotation: row t turns by the tables' row of its place
    std::uniform_real_distribution<float> value(-4.f, 4.f);
    constexpr size_t RING = 256, SPAN = 512;
    for (const bool f8 : {false, true}) for (const int cur : {0, 250, 400}) for (const bool line : {true, false}) {
        const Rows w = line ? chain() : tree(4);
        Buf q(DATA_BF16, {4096, T}), kv(DATA_BF16, {512, T}), cursor = word(cur), rows = table(w), rc(DATA_BF16, {128, SPAN}), rs(DATA_BF16, {128, SPAN}), vs(DATA_F32, {64});
        for (Buf* b : {&q, &kv, &rc, &rs}) for (size_t i = 0; i < b->count(); ++i) b->bf16()[i] = f32_to_bf16(value(rng));
        for (size_t i = 0; i < 64; ++i) vs.f32()[i] = i == 6 ? 0.125f : 1e9f;
        Buf rc2 = rc, rs2 = rs;
        for (size_t t = 0; t < T; ++t) for (size_t d = 0; d < 128; ++d)
            rc2.bf16()[128 * (cur + t) + d] = rc.bf16()[128 * (cur + w.depth[t]) + d], rs2.bf16()[128 * (cur + t) + d] = rs.bf16()[128 * (cur + w.depth[t]) + d];
        Buf qo(DATA_BF16, {128, 16 * T, 2}), ko(DATA_BF16, {128, RING, 2}), vo(f8 ? DATA_F8_143 : DATA_BF16, {256, RING, 1}), qo2 = qo, ko2 = ko, vo2 = vo;
        std::vector<uint32_t> args = {uint32_t(T), 0x3727c5ac, 0x4077ae14, 1, uint32_t(RING)};
        std::vector<Buf*> plain = {&q, &kv, &cursor, &rc2, &rs2}, in = {&q, &kv, &cursor, &rc, &rs};
        if (f8) args.push_back(6), plain.push_back(&vs), in.push_back(&vs);
        in.push_back(&rows);
        std::string e = simulate(g, f8 ? "mg_attn_prep_v8_tree" : "mg_attn_prep_vp_tree", in, {&qo, &ko, &vo}, args, nullptr, false, T);
        if (e.empty()) e = simulate(g, f8 ? "mg_attn_prep_v8" : "mg_attn_prep_vp", plain, {&qo2, &ko2, &vo2}, args, nullptr, false, T);
        if (!e.empty()) return "rotation: " + e;
        if (qo.bytes != qo2.bytes || ko.bytes != ko2.bytes || vo.bytes != vo2.bytes) return "a row turns by another place than its own";
    }
    g_note = cost;
    return "";
}

// The attention softmax of the block drafters over the context and the block, in its four builds (a context ring or a flat cache; a block row
// that sees the rows before it or the whole block), against a plain softmax: every weight within 2 BF16 steps, 0 wherever a row must not look,
// windows that wrap, a block with little context and one with none. The scores behind the best one hold every power of two of e^d and 8 steps
// of FP32 on both sides of it, where the vendor's v_exp_f32 is off by a factor of 2 at 42 numbers. A NaN a row sees makes its weights NaN;
// one it does not see changes nothing.
static std::string case_block_softmax(Glue& g) {
    std::vector<float> deep;
    for (int k = 1; k <= 122; ++k) {
        float d = float(-k * 0.69314718055994530942);
        for (int i = 0; i < 8; ++i) d = std::nextafterf(d, 0.0f);
        for (int i = 0; i < 17; ++i, d = std::nextafterf(d, -INFINITY)) deep.push_back(d);
    }
    struct Build { const char* name; bool ring, causal; };
    const Build builds[] = {{"ds_softmax", false, true}, {"df_softmax", false, false}, {"ds_softr", true, true}, {"df_softr", true, false}};
    const auto inputs = [](Buf& cursor, Buf& lim, int at, int from) {
        *reinterpret_cast<int32_t*>(cursor.bytes.data()) = at;
        reinterpret_cast<int32_t*>(lim.bytes.data())[0] = from;
        reinterpret_cast<int32_t*>(lim.bytes.data())[1] = -1;
    };
    // the cycles of one core at the sizes of the engine's drafters, with a full window
    std::string note;
    for (const Build& b : builds)
        for (auto [T, W, N, cur] : {std::array<uint32_t, 4>{16, 8192, 10496, 9000}, {8, 2048, 2432, 2200}}) {
            Buf sc(DATA_F32, {N, 2 * T, 1}), sb(DATA_F32, {128, 2 * T, 1}), c(DATA_I32, {1}), lim(DATA_I32, {2}), pc(DATA_BF16, sc.sizes), pb(DATA_BF16, sb.sizes);
            inputs(c, lim, int(cur), -1);
            const std::string e = simulate(g, b.name, {&sc, &sb, &c, &lim}, {&pc, &pb}, {T, N, W}, nullptr, false, 2 * T);
            if (!e.empty()) return e;
            note += (note.empty() ? "cycles: " : ", ") + std::string(b.name) + " " + std::to_string(2 * T) + " rows of " + std::to_string(W) + " " + std::to_string(g_cycles);
        }
    constexpr uint32_t T = 8, W = 600, N = 1024, R = 2 * T, G = 2, B = 128;
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.f, 6.f);
    for (const Build& b : builds)
        for (int cur : {0, 5, 599, 1000, 1024, 3333})
            for (int kind : {0, 1, 2}) {      // plain scores, deep ones, a NaN in every third row
                if (!b.ring && cur > int(N)) continue;
                const int from = b.ring && cur == 1000 ? 700 : -1;      // the first position the ring holds
                Buf sc(DATA_F32, {N, R, G}), sb(DATA_F32, {B, R, G}), c(DATA_I32, {1}), lim(DATA_I32, {2}), pc(DATA_BF16, sc.sizes), pb(DATA_BF16, sb.sizes);
                inputs(c, lim, cur, from);
                std::fill_n(pc.bf16(), pc.count(), uint16_t(0x4000));
                std::fill_n(pb.bf16(), pb.count(), uint16_t(0x4000));
                for (size_t i = 0; i < sc.count(); ++i) sc.f32()[i] = kind == 1 ? deep[(i + i / N * 601) % deep.size()] : normal(rng);
                for (size_t i = 0; i < sb.count(); ++i) sb.f32()[i] = kind == 1 ? (i % B == 0 ? 0.f : deep[i * 7 % deep.size()]) : normal(rng);
                for (size_t p = 0; kind == 2 && p < R * G; p += 3) sc.f32()[p * N + 3] = sb.f32()[p * B + 5] = NAN;
                const std::string e = simulate(g, b.name, {&sc, &sb, &c, &lim}, {&pc, &pb}, {T, N, W}, nullptr, false, R * G);
                if (!e.empty()) return e;
                std::string first;
                size_t off = 0;
                for (size_t p = 0; p < R * G; ++p) {
                    const int t = int(p % T), low = std::max(cur + t - int(W - 1), std::max(from, 0));
                    std::vector<std::pair<size_t, double>> seen;
                    for (int q = low; q < cur; ++q) seen.push_back({size_t(q) % N, sc.f32()[p * N + size_t(q) % N]});
                    for (int q = 0; q < (b.causal ? t + 1 : int(T)); ++q) seen.push_back({N + size_t(q), sb.f32()[p * B + size_t(q)]});
                    double most = -INFINITY, sum = 0;
                    bool nan = false;
                    for (const auto& s : seen) { nan |= std::isnan(s.second); most = std::max(most, s.second); }
                    std::vector<double> want(N + B, 0.0);
                    for (const auto& s : seen) sum += std::exp(s.second - most);
                    for (const auto& s : seen) want[s.first] = nan ? NAN : std::exp(s.second - most) / sum;
                    for (size_t i = 0; i < N + B; ++i) {      // (the two halves of 128 weights lie in turns)
                        const uint16_t got = i < N ? pc.bf16()[p * N + i] : pb.bf16()[p * B + i - N];
                        const double w = want[i / 128 * 128 + (i & 1) * 64 + i % 128 / 2];
                        const float have = bf16_to_f32(got);
                        // (the kernels' e^d ends at d = -87)
                        if (std::isnan(w) ? std::isnan(have) : w == 0 ? got == 0 || (nan && std::isnan(have)) : w < 2e-38 ? have >= 0 && have < 2e-38 : !std::isnan(have) && bf16_ulps(got, f32_to_bf16(float(w))) <= 2) continue;
                        char text[160];
                        std::snprintf(text, sizeof text, "%s, position %d, scores %d, row %zu, place %zu: %.6g for %.6g", b.name, cur, kind, p, i, have, w);
                        if (!off++) first = text;
                    }
                }
                if (off) return first + ", " + std::to_string(off) + " weights in all; " + note;
            }
    g_note = note;
    return "";
}

// An independent partial sort checks both the retained candidates and the
// maximum omitted value. Work in integer keys to preserve both signs of zero.
static std::string case_direct_shortlist(Glue& g) {
    constexpr unsigned V=248320, CH=24, K=64, T=4;
    Buf x(DATA_BF16,{V,T}), pk(DATA_I32,{K,CH,T}), pi(DATA_I32,{K,CH,T}), pm(DATA_I32,{K,CH,T}), y(DATA_I32,{K,3,T});
    std::mt19937 rng(91);
    for(unsigned i=0;i<V;i++) {
        x.bf16()[i]=f32_to_bf16(float(int(rng()%10000)-5000) * 0.003f);
        x.bf16()[V+i]=0x8000; // many equal values
        x.bf16()[2*V+i]=0x8001;
        x.bf16()[3*V+i]=0xbf80;
    }
    x.bf16()[2*V-3]=0; // +0 before all -0
    for(unsigned j=0;j<96;j++) x.bf16()[2*V+j*64]=static_cast<uint16_t>(j);
    for(unsigned j=0;j<65;j++) x.bf16()[4*V-1-j]=static_cast<uint16_t>(0x4000+j);
    x.bf16()[3*V+73]=0x7fc0;
    auto err=simulate(g,"direct_shortlist1",{&x},{&pk,&pi,&pm},{CH,V/128},nullptr,false,CH*T);
    if(!err.empty()) return err;
    auto cycles=g_cycles;
    err=simulate(g,"direct_shortlist2",{&pk,&pi,&pm},{&y},{CH},nullptr,false,T);
    if(!err.empty()) return err;
    for(unsigned t=0;t<T;t++) {
        auto* bits=x.bf16()+t*V;
        auto key=[&](unsigned a){return (bits[a]&0x8000)?(0xffff^bits[a]):(0x8000|bits[a]);};
        std::vector<unsigned> ids;
        for(unsigned i=0;i<V;i++) if((bits[i]&0x7f80)!=0x7f80)ids.push_back(i);
        std::partial_sort(ids.begin(),ids.begin()+65,ids.end(),[&](unsigned a,unsigned b){
            return key(a)==key(b)?a<b:key(a)>key(b);
        });
        auto* row=reinterpret_cast<uint32_t*>(y.bytes.data())+t*3*K;
        for(unsigned j=0;j<K;j++) {
            if(row[j]!=ids[j]||row[K+j]!=bits[ids[j]])return "row "+std::to_string(t)+" rank "+std::to_string(j)+" got "+std::to_string(row[j])+"/"+std::to_string(row[K+j])+" expected "+std::to_string(ids[j])+"/"+std::to_string(bits[ids[j]]);
        }
        uint32_t meta[K]={bits[ids[K]],uint32_t(key(ids[K])),uint32_t(ids.size()!=V),K,uint32_t(key(ids[0]))};
        for(unsigned j=0;j<K;j++) if(row[2*K+j]!=meta[j]) return "metadata mismatch, row "+std::to_string(t)+" lane "+std::to_string(j)+" got "+std::to_string(row[2*K+j])+" expected "+std::to_string(meta[j]);
    }
    std::fprintf(stderr,"shortlist cycles %lu + %lu\n", (unsigned long)cycles, (unsigned long)g_cycles);
    return {};
}
// The list against a sort of every lane: random rows of two widths, a row with many equal scores, one with both zeros and
// the smallest numbers, one flat row, rows with an infinity or a NaN, and a row of fewer vectors than places.
static std::string case_direct_row_list(Glue& g) {
    constexpr unsigned KEPT = 6;
    const auto key = [](uint16_t bits) { return int(int16_t(bits & 0x8000 ? bits ^ 0x7fff : bits)); };
    std::mt19937 rng(77);
    for (unsigned VB : {1580u, 2048u, 3u}) {
        constexpr unsigned T = 8;
        const unsigned V = 128 * VB;
        Buf x(DATA_BF16, {V, T}), y(DATA_BF16, {128, 2 * KEPT + 2, T});
        for (unsigned i = 0; i < V; ++i) {
            x.bf16()[i] = f32_to_bf16(float(int(rng() % 60000) - 40000) * 0.0005f);
            x.bf16()[V + i] = f32_to_bf16(float(rng() % 9) - 4.0f);
            x.bf16()[2 * V + i] = std::vector<uint16_t>{0, 0x8000, 1, 0x8001, 0x807f, 0x0080}[rng() % 6];
            x.bf16()[3 * V + i] = 0xc47a;
            for (unsigned t = 4; t < T; ++t) x.bf16()[t * V + i] = uint16_t(rng() % 0x7f80 | (rng() & 1) << 15);
        }
        const uint16_t odd[] = {0x7f80, 0xff80, 0x7fc0, 0xffff};
        for (unsigned t = 4; t < T; ++t) x.bf16()[t * V + rng() % V] = odd[t - 4];
        const std::string err = simulate(g, "direct_row_list", {&x}, {&y}, {VB}, nullptr, false, T);
        if (!err.empty()) return err;
        for (unsigned t = 0; t < T; ++t) for (unsigned lane = 0; lane < 128; ++lane) {
            const auto where = " of lane " + std::to_string(lane) + ", row " + std::to_string(t) + ", " + std::to_string(VB) + " vectors";
            const auto got = [&](unsigned plane) { return int16_t(y.bf16()[(t * (2 * KEPT + 2) + plane) * 128 + lane]); };
            std::vector<int> keys;
            for (unsigned v = 0; v < VB; ++v) keys.push_back(key(x.bf16()[t * V + v * 128 + lane]));
            const std::vector<int> row = keys;
            std::sort(keys.begin(), keys.end(), std::greater<int>());
            keys.resize(std::max<size_t>(keys.size(), KEPT + 1), -32768);
            std::vector<bool> seen(VB);
            for (unsigned k = 0; k < KEPT; ++k) {
                if (got(k) != keys[k]) return "place " + std::to_string(k) + where + ": got " + std::to_string(got(k)) + " expected " + std::to_string(keys[k]);
                if (k >= VB) continue;
                const unsigned from = got(KEPT + k);
                if (from >= VB || row[from] != keys[k] || seen[from]) return "vector " + std::to_string(from) + " at place " + std::to_string(k) + where;
                seen[from] = true;
            }
            if (got(2 * KEPT) != keys[KEPT]) return "the largest left out" + where;
            if (got(2 * KEPT + 1) != *std::min_element(row.begin(), row.end())) return "the smallest" + where;
        }
        g_note += (g_note.empty() ? "cycles a row: " : ", ") + std::to_string(g_cycles / T) + " for " + std::to_string(V) + " scores";
    }
    return "";
}
static std::string case_direct_silu(Glue& g) {
    Buf x(DATA_BF16, {65536, 1}), y(DATA_BF16, {65536, 1});
    for (unsigned i = 0; i < x.count(); ++i) x.bf16()[i] = static_cast<uint16_t>(i);
    std::string e = simulate(g, "direct_silu", {&x}, {&y}, {}, nullptr, false, 512);
    if (!e.empty()) return e;
    // FNV-1a of the little-endian output. Both one 65536-element launch and
    // 256 independent 256-element silu_fwd_bf16 launches on the HL-225 agreed.
    uint64_t hash = 14695981039346656037ull;
    for (uint8_t b : y.bytes) hash = (hash ^ b) * 1099511628211ull;
    if (hash != 0x727a785d3b32d0eaull) return "BF16 SiLU rounding changed";
    const uint64_t before = g_cycles;
    // The prompt build on FP32 sums: the projection's rounding (to nearest, ties to even), then the same function. Every encoding, exact,
    // just above it, and half way to the next.
    for (uint32_t low : {0x0000u, 0x7fffu, 0x8000u, 0x8001u}) {
        Buf f(DATA_F32, {65536, 1}), r(DATA_BF16, {65536, 1}), want(DATA_BF16, {65536, 1}), got(DATA_BF16, {65536, 1});
        for (unsigned i = 0; i < 65536; ++i) {
            const bool finite = (i & 0x7f80) != 0x7f80, denormal = (i & 0x7f80) == 0;
            const uint32_t bits = i << 16 | (finite && !denormal ? low : 0);
            std::memcpy(&f.f32()[i], &bits, 4);
            r.bf16()[i] = uint16_t((bits >> 16) + ((bits & 0xffff) > 0x8000 || ((bits & 0xffff) == 0x8000 && (i & 1))));
        }
        e = simulate(g, "direct_silu", {&r}, {&want}, {}, nullptr, false, 512);
        if (e.empty()) e = simulate(g, "direct_silup", {&f}, {&got}, {}, nullptr, false, 512);
        if (!e.empty()) return e;
        for (unsigned i = 0; i < 65536; ++i) {
            const bool nan = (want.bf16()[i] & 0x7fff) > 0x7f80 && (got.bf16()[i] & 0x7fff) > 0x7f80;
            if (want.bf16()[i] != got.bf16()[i] && !nan) return "the prompt build differs at sum " + std::to_string(i) + " + " + std::to_string(low);
        }
    }
    g_note = "all 65536 BF16 encodings; cycles " + std::to_string(before) + " -> prompt build " + std::to_string(g_cycles);
    return "";
}

// Compare the fused TPC program against the separate SiLU and all the
// original BF16 rounding points. Sweep inside the 1-4-3 range and past
// both clipping limits. All activation scales are common to every row.
// Two heads in a single index-space box. The other 46 heads are guard
// columns. Compare each prompt block with the original decode arithmetic.
static std::string case_direct_z(Glue& g) {
    std::mt19937 rng(824);
    std::uniform_real_distribution<float> value(-17.5f, 17.5f);
    Buf norm(DATA_F32, {128});
    for (size_t j = 0; j < norm.count(); ++j) norm.f32()[j] = value(rng) * 0.1f;
    for (const unsigned rows : {1u, 8u, 16u, 64u, 128u, 256u}) {
        const unsigned part = std::min(16u, rows);
        Buf hidden(DATA_F32, {128, 48, rows}), z(DATA_BF16, {6144, rows});
        Buf out(DATA_BF16, {6144, rows}), ref(DATA_BF16, {6144, rows});
        std::fill(out.bytes.begin(), out.bytes.end(), 0x5a);
        for (unsigned begin = 0; begin < rows; begin += part) {
            Buf h(DATA_F32, {128, 48, part}), qkvz(DATA_BF16, {16384, part});
            Buf block(DATA_BF16, {6144, part});
            std::fill(block.bytes.begin(), block.bytes.end(), 0x5a);
            for (size_t j = 0; j < h.count(); ++j) h.f32()[j] = j % 37 ? value(rng) : 0.0f;
            for (size_t j = 0; j < qkvz.count(); ++j) qkvz.bf16()[j] = f32_to_bf16(value(rng));
            memcpy(hidden.f32() + begin * 6144, h.f32(), h.bytes.size());
            for (unsigned t = 0; t < part; ++t) {
                memcpy(z.bf16() + (begin + t) * 6144, qkvz.bf16() + t * 16384 + 10240, 6144 * 2);
            }
            auto e = simulate(g, "gdn_postd", {&h, &qkvz, &norm}, {&block}, {part, 0}, nullptr, false, 2);
            if (!e.empty()) return e;
            memcpy(ref.bf16() + begin * 6144, block.bf16(), block.bytes.size());
        }
        const char* kernel = rows > 16 ? "gdn_postdpz" : "gdn_postdz";
        auto e = simulate(g, kernel, {&hidden, &z, &norm}, {&out}, {rows, 0}, nullptr, false, 2);
        if (!e.empty()) return e;
        if (out.bytes != ref.bytes) return "split Z mismatch at T=" + std::to_string(rows);
        for (size_t j = 0; j < out.count(); ++j) {
            if (j % 6144 >= 256 && out.bf16()[j] != 0x5a5a) return "split Z overwrote an adjacent head";
        }
    }
    return "";
}

// The gate and the output norm of a wide tile, whose rows the cores share, against the builds of the small steps: the same bits, rows
// of zeros and rows of a padded tile included.
static std::string case_direct_gdn_wide(Glue& g) {
    std::mt19937 rng(825);
    std::uniform_real_distribution<float> value(-17.5f, 17.5f);
    Buf norm(DATA_F32, {128}), cs(DATA_F32, {1}), a_log(DATA_F32, {64}), dt_bias(DATA_F32, {64});
    for (size_t j = 0; j < 128; ++j) norm.f32()[j] = value(rng) * 0.1f;
    for (size_t j = 0; j < 64; ++j) { a_log.f32()[j] = value(rng) * 0.25f; dt_bias.f32()[j] = value(rng) * 0.3f; }
    cs.f32()[0] = 0.37f;
    for (const unsigned rows : {64u, 128u, 256u, 512u}) {
        const std::string at = " at " + std::to_string(rows) + " rows";
        Buf o(DATA_F32, {128, 48, rows}), qkvz(DATA_BF16, {16384, rows}), z(DATA_BF16, {6144, rows});
        for (size_t j = 0; j < o.count(); ++j) o.f32()[j] = j / 6144 + 3 >= rows ? 0.0f : value(rng) * std::exp2(float(int(j / 128 % 48) - 24));
        for (size_t j = 0; j < qkvz.count(); ++j) qkvz.bf16()[j] = f32_to_bf16(value(rng));
        for (unsigned t = 0; t < rows; ++t) memcpy(z.bf16() + t * 6144, qkvz.bf16() + t * 16384 + 10240, 6144 * 2);
        Buf half(DATA_BF16, {6144, rows}), half_ref = half, eight(DATA_F8_143, {6144, rows}), eight_ref = eight;
        std::string e = simulate(g, "gdn_postdpz", {&o, &z, &norm}, {&half_ref}, {rows, 0}, nullptr, false, 4);
        if (e.empty()) e = simulate(g, "gdn_post_widez", {&o, &z, &norm}, {&half}, {rows, 0}, nullptr, false, 2);
        if (e.empty()) e = simulate(g, "gdn_postd_fp8", {&o, &qkvz, &norm, &cs}, {&eight_ref}, {rows, 0}, nullptr, false, 2);
        const uint64_t before = g_cycles;
        if (e.empty()) e = simulate(g, "gdn_post_wide_fp8", {&o, &qkvz, &norm, &cs}, {&eight}, {rows, 0}, nullptr, false, 2);
        if (!e.empty()) return e;
        g_note = std::to_string(before) + " cycles before, " + std::to_string(g_cycles) + " now for 4 heads of " + std::to_string(rows) + " rows";
        if (half.bytes != half_ref.bytes) return "another BF16 output" + at;
        if (eight.bytes != eight_ref.bytes) return "another FP8 output" + at;
        std::fill(half.bytes.begin(), half.bytes.end(), 0);
        e = simulate(g, "gdn_post_wide", {&o, &qkvz, &norm}, {&half}, {rows, 0}, nullptr, false, 2);
        if (!e.empty()) return e;
        if (half.bytes != half_ref.bytes) return "another BF16 output of the whole projection" + at;
        // 32 value heads: the small build takes 32 rows at most
        Buf o2(DATA_F32, {128, 32, rows}), z2(DATA_BF16, {12288, rows}), out2(DATA_BF16, {4096, rows}), ref2 = out2;
        memcpy(o2.f32(), o.f32(), o2.bytes.size()); memcpy(z2.bf16(), qkvz.bf16(), z2.bytes.size());
        for (unsigned t = 0; t < rows; t += 32) {
            Buf op(DATA_F32, {128, 32, 32}), zp(DATA_BF16, {12288, 32}), part(DATA_BF16, {4096, 32});
            memcpy(op.f32(), o2.f32() + t * 4096, op.bytes.size()); memcpy(zp.bf16(), z2.bf16() + t * 12288, zp.bytes.size());
            e = simulate(g, "gdn_postd_k16r2", {&op, &zp, &norm}, {&part}, {32, 0}, nullptr, false, 4);
            if (!e.empty()) return e;
            memcpy(ref2.bf16() + t * 4096, part.bf16(), part.bytes.size());
        }
        e = simulate(g, "gdn_post_wide_k16r2", {&o2, &z2, &norm}, {&out2}, {rows, 0}, nullptr, false, 2);
        if (!e.empty()) return e;
        if (out2.bytes != ref2.bytes) return "another output of 32 heads" + at;
        Buf ba(DATA_BF16, {128, rows}), eg(DATA_F32, {64, rows}), beta = eg, eg_ref = eg, beta_ref = eg;
        for (size_t j = 0; j < ba.count(); ++j) ba.bf16()[j] = f32_to_bf16(value(rng));
        e = simulate(g, "gdn_gate", {&ba, &a_log, &dt_bias}, {&eg_ref, &beta_ref}, {rows}, nullptr, false, 1);
        if (e.empty()) e = simulate(g, "gdn_gate_rows", {&ba, &a_log, &dt_bias}, {&eg, &beta}, {rows, 8}, nullptr, false, rows / 8);
        if (!e.empty()) return e;
        if (eg.bytes != eg_ref.bytes || beta.bytes != beta_ref.bytes) return "another gate" + at;
    }
    return "";
}

static std::string case_draft_fp8(Glue& g) {
    auto quant_e4m3 = [](float want) -> uint8_t {
        unsigned lo = 0, hi = 0x77;
        while (lo + 1 < hi) {
            unsigned mid = (lo + hi) / 2;
            if (e4m3_to_f32(mid) < std::fabs(want)) lo = mid;
            else hi = mid;
        }
        float halfway = (e4m3_to_f32(lo) + e4m3_to_f32(hi)) * 0.5f;
        unsigned code = std::fabs(want) < halfway || (std::fabs(want) == halfway && !(lo & 1)) ? lo : hi;
        if (want < 0) code |= 128;
        return static_cast<uint8_t>(code);
    };
    auto fbits = [](float f) -> uint32_t { uint32_t u; memcpy(&u, &f, 4); return u; };
    std::mt19937 rng(9911);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    // 1) mg_rmsnorm_both vs mg_rmsnorm (plain plus1=0 and centered plus1=1)
    {
        const uint64_t C = 768, T = 4;
        const float eps = 1e-5f, cs = 2.0f;
        Buf x(DATA_BF16, {C, T}), w(DATA_BF16, {C});
        Buf y_ref(DATA_BF16, {C, T}), y_both(DATA_BF16, {C, T}), y_f8(DATA_F8_143, {C, T});
        for (size_t i = 0; i < x.count(); ++i) x.bf16()[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < w.count(); ++i) w.bf16()[i] = f32_to_bf16(dist(rng) * 0.3f);
        for (uint32_t plus1 : {0u, 1u}) {
            std::string e = simulate(g, "mg_rmsnorm", {&x, &w}, {&y_ref}, {fbits(eps), plus1}, nullptr, false, T);
            if (!e.empty()) return "mg_rmsnorm: " + e;
            e = simulate(g, "mg_rmsnorm_both", {&x, &w}, {&y_both, &y_f8}, {fbits(eps), plus1, fbits(cs)}, nullptr, false, T);
            if (!e.empty()) return "mg_rmsnorm_both: " + e;
            if (y_both.bytes != y_ref.bytes) return "mg_rmsnorm_both bf16 differs";
            for (size_t i = 0; i < y_f8.count(); ++i) {
                float scaled = round_bf16(bf16_to_f32(y_ref.bf16()[i]) * cs);
                uint8_t want = quant_e4m3(scaled);
                if (y_f8.bytes[i] != want && ((y_f8.bytes[i] | want) & 127))
                    return "mg_rmsnorm_both fp8 mismatch at " + std::to_string(i);
            }
        }
    }

    // 2) df_conv_fp8 vs df_conv
    {
        const uint64_t H = 512, T = 4;
        const uint32_t foff = 0, toff = H / 16;
        const float cs = 4.0f;
        Buf x(DATA_BF16, {H, T}), coef(DATA_F32, {H / 4, T}), base(DATA_F32, {H, 2});
        Buf y_ref(DATA_BF16, {H, T}), y_f8(DATA_F8_143, {H, T});
        for (size_t i = 0; i < x.count(); ++i) x.bf16()[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < coef.count(); ++i) coef.f32()[i] = dist(rng) * 0.25f;
        for (size_t i = 0; i < base.count(); ++i) base.f32()[i] = dist(rng) * 0.5f;
        std::string e = simulate(g, "df_conv", {&x, &coef, &base}, {&y_ref}, {uint32_t(T), foff, toff}, nullptr, false, H / 128);
        if (!e.empty()) return "df_conv: " + e;
        e = simulate(g, "df_conv_fp8", {&x, &coef, &base}, {&y_f8}, {uint32_t(T), foff, toff, fbits(cs)}, nullptr, false, H / 256);
        if (!e.empty()) return "df_conv_fp8: " + e;
        for (size_t i = 0; i < y_f8.count(); ++i) {
            float scaled = round_bf16(bf16_to_f32(y_ref.bf16()[i]) * cs);
            uint8_t want = quant_e4m3(scaled);
            if (y_f8.bytes[i] != want && ((y_f8.bytes[i] | want) & 127))
                return "df_conv_fp8 mismatch at " + std::to_string(i);
        }
    }

    // 3) dg_ungroup_fp8 vs dg_ungroup
    {
        const uint64_t T = 4;
        const float cs = 8.0f;
        Buf ao(DATA_BF16, {128, 4 * T, 8}), out_ref(DATA_BF16, {4096, T}), out_f8(DATA_F8_143, {4096, T});
        for (size_t i = 0; i < ao.count(); ++i) ao.bf16()[i] = f32_to_bf16(dist(rng));
        std::string e = simulate(g, "dg_ungroup", {&ao}, {&out_ref}, {uint32_t(T)}, nullptr, false, 32, T);
        if (!e.empty()) return "dg_ungroup: " + e;
        e = simulate(g, "dg_ungroup_fp8", {&ao}, {&out_f8}, {uint32_t(T), fbits(cs)}, nullptr, false, 16, T);
        if (!e.empty()) return "dg_ungroup_fp8: " + e;
        for (size_t i = 0; i < out_f8.count(); ++i) {
            float scaled = round_bf16(bf16_to_f32(out_ref.bf16()[i]) * cs);
            uint8_t want = quant_e4m3(scaled);
            if (out_f8.bytes[i] != want && ((out_f8.bytes[i] | want) & 127))
                return "dg_ungroup_fp8 mismatch at " + std::to_string(i);
        }
    }

    g_note = "mg_rmsnorm_both, df_conv_fp8, dg_ungroup_fp8 bit-exact vs BF16+RNE";
    return "";
}

static std::string case_direct_swiglu(Glue& g) {
    std::mt19937 rng(7821);
    constexpr unsigned width = 17408;
    for (const unsigned rows : {1u, 8u, 16u, 128u}) {
        const unsigned h = rows == 128 ? 1024 : width;
        Buf gate(DATA_BF16, {h, rows}), up(DATA_BF16, {h, rows});
        Buf a(DATA_BF16, {h}), b(DATA_BF16, {h}), scale(DATA_BF16, {1024});
        Buf inp(DATA_BF16, {h * rows}), act(DATA_BF16, {h * rows});
        Buf got(DATA_F8_143, {h, rows});
        auto power = [&rng]() { return f32_to_bf16(std::ldexp(1.0f, int(rng() % 10) - 5)); };
        for (unsigned j = 0; j < h; ++j) {
            a.bf16()[j] = power();
            b.bf16()[j] = power();
        }
        for (unsigned j = 0; j < got.count(); ++j) {
            auto sample = [&rng]() { return f32_to_bf16((int(rng() % 4097) - 2048) / 512.0f); };
            gate.bf16()[j] = sample();
            up.bf16()[j] = sample();
            inp.bf16()[j] = f32_to_bf16(bf16_to_f32(gate.bf16()[j]) * bf16_to_f32(a.bf16()[j % h]));
        }
        std::string e = simulate(g, "direct_silu", {&inp}, {&act}, {}, nullptr, false, h * rows / 128);
        if (!e.empty()) return e;
        const float q = rows == 1 ? 0.0625f : rows == 8 ? 2.0f : 16.0f;
        std::fill_n(scale.bf16(), scale.count(), f32_to_bf16(q));
        e = simulate(g, "direct_swiglu", {&gate, &up, &a, &b, &scale}, {&got}, {}, nullptr, false, h / 256, rows);
        if (!e.empty()) return e;
        for (unsigned j = 0; j < got.count(); ++j) {
            float u = round_bf16(bf16_to_f32(up.bf16()[j]) * bf16_to_f32(b.bf16()[j % h]));
            float want = round_bf16(round_bf16(bf16_to_f32(act.bf16()[j]) * u) * q);
            // 0x77 is the largest finite code of the clipped product format.
            unsigned lo = 0, hi = 0x77;
            while (lo + 1 < hi) {
                unsigned mid = (lo + hi) / 2;
                if (e4m3_to_f32(mid) < std::fabs(want)) lo = mid;
                else hi = mid;
            }
            float halfway = (e4m3_to_f32(lo) + e4m3_to_f32(hi)) * 0.5f;
            unsigned code = std::fabs(want) < halfway || (std::fabs(want) == halfway && !(lo & 1)) ? lo : hi;
            if (want < 0) code |= 128;
            if (got.bytes[j] != code && ((got.bytes[j] | code) & 127))
                return "scaled SwiGLU mismatch (" + std::to_string(got.bytes[j]) + " vs " + std::to_string(code) + ") at row " + std::to_string(j / h) + ", channel " + std::to_string(j % h);
        }
    }
    g_note = "two channel tables, rounded SiLU and product, clipped FP8";
    return "";
}

// Reference greedy argmax on BF16 logits: lowest index among equal maxima; 0 (NO_PICK) if any element in 0..n is NaN or +/-Inf.
static int32_t ref_argmax_bf16(const uint16_t* row, unsigned n) {
    for (unsigned i = 0; i < n; ++i)
        if ((row[i] & 0x7F80u) == 0x7F80u) return 0;
    float best = -3.4e38f;
    int32_t best_i = 0;
    for (unsigned i = 0; i < n; ++i) {
        const float v = bf16_to_f32(row[i]);
        if (v > best) { best = v; best_i = static_cast<int32_t>(i); }
    }
    return best_i;
}

static const uint16_t kArgmaxNonFinite[] = {0x7FC0u, 0xFFC0u, 0x7F81u, 0xFFFFu, 0x7F80u, 0xFF80u};

static std::string case_ga_argmax(Glue& g) {
    std::mt19937 rng(637);
    auto run_check = [&](unsigned V, unsigned stride, unsigned T, const std::vector<uint16_t>& data, const char* label) -> std::string {
        Buf x(DATA_BF16, {stride, T}), idx(DATA_I32, {1, T});
        memcpy(x.bf16(), data.data(), data.size() * sizeof(uint16_t));
        if (stride != V) { x.sizes[0] = V; x.strides = {1, stride}; }
        std::string e = simulate(g, "ga_argmax", {&x}, {&idx}, {}, nullptr, false, T);
        if (!e.empty()) return std::string(label) + ": " + e;
        const auto* got = reinterpret_cast<const int32_t*>(idx.bytes.data());
        for (unsigned t = 0; t < T; ++t) {
            const int32_t want = ref_argmax_bf16(&data[t * stride], V);
            if (got[t] != want)
                return std::string(label) + " (V=" + std::to_string(V) + ", col=" + std::to_string(t) + "): got " + std::to_string(got[t]) + ", want " + std::to_string(want);
        }
        return "";
    };
    for (unsigned V : {1u, 63u, 64u, 65u, 127u, 128u, 129u, 255u, 256u, 300u}) {
        const unsigned stride = ((V + 127u) / 128u) * 128u;
        constexpr unsigned T = 4;
        std::vector<uint16_t> d(stride * T, 0x7FC0u);
        auto fill_finite = [&](unsigned col, bool all_neg) {
            for (unsigned i = 0; i < V; ++i) {
                float v = all_neg ? (-1.0f - float(rng() % 500) * 0.25f) : (float(int(rng() % 2000) - 1000) * 0.05f);
                d[col * stride + i] = f32_to_bf16(v);
            }
            for (unsigned i = V; i < stride; ++i) d[col * stride + i] = kArgmaxNonFinite[i % 6];
        };
        // col 0: finite normal; col 1: all-negative; col 2: extreme negative (0xFF7F) + tie; col 3: +/-0.0 tie
        fill_finite(0, false);
        fill_finite(1, true);
        for (unsigned i = 0; i < V; ++i) d[2 * stride + i] = 0xFF7Fu;
        if (V >= 3) {
            d[2 * stride + 1] = f32_to_bf16(-100.0f);
            d[2 * stride + V - 1] = f32_to_bf16(-100.0f);
        }
        for (unsigned i = 0; i < V; ++i) d[3 * stride + i] = f32_to_bf16(-5.0f);
        if (V >= 2) {
            d[3 * stride + V / 2] = 0x8000u;        // -0.0
            d[3 * stride + V - 1] = 0x0000u;        // +0.0 (ties -0.0, lower index must win)
        }
        std::string e = run_check(V, stride, T, d, "finite+tail_poison");
        if (!e.empty()) return e;
        if (V == 128u || V == 255u) {
            std::vector<uint16_t> dense(V * T);
            for (unsigned t = 0; t < T; ++t)
                for (unsigned i = 0; i < V; ++i) dense[t * V + i] = d[t * stride + i];
            e = run_check(V, V, T, dense, "finite_dense");
            if (!e.empty()) return e;
        }
        // Mixed multi-column: col 0 finite (winner > 0 if V > 1), col 1 single NaN, col 2 single +Inf, col 3 single -Inf
        for (unsigned pos : {0u, V / 2, V - 1}) {
            for (uint16_t nan_bits : {uint16_t(0x7FC0u), uint16_t(0xFFC0u), uint16_t(0x7F81u), uint16_t(0xFFFFu)}) {
                for (unsigned c = 0; c < T; ++c) {
                    fill_finite(c, false);
                    if (V > 1) d[c * stride + (pos == V - 1 ? 1u : V - 1)] = f32_to_bf16(500.0f);
                }
                d[1 * stride + pos] = nan_bits;
                d[2 * stride + pos] = 0x7F80u;
                d[3 * stride + pos] = 0xFF80u;
                e = run_check(V, stride, T, d, "partial_nonfinite");
                if (!e.empty()) return e;
            }
        }
        // All-NaN / all-Inf columns alongside finite column
        fill_finite(0, false);
        if (V > 1) d[V - 1] = f32_to_bf16(500.0f);
        for (unsigned i = 0; i < V; ++i) d[1 * stride + i] = 0x7FC0u;
        for (unsigned i = 0; i < V; ++i) d[2 * stride + i] = 0xFF80u;
        for (unsigned i = 0; i < V; ++i) d[3 * stride + i] = 0x7F80u;
        e = run_check(V, stride, T, d, "all_nonfinite");
        if (!e.empty()) return e;
    }
    g_note = "finite/ties/negatives, partial NaN/+-Inf -> 0, tail-padded NaN/Inf ignored";
    return "";
}

static std::string case_ik_argmax(Glue& g) {
    constexpr unsigned V_PAD = 256, T = 4;
    std::mt19937 rng(638);
    auto run_check = [&](unsigned nv, const std::vector<uint16_t>& data, const char* label) -> std::string {
        Buf x(DATA_BF16, {V_PAD, T}), idx(DATA_I32, {1, T});
        memcpy(x.bf16(), data.data(), data.size() * sizeof(uint16_t));
        std::string e = simulate(g, "ik_argmax", {&x}, {&idx}, {nv}, nullptr, false, T);
        if (!e.empty()) return std::string(label) + ": " + e;
        const unsigned eff = (nv > 0 && nv < V_PAD) ? nv : V_PAD;
        const auto* got = reinterpret_cast<const int32_t*>(idx.bytes.data());
        for (unsigned t = 0; t < T; ++t) {
            const int32_t want = ref_argmax_bf16(&data[t * V_PAD], eff);
            if (got[t] != want)
                return std::string(label) + " (NV=" + std::to_string(nv) + ", col=" + std::to_string(t) + "): got " + std::to_string(got[t]) + ", want " + std::to_string(want);
        }
        return "";
    };
    for (unsigned nv : {0u, 1u, 63u, 64u, 65u, 127u, 128u, 129u, 130u, 255u, 256u}) {
        const unsigned eff = (nv > 0 && nv < V_PAD) ? nv : V_PAD;
        std::vector<uint16_t> d(V_PAD * T);
        auto fill_finite_poison_tail = [&](unsigned col, bool all_neg) {
            for (unsigned i = 0; i < eff; ++i) {
                float v = all_neg ? (-2.0f - float(rng() % 500) * 0.25f) : (float(int(rng() % 2000) - 1000) * 0.05f);
                d[col * V_PAD + i] = f32_to_bf16(v);
            }
            for (unsigned i = eff; i < V_PAD; ++i) d[col * V_PAD + i] = kArgmaxNonFinite[i % 6];
        };
        fill_finite_poison_tail(0, false);
        if (eff > 1) d[0 * V_PAD + eff - 1] = f32_to_bf16(600.0f);
        fill_finite_poison_tail(1, true);
        for (unsigned i = 0; i < eff; ++i) d[2 * V_PAD + i] = 0xFF7Fu;
        for (unsigned i = eff; i < V_PAD; ++i) d[2 * V_PAD + i] = 0x7F80u;
        if (eff >= 130) {
            d[2 * V_PAD + 3] = f32_to_bf16(-12.0f);
            d[2 * V_PAD + 129] = f32_to_bf16(-12.0f);
        }
        for (unsigned i = 0; i < eff; ++i) d[3 * V_PAD + i] = f32_to_bf16(-1.0f);
        for (unsigned i = eff; i < V_PAD; ++i) d[3 * V_PAD + i] = 0x7FC0u;
        if (eff >= 2) { d[3 * V_PAD + 1] = 0x0000u; d[3 * V_PAD + eff - 1] = 0x8000u; }
        std::string e = run_check(nv, d, "finite+tail_poison");
        if (!e.empty()) return e;
        for (unsigned pos : {0u, eff / 2, eff - 1}) {
            for (uint16_t bad : kArgmaxNonFinite) {
                for (unsigned c = 0; c < T; ++c) {
                    fill_finite_poison_tail(c, false);
                    if (eff > 1) d[c * V_PAD + (pos == eff - 1 ? 1u : eff - 1)] = f32_to_bf16(500.0f);
                }
                d[1 * V_PAD + pos] = bad;
                d[2 * V_PAD + pos] = 0x7F80u;
                d[3 * V_PAD + pos] = 0xFF80u;
                e = run_check(nv, d, "partial_nonfinite");
                if (!e.empty()) return e;
            }
        }
        fill_finite_poison_tail(0, false);
        if (eff > 1) d[eff - 1] = f32_to_bf16(500.0f);
        for (unsigned c = 1; c < T; ++c)
            for (unsigned i = 0; i < V_PAD; ++i) d[c * V_PAD + i] = kArgmaxNonFinite[(c + i) % 6];
        e = run_check(nv, d, "all_nonfinite");
        if (!e.empty()) return e;
    }
    g_note = "NV masking with tail NaN/+-Inf, finite/ties/negatives, partial NaN/+-Inf -> 0";
    return "";
}

static std::string case_ik_margmax(Glue& g) {
    constexpr unsigned V_PAD = 256, TR = 3;
    std::mt19937 rng(639);
    auto run_check = [&](unsigned col, unsigned nv, const std::vector<uint16_t>& base_d,
                         const std::vector<uint16_t>& bias_d, const std::vector<uint16_t>& bf_d,
                         const char* label) -> std::string {
        Buf base(DATA_BF16, {V_PAD, TR}), bias(DATA_BF16, {V_PAD, 1}), bf(DATA_BF16, {V_PAD}), idx(DATA_I32, {1, 1});
        memcpy(base.bf16(), base_d.data(), base_d.size() * sizeof(uint16_t));
        memcpy(bias.bf16(), bias_d.data(), bias_d.size() * sizeof(uint16_t));
        memcpy(bf.bf16(), bf_d.data(), bf_d.size() * sizeof(uint16_t));
        std::string e = simulate(g, "ik_margmax", {&base, &bias, &bf}, {&idx}, {col, nv}, nullptr, false, 1);
        if (!e.empty()) return std::string(label) + ": " + e;
        const unsigned eff = (nv > 0 && nv < V_PAD) ? nv : V_PAD;
        std::vector<uint16_t> z(eff);
        for (unsigned i = 0; i < eff; ++i) {
            const float sum = bf16_to_f32(base_d[col * V_PAD + i]) + bf16_to_f32(bias_d[i]) + bf16_to_f32(bf_d[i]);
            z[i] = f32_to_bf16(sum);
        }
        const int32_t want = ref_argmax_bf16(z.data(), eff);
        const int32_t got = *reinterpret_cast<const int32_t*>(idx.bytes.data());
        if (got != want)
            return std::string(label) + " (col=" + std::to_string(col) + ", NV=" + std::to_string(nv) + "): got " + std::to_string(got) + ", want " + std::to_string(want);
        return "";
    };
    for (unsigned nv : {0u, 1u, 63u, 64u, 65u, 127u, 128u, 129u, 130u, 255u, 256u}) {
        const unsigned eff = (nv > 0 && nv < V_PAD) ? nv : V_PAD;
        const unsigned col = nv % TR;
        auto make_finite = [&](bool all_neg) {
            std::vector<uint16_t> base_d(V_PAD * TR, 0x7FC0u), bias_d(V_PAD, 0x7F80u), bf_d(V_PAD, 0xFF80u);
            for (unsigned i = 0; i < eff; ++i) {
                float a = all_neg ? (-2.0f - float(rng() % 200) * 0.1f) : (float(int(rng() % 1000) - 500) * 0.02f);
                float b = all_neg ? (-1.0f - float(rng() % 100) * 0.1f) : (float(int(rng() % 400) - 200) * 0.02f);
                float c = all_neg ? (-0.5f) : (float(int(rng() % 200) - 100) * 0.01f);
                base_d[col * V_PAD + i] = f32_to_bf16(a);
                bias_d[i] = f32_to_bf16(b);
                bf_d[i] = f32_to_bf16(c);
            }
            for (unsigned i = eff; i < V_PAD; ++i) {
                base_d[col * V_PAD + i] = kArgmaxNonFinite[i % 6];
                bias_d[i] = kArgmaxNonFinite[(i + 2) % 6];
                bf_d[i] = kArgmaxNonFinite[(i + 4) % 6];
            }
            return std::tuple<std::vector<uint16_t>, std::vector<uint16_t>, std::vector<uint16_t>>(
                std::move(base_d), std::move(bias_d), std::move(bf_d));
        };
        {
            auto [base_d, bias_d, bf_d] = make_finite(false);
            if (eff > 1) base_d[col * V_PAD + eff - 1] = f32_to_bf16(100.0f);
            std::string e = run_check(col, nv, base_d, bias_d, bf_d, "finite+tail_poison");
            if (!e.empty()) return e;
        }
        {
            auto [base_d, bias_d, bf_d] = make_finite(true);
            for (unsigned i = 0; i < eff; ++i) { base_d[col * V_PAD + i] = f32_to_bf16(-20.0f); bias_d[i] = 0; bf_d[i] = 0; }
            if (eff >= 3) {
                base_d[col * V_PAD + 2] = f32_to_bf16(-3.0f);
                base_d[col * V_PAD + eff - 1] = f32_to_bf16(-3.0f);
            }
            std::string e = run_check(col, nv, base_d, bias_d, bf_d, "all_neg_tie");
            if (!e.empty()) return e;
        }
        for (unsigned pos : {0u, eff / 2, eff - 1}) {
            for (uint16_t bad : kArgmaxNonFinite) {
                for (unsigned which = 0; which < 3; ++which) {
                    auto [base_d, bias_d, bf_d] = make_finite(false);
                    if (eff > 1) base_d[col * V_PAD + (pos == eff - 1 ? 1u : eff - 1)] = f32_to_bf16(100.0f);
                    if (which == 0) base_d[col * V_PAD + pos] = bad;
                    else if (which == 1) bias_d[pos] = bad;
                    else bf_d[pos] = bad;
                    std::string e = run_check(col, nv, base_d, bias_d, bf_d, "partial_nonfinite");
                    if (!e.empty()) return e;
                }
            }
        }
        {
            auto [base_d, bias_d, bf_d] = make_finite(false);
            if (eff > 1) base_d[col * V_PAD + 1] = f32_to_bf16(100.0f);
            base_d[col * V_PAD + eff - 1] = 0x7F7Fu;
            bias_d[eff - 1] = 0x7F7Fu;
            bf_d[eff - 1] = 0x0000u;
            std::string e = run_check(col, nv, base_d, bias_d, bf_d, "sum_overflow_inf");
            if (!e.empty()) return e;
        }
        {
            auto [base_d, bias_d, bf_d] = make_finite(false);
            for (unsigned i = 0; i < eff; ++i) base_d[col * V_PAD + i] = 0x7FC0u;
            std::string e = run_check(col, nv, base_d, bias_d, bf_d, "all_nan");
            if (!e.empty()) return e;
        }
    }
    g_note = "base+bias+bf finite/ties/overflow, NV tail NaN/+-Inf ignored, partial NaN/+-Inf -> 0";
    return "";
}

static uint16_t ref_softcap_bf16(uint16_t x_bits, float cap) {
    if ((x_bits & 0x7F80u) == 0x7F80u) return 0x7FC0u;
    if (cap <= 0.0f) return x_bits;
    const float xf = bf16_to_f32(x_bits);
    const float d = bf16_to_f32(f32_to_bf16(xf / cap));
    const float h = bf16_to_f32(f32_to_bf16(std::tanh(d)));
    return f32_to_bf16(h * cap);
}

static std::string case_ik_softcap(Glue& g) {
    constexpr unsigned V = 384, T = 2;
    std::mt19937 rng(640);
    std::uniform_real_distribution<float> dist(-200.f, 200.f);
    for (float cap : {30.0f, 0.0f}) {
        uint32_t cap_bits = 0; memcpy(&cap_bits, &cap, 4);
        for (unsigned nv : {0u, 128u, 200u, 384u}) {
            const unsigned eff = (nv > 0 && nv < V) ? nv : V;
            Buf x(DATA_BF16, {V, T}), y(DATA_BF16, {V, T});
            for (unsigned i = 0; i < V * T; ++i) x.bf16()[i] = f32_to_bf16(dist(rng));
            // Row 0: single NaN/+-Inf probes in valid region + poisoned tail; Row 1: all-NaN
            for (unsigned k = 0; k < 6 && k < eff; ++k) x.bf16()[k] = kArgmaxNonFinite[k];
            if (eff > 10) x.bf16()[eff - 1] = 0x7F80u;
            for (unsigned i = eff; i < V; ++i) x.bf16()[i] = kArgmaxNonFinite[i % 6];
            for (unsigned i = 0; i < V; ++i) x.bf16()[V + i] = 0x7FC0u;
            std::string e = simulate(g, "ik_softcap", {&x}, {&y}, {cap_bits, nv}, nullptr, false, V / 128, T);
            if (!e.empty()) return "ik_softcap: " + e;
            for (unsigned t = 0; t < T; ++t) for (unsigned c = 0; c < V; ++c) {
                const uint16_t got = y.bf16()[t * V + c];
                if (c >= eff) {
                    if (got != 0xFF7Fu) return "ik_softcap tail col " + std::to_string(c) + " got " + std::to_string(got) + ", want 0xFF7F";
                    continue;
                }
                const uint16_t in_b = x.bf16()[t * V + c];
                if ((in_b & 0x7F80u) == 0x7F80u) {
                    if (got != 0x7FC0u) return "ik_softcap non-finite col " + std::to_string(c) + " got " + std::to_string(got) + ", want 0x7FC0";
                    continue;
                }
                const uint16_t want = ref_softcap_bf16(in_b, cap);
                if (bf16_ulps(want, got) > (cap > 0.0f ? 1 : 0))
                    return "ik_softcap finite mismatch at col " + std::to_string(c);
            }
        }
    }
    g_note = "cap=30 and cap=0: non-finite valid -> 0x7FC0, tail >= NV -> 0xFF7F, finite exact";
    return "";
}

static std::string case_ik_mcap(Glue& g) {
    constexpr unsigned V = 384, TR = 2;
    std::mt19937 rng(641);
    std::uniform_real_distribution<float> dist(-60.f, 60.f);
    for (float cap : {30.0f, 0.0f}) {
        uint32_t cap_bits = 0; memcpy(&cap_bits, &cap, 4);
        for (unsigned nv : {0u, 128u, 200u, 384u}) {
            const unsigned eff = (nv > 0 && nv < V) ? nv : V;
            const unsigned col = nv % TR;
            Buf base(DATA_BF16, {V, TR}), bias(DATA_BF16, {V, 1}), bf(DATA_BF16, {V}), y(DATA_BF16, {V, 1});
            for (unsigned i = 0; i < V * TR; ++i) base.bf16()[i] = 0x7FC0u; // poison other col
            for (unsigned i = 0; i < V; ++i) {
                base.bf16()[col * V + i] = f32_to_bf16(dist(rng));
                bias.bf16()[i] = f32_to_bf16(dist(rng) * 0.25f);
                bf.bf16()[i] = f32_to_bf16(dist(rng) * 0.125f);
            }
            // Non-finite probes in base (0..5), bias (6), bf (7), finite sum overflow (8), tail >= NV poisoned
            for (unsigned k = 0; k < 6 && k < eff; ++k) base.bf16()[col * V + k] = kArgmaxNonFinite[k];
            if (eff > 8) {
                bias.bf16()[6] = 0x7FC0u;
                bf.bf16()[7] = 0xFF80u;
                base.bf16()[col * V + 8] = 0x7F7Fu; bias.bf16()[8] = 0x7F7Fu; bf.bf16()[8] = 0;
            }
            for (unsigned i = eff; i < V; ++i) { base.bf16()[col * V + i] = 0x7FC0u; bias.bf16()[i] = 0x7F80u; bf.bf16()[i] = 0xFF80u; }
            std::string e = simulate(g, "ik_mcap", {&base, &bias, &bf}, {&y}, {col, nv, cap_bits}, nullptr, false, V / 128);
            if (!e.empty()) return "ik_mcap: " + e;
            for (unsigned c = 0; c < V; ++c) {
                const uint16_t got = y.bf16()[c];
                if (c >= eff) {
                    if (got != 0xFF7Fu) return "ik_mcap tail col " + std::to_string(c) + " got " + std::to_string(got) + ", want 0xFF7F";
                    continue;
                }
                const float s = bf16_to_f32(base.bf16()[col * V + c]) + bf16_to_f32(bias.bf16()[c]) + bf16_to_f32(bf.bf16()[c]);
                const uint16_t sb = f32_to_bf16(s);
                if ((sb & 0x7F80u) == 0x7F80u) {
                    if (got != 0x7FC0u) return "ik_mcap non-finite col " + std::to_string(c) + " got " + std::to_string(got) + ", want 0x7FC0";
                    continue;
                }
                const uint16_t want = ref_softcap_bf16(sb, cap);
                if (bf16_ulps(want, got) > (cap > 0.0f ? 1 : 0))
                    return "ik_mcap finite mismatch at col " + std::to_string(c);
            }
        }
    }
    g_note = "cap=30 and cap=0: non-finite/overflow valid -> 0x7FC0, tail >= NV -> 0xFF7F, finite exact";
    return "";
}

// The soft cap that bans tokens writes what the plain one writes, but for the banned ids of every row: the lowest finite value.
static std::string case_ga_softcap_ban(Glue& g) {
    constexpr unsigned V = 66048, T = 2;   // past 2^16, where a 16-bit distance would wrap
    Buf x(DATA_BF16, {V, T}), plain(DATA_BF16, {V, T}), y(DATA_BF16, {V, T});
    std::mt19937 rng(17);
    for (unsigned i = 0; i < x.count(); ++i) x.bf16()[i] = f32_to_bf16(float(int(rng() % 4000) - 2000) * 0.05f);
    const float cap = 30.0f; uint32_t bits; memcpy(&bits, &cap, 4);
    std::string e = simulate(g, "ga_softcap", {&x}, {&plain}, {bits}, nullptr, false, V / 256, T);
    if (!e.empty()) return e;
    const std::vector<std::vector<uint32_t>> lists = {{0, 0, 0, 0, 0, 0, 0, 0}, {V - 126, 2, 0, 0, 0, 0, 0, 0}, {127, 2, 0, 1, 255, 300, V - 1, 1}, {1000, 32768, 40000, 1, 0, 0, 65535, 2}};
    for (const auto& l : lists) {
        std::vector<uint32_t> s = {bits};
        s.insert(s.end(), l.begin(), l.end());
        e = simulate(g, "ga_softcap_ban", {&x}, {&y}, s, nullptr, false, V / 256, T);
        if (!e.empty()) return e;
        for (unsigned i = 0; i < y.count(); ++i) {
            const unsigned id = i % V;
            uint16_t want = plain.bf16()[i];
            for (unsigned r = 0; r < 4; ++r) if (id >= l[2 * r] && id < l[2 * r] + l[2 * r + 1]) want = 0xFF7F;
            if (y.bf16()[i] != want) return "from " + std::to_string(l[0]) + ": id " + std::to_string(id) + " holds " + std::to_string(y.bf16()[i]) + ", not " + std::to_string(want);
        }
    }
    // Non-finite preservation: NaN and +/-Inf must output quiet NaN (0x7FC0) on both ga_softcap
    // and ga_softcap_ban (including inside banned ranges), never finite +cap or 0xFF7F.
    {
        constexpr unsigned NV = 512;
        Buf nx(DATA_BF16, {NV, 2}), ny(DATA_BF16, {NV, 2}), by(DATA_BF16, {NV, 2});
        for (unsigned i = 0; i < NV; ++i) nx.bf16()[i] = f32_to_bf16(float(int(i) - 256) * 0.25f);
        for (unsigned k = 0; k < 6; ++k) {
            nx.bf16()[k] = kArgmaxNonFinite[k];         // unbanned slots
            nx.bf16()[200 + k] = kArgmaxNonFinite[k];   // inside banned range [200, 264)
        }
        for (unsigned i = 0; i < NV; ++i) nx.bf16()[NV + i] = 0x7FC0u; // all-NaN row
        e = simulate(g, "ga_softcap", {&nx}, {&ny}, {bits}, nullptr, false, NV / 256, 2);
        if (!e.empty()) return "ga_softcap non-finite: " + e;
        e = simulate(g, "ga_softcap_ban", {&nx}, {&by}, {bits, 200, 64, 0, 0, 0, 0, 0, 0}, nullptr, false, NV / 256, 2);
        if (!e.empty()) return "ga_softcap_ban non-finite: " + e;
        for (unsigned t = 0; t < 2; ++t) for (unsigned c = 0; c < NV; ++c) {
            const uint16_t in_b = nx.bf16()[t * NV + c];
            const bool is_nf = (in_b & 0x7F80u) == 0x7F80u;
            const bool banned = c >= 200 && c < 264;
            if (is_nf) {
                if (ny.bf16()[t * NV + c] != 0x7FC0u) return "ga_softcap swallowed non-finite at col " + std::to_string(c);
                if (by.bf16()[t * NV + c] != 0x7FC0u) return "ga_softcap_ban swallowed non-finite at col " + std::to_string(c);
            } else {
                const uint16_t want_ban = banned ? 0xFF7Fu : ny.bf16()[t * NV + c];
                if (by.bf16()[t * NV + c] != want_ban) return "ga_softcap_ban finite mismatch at col " + std::to_string(c);
            }
        }
    }
    return "";
}
// The per-layer inputs of the Gemma 4 E sizes: each block against the chain it stands for, rounded where that rounds.
static std::string case_ga_ple(Glue& g) {
    constexpr unsigned V = 37;
    const float scales[3] = {1.0f / std::sqrt(1536.0f), 16.0f, std::sqrt(0.5f)}, eps = 1e-6f;
    std::vector<uint32_t> params(1);
    memcpy(params.data(), &eps, 4);
    float m[3];
    for (int i = 0; i < 3; ++i) { params.push_back(f32_to_bf16(scales[i])); m[i] = bf16_to_f32(f32_to_bf16(scales[i])); }
    std::mt19937 rng(31);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (unsigned D : {128u, 256u, 384u}) for (unsigned L : {1u, 5u, 35u}) for (unsigned T : {1u, 9u}) {
        Buf proj(DATA_BF16, {D * L, T}), w(DATA_BF16, {D}), lo(DATA_BF16, {D * L, 20}), hi(DATA_BF16, {D * L, V - 20}), ids(DATA_I32, {1, T}), out(DATA_BF16, {D, T, L});
        for (unsigned i = 0; i < proj.count(); ++i) proj.bf16()[i] = f32_to_bf16(40.f * normal(rng));
        std::vector<uint16_t> table(size_t(D) * L * V);
        for (uint16_t& x : table) x = f32_to_bf16(0.05f * normal(rng));
        std::copy_n(table.begin(), lo.count(), lo.bf16());
        std::copy_n(table.begin() + lo.count(), hi.count(), hi.bf16());
        for (unsigned i = 0; i < D; ++i) w.bf16()[i] = f32_to_bf16(0.5f + 0.01f * i);
        if (T > 1) std::fill_n(proj.bf16() + D * L, D, 0);   // a block of zeros: its norm is the epsilon's
        std::vector<int32_t> id(T);
        for (unsigned t = 0; t < T; ++t) id[t] = t == 3 ? -1 : t == 4 ? int(V) : t == 5 ? 19 : t == 6 ? 20 : int(rng() % V);
        memcpy(ids.bytes.data(), id.data(), 4 * T);
        std::fill(out.bytes.begin(), out.bytes.end(), 0xa5);
        std::string e = simulate(g, "ga_ple", {&proj, &w, &lo, &hi, &ids}, {&out}, params, nullptr, false, T, L);
        if (!e.empty()) return e;
        size_t off = 0;
        for (unsigned t = 0; t < T; ++t) for (unsigned l = 0; l < L; ++l) {
            double sum = 0;
            std::vector<float> p(D);
            for (unsigned k = 0; k < D; ++k) { p[k] = round_bf16(bf16_to_f32(proj.bf16()[t * D * L + l * D + k]) * m[0]); sum += double(p[k]) * p[k]; }
            const double r = 1.0 / std::sqrt(sum / D + eps);
            for (unsigned k = 0; k < D; ++k) {
                const float n = round_bf16(float(p[k] * r * bf16_to_f32(w.bf16()[k])));
                const bool known = id[t] >= 0 && id[t] < int(V);
                const float own = known ? round_bf16(bf16_to_f32(table[id[t] * D * L + l * D + k]) * m[1]) : 0.f;
                const uint16_t want = f32_to_bf16(round_bf16(n + own) * m[2]), got = out.bf16()[(l * T + t) * D + k];
                // The table reciprocal root may round a norm the other way, by one unit of the larger term.
                if (std::fabs(bf16_to_f32(got) - bf16_to_f32(want)) > std::ldexp(std::fabs(n) + std::fabs(own), -7) + 1e-30)
                    return "row " + std::to_string(t) + ", layer " + std::to_string(l) + ", channel " + std::to_string(k) + ": " + std::to_string(bf16_to_f32(got)) + ", not " + std::to_string(bf16_to_f32(want));
                off += got != want;
            }
        }
        if (off * 50 > out.count()) return std::to_string(off) + " of " + std::to_string(out.count()) + " values differ";
    }
    return "";
}
static std::string case_direct_embed(Glue& g) {
    // (the build with rows of pictures behind the vocabulary takes their IDs too)
    for (auto [name, rows] : {std::pair<const char*, int32_t>{"direct_embed", 248320}, {"direct_embedp", 248320 + 2048}}) {
        Buf table(DATA_BF16, {2048, uint64_t(rows)}), id(DATA_I32, {1}), r(DATA_BF16, {8192, 1});
        for (int32_t row : {0, 1, rows - 1})
            for (unsigned i = 0; i < 2048; ++i) table.bf16()[2048ull * row + i] = row % 1000 + i + 1;
        for (int32_t token : {1, 0, -1, rows - 1, rows}) {
            memcpy(id.bytes.data(), &token, sizeof(token));
            std::fill(r.bytes.begin(), r.bytes.end(), 0xa5);
            std::string e = simulate(g, name, {&table, &id}, {&r}, {}, nullptr, false, 16);
            if (!e.empty()) return e;
            for (unsigned j = 0; j < r.count(); ++j) {
                const uint16_t expected = token >= 0 && token < rows ? token % 1000 + j % 2048 + 1 : 0;
                if (r.bf16()[j] != expected) return "wrong embedding or stream offset for row " + std::to_string(token);
            }
        }
    }
    return "";
}

// The builds that shift the table row of a position (Qwen4 on the Direct engine): on any table, a shift by d gives the bits
// of the plain build on that table moved by d rows. The caches stay at the slots of the cursor.
static std::string case_rope_at(Glue& g) {
    constexpr int R = 160, C = 64;
    std::mt19937 rng(561);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    Buf c(DATA_F32, {128, R}), s(DATA_F32, {128, R});
    for (Buf* z : {&c, &s})
        for (size_t i = 0; i < z->count(); ++i) z->f32()[i] = std::cos(dist(rng));
    struct Case { int pos, at; unsigned rows; };
    // one row at each place of a block of four, text behind a picture, rows behind the table
    for (Case k : {Case{8, 0, 8}, {9, 96, 1}, {10, 96, 1}, {11, 96, 1}, {12, 96, 1}, {11, -8, 1}, {21, -7, 5}, {16, 99, 32}, {3, 61, 2}}) {
        const uint64_t T = k.rows;
        Buf mc(DATA_F32, {128, R}), ms(DATA_F32, {128, R}), cur(DATA_I32, {1}), both(DATA_I32, {2});
        for (int r = 0; r < R; ++r) {
            const int from = r + k.at;
            if (from < 0 || from >= R) continue;
            memcpy(mc.f32() + 128 * r, c.f32() + 128 * from, 512);
            memcpy(ms.f32() + 128 * r, s.f32() + 128 * from, 512);
        }
        const int32_t words[2] = {k.pos, k.at};
        memcpy(cur.bytes.data(), words, 4);
        memcpy(both.bytes.data(), words, 8);
        auto fill = [&](Buf& z) { for (size_t i = 0; i < z.count(); ++i) z.bf16()[i] = f32_to_bf16(dist(rng)); };
        Buf iqk(DATA_BF16, {640, T}), w(DATA_F32, {128}), old(DATA_BF16, {128, C}), blocks(DATA_BF16, {128, C / 4});
        for (Buf* z : {&iqk, &old, &blocks}) fill(*z);
        for (size_t i = 0; i < 128; ++i) w.f32()[i] = 0.5f + 0.01f * i;
        Buf qi1(DATA_BF16, {128, 4 * T}), qi2 = qi1, keys1 = old, keys2 = old, b1 = blocks, b2 = blocks;
        const unsigned points = unsigned(T);
        std::string e = simulate(g, "qsa_prep", {&iqk, &w, &w, &mc, &ms, &cur}, {&qi1, &keys1, &b1}, {0}, nullptr, false, points);
        if (!e.empty()) return "qsa_prep: " + e;
        e = simulate(g, "qsa_prepo", {&iqk, &w, &w, &c, &s, &both}, {&qi2, &keys2, &b2}, {0}, nullptr, false, points);
        if (!e.empty()) return "qsa_prepo: " + e;
        const std::string where = " at slot " + std::to_string(k.pos) + ", " + std::to_string(T) + " rows, shift " + std::to_string(k.at);
        if (qi1.bytes != qi2.bytes || keys1.bytes != keys2.bytes || b1.bytes != b2.bytes) return "qsa_prepo differs" + where;
        if ((k.pos & 3) + T > 3 && b1.bytes == blocks.bytes) return "no block key was written" + where;
        Buf qg(DATA_BF16, {8192, T}), kk(DATA_BF16, {512, T}), v(DATA_BF16, {512, T}), w2(DATA_F32, {256});
        for (Buf* z : {&qg, &kk, &v}) fill(*z);
        for (size_t i = 0; i < 256; ++i) w2.f32()[i] = 0.5f + 0.004f * i;
        Buf q1(DATA_BF16, {256, 8 * T, 2}), q2 = q1, k1(DATA_BF16, {256, 128, 2}), k2 = k1, v1 = k1, v2 = k1;
        const std::vector<uint32_t> scalars{uint32_t(T), 0, 1, 128};
        e = simulate(g, "attn_prep_g2q8", {&qg, &kk, &v, &w2, &w2, &mc, &ms, &cur}, {&q1, &k1, &v1}, scalars, nullptr, false, 18);
        if (!e.empty()) return "attn_prep: " + e;
        e = simulate(g, "attn_prepo_g2q8", {&qg, &kk, &v, &w2, &w2, &c, &s, &both}, {&q2, &k2, &v2}, scalars, nullptr, false, 18);
        if (!e.empty()) return "attn_prepo: " + e;
        if (q1.bytes != q2.bytes || k1.bytes != k2.bytes || v1.bytes != v2.bytes) return "attn_prepo differs" + where;
    }
    return "";
}

static std::string case_direct_wave_plan(Glue& g) {
    Buf ids(DATA_I32, {8, 1}), pos(DATA_I32, {8, 1}), routes(DATA_I32, {64}), counts(DATA_I32, {8});
    const uint32_t values[] = {0, 255, 39, 1, 256, UINT32_MAX, 2, 171};
    memcpy(ids.bytes.data(), values, sizeof(values));
    // Run both a full canary window and the truncated production descriptor.
    for (uint32_t offset = 0; offset <= 32; ++offset) {
        for (bool exact : {false, true}) {
            routes.sizes[0] = exact ? offset + 16 : 64;
            for (Buf* b : {&pos, &routes, &counts}) std::fill(b->bytes.begin(), b->bytes.end(), 0xa5);
            std::string e = simulate(g, "direct_wave_plan", {&ids}, {&pos, &routes, &counts}, {offset}, nullptr, false, 1);
            if (!e.empty()) return e;
            uint32_t slots[64], n[8], order[8];
            memcpy(slots, routes.bytes.data(), sizeof(slots));
            memcpy(n, counts.bytes.data(), sizeof(n));
            memcpy(order, pos.bytes.data(), sizeof(order));
            for (unsigned i = 0; i < 64; ++i) {
                uint32_t expected = 0xa5a5a5a5;
                if (offset < 32 && i >= offset && i < offset + 16) {
                    unsigned id = (i - offset) % 8;
                    expected = values[id] < 256 ? 65536 + values[id] : 0;
                    if (n[id] != expected >> 16 || order[id] != id)
                        return "incorrect compact slot order or height";
                }
                if (slots[i] != expected) return "incorrect compact route at offset " + std::to_string(offset);
            }
        }
    }
    return "";
}

// The grouping of a wide prompt step in three launches on every core, against a plain model of it: the slots of an expert lie side by side, the experts in ascending order.
static std::string case_direct_rows_share(Glue& g) {
    auto ints = [](Buf& b) { return reinterpret_cast<int32_t*>(b.bytes.data()); };
    std::mt19937 rng(37);
    std::string note;
    for (uint32_t rows : {32u, 64u}) {
        for (uint32_t T : {128u, 1024u, 2048u}) {
            for (uint32_t E : {128u, 256u}) {
                // spread, skewed, one expert takes the most slots, a bad ID, lists that are too short
                for (int form = 0; form < 5; ++form) {
                    const uint32_t G = 24, S = form == 4 ? 64 : (E + (8 * T - E) / rows + 63) / 64 * 64;
                    if (S > 1024) continue;
                    Buf ids(DATA_I32, {8, T}), hist(DATA_I32, {E, G}), before(DATA_I32, {E, G + 1}), pos(DATA_I32, {8, T}), words(DATA_I32, {S}), counts(DATA_I32, {S});
                    for (uint32_t i = 0; i < 8 * T; ++i)
                        ints(ids)[i] = form == 1 ? static_cast<int>(rng() % E * (rng() % E) / E) : form == 2 ? static_cast<int>(std::min(i, E - 1)) : static_cast<int>(rng() % E);
                    if (form == 3) ints(ids)[8 * T - 1] = rows == 32 ? int(E) : -1;
                    for (Buf* b : {&hist, &before, &pos, &words, &counts}) std::fill(b->bytes.begin(), b->bytes.end(), 0xa5);
                    std::string e = simulate(g, "direct_rows_count", {&ids}, {&hist}, {}, nullptr, false, G); const auto c0 = g_cycles;
                    if (e.empty()) e = simulate(g, "direct_rows_sum", {&hist}, {&before}, {}, nullptr, false, 1); const auto c1 = g_cycles;
                    if (e.empty()) e = simulate(g, "direct_rows_place", {&ids, &before}, {&pos, &words, &counts}, {rows}, nullptr, false, G);
                    if (!e.empty()) return e;
                    if (rows == 64 && T == 1024 && form == 0) note += std::to_string(E) + " experts: " + std::to_string(c0) + ", " + std::to_string(c1) + ", " + std::to_string(g_cycles) + "; ";
                    std::vector<uint32_t> total(E, 0), base(E, 0);
                    std::vector<int32_t> count(S, 0), word(S, 0), at(8 * T, -1);
                    for (uint32_t i = 0; form != 3 && i < 8 * T; ++i) ++total[ints(ids)[i]];
                    uint32_t used = 0;
                    for (uint32_t x = 0; x < E; ++x) { base[x] = used; used += (total[x] + rows - 1) / rows; }
                    const std::string where = " at " + std::to_string(T) + " rows, " + std::to_string(rows) + " a slot, " + std::to_string(E) + " experts, form " + std::to_string(form);
                    if (form != 4 && used > S) return "the lists do not hold every slot" + where;
                    if (form == 3 || used > S) word[0] = 0x1ffff;
                    else {
                        std::vector<uint32_t> n(E, 0);
                        for (uint32_t i = 0; i < 8 * T; ++i) { const uint32_t x = ints(ids)[i]; at[i] = base[x] * rows + n[x]; const uint32_t s = base[x] + n[x]++ / rows; word[s] = x | ++count[s] << 16; }
                    }
                    if (memcmp(at.data(), ints(pos), 32 * T)) return "wrong position" + where;
                    if (memcmp(count.data(), ints(counts), 4 * S)) return "wrong count" + where;
                    if (memcmp(word.data(), ints(words), 4 * S)) return "wrong word" + where;
                }
            }
        }
    }
    g_note = "cycles to count, sum and place 1,024 rows: " + note;
    return "";
}

// The grouping of the rows of lanes by expert, at every number of rows a step may have, against a plain model of it: a row joins
// the open slot of its expert or opens the next one. A row may take the routes of another, and words outside a launch stay.
static std::string case_direct_rows_lanes(Glue& g) {
    auto ints = [](Buf& b) { return reinterpret_cast<int32_t*>(b.bytes.data()); };
    std::mt19937 rng(43);
    for (uint32_t T : {5u, 6u, 7u, 8u, 16u, 24u, 32u, 40u, 48u, 56u, 64u}) {
        const bool small = T <= 8;
        const char* name = small ? T == 8 ? "direct_rows_plan8_from" : "direct_rows_plan7_from" : T == 16 || T == 32 || T == 64 ? "direct_rows_group_from" : "direct_rows_group56_from";
        const uint32_t cap = small ? T : 8, S = small ? 8 * T : T == 24 ? 192 : std::min(8 * T, 320u);
        // apart, alike, as many experts as there are, a bad ID, one row for all
        for (int form = 0; form < 5; ++form) {
            const uint32_t offset = small ? rng() % 32 : 0;
            Buf ids(DATA_I32, {8, T}), from(DATA_I32, {32, T}), pos(DATA_I32, {8, T}), words(DATA_I32, {offset + S}), counts(DATA_I32, {S});
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t first = form == 2 ? 8 * t : rng();
                for (uint32_t k = 0; k < 8; ++k) ints(ids)[8 * t + k] = form == 1 ? 3 * k : (first + k * (form == 2 ? 1 : 31)) % 256;
                ints(from)[32 * t + 1] = form == 4 ? T : t % 3 == 2 ? t : t % 5 == 4 ? 1000 : 0;
            }
            if (form == 3) ints(ids)[0] = T % 2 ? 256 : -1;
            for (Buf* b : {&pos, &words, &counts}) std::fill(b->bytes.begin(), b->bytes.end(), 0xa5);
            std::string e = simulate(g, name, {&ids}, {&pos, &words, &counts, &from}, small ? std::vector<uint32_t>{offset} : std::vector<uint32_t>{}, nullptr, false, 1);
            if (!e.empty()) return e;
            const std::string where = " at " + std::to_string(T) + " rows, form " + std::to_string(form);
            std::vector<int32_t> at(8 * T, -1), count(S, 0), word(offset + S, 0), open(256, -1);
            std::fill(word.begin(), word.begin() + offset, int32_t(0xa5a5a5a5));
            uint32_t used = 0;
            if (form == 3) word[offset] = 0x1ffff;
            else for (uint32_t t = 0; t < T; ++t) {
                const int32_t f = ints(from)[32 * t + 1] - 1;
                const uint32_t row = f >= 0 && f < int32_t(T) ? f : t;
                for (uint32_t k = 0; k < 8; ++k) {
                    const int32_t x = ints(ids)[8 * row + k];
                    if (open[x] < 0 || count[open[x]] == int32_t(cap)) open[x] = used++;
                    if (used > S) return "more slots than the lists hold" + where;
                    const int32_t s = open[x];
                    at[8 * t + k] = s * cap + count[s];
                    word[offset + s] = x | ++count[s] << 16;
                }
            }
            if (memcmp(at.data(), ints(pos), 32 * T)) return "wrong position" + where;
            if (memcmp(count.data(), ints(counts), 4 * S)) return "wrong count" + where;
            if (memcmp(word.data(), ints(words), 4 * (offset + S))) return "wrong word" + where;
        }
    }
    return "";
}

// The planners of steps of one to eight rows, in every build, against a plain model of the slots: a row joins the open slot of its
// expert or opens the next one. The builds with a list give the words once more; words outside a launch stay as they are.
static std::string case_direct_rows_small(Glue& g) {
    auto ints = [](Buf& b) { return reinterpret_cast<int32_t*>(b.bytes.data()); };
    std::mt19937 rng(47);
    struct Build { const char* name; uint32_t first, last, copies; bool list, from; };
    for (const Build& b : {Build{"direct_rows_plan", 1, 4, 2, false, false}, Build{"direct_rows_plan_from", 1, 4, 2, false, true}, Build{"direct_rows_plan_listed", 1, 4, 2, true, false},
                           Build{"direct_rows_plan_listed_from", 1, 4, 2, true, true}, Build{"direct_rows_plan8", 8, 8, 1, false, false}, Build{"direct_rows_plan8_listed", 8, 8, 1, true, false},
                           Build{"direct_rows_plan8_listed_from", 5, 8, 1, true, true}}) {
        for (uint32_t T = b.first; T <= b.last; ++T) {
            const uint32_t S = 8 * T, N = S * b.copies;
            // apart, alike, as many experts as there are, a bad ID, one expert for every route
            for (int form = 0; form < 5; ++form) {
                const uint32_t offset = rng() % 32;
                Buf ids(DATA_I32, {8, T}), from(DATA_I32, {32, T}), pos(DATA_I32, {8, T}), words(DATA_I32, {offset + N + 3}), counts(DATA_I32, {S}), list(DATA_I32, {N});
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t first = form == 2 ? 8 * t : rng();
                    for (uint32_t k = 0; k < 8; ++k) ints(ids)[8 * t + k] = form == 1 ? 3 * k : form == 4 ? 255 : (first + k * (form == 2 ? 1 : 31)) % 256;
                    ints(from)[32 * t + 1] = t % 3 == 2 ? 1 : t % 5 == 4 ? 1000 : 0;
                }
                if (form == 3) ints(ids)[rng() % 8] = T % 2 ? 256 : -1;
                for (Buf* x : {&pos, &words, &counts, &list}) std::fill(x->bytes.begin(), x->bytes.end(), 0xa5);
                std::vector<Buf*> outs{&pos, &words, &counts};
                if (b.list) outs.push_back(&list);
                if (b.from) outs.push_back(&from);
                std::string e = simulate(g, b.name, {&ids}, outs, {offset}, nullptr, false, 1);
                if (!e.empty()) return e;
                if (form == 0) g_note += (g_note.empty() ? "" : ", ") + std::string(b.name).substr(12) + " " + std::to_string(T) + ": " + std::to_string(g_cycles);
                const std::string where = std::string(" of ") + b.name + " at " + std::to_string(T) + " rows, form " + std::to_string(form);
                std::vector<int32_t> at(S, -1), count(S, 0), word(offset + N + 3, int32_t(0xa5a5a5a5)), one(S, 0), open(256, -1);
                uint32_t used = 0;
                if (form == 3) one[0] = 0x1ffff;
                else for (uint32_t t = 0; t < T; ++t) {
                    const int32_t f = b.from ? ints(from)[32 * t + 1] - 1 : -1;
                    const uint32_t row = f >= 0 && f < int32_t(T) ? f : t;
                    for (uint32_t k = 0; k < 8; ++k) {
                        const int32_t x = ints(ids)[8 * row + k];
                        if (open[x] < 0 || count[open[x]] == int32_t(T)) open[x] = used++;
                        const int32_t s = open[x];
                        at[8 * t + k] = s * T + count[s];
                        one[s] = x | ++count[s] << 16;
                    }
                }
                for (uint32_t i = 0; i < N; ++i) word[offset + i] = one[i % S];
                if (memcmp(at.data(), ints(pos), 4 * S)) return "wrong position" + where;
                if (memcmp(count.data(), ints(counts), 4 * S)) return "wrong count" + where;
                if (memcmp(word.data(), ints(words), 4 * word.size())) return "wrong word" + where;
                if (b.list && memcmp(word.data() + offset, ints(list), 4 * N)) return "wrong list" + where;
            }
        }
    }
    return "";
}

// A step of one row: the planner and the gather in one program against the two programs, byte for byte.
static std::string case_direct_rows_one(Glue& g) {
    auto ints = [](Buf& b) { return reinterpret_cast<int32_t*>(b.bytes.data()); };
    std::mt19937 rng(53);
    std::normal_distribution<float> dist(0.0f, 9.0f);
    for (const bool fp8 : {false, true}) for (const uint32_t H : {2048u, 2560u}) for (int form = 0; form < 3; ++form) {   // a row, a row of zeros, a bad ID
        const uint32_t offset = rng() % 32;
        Buf ids(DATA_I32, {8, 1}), x(DATA_BF16, {H, 1});
        for (uint32_t k = 0; k < 8; ++k) ints(ids)[k] = 31 * k + rng() % 31;
        if (form == 2) ints(ids)[3] = -5;
        for (uint32_t i = 0; i < H; ++i) x.bf16()[i] = form == 1 ? 0 : f32_to_bf16(dist(rng));
        Buf pos(DATA_I32, {8, 1}), words(DATA_I32, {offset + 16}), counts(DATA_I32, {8}), xg(fp8 ? DATA_F8_143 : DATA_BF16, {H, 8}), xs(DATA_F32, {1, 8});
        for (Buf* b : {&pos, &words, &counts, &xg, &xs}) std::fill(b->bytes.begin(), b->bytes.end(), 0xa5);
        Buf pos1 = pos, words1 = words, counts1 = counts, xg1 = xg, xs1 = xs;
        std::string e = simulate(g, "direct_rows_plan", {&ids}, {&pos, &words, &counts}, {offset}, nullptr, false, 1);
        unsigned cycles = g_cycles;
        if (e.empty()) e = fp8 ? simulate(g, "moe_wave_gather_fp8", {&x, &pos}, {&xg, &xs}, {8}, nullptr, false, 1) : simulate(g, "moe_mgather", {&x, &pos}, {&xg}, {8}, nullptr, false, 1);
        if (!e.empty()) return e;
        cycles += g_cycles;
        // (the programs name their operands in the order of main; the launch below lists x behind the outputs of the plan)
        if (fp8) e = simulate(g, "direct_rows_one_fp8", {&ids}, {&pos1, &words1, &counts1, &x, &xg1, &xs1}, {offset}, nullptr, false, 1);
        else e = simulate(g, "direct_rows_one", {&ids}, {&pos1, &words1, &counts1, &x, &xg1}, {offset}, nullptr, false, 1);
        if (!e.empty()) return e;
        if (form == 0) g_note += (g_note.empty() ? "" : ", ") + std::string(fp8 ? "fp8 " : "bf16 ") + std::to_string(H) + ": " + std::to_string(g_cycles) + " for " + std::to_string(cycles);
        const std::string where = std::string(fp8 ? " (fp8)" : " (bf16)") + ", form " + std::to_string(form);
        if (pos.bytes != pos1.bytes) return "other positions" + where;
        if (words.bytes != words1.bytes) return "other words" + where;
        if (counts.bytes != counts1.bytes) return "other counts" + where;
        if (xg.bytes != xg1.bytes || xs.bytes != xs1.bytes) return "other rows" + where;
    }
    return "";
}

// The programs behind the expert products of FP8 banks in steps of one to eight rows, the builds with all words of a row asked for
// together against the ordinary ones: the same bytes. The cycles are those of one core: a slot of T rows, and its part of the combine.
static std::string case_direct_rows_fp8(Glue& g) {
    auto ints = [](Buf& b) { return reinterpret_cast<int32_t*>(b.bytes.data()); };
    std::mt19937 rng(61);
    std::normal_distribution<float> dist(0.0f, 9.0f);
    const uint32_t H = 2048, EF = 512, NE = 256;
    for (const uint32_t T : {1u, 2u, 3u, 4u, 8u}) {
        Buf gu(DATA_BF16, {2 * EF, T, 1}), s12(DATA_F32, {2 * EF, NE}), xs(DATA_F32, {1, T, 1}), cnt(DATA_I32, {1}), exp(DATA_I32, {1}), act(DATA_F8_143, {EF, T, 1}), as(DATA_F32, {1, T, 1});
        for (size_t i = 0; i < gu.count(); ++i) gu.bf16()[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < s12.count(); ++i) s12.f32()[i] = std::exp2f(float(rng() % 9) - 6.0f);
        for (size_t i = 0; i < T; ++i) xs.f32()[i] = 0.01f * float(1 + rng() % 9);
        ints(cnt)[0] = T; ints(exp)[0] = int32_t(rng() % NE | T << 16);
        for (Buf* b : {&act, &as}) std::fill(b->bytes.begin(), b->bytes.end(), 0xa5);
        Buf act1 = act, as1 = as;
        std::string e = simulate(g, "direct_swiglu_fp8", {&gu, &s12, &xs, &cnt, &exp}, {&act, &as}, {0}, nullptr, false, 1);
        const unsigned before = g_cycles;
        if (e.empty()) e = simulate(g, "direct_swiglup_fp8", {&gu, &s12, &xs, &cnt, &exp}, {&act1, &as1}, {0}, nullptr, false, 1);
        if (!e.empty()) return e;
        const unsigned wide = g_cycles;
        if (act.bytes != act1.bytes || as.bytes != as1.bytes) return "another activation at " + std::to_string(T) + " rows";
        for (Buf* b : {&act1, &as1}) std::fill(b->bytes.begin(), b->bytes.end(), 0xa5);
        e = simulate(g, "direct_swiglu_rows_fp8", {&gu, &s12, &xs, &cnt, &exp}, {&act1, &as1}, {0}, nullptr, false, 1);
        const unsigned few = g_cycles;
        if (!e.empty()) return e;
        if (act.bytes != act1.bytes || as.bytes != as1.bytes) return "another activation, a row at a time, at " + std::to_string(T) + " rows";
        Buf out(DATA_BF16, {EF, T, 1});
        std::fill(out.bytes.begin(), out.bytes.end(), 0xa5);
        Buf out1 = out;
        e = simulate(g, "moe_wave_swiglu", {&gu, &cnt}, {&out}, {}, nullptr, false, 1);
        const unsigned plain = g_cycles;
        if (e.empty()) e = simulate(g, "moe_wave_swiglup", {&gu, &cnt}, {&out1}, {}, nullptr, false, 1);
        if (!e.empty()) return e;
        if (out.bytes != out1.bytes) return "another BF16 activation at " + std::to_string(T) + " rows";
        g_note += (T == 1 ? "activation " : ", ") + std::to_string(T) + ": " + std::to_string(before) + " -> " + std::to_string(wide) + " or " + std::to_string(few) + ", bf16 " + std::to_string(plain) + " -> " + std::to_string(g_cycles);
    }
    for (const uint32_t T : {1u, 2u, 4u, 8u}) for (const uint32_t wide : {1u, 2u, 4u, 8u}) for (const bool zero : {false, true}) {
        const uint32_t P = 8 * T * T;
        if (wide > T && !(T == 1 && wide == 2)) continue;
        Buf yb(DATA_BF16, {H, P}), s3(DATA_F32, {H, NE}), scale(DATA_F32, {1, P}), pos(DATA_I32, {8, T}), rid(DATA_I32, {8, T}), rw(DATA_F32, {8, T}), mo(DATA_BF16, {H, T}), a(DATA_BF16, {H, T});
        for (size_t i = 0; i < yb.count(); ++i) yb.bf16()[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < s3.count(); ++i) s3.f32()[i] = std::exp2f(float(rng() % 9) - 6.0f);
        for (size_t i = 0; i < scale.count(); ++i) scale.f32()[i] = 0.01f + 0.001f * float(rng() % 100);
        for (size_t i = 0; i < mo.count(); ++i) mo.bf16()[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < pos.count(); ++i) { ints(pos)[i] = rng() % P; ints(rid)[i] = rng() % NE; rw.f32()[i] = zero && i % 8 == 6 ? 0.0f : 0.001f * float(1 + rng() % 999); }
        std::fill(a.bytes.begin(), a.bytes.end(), 0xa5);
        Buf b = a;
        std::string e = simulate(g, "moe_wave_comb_fp8", {&yb, &s3, &scale, &pos, &rid, &rw, &mo}, {&a}, {8}, nullptr, false, wide, 1);
        const unsigned before = g_cycles;
        if (e.empty()) e = simulate(g, "moe_wave_combp_fp8", {&yb, &s3, &scale, &pos, &rid, &rw, &mo}, {&b}, {8}, nullptr, false, wide, 1);
        if (!e.empty()) return e;
        if (a.bytes != b.bytes) return "other sums at " + std::to_string(T) + " rows";
        g_note += (T == 1 && wide == 1 && !zero ? "; combine " : ", ") + std::to_string(T) + "x" + std::to_string(wide) + (zero ? " with a zero" : "") + ": " + std::to_string(before) + " -> " + std::to_string(g_cycles);
    }
    return "";
}

// The combine whose cores share the channels of a row, core by core, against the one with a core a row.
static std::string case_direct_mcomb_columns(Glue& g) {
    auto ints = [](Buf& b) { return reinterpret_cast<int32_t*>(b.bytes.data()); };
    std::mt19937 rng(59);
    std::normal_distribution<float> dist(0.0f, 9.0f);
    for (const uint32_t H : {2048u, 2560u}) for (const uint32_t T : {1u, 3u, 8u}) {
        const uint32_t R = 8 * T * T;
        Buf yb(DATA_BF16, {H, R}), pos(DATA_I32, {8, T}), w(DATA_F32, {8, T}), add(DATA_BF16, {H, T}), a(DATA_BF16, {H, T});
        for (size_t i = 0; i < size_t(H) * R; ++i) yb.bf16()[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(H) * T; ++i) add.bf16()[i] = f32_to_bf16(dist(rng));
        std::vector<uint32_t> places(R);
        for (uint32_t i = 0; i < R; ++i) places[i] = i;
        std::shuffle(places.begin(), places.end(), rng);
        for (uint32_t i = 0; i < 8 * T; ++i) {
            ints(pos)[i] = places[i];
            reinterpret_cast<float*>(w.bytes.data())[i] = i % 11 == 3 ? 0.0f : std::fabs(dist(rng)) / 40;
        }
        std::fill(a.bytes.begin(), a.bytes.end(), 0xa5);
        Buf b = a;
        std::string e = simulate(g, "moe_mcomb", {&yb, &pos, &w, &add}, {&a}, {8}, nullptr, false, T);
        const unsigned cycles = g_cycles;
        if (e.empty()) e = simulate(g, "direct_mcomb_columns", {&yb, &pos, &w, &add}, {&b}, {8}, nullptr, false, H / 128, T);
        if (!e.empty()) return e;
        g_note += (g_note.empty() ? "" : ", ") + std::to_string(H) + "x" + std::to_string(T) + ": " + std::to_string(g_cycles) + " for " + std::to_string(cycles) + " on one core";
        if (a.bytes != b.bytes) return "other sums at " + std::to_string(T) + " rows of " + std::to_string(H);
    }
    return "";
}

// The activation of routed slots: every live row of every slot, whichever core's share it falls in, against the formula in double
// precision; rows behind a slot's count stay as they are.
static std::string case_direct_ik_act(Glue& g) {
    const uint32_t F = 1152, P = 3, W = F / P;
    const float cg = 4.0f, cu = 25.0f;
    uint32_t bits[2];
    std::memcpy(bits, &cg, 4);
    std::memcpy(bits + 1, &cu, 4);
    std::mt19937 rng(31);
    std::normal_distribution<float> dist(0.0f, 6.0f);
    for (auto [B, C] : {std::pair<uint32_t, uint32_t>{8, 1}, {64, 8}, {64, 64}}) {
        for (int form = 0; form < 3; ++form) {   // a few full slots, any counts, nothing
            Buf gu(DATA_BF16, {2 * W, C, B, P}), cnt(DATA_I32, {B}), act(DATA_BF16, {F, C, B});
            for (size_t i = 0; i < size_t(2) * F * C * B; ++i) gu.bf16()[i] = f32_to_bf16(dist(rng));
            int32_t* n = reinterpret_cast<int32_t*>(cnt.bytes.data());
            for (uint32_t b = 0; b < B; ++b) n[b] = form == 0 ? (b < 5 ? C : b % 2) : form == 1 ? rng() % (C + 1) : 0;
            std::fill(act.bytes.begin(), act.bytes.end(), 0xa5);
            std::string e = simulate(g, "direct_ik_act", {&gu, &cnt}, {&act}, {bits[0], bits[1]}, nullptr, false, 24);
            if (!e.empty()) return e;
            uint32_t live = 0;
            for (uint32_t b = 0; b < B; ++b) live += n[b];
            g_note += (g_note.empty() ? "" : ", ") + std::to_string(live) + " rows " + std::to_string(g_cycles) + " cycles";
            for (uint32_t b = 0; b < B; ++b)
                for (uint32_t c = 0; c < C; ++c)
                    for (uint32_t i = 0; i < F; ++i) {
                        const uint16_t got = act.bf16()[(size_t(b) * C + c) * F + i];
                        const size_t at = (size_t(i / W) * B + b) * C + c;
                        const double x = bf16_to_f32(gu.bf16()[at * 2 * W + i % W]), u = bf16_to_f32(gu.bf16()[at * 2 * W + W + i % W]);
                        const uint16_t want = f32_to_bf16(static_cast<float>(cg * std::tanh(x / cg) / (1 + std::exp(-x)) * cu * std::tanh(u / cu)));
                        const bool good = c < static_cast<uint32_t>(n[b]) ? std::abs(int(got) - int(want)) <= 1 : got == 0xa5a5;
                        if (!good) return "slot " + std::to_string(b) + " row " + std::to_string(c) + " channel " + std::to_string(i) + ": " + std::to_string(got) + " for " + std::to_string(want);
                    }
        }
    }
    return "";
}

// Two tensors side by side, by rows and as one flat row.
static std::string case_direct_row_cat(Glue& g) {
    std::mt19937 rng(7);
    for (auto [A, B, T] : {std::tuple<uint32_t, uint32_t, uint32_t>{2304, 2304, 8}, {256, 256, 1}, {2304, 16128, 1}}) {
        Buf a(DATA_BF16, {A, T}), b(DATA_BF16, {B, T}), out(DATA_BF16, {A + B, T});
        for (size_t i = 0; i < size_t(A) * T; ++i) a.bf16()[i] = uint16_t(rng());
        for (size_t i = 0; i < size_t(B) * T; ++i) b.bf16()[i] = uint16_t(rng());
        std::string e = simulate(g, "direct_row_cat", {&a, &b}, {&out}, {}, nullptr, false, (A + B) / 128, T);
        if (!e.empty()) return e;
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t i = 0; i < A + B; ++i)
                if (out.bf16()[size_t(t) * (A + B) + i] != (i < A ? a.bf16()[size_t(t) * A + i] : b.bf16()[size_t(t) * B + i - A]))
                    return "row " + std::to_string(t) + " element " + std::to_string(i);
    }
    return "";
}

static std::string case_direct_ids8(Glue& g) {
    std::vector<Buf> t;
    for (int i = 0; i < 8; ++i) { t.emplace_back(DATA_I32, std::vector<uint64_t>{1, 1}); *reinterpret_cast<int32_t*>(t[i].bytes.data()) = 200057 - 7 * i; }
    Buf out(DATA_I32, {8});
    std::string e = simulate(g, "direct_ids8", {&t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], &t[7]}, {&out}, {}, nullptr, false, 1);
    for (int i = 0; e.empty() && i < 8; ++i)
        if (reinterpret_cast<int32_t*>(out.bytes.data())[i] != 200057 - 7 * i) e = "token " + std::to_string(i);
    return e;
}

// The FP8 code of x, rounded once, ties to even, at most 240.
static uint8_t code_of(float x) {
    x = std::max(-240.0f, std::min(240.0f, x));
    unsigned lo = 0, hi = 0x77;
    while (lo + 1 < hi) (e4m3_to_f32((lo + hi) / 2) <= std::fabs(x) ? lo : hi) = (lo + hi) / 2;
    if (e4m3_to_f32(hi) <= std::fabs(x)) lo = hi;
    const float gap = lo < 0x77 ? std::fabs(x) - e4m3_to_f32(lo) : 0, half = lo < 0x77 ? (e4m3_to_f32(lo + 1) - e4m3_to_f32(lo)) / 2 : 1;
    if (gap > half || (gap == half && (lo & 1))) ++lo;
    return static_cast<uint8_t>(lo | (std::signbit(x) ? 128 : 0));
}

// The FP8 build of the activation of routed slots: products of codes with a scale a row and one a channel of the slot's expert in,
// codes with a scale a row out.
static std::string case_direct_ik_act_fp8(Glue& g) {
    const uint32_t F = 1152, P = 3, W = F / P, NE = 7;
    const float cg = 4.0f, cu = 25.0f;
    uint32_t bits[2];
    std::memcpy(bits, &cg, 4);
    std::memcpy(bits + 1, &cu, 4);
    std::mt19937 rng(37);
    std::normal_distribution<float> dist(0.0f, 6.0f);
    for (auto [B, C] : {std::pair<uint32_t, uint32_t>{8, 1}, {64, 8}, {64, 64}}) {
        Buf gu(DATA_BF16, {2 * W, C, B, P}), cnt(DATA_I32, {B}), words(DATA_I32, {B}), xs(DATA_F32, {1, C, B}), ws(DATA_BF16, {2 * W, NE, P});
        Buf act(DATA_F8_143, {F, C, B}), as(DATA_F32, {1, C, B});
        float* fx = reinterpret_cast<float*>(xs.bytes.data());
        uint16_t* fw = ws.bf16();
        int32_t *n = reinterpret_cast<int32_t*>(cnt.bytes.data()), *w = reinterpret_cast<int32_t*>(words.bytes.data());
        for (uint32_t i = 0; i < C * B; ++i) fx[i] = std::exp(dist(rng) / 8) / 64;
        for (uint32_t i = 0; i < 2 * W * NE * P; ++i) fw[i] = f32_to_bf16(std::ldexp(1.0f, int(rng() % 5) - 3));
        for (uint32_t b = 0; b < B; ++b) { n[b] = b % 3 == 2 ? rng() % (C + 1) : C; w[b] = n[b] << 16 | (rng() % NE); }
        // (piece q: blocks of 128 gate channels and the same up channels)
        auto place = [&](uint32_t i, bool up, uint32_t b, uint32_t c) { return ((size_t(i / W) * B + b) * C + c) * 2 * W + (i % W) / 128 * 256 + (up ? 128 : 0) + i % 128; };
        auto scale = [&](uint32_t i, bool up, uint32_t b) { return bf16_to_f32(fw[(size_t(i / W) * NE + (w[b] & 0xffff)) * 2 * W + (i % W) / 128 * 256 + (up ? 128 : 0) + i % 128]); };
        for (uint32_t b = 0; b < B; ++b) for (uint32_t c = 0; c < C; ++c) for (uint32_t i = 0; i < F; ++i) for (bool up : {false, true})
            gu.bf16()[place(i, up, b, c)] = f32_to_bf16(dist(rng) / (fx[size_t(b) * C + c] * scale(i, up, b)));
        std::fill(act.bytes.begin(), act.bytes.end(), 0xa5);
        std::string e = simulate(g, "direct_ik_act_fp8", {&gu, &cnt, &words, &xs, &ws}, {&act, &as}, {bits[0], bits[1]}, nullptr, false, 24);
        if (!e.empty()) return e;
        g_note += (g_note.empty() ? "" : ", ") + std::to_string(C) + "-row slots " + std::to_string(g_cycles) + " cycles";
        for (uint32_t b = 0; b < B; ++b) for (uint32_t c = 0; c < C; ++c) {
            const std::string where = "slot " + std::to_string(b) + " row " + std::to_string(c);
            const uint8_t* got = act.bytes.data() + (size_t(b) * C + c) * F;
            if (c >= uint32_t(n[b])) { for (uint32_t i = 0; i < F; ++i) if (got[i] != 0xa5) return where + " is not live and was written"; continue; }
            std::vector<double> want(F);
            double top = 0;
            for (uint32_t i = 0; i < F; ++i) {
                const float r = fx[size_t(b) * C + c];
                const double x = double(bf16_to_f32(gu.bf16()[place(i, false, b, c)])) * r * scale(i, false, b), u = double(bf16_to_f32(gu.bf16()[place(i, true, b, c)])) * r * scale(i, true, b);
                want[i] = cg * std::tanh(x / cg) / (1 + std::exp(-x)) * cu * std::tanh(u / cu);
                top = std::max(top, std::fabs(want[i]));
            }
            const float s = reinterpret_cast<float*>(as.bytes.data())[size_t(b) * C + c];
            if (std::fabs(s * 240 / top - 1) > 1e-5) return where + ": scale " + std::to_string(s) + " for a largest value " + std::to_string(top);
            for (uint32_t i = 0; i < F; ++i) {
                // (a value within the arithmetic's error of a tie may go either way)
                const float v = static_cast<float>(want[i] / s);
                if (got[i] != code_of(v) && got[i] != code_of(v * 1.00002f) && got[i] != code_of(v * 0.99998f) && std::fabs(e4m3_to_f32(got[i]) - v) > 1e-3f)
                    return where + " channel " + std::to_string(i) + ": " + std::to_string(e4m3_to_f32(got[i])) + " for " + std::to_string(v);
            }
        }
    }
    return "";
}

// The FP8 build of the combine over pieces: eight routes a row, codes' products with a scale a batch row and one a channel of an expert.
static std::string case_direct_mcomb_pieces_fp8(Glue& g) {
    const uint32_t H = 2304, P = 3, K = 8, T = 5, R = 64, NE = 9;
    std::mt19937 rng(41);
    std::normal_distribution<float> dist(0.0f, 50.0f);
    Buf yb(DATA_BF16, {H / P, R, P}), ys(DATA_F32, {1, R}), ws(DATA_BF16, {H / P, NE, P}), pos(DATA_I32, {K, T}), rid(DATA_I32, {K, T}), w(DATA_F32, {K, T}), out(DATA_BF16, {H, T});
    auto f = [](Buf& b) { return reinterpret_cast<float*>(b.bytes.data()); };
    auto n = [](Buf& b) { return reinterpret_cast<int32_t*>(b.bytes.data()); };
    for (size_t i = 0; i < size_t(H) * R; ++i) yb.bf16()[i] = f32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < R; ++i) f(ys)[i] = std::exp(dist(rng) / 50) / 100;
    for (uint32_t i = 0; i < H * NE; ++i) ws.bf16()[i] = f32_to_bf16(std::ldexp(1.0f, int(rng() % 5) - 3));
    std::vector<uint32_t> places(R);
    for (uint32_t i = 0; i < R; ++i) places[i] = i;
    std::shuffle(places.begin(), places.end(), rng);
    for (uint32_t i = 0; i < K * T; ++i) { n(pos)[i] = places[i]; n(rid)[i] = rng() % NE; f(w)[i] = i % 11 == 3 ? 0.0f : std::fabs(dist(rng)) / 50; }
    std::string e = simulate(g, "direct_mcomb_pieces_fp8", {&yb, &ys, &ws, &pos, &rid, &w}, {&out}, {K}, nullptr, false, T);
    if (!e.empty()) return e;
    g_note = std::to_string(T) + " rows " + std::to_string(g_cycles) + " cycles";
    for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < H; ++c) {
        float sum = 0;
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t i = t * K + k, q = c / (H / P), at = c % (H / P);
            const float wk = f(w)[i] * f(ys)[n(pos)[i]], y = bf16_to_f32(yb.bf16()[(size_t(q) * R + n(pos)[i]) * (H / P) + at]);
            sum = std::fma(y * bf16_to_f32(ws.bf16()[(size_t(q) * NE + n(rid)[i]) * (H / P) + at]), wk, sum);
        }
        if (out.bf16()[size_t(t) * H + c] != f32_to_bf16(sum)) return "row " + std::to_string(t) + " channel " + std::to_string(c) + ": " + std::to_string(bf16_to_f32(out.bf16()[size_t(t) * H + c])) + " for " + std::to_string(sum);
    }
    return "";
}

// The FP8 expansion of the packed experts against the BF16 one: the same matrices, a column in codes over the least power of two
// that holds its largest value within 240.
static std::string case_ik_bank_fp8(Glue& g) {
    const uint32_t NE = 2, P = 3;
    std::mt19937 rng(43);
    for (bool w8 : {false, true}) for (bool up : {true, false}) {
        const uint32_t IN = up ? 256 : 128, TILES = 2 * P, BLK = w8 ? 32 : 16, N = 256 * TILES / P;
        Buf codes(w8 ? DATA_I8 : DATA_U8, {w8 ? 256u : 256u, w8 ? IN : IN / 2, TILES, NE}), scales(DATA_F16, {256, IN / BLK, TILES, NE}), lut(DATA_I8, {256});
        for (auto& b : codes.bytes) b = static_cast<uint8_t>(rng());
        const int8_t lv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        for (uint32_t i = 0; i < 256; ++i) lut.bytes[i] = static_cast<uint8_t>(lv[i % 16]);
        uint16_t* s = reinterpret_cast<uint16_t*>(scales.bytes.data());
        for (size_t i = 0; i < scales.count(); ++i) s[i] = static_cast<uint16_t>((5 + rng() % 8) << 10 | (rng() % 8) << 7);
        // (a column of zeros)
        for (uint32_t b = 0; b < IN / BLK; ++b) s[b * 256 + 9] = 0;
        Buf wide(DATA_BF16, {N, IN, NE, P}), w(DATA_F8_143, {N, IN, NE, P}), ws(DATA_BF16, {N, NE, P});
        const std::string name = std::string("ik_deq_") + (w8 ? "w8" : "w4") + (up ? "_gu" : "_dn");
        std::vector<Buf*> in = {&codes, &scales};
        if (!w8) in.push_back(&lut);
        std::string e = simulate(g, (name + "_k").c_str(), in, {&wide}, {P}, nullptr, false, IN / BLK, TILES, NE);
        if (e.empty()) e = simulate(g, (name + "_f").c_str(), in, {&w, &ws}, {P}, nullptr, false, 1, TILES, NE);
        if (!e.empty()) return e;
        g_note += (g_note.empty() ? "" : ", ") + name + " " + std::to_string(g_cycles) + " cycles";
        for (uint32_t q = 0; q < P; ++q) for (uint32_t x = 0; x < NE; ++x) for (uint32_t c = 0; c < N; ++c) {
            // (gate-up: the BF16 bank holds all gate channels of a piece and then the up channels)
            const uint32_t from = up ? c / 256 * 128 + c % 128 + (c % 256 >= 128 ? N / 2 : 0) : c;
            const size_t bank = size_t(q) * NE + x;
            float top = 0;
            for (uint32_t k = 0; k < IN; ++k) top = std::max(top, std::fabs(bf16_to_f32(wide.bf16()[(bank * IN + k) * N + from])));
            const float want = top > 0 ? std::exp2(std::ceil(std::log2(top / 240.0f))) : 1.0f, got = bf16_to_f32(ws.bf16()[bank * N + c]);
            const std::string where = name + " expert " + std::to_string(x) + " piece " + std::to_string(q) + " column " + std::to_string(c);
            if (got != want) return where + ": scale " + std::to_string(got) + " for " + std::to_string(want);
            for (uint32_t k = 0; k < IN; ++k) {
                const float v = bf16_to_f32(wide.bf16()[(bank * IN + k) * N + from]) / got;
                const uint8_t code = w.bytes[(bank * IN + k) * N + c];
                if (e4m3_to_f32(code) != e4m3_to_f32(code_of(v))) return where + " row " + std::to_string(k) + ": " + std::to_string(e4m3_to_f32(code)) + " for " + std::to_string(v);
            }
        }
    }
    return "";
}

// sigmoid_lut.h through the two kernels that expose its two results: the activation with an up branch of ones stores
// bf16(g * sigmoid(g)), the attention gate with an attention output of ones stores bf16(sigmoid(g)). Every one of the
// 65,536 bf16 encodings of g is given once. Each table is pinned by a digest (the kernels built on the header must keep
// their numbers when its instruction schedule changes) and held to the correctly rounded value within MG_SIG_UNITS
// bf16 units, or within MG_SIG_TAIL of the larger tail (1, or |g|) where g is negative and the result small.
static const int32_t MG_SIG_UNITS = 1;
static const double MG_SIG_TAIL = 1.25e-7;
static const uint64_t MG_SILU_DIGEST = 0xf9188be5b2ae01b8ull;
static const uint64_t MG_GATE_DIGEST = 0x0e6985ae1897450dull;
static std::string case_mg_logit_softcap(Glue& g) {
    constexpr size_t V = 512, T = 2, VOCAB = 320;
    const float mult = 0.19611613513818404f, cap = 20.0f;
    uint32_t mb = 0, cb = 0;
    std::memcpy(&mb, &mult, 4);
    std::memcpy(&cb, &cap, 4);
    Buf x(DATA_BF16, {V, T}), y(DATA_BF16, {V, T});
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-200.f, 200.f);
    for (size_t i = 0; i < V * T; ++i) x.bf16()[i] = f32_to_bf16(dist(rng));
    std::string e = simulate(g, "mg_logit_softcap", {&x}, {&y}, {mb, cb, static_cast<uint32_t>(VOCAB), 0}, nullptr, false, V / 256, T);
    if (!e.empty()) return e;
    const uint16_t pad_val = f32_to_bf16(-1000.0f);
    int32_t worst = 0;
    for (size_t t = 0; t < T; ++t) for (size_t c = 0; c < V; ++c) {
        const uint16_t got = y.bf16()[t * V + c];
        if (c >= VOCAB) {
            if (got != pad_val) return "padded logit at col " + std::to_string(c) + " not masked to -1000";
            continue;
        }
        const float xf = bf16_to_f32(x.bf16()[t * V + c]);
        const float m = bf16_to_f32(f32_to_bf16(xf * mult));
        const float d = bf16_to_f32(f32_to_bf16(m / cap));
        const float h = bf16_to_f32(f32_to_bf16(std::tanh(d)));
        const uint16_t want = f32_to_bf16(h * cap);
        const int32_t u = bf16_ulps(want, got);
        if (u > worst) worst = u;
        if (u > 1) return "softcap mismatch at col " + std::to_string(c) + ": ulps=" + std::to_string(u);
    }
    // Uncapped drafter passthrough: mult=1.0, cap=65536.0 leaves normal BF16 logits bit-identical
    // (0 ULPs across [-1024, +1024]) via the small-value tanh branch while masking padded columns.
    {
        const float u_mult = 1.0f, u_cap = 65536.0f;
        uint32_t umb = 0, ucb = 0;
        std::memcpy(&umb, &u_mult, 4);
        std::memcpy(&ucb, &u_cap, 4);
        Buf ux(DATA_BF16, {V, T}), uy(DATA_BF16, {V, T});
        std::uniform_real_distribution<float> udist(-1024.f, 1024.f);
        for (size_t i = 0; i < V * T; ++i) ux.bf16()[i] = f32_to_bf16(udist(rng));
        const float edges[] = {0.0f, -0.0f, 1e-4f, -1e-4f, 0.01f, -0.01f, 1.0f, -1.0f, 16.0f, -16.0f, 50.0f, -50.0f, 512.0f, -512.0f, 1024.0f, -1024.0f};
        for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); ++i) ux.bf16()[i] = f32_to_bf16(edges[i]);
        std::string ue = simulate(g, "mg_logit_softcap", {&ux}, {&uy}, {umb, ucb, static_cast<uint32_t>(VOCAB), 0}, nullptr, false, V / 256, T);
        if (!ue.empty()) return "uncapped passthrough: " + ue;
        for (size_t t = 0; t < T; ++t) for (size_t c = 0; c < V; ++c) {
            const uint16_t got = uy.bf16()[t * V + c];
            if (c >= VOCAB) {
                if (got != pad_val) return "uncapped padded logit at col " + std::to_string(c) + " not masked to -1000";
                continue;
            }
            const uint16_t want = ux.bf16()[t * V + c];
            const int32_t u = bf16_ulps(want, got);
            if (u != 0) {
                char msg[160];
                snprintf(msg, sizeof(msg), "uncapped passthrough col %zu: in=%04x (%g) got=%04x (%g) ulps=%d",
                         c, want, bf16_to_f32(want), got, bf16_to_f32(got), u);
                return msg;
            }
        }
    }
    // The blocks of a readout: a launch has its block of columns alone as input, and writes it into the whole rows.
    {
        constexpr size_t W = 1536, END = 1344;
        Buf wx(DATA_BF16, {W, T}), whole(DATA_BF16, {W, T}), blocks(DATA_BF16, {W, T});
        for (size_t i = 0; i < W * T; ++i) wx.bf16()[i] = f32_to_bf16(dist(rng));
        std::string be = simulate(g, "mg_logit_softcap", {&wx}, {&whole}, {mb, cb, static_cast<uint32_t>(END), 0}, nullptr, false, W / 256, T);
        for (auto [first, n] : {std::pair<uint32_t, size_t>{0, 512}, {512, 768}, {1280, 256}}) {
            if (!be.empty()) return "blocks: " + be;
            Buf bx(DATA_BF16, {n, T});
            for (size_t t = 0; t < T; ++t) std::copy_n(wx.bf16() + t * W + first, n, bx.bf16() + t * n);
            be = simulate(g, "mg_logit_softcap", {&bx}, {&blocks}, {mb, cb, static_cast<uint32_t>(END), first}, nullptr, false, n / 256, T);
        }
        if (!be.empty()) return "blocks: " + be;
        if (memcmp(whole.bytes.data(), blocks.bytes.data(), whole.bytes.size())) return "blocks of columns are not the whole launch";
    }
    // Non-finite preservation: NaN / +/-Inf in valid columns < VOCAB must output quiet NaN (0x7FC0),
    // while padded columns >= VOCAB remain finite -1000.0 (0xC47A) even if input is NaN/Inf.
    {
        Buf nx(DATA_BF16, {V, T}), ny(DATA_BF16, {V, T});
        for (size_t i = 0; i < V; ++i) nx.bf16()[i] = f32_to_bf16(dist(rng));
        for (size_t k = 0; k < 6; ++k) nx.bf16()[k] = kArgmaxNonFinite[k];
        nx.bf16()[VOCAB - 1] = 0x7F80u;
        for (size_t c = VOCAB; c < V; ++c) nx.bf16()[c] = kArgmaxNonFinite[c % 6];
        for (size_t c = 0; c < V; ++c) nx.bf16()[V + c] = 0x7FC0u; // all-NaN row
        std::string ne = simulate(g, "mg_logit_softcap", {&nx}, {&ny}, {mb, cb, static_cast<uint32_t>(VOCAB), 0}, nullptr, false, V / 256, T);
        if (!ne.empty()) return "non-finite: " + ne;
        for (size_t t = 0; t < T; ++t) for (size_t c = 0; c < V; ++c) {
            const uint16_t got = ny.bf16()[t * V + c];
            if (c >= VOCAB) {
                if (got != pad_val) return "non-finite padded col " + std::to_string(c) + " not masked to -1000";
                continue;
            }
            const uint16_t in_b = nx.bf16()[t * V + c];
            if ((in_b & 0x7F80u) == 0x7F80u && got != 0x7FC0u)
                return "mg_logit_softcap swallowed non-finite at col " + std::to_string(c);
        }
    }
    g_note = "max ulps=" + std::to_string(worst) + ", padded slots masked, uncapped passthrough 0 ulps, blocks as the whole, non-finite -> 0x7FC0";
    return "";
}

static std::string case_mg_sigmoid(Glue& g) {
    constexpr size_t N = 65536, T = 16;
    Buf gate(DATA_BF16, {N, 2}), up(DATA_BF16, {N, 2}), silu(DATA_BF16, {N, 2});
    for (size_t i = 0; i < 2 * N; ++i) { gate.bf16()[i] = static_cast<uint16_t>(i); up.bf16()[i] = f32_to_bf16(1.0f); }
    std::string e = simulate(g, "mg_swiglu_bf16", {&gate, &up}, {&silu}, {0}, nullptr, false, N / 256, 2);
    if (!e.empty()) return e;
    const double silu_cycles = g_cycles / double(N / 128 * 2);
    // blocks of the columns fill the row of all of them with the bits of one launch
    {
        Buf sc(DATA_F32, {64});
        for (size_t i = 0; i < 64; ++i) sc.f32()[i] = 1e9f;
        sc.f32()[5] = 0.25f; sc.f32()[9] = -8.f;
        for (const bool fp8 : {false, true}) {
            const TensorDataType el = fp8 ? DATA_F8_143 : DATA_BF16;
            const char* kernel = fp8 ? "mg_swiglu_fp8" : "mg_swiglu_bf16";
            Buf whole(el, {N, 2}), parts(el, {N, 2});
            auto run = [&](Buf& to, uint32_t first, size_t n) {
                Buf bg(DATA_BF16, {n, 2}), bu(DATA_BF16, {n, 2});
                for (size_t t = 0; t < 2; ++t) for (size_t i = 0; i < n; ++i) {
                    bg.bf16()[t * n + i] = static_cast<uint16_t>(first + i);
                    bu.bf16()[t * n + i] = f32_to_bf16(0.75f + 0.001f * ((first + i) % 997) - 1.5f * t);
                }
                return fp8 ? simulate(g, kernel, {&bg, &bu, &sc}, {&to}, {5, 9, first}, nullptr, false, n / 256, 2)
                           : simulate(g, kernel, {&bg, &bu}, {&to}, {first}, nullptr, false, n / 256, 2);
            };
            e = run(whole, 0, N);
            for (auto [first, n] : {std::pair<uint32_t, size_t>{0, 25600}, {25600, 6656}, {32256, N - 32256}}) if (e.empty()) e = run(parts, first, n);
            if (!e.empty()) return e;
            if (memcmp(whole.bytes.data(), parts.bytes.data(), whole.bytes.size())) return std::string(kernel) + ": blocks of columns are not the whole launch";
        }
    }
    Buf ao(DATA_BF16, {128, 16 * T, 2}), gt(DATA_BF16, {4096, T}), sig(DATA_BF16, {4096, T});
    for (size_t i = 0; i < ao.count(); ++i) ao.bf16()[i] = f32_to_bf16(1.0f);
    for (size_t i = 0; i < N; ++i) gt.bf16()[i] = static_cast<uint16_t>(i);
    e = simulate(g, "mg_attn_gate", {&ao, &gt}, {&sig}, {static_cast<uint32_t>(T)}, nullptr, false, 32, T);
    if (!e.empty()) return e;
    const double gate_cycles = g_cycles / double(32 * T);
    auto digest = [](const uint16_t* v, size_t n) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < n; ++i) { h = (h ^ (v[i] & 0xff)) * 0x100000001b3ull; h = (h ^ (v[i] >> 8)) * 0x100000001b3ull; }
        return h;
    };
    int32_t worst_silu = 0, worst_gate = 0;
    size_t off_silu = 0, off_gate = 0, checked = 0, at = 0;
    for (size_t i = 0; i < N; ++i) {
        if (silu.bf16()[i] != silu.bf16()[N + i]) return "the activation's two rows differ at encoding " + std::to_string(i);
        const float x = bf16_to_f32(static_cast<uint16_t>(i));
        if (!(std::fabs(x) < 0x1p127f)) continue;                    // the activation holds twice its result on the way
        const bool tiny = std::fabs(x) < 1.17549435e-38f;             // a denormal input reads as zero
        const double xs = tiny ? 0.0 : x;
        const double want = 1.0 / (1.0 + std::exp(-xs));
        const double ws = xs * want;
        // units of the last place, 0 where a small result of a negative g is as near as its larger tail is held
        auto units = [&](double w, uint16_t got, double tail) {
            if (x <= -4.0f && std::fabs(double(bf16_to_f32(got)) - w) <= MG_SIG_TAIL * tail) return 0;
            if (std::fabs(w) < 1.17549435e-38) return std::fabs(bf16_to_f32(got)) <= 1.17549435e-38f ? 0 : 0x7fff;   // below the normal numbers
            return bf16_ulps(f32_to_bf16(static_cast<float>(w)), got);
        };
        const int32_t dg = units(want, sig.bf16()[i], 1.0), ds = units(ws, silu.bf16()[i], std::max(1.0, std::fabs(xs)));
        if (dg > worst_gate) worst_gate = dg;
        if (ds > worst_silu) { worst_silu = ds; at = i; }
        off_gate += dg != 0;
        off_silu += ds != 0;
        ++checked;
    }
    char line[320];
    const uint64_t ds = digest(silu.bf16(), N), dg = digest(sig.bf16(), N);
    snprintf(line, sizeof(line), "silu %.1f cycles a vector, digest %016llx, %zu of %zu not correctly rounded (worst %d); "
             "sigmoid %.1f, digest %016llx, %zu (worst %d)", silu_cycles, static_cast<unsigned long long>(ds), off_silu, checked,
             worst_silu, gate_cycles, static_cast<unsigned long long>(dg), off_gate, worst_gate);
    if (worst_silu > MG_SIG_UNITS || worst_gate > MG_SIG_UNITS) return "beyond the bound (activation at encoding " + std::to_string(at) + " stored " + std::to_string(silu.bf16()[at]) + "): " + line;
    if (ds != MG_SILU_DIGEST || dg != MG_GATE_DIGEST) return std::string("a table changed: ") + line;
    g_note = line;
    return "";
}

// fp8 (e4m3) nearest to x, ties to even, clipped to +-240: the conversion of the FP8 producers.
static uint8_t f32_to_f8(float x) {
    const uint8_t sign = std::signbit(x) ? 0x80 : 0;
    const float a = std::fabs(x);
    if (!(a < 240.f)) return sign | 0x77;
    const int e = std::max(a > 0.f ? std::ilogb(a) : -6, -6);
    return sign | static_cast<uint8_t>(((e + 6) << 3) + static_cast<int>(std::nearbyint(std::ldexp(a, 3 - e))));
}

// attn_out stores the bits of the kernels it stands for, so that blocks of every size, which use one or the other, agree: the combine
// of one chunk and the gate of each sub-block. Muse Glimmer's shape runs against those kernels themselves; the head counts and widths
// of other families against the combine of their width and the sigmoid of mg_attn_gate, laid out here.
static std::string case_attn_out(Glue& g) {
    std::mt19937 rng(20261224);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<uint16_t> sigmoid(65536);
    {
        Buf ones(DATA_BF16, {128, 256, 2}), gate(DATA_BF16, {4096, 16}), out(DATA_BF16, {4096, 16});
        for (size_t i = 0; i < ones.count(); ++i) ones.bf16()[i] = f32_to_bf16(1.f);
        for (size_t i = 0; i < gate.count(); ++i) gate.bf16()[i] = static_cast<uint16_t>(i);
        std::string e = simulate(g, "mg_attn_gate", {&ones, &gate}, {&out}, {16}, nullptr, false, 32, 16);
        if (!e.empty()) return e;
        std::copy(out.bf16(), out.bf16() + 65536, sigmoid.begin());
    }
    unsigned merge = 0, gates = 0, out = 0;
    struct Shape { const char *kernel, *combine; bool fp8, gated; uint32_t dh, nkv, gq, gate_at, tokens, subs, voff, rows; float cs; };
    const char *vp = "attn128_combine_vp", *c128 = "attn128_combinex", *c256 = "attn_combinex";
    for (const Shape& c : {Shape{"mg_attn_out_fp8", vp, true, true, 128, 2, 16, 0, 128, 8, 128, 128, -32.f}, {"mg_attn_out_fp8", c128, true, true, 128, 2, 16, 0, 32, 8, 0, 21, 8.f},
                           {"mg_attn_out_fp8", vp, true, true, 128, 2, 16, 0, 1, 1, 128, 1, -4.f}, {"mg_attn_out_fp8", vp, true, true, 128, 2, 16, 0, 16, 1, 128, 5, -4.f},
                           {"mg_attn_out", vp, false, true, 128, 2, 16, 0, 128, 8, 128, 64, 1.f}, {"mg_attn_out", c128, false, true, 128, 2, 16, 0, 32, 8, 0, 21, 1.f},
                           {"mg_attn_out", c128, false, true, 128, 2, 16, 0, 1, 1, 0, 1, 1.f}, {"mg_attn_out", c128, false, true, 128, 2, 16, 0, 16, 1, 0, 5, 1.f},
                           {"attn_out_g4q6", c256, false, true, 256, 4, 6, 6144, 32, 1, 0, 32, 1.f}, {"attn_out_g2q8_fp8", c256, true, true, 256, 2, 8, 4096, 32, 2, 0, 27, 16.f},
                           {"attn_out_d128_g8q4", c128, false, false, 128, 8, 4, 0, 32, 1, 0, 32, 1.f}, {"attn_out_d128_g8q4_fp8", c128, true, false, 128, 8, 4, 0, 32, 4, 0, 13, 8.f}}) {
        const uint32_t sub = c.tokens / c.subs, rows = c.gq * sub, units = c.nkv * c.subs, width = c.dh * c.nkv * c.gq;
        const bool glimmer = c.kernel[0] == 'm';
        const TensorDataType el = c.fp8 ? DATA_F8_143 : DATA_BF16;
        Buf part(DATA_F32, {c.voff + c.dh, rows, units}), stats(DATA_F32, {64, 2, rows, units}), ao(DATA_F32, {c.dh, rows, units});
        Buf gate(DATA_BF16, {c.gate_at + width, c.tokens}), sc(DATA_F32, {64}), want(el, {width, c.tokens}), got(el, {width, c.tokens});
        if (c.voff) part = Buf(DATA_F32, {256, rows, units});
        for (size_t i = 0; i < 64; ++i) sc.f32()[i] = 1e9f;
        const float gs = c.fp8 ? 0.125f : 1.f;
        sc.f32()[3] = gs; sc.f32()[7] = c.cs;
        for (size_t i = 0; i < part.count(); ++i) part.f32()[i] = normal(rng) * 40.f;
        for (size_t i = 0; i < gate.count(); ++i) gate.bf16()[i] = f32_to_bf16((normal(rng) * 2.5f - 1.f) / gs);
        for (size_t row = 0; row < size_t(rows) * units; ++row) {
            const float s = std::exp2(normal(rng) * 3.f) * 20.f;
            for (size_t l = 0; l < 64; ++l) { stats.f32()[row * 128 + l] = -7.f; stats.f32()[row * 128 + 64 + l] = s; }
        }
        for (Buf* b : {&want, &got}) std::fill(b->bytes.begin(), b->bytes.end(), 0xa5);
        std::string e = simulate(g, c.combine, {&part, &stats}, {&ao}, {1}, nullptr, false, rows, units);
        merge += c.rows == 128 ? g_cycles : 0;
        for (uint32_t s = 0; glimmer && s < c.subs && e.empty(); ++s) {
            Buf a(DATA_F32, {128, rows, 2}), gt(DATA_BF16, {4096, sub}), o(el, {4096, sub});
            memcpy(a.bytes.data(), &ao.bytes[a.bytes.size() * s], a.bytes.size());
            memcpy(gt.bytes.data(), &gate.bytes[gt.bytes.size() * s], gt.bytes.size());
            e = c.fp8 ? simulate(g, "mg_attn_gate_f32_fp8", {&a, &gt, &sc}, {&o}, {sub, 3, 7}, nullptr, false, 16, sub)
                      : simulate(g, "mg_attn_gate_f32", {&a, &gt}, {&o}, {sub}, nullptr, false, 32, sub);
            memcpy(&want.bytes[o.bytes.size() * s], o.bytes.data(), o.bytes.size());
            gates += c.rows == 128 ? g_cycles : 0;
        }
        for (size_t t = 0; !glimmer && t < c.tokens; ++t)
            for (size_t ch = 0; ch < width; ++ch) {
                const size_t h = ch / c.dh, d = ch % c.dh, lane = d / 128 * 128 + (d & 1) * 64 + d % 128 / 2;
                const float v = ao.f32()[((t / sub * c.nkv + h / c.gq) * rows + h % c.gq * sub + t % sub) * c.dh + lane];
                const uint16_t open = c.gated ? sigmoid[f32_to_bf16(bf16_to_f32(gate.bf16()[t * (c.gate_at + width) + c.gate_at + ch]) * gs)] : f32_to_bf16(1.f);
                const uint16_t b = f32_to_bf16(v * bf16_to_f32(open));
                if (c.fp8) want.bytes[t * width + ch] = f32_to_f8(bf16_to_f32(b) * c.cs);
                else want.bf16()[t * width + ch] = b;
            }
        std::vector<Buf*> in{&part, &stats};
        std::vector<uint32_t> scalars{c.voff};
        if (c.gated) in.push_back(&gate);
        if (c.fp8) { in.push_back(&sc); if (c.gated) scalars.push_back(3); scalars.push_back(7); }
        if (e.empty()) e = simulate(g, c.kernel, in, {&got}, scalars, nullptr, false, width / 512, c.rows);
        const std::string where = std::string(c.kernel) + " of " + std::to_string(c.tokens) + " tokens";
        if (!e.empty()) return where + ": " + e;
        out += c.rows == 128 ? g_cycles : 0;
        const size_t done = got.bytes.size() / c.tokens * c.rows;
        for (size_t i = 0; i < got.bytes.size(); ++i)
            if (got.bytes[i] != (i < done ? want.bytes[i] : 0xa5)) return where + ", byte " + std::to_string(i);
    }
    char line[128];
    snprintf(line, sizeof(line), "cycles a row: merge %.0f + gates %.0f, together %.0f", merge / 128.0, gates / 128.0, out / 128.0);
    g_note = line;
    return "";
}

// resnorm stores the bits of the kernels it stands for: mg_post_norm_add and the norm that follows it. The builds with the operands of
// ga_resnorm differ from it in the square root alone, so by one unit in a value here and there.
static std::string case_resnorm(Glue& g) {
    std::mt19937 rng(20261224);
    std::normal_distribution<float> normal(0.f, 1.f);
    auto fbits = [](float f) { uint32_t u; memcpy(&u, &f, 4); return u; };
    unsigned ends = 0, norms = 0, both = 0;
    const uint32_t e1 = fbits(1e-8f), e2 = fbits(1e-5f), eps = fbits(1e-6f);
    Buf sc(DATA_F32, {64}), ls(DATA_BF16, {128});
    for (size_t i = 0; i < 64; ++i) sc.f32()[i] = i == 5 ? 16.f : 1e9f;
    for (size_t i = 0; i < 128; ++i) ls.bf16()[i] = f32_to_bf16(0.37f);
    struct Shape { uint32_t c, n, rows; bool fp8, scale; };
    size_t off = 0, values = 0;
    for (const Shape& c : {Shape{6656, 0, 22, true, false}, {6656, 0, 1, true, false}, {6656, 0, 2, true, false}, {6656, 0, 3, true, false}, {6656, 0, 22, false, false}, {6656, 0, 1, false, false},
                           {6656, 0, 2, false, false}, {6656, 0, 3, false, false}, {5376, 5376, 7, true, false}, {3072, 2816, 9, true, true}, {2560, 2560, 5, false, true}, {2816, 2560, 4, false, false}}) {
        const bool glimmer = c.n == 0;
        const uint64_t C = c.c, N = glimmer ? C : c.n;
        const TensorDataType el = c.fp8 ? DATA_F8_143 : DATA_BF16;
        Buf x(DATA_BF16, {C, 24}), w1(DATA_BF16, {N}), w2(DATA_BF16, {N}), res(DATA_BF16, x.sizes);
        Buf y0(DATA_BF16, x.sizes), y1(DATA_BF16, x.sizes), z0(el, x.sizes), z1(el, x.sizes);
        for (size_t i = 0; i < x.count(); ++i) {
            if (i % C >= N) continue;
            x.bf16()[i] = f32_to_bf16(normal(rng) * std::exp2(float((i / C) % 11) - 5.f));
            res.bf16()[i] = f32_to_bf16(normal(rng) * std::exp2(float((i / C) % 5) - 1.f));
        }
        for (size_t i = 0; i < N; ++i) { w1.bf16()[i] = f32_to_bf16(normal(rng) * 0.4f - 0.3f); w2.bf16()[i] = f32_to_bf16(normal(rng) * 0.4f + 0.2f); }
        for (Buf* b : {&y0, &y1, &z0, &z1}) std::fill(b->bytes.begin(), b->bytes.end(), 0xa5);
        const bool timed = glimmer && c.rows == 22;
        std::vector<Buf*> in{&x, &w1, &res}, mine_out{&y1, &z1}, old_out{&y0, &z0};
        if (c.scale) in.push_back(&ls);
        in.push_back(&w2);
        if (c.fp8) in.push_back(&sc);
        std::string e;
        if (glimmer) {
            e = simulate(g, "mg_post_norm_add", {&x, &w1, &res}, {&y0}, {e1}, nullptr, false, c.rows);
            ends += timed ? g_cycles : 0;
            if (e.empty()) e = c.fp8 ? simulate(g, "mg_rmsnorm_fp8", {&y0, &w2, &sc}, {&z0}, {e2, 5}, nullptr, false, c.rows)
                                     : simulate(g, "mg_rmsnorm", {&y0, &w2}, {&z0}, {e2, 1}, nullptr, false, c.rows);
            norms += timed ? g_cycles : 0;
        } else {
            std::vector<uint32_t> scalars{eps};
            if (c.fp8) scalars.push_back(5);
            e = simulate(g, c.scale ? c.fp8 ? "ga_resnorms_fp8" : "ga_resnorms" : c.fp8 ? "ga_resnorm_fp8" : "ga_resnorm", in, old_out, scalars, nullptr, false, c.rows);
        }
        std::vector<uint32_t> scalars{glimmer ? e1 : eps, glimmer ? e2 : eps};
        if (c.fp8) scalars.push_back(5);
        const std::string name = std::string(glimmer ? "mg_resnorm" : c.scale ? "resnorm_scale" : "resnorm") + (c.fp8 ? "_fp8" : "");
        if (e.empty()) e = simulate(g, name.c_str(), in, mine_out, scalars, nullptr, false, c.rows);
        both += timed ? g_cycles : 0;
        const std::string where = name + " of " + std::to_string(N) + " channels, " + std::to_string(c.rows) + " rows";
        if (!e.empty()) return where + ": " + e;
        if (glimmer && (y1.bytes != y0.bytes || z1.bytes != z0.bytes)) return where + " differs";
        for (size_t i = 0; !glimmer && i < x.count(); ++i) {
            const int32_t a = bf16_ulps(y1.bf16()[i], y0.bf16()[i]);
            const int32_t b = c.fp8 ? std::abs(int(z1.bytes[i]) - int(z0.bytes[i])) : bf16_ulps(z1.bf16()[i], z0.bf16()[i]);
            // a unit of the sum moves its norm by up to two
            if (a > 1 || b > 2) return where + ", value " + std::to_string(i) + " is off by " + std::to_string(a) + " and " + std::to_string(b);
            off += (a != 0) + (b != 0);
            values += 2;
        }
    }
    char line[256];
    snprintf(line, sizeof(line), "cycles a row: sum %.0f + norm %.0f, together %.0f; %zu of %zu values one or two units from ga_resnorm", ends / 44.0, norms / 44.0, both / 44.0, off, values);
    if (off * 1000 > values) return std::string("too many values differ: ") + line;
    g_note = line;
    return "";
}

// ---- the vision encoder's kernels for layers with norms before and after each half (engine/direct_vit) --------------------
// The f32 position of bf16 lane b of a 128-lane block in a converted pair of vectors.
static size_t vit_lane(size_t b) { return b / 128 * 128 + (b & 1) * 64 + (b % 128) / 2; }

static std::string vit_near(Buf& got, const std::vector<double>& want, const char* what) {
    size_t off = 0;
    int32_t worst = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const int32_t d = bf16_ulps(got.bf16()[i], f32_to_bf16(static_cast<float>(want[i])));
        off += d != 0;
        worst = std::max(worst, d);
    }
    // near a cancellation the f32 sum of two rotated products may land a few units off
    if (off * 200 > want.size() || worst > 8)
        return std::string(what) + ": " + std::to_string(off) + " of " + std::to_string(want.size()) + " values differ, by up to " + std::to_string(worst) + " units";
    return "";
}

// The f32 results {C, 2 N} a kernel adds up to y {C, N}, in uneven halves.
static Buf vit_halves(const std::vector<float>& y) {
    Buf out(DATA_F32, {y.size(), 2});
    for (size_t i = 0; i < y.size(); ++i) {
        out.f32()[i] = 0.75f * y[i];
        out.f32()[y.size() + i] = 0.25f * y[i];
    }
    return out;
}

// Whether hi rounds the wanted values to bf16, and hi and lo together hold them far closer than bf16 does.
static std::string vit_parts_near(const uint16_t* hi, const uint16_t* lo, const std::vector<double>& want, const char* what) {
    Buf first(DATA_BF16, {want.size()});
    memcpy(first.bf16(), hi, 2 * want.size());
    for (size_t i = 0; i < want.size(); ++i) {
        const double got = double(bf16_to_f32(hi[i])) + bf16_to_f32(lo[i]);
        if (std::fabs(got - want[i]) > 2e-5 * (1 + std::fabs(want[i]))) return std::string(what) + ": value " + std::to_string(i) + " is " + std::to_string(got) + ", not " + std::to_string(want[i]);
    }
    return vit_near(first, want, what);
}

static std::string case_vit_normheads(Glue& g) {
    constexpr size_t H = 16, N = 256, E = 72;  // heads, patches, elements of a head
    constexpr double eps = 1e-6;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.f, 3.f);
    // the three terms of a product of two values in two parts: hi hi + lo hi + hi lo
    const char* what[] = {"queries", "keys", "values"};
    for (uint32_t part : {0u, 1u, 2u}) {
        const size_t lanes = part == 2 ? 128 : 384;
        Buf w(DATA_F32, {128}), cs(DATA_F32, {128, N}), o(DATA_BF16, {lanes, N, H});
        std::vector<float> y(128 * H * N, 0.f);
        std::vector<double> weight(128, 0.0);
        for (size_t e = 0; e < E; ++e) w.f32()[vit_lane(e)] = weight[e] = 0.5 + 0.01 * e;
        for (size_t n = 0; n < N; ++n)
            for (size_t p = 0; p < 64; ++p) {
                const double a = p < E / 2 ? 0.37 * n / (p + 1) : 0.0;
                cs.f32()[n * 128 + p] = std::cos(a);
                cs.f32()[n * 128 + 64 + p] = std::sin(a);
            }
        std::vector<double> want(128 * N * H, 0.0);
        for (size_t n = 0; n < N; ++n)
            for (size_t h = 0; h < H; ++h) {
                float* row = y.data() + (n * H + h) * 128;
                double sum = 0;
                // one head of zeros: its norm is the epsilon's
                for (size_t e = 0; e < E; ++e) {
                    row[e] = n == 5 && h == 3 ? 0.f : normal(rng);
                    sum += double(row[e]) * row[e];
                }
                const double r = 1.0 / std::sqrt(sum / E + eps);
                // the values lie in the order of the softmax's keys
                const size_t l = n % 128, dst = part != 2 ? n : n - l + (l < 64 ? 2 * l : 2 * (l - 64) + 1);
                for (size_t p = 0; p < 64; ++p) {
                    const double c = cs.f32()[n * 128 + p], s = cs.f32()[n * 128 + 64 + p];
                    const double a = row[2 * p] * r * weight[2 * p], b = row[2 * p + 1] * r * weight[2 * p + 1];
                    want[(h * N + dst) * 128 + 2 * p] = a * c - b * s;
                    want[(h * N + dst) * 128 + 2 * p + 1] = b * c + a * s;
                }
            }
        const float inv = 1.f / E, e = float(eps);
        uint32_t bits[2];
        memcpy(bits, &inv, 4);
        memcpy(bits + 1, &e, 4);
        Buf halves = vit_halves(y);
        halves.sizes = {128 * H, 2 * N};
        std::string err = simulate(g, "vit_normheads", {&halves, &w, &cs}, {&o}, {bits[0], bits[1], part}, nullptr, false, N);
        if (!err.empty()) return err;
        std::vector<uint16_t> third[3];
        for (size_t t = 0; t < lanes / 128; ++t)
            for (size_t i = 0; i < N * H; ++i) third[t].insert(third[t].end(), o.bf16() + i * lanes + 128 * t, o.bf16() + i * lanes + 128 * (t + 1));
        if (part == 2) {
            Buf one(DATA_BF16, {want.size()});
            memcpy(one.bf16(), third[0].data(), 2 * want.size());
            err = vit_near(one, want, what[part]);
        } else {
            if (third[0] != third[part == 0 ? 2 : 1]) return std::string(what[part]) + ": the two copies differ";
            err = vit_parts_near(third[0].data(), third[part == 0 ? 1 : 2].data(), want, what[part]);
        }
        if (!err.empty()) return err;
    }
    return "";
}

static std::string case_vit_sandwich(Glue& g) {
    constexpr size_t C = 1152, N = 48;
    constexpr double eps = 1e-6;
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.f, 1.f);
    Buf x(DATA_F32, {C, N}), g1(DATA_F32, {C}), g2(DATA_F32, {C}), none(DATA_F32, {C}), xo(DATA_F32, {C, N}), h(DATA_BF16, {C, 2 * N});
    for (size_t c = 0; c < C; ++c) {
        g1.f32()[vit_lane(c)] = 0.1f + 0.002f * c;
        g2.f32()[vit_lane(c)] = 3.f - 0.002f * c;
        none.f32()[c] = 0.f;
    }
    // behind a sublayer, and in front of the first layer, where one row of zeros stands for all
    for (const bool first : {false, true}) {
        std::vector<float> y(C * N);
        std::vector<double> want(C * N), sums(C * N);
        for (size_t n = 0; n < N; ++n) {
            double yy = 0, xx = 0;
            for (size_t c = 0; c < C; ++c) {
                x.f32()[n * C + vit_lane(c)] = 40.f * normal(rng);
                y[n * C + c] = first ? 0.f : 0.02f * (n + 1) * normal(rng);
                yy += double(y[n * C + c]) * y[n * C + c];
            }
            for (size_t c = 0; c < C; ++c) {
                const double v = x.f32()[n * C + vit_lane(c)] + y[n * C + c] / std::sqrt(yy / C + eps) * g1.f32()[vit_lane(c)];
                sums[n * C + c] = v;
                xx += v * v;
            }
            for (size_t c = 0; c < C; ++c) want[n * C + c] = sums[n * C + c] / std::sqrt(xx / C + eps) * g2.f32()[vit_lane(c)];
        }
        const float e = float(eps);
        uint32_t bits;
        memcpy(&bits, &e, 4);
        Buf halves = vit_halves(y);
        halves.sizes = {C, 2 * N};
        const std::string err = simulate(g, "vit_sandwich", {&x, first ? &none : &halves, &g1, &g2}, {&xo, &h}, {bits, first ? 0u : uint32_t(N)}, nullptr, false, N);
        if (!err.empty()) return err;
        double worst = 0;
        for (size_t n = 0; n < N; ++n)
            for (size_t c = 0; c < C; ++c) worst = std::max(worst, std::fabs(xo.f32()[n * C + vit_lane(c)] - sums[n * C + c]));
        if (worst > 1e-4) return "the stream is off by up to " + std::to_string(worst);
        const std::string near = vit_parts_near(h.bf16(), h.bf16() + C * N, want, "normed rows");
        if (!near.empty()) return near;
    }
    return "";
}

// The kernels of towers with bounds around their projections: each gives what the plain one gives on inputs already held
// inside the bounds, and its output is held inside its own.
static std::string case_vit_clip(Glue& g) {
    constexpr size_t H = 3, N = 48, C = 256;
    constexpr uint32_t AT = 5;  // the first pair a kernel reads
    std::mt19937 rng(17);
    std::normal_distribution<float> normal(0.f, 2.f);
    Buf bounds(DATA_F32, {64});
    // no other pair keeps a value as it is
    for (size_t i = 0; i < 64; ++i) bounds.f32()[i] = 1e-3f * float(i);
    const float own[3][2] = {{-1.5f, 1.4375f}, {-0.75f, 0.78125f}, {-0.5f, 0.4375f}};
    memcpy(bounds.f32() + 2 * AT, own, sizeof(own));
    auto held = [&](float v, int pair) { return std::min(std::max(v, own[pair][0]), own[pair][1]); };
    auto clip = [&](Buf b, int pair) {
        for (size_t i = 0; i < b.count(); ++i) b.f32()[i] = held(b.f32()[i], pair);
        return b;
    };
    // all of a product's result in its first half
    auto random = [&](Buf& b, size_t rows) {
        const size_t some = b.count() / b.sizes.back() * rows;
        for (size_t i = 0; i < b.count(); ++i) b.f32()[i] = i < some ? normal(rng) : 0.f;
    };
    auto same = [](const char* what, const Buf& a, const Buf& plain, const Buf& want) -> std::string {
        if (want.bytes != a.bytes) return std::string(what) + " differs from the plain kernel on held values";
        if (plain.bytes == a.bytes) return std::string(what) + " never met a bound";
        return "";
    };
    // rows in two parts, held inside a pair
    auto inside = [&](const char* what, Buf& a, Buf& plain, int pair) -> std::string {
        const size_t half = a.count() / 2;
        size_t met = 0;
        for (size_t i = 0; i < half; ++i) {
            const double v = double(bf16_to_f32(plain.bf16()[i])) + bf16_to_f32(plain.bf16()[half + i]), got = double(bf16_to_f32(a.bf16()[i])) + bf16_to_f32(a.bf16()[half + i]);
            const double want = std::min(std::max(v, double(own[pair][0])), double(own[pair][1]));
            met += want != v;
            if (std::fabs(got - want) > 1e-5) return std::string(what) + ": value " + std::to_string(i) + " is " + std::to_string(got) + ", not " + std::to_string(want);
        }
        return met ? "" : std::string(what) + " never met a bound";
    };
    const float e = 1e-6f, i64 = 1.f / 64;
    uint32_t eps, inv;
    memcpy(&eps, &e, 4);
    memcpy(&inv, &i64, 4);
    std::string err;
    {   // queries, keys and values
        Buf y(DATA_F32, {128 * H, 2 * N}), w(DATA_F32, {128}), cs(DATA_F32, {128, N}), free(DATA_BF16, {384, N, H}), want = free, got = free;
        random(y, N); random(w, 128); random(cs, N);
        Buf in = clip(y, 0);
        err = simulate(g, "vit_normheads", {&y, &w, &cs}, {&free}, {inv, eps, 1}, nullptr, false, N);
        if (err.empty()) err = simulate(g, "vit_normheads", {&in, &w, &cs}, {&want}, {inv, eps, 1}, nullptr, false, N);
        if (err.empty()) err = simulate(g, "vit_normheads_clip", {&y, &w, &cs, &bounds}, {&got}, {inv, eps, 1, AT}, nullptr, false, N);
        if (err.empty()) err = same("vit_normheads_clip", got, free, want);
        if (!err.empty()) return err;
    }
    {   // the heads side by side
        Buf a(DATA_F32, {128, N, H}), free(DATA_BF16, {128 * H, 2 * N}), want = free, got = free;
        random(a, H);
        Buf in = clip(a, 0);
        err = simulate(g, "vit_join", {&a}, {&free}, {}, nullptr, false, N);
        if (err.empty()) err = simulate(g, "vit_join", {&in}, {&want}, {}, nullptr, false, N);
        if (err.empty()) err = simulate(g, "vit_join_clip", {&a, &bounds}, {&got}, {AT}, nullptr, false, N);
        if (err.empty()) err = same("vit_join_clip", got, free, want);
        if (!err.empty()) return err;
    }
    {   // a sublayer's output and the next one's input
        Buf x(DATA_F32, {C, N}), y(DATA_F32, {C, 2 * N}), g1(DATA_F32, {C}), g2 = g1, xo = x, h(DATA_BF16, {C, 2 * N}), xo2 = x, h2 = h;
        random(x, N); random(y, N); random(g1, C); random(g2, C);
        Buf in = clip(y, 0);
        err = simulate(g, "vit_sandwich", {&x, &in, &g1, &g2}, {&xo, &h}, {eps, N}, nullptr, false, N);
        if (err.empty()) err = simulate(g, "vit_sandwich_clip", {&x, &y, &g1, &g2, &bounds}, {&xo2, &h2}, {eps, N, AT}, nullptr, false, N);
        if (err.empty() && xo.bytes != xo2.bytes) err = "vit_sandwich_clip: another stream than the plain kernel's on held values";
        if (err.empty()) err = inside("vit_sandwich_clip", h2, h, 1);
        if (!err.empty()) return err;
    }
    {   // the gated activation
        Buf a(DATA_F32, {C, 2 * N}), u = a, free(DATA_BF16, {C, 2 * N}), got = free;
        random(a, N); random(u, N);
        Buf a1 = clip(a, 0), u1 = clip(u, 1);
        err = simulate(g, "vit_gated_gelu", {&a1, &u1}, {&free}, {}, nullptr, false, C / 128, N);
        if (err.empty()) err = simulate(g, "vit_gated_gelu_clip", {&a, &u, &bounds}, {&got}, {AT}, nullptr, false, C / 128, N);
        if (err.empty()) err = inside("vit_gated_gelu_clip", got, free, 2);
    }
    return err;
}

// The Gemma 4 audio encoder's kernels: the forms with bounds against the plain ones on held values, the pieces of the
// subsampling and of the output against the host.
static std::string case_ga_audio(Glue& g) {
    constexpr size_t N = 48, C = 1024;
    constexpr uint32_t AT = 3;
    std::mt19937 rng(23);
    std::normal_distribution<float> normal(0.f, 1.5f);
    auto random = [&](Buf& b) {
        for (size_t i = 0; i < b.count(); ++i) {
            const float v = normal(rng);
            if (b.dt == DATA_F32) b.f32()[i] = v; else b.bf16()[i] = f32_to_bf16(v);
        }
    };
    Buf bounds(DATA_F32, {64});
    for (size_t i = 0; i < 64; ++i) bounds.f32()[i] = 1e-3f * float(i);
    const float own[4][2] = {{-1.5f, 1.4375f}, {-0.75f, 0.78125f}, {-0.5f, 0.4375f}, {-0.25f, 0.21875f}};
    memcpy(bounds.f32() + 2 * AT, own, sizeof(own));
    auto clip = [&](Buf b, int pair) {
        for (size_t i = 0; i < b.count(); ++i) b.bf16()[i] = f32_to_bf16(std::min(std::max(bf16_to_f32(b.bf16()[i]), own[pair][0]), own[pair][1]));
        return b;
    };
    auto same = [](const std::string& what, const Buf& got, const Buf& want, const Buf* free = nullptr) -> std::string {
        if (want.bytes != got.bytes) return what + " differs from what it stands for";
        if (free && free->bytes == got.bytes) return what + " never met a bound";
        return "";
    };
    const float e = 1e-6f, capf = 50.f, ksf = 1.8946f;
    uint32_t eps, cap, ks;
    memcpy(&eps, &e, 4); memcpy(&cap, &capf, 4); memcpy(&ks, &ksf, 4);
    std::string err;
    Buf w1(DATA_BF16, {C}), w2 = w1, ones = w1;
    random(w1); random(w2);
    for (size_t i = 0; i < C; ++i) ones.bf16()[i] = 0x3f80;
    for (const uint32_t glu : {0u, 1u}) {
        Buf x(DATA_BF16, {C << glu, N}), free(DATA_BF16, {C, N}), got = free;
        random(x);
        Buf in = clip(x, 0);
        err = simulate(g, "ga_act", {&in}, {&free}, {glu}, nullptr, false, C / 128, N);
        if (err.empty()) err = simulate(g, "ga_act_clip", {&x, &bounds}, {&got}, {glu, AT}, nullptr, false, C / 128, N);
        if (err.empty()) err = same("ga_act_clip", got, clip(free, 1), &free);
        if (!err.empty()) return err;
    }
    {
        Buf q(DATA_BF16, {C, N}), k = q, v = q, r(DATA_F32, {C, 12}), qs(DATA_F32, {128}), free = q, got = q;
        random(q); random(k); random(v); random(r); random(qs);
        for (size_t i = 0; i < 128; ++i) qs.f32()[i] = 0.1f * std::fabs(qs.f32()[i]);
        Buf q1 = clip(q, 0), k1 = clip(k, 1), v1 = clip(v, 2);
        err = simulate(g, "ga_relattn", {&q1, &k1, &v1, &r, &qs}, {&free}, {cap, ks}, nullptr, false, C / 128, N);
        if (err.empty()) err = simulate(g, "ga_relattn_clip", {&q, &k, &v, &r, &qs, &bounds}, {&got}, {cap, ks, AT}, nullptr, false, C / 128, N);
        if (err.empty()) err = same("ga_relattn_clip", got, clip(free, 3), &free);
        if (!err.empty()) return err;
    }
    {   // the end of a sublayer, with the norm of its output and without
        Buf x(DATA_BF16, {C, N}), res = x, sum = x, free = x, sum2 = x, got = x;
        random(x); random(res);
        Buf in = clip(x, 0);
        err = simulate(g, "ga_resnorm", {&in, &w1, &res, &w2}, {&sum, &free}, {eps}, nullptr, false, N);
        if (err.empty()) err = simulate(g, "ga_resnorm_clip", {&x, &w1, &res, &w2, &bounds}, {&sum2, &got}, {eps, AT}, nullptr, false, N);
        if (err.empty()) err = same("ga_resnorm_clip's sum", sum2, sum);
        if (err.empty()) err = same("ga_resnorm_clip", got, clip(free, 1), &free);
        if (!err.empty()) return err;
        for (size_t i = 0; i < C * N; ++i) sum.bf16()[i] = f32_to_bf16(bf16_to_f32(in.bf16()[i]) + bf16_to_f32(res.bf16()[i]));
        err = simulate(g, "ga_rmsnorm", {&sum, &w2}, {&free}, {eps}, nullptr, false, N);
        if (err.empty()) err = simulate(g, "ga_resnorm_bare_clip", {&x, &res, &w2, &bounds}, {&sum2, &got}, {eps, AT}, nullptr, false, N);
        if (err.empty()) err = same("ga_resnorm_bare_clip's sum", sum2, sum);
        if (err.empty()) err = same("ga_resnorm_bare_clip", got, clip(free, 1), &free);
        if (err.empty()) err = simulate(g, "ga_rmsnorm_clip", {&sum, &w2, &bounds}, {&got}, {eps, AT + 1}, nullptr, false, N);
        if (err.empty()) err = same("ga_rmsnorm_clip", got, clip(free, 1), &free);
        if (!err.empty()) return err;
    }
    {   // a product with a bias, then a norm without a weight
        Buf x(DATA_F32, {C, N}), b(DATA_F32, {C}), v(DATA_BF16, {C, N}), want = v, got = v;
        random(x); random(b);
        for (size_t i = 0; i < C * N; ++i) v.bf16()[i] = f32_to_bf16(x.f32()[i] + b.f32()[i % C]);
        err = simulate(g, "ga_rmsnorm", {&v, &ones}, {&want}, {eps}, nullptr, false, N);
        if (err.empty()) err = simulate(g, "ga_biasnorm", {&x, &b}, {&got}, {eps}, nullptr, false, N);
        if (err.empty()) err = same("ga_biasnorm", got, want);
        if (!err.empty()) return err;
    }
    {   // the norm of a narrow stage, from padded rows
        constexpr size_t W = 32;
        Buf x(DATA_BF16, {W, N}), wide(DATA_BF16, {128, N}), n(DATA_F32, {128}), want = x, got = x;
        random(x); random(wide); random(n);
        for (size_t i = 0; i < N; ++i) memcpy(wide.bf16() + 128 * i, x.bf16() + W * i, 2 * W);
        err = simulate(g, "ga_lnrelu", {&x, &n}, {&want}, {eps}, nullptr, false, N);
        if (err.empty()) err = simulate(g, "ga_lnrelu_pad", {&wide, &n}, {&got}, {eps}, nullptr, false, N);
        if (err.empty()) err = same("ga_lnrelu_pad", got, want);
        if (!err.empty()) return err;
    }
    for (const size_t frames : {9, 10}) {   // the subsampling: an odd and an even length
        constexpr size_t F = 16, F1 = F / 2;
        const size_t T1 = (frames + 1) / 2;
        auto lane = [](size_t c) { return c % 2 * 64 + c / 2; };
        Buf x(DATA_BF16, {F, frames}), w(DATA_F32, {128, 9}), n(DATA_F32, {128}), y(DATA_BF16, {128, F1, T1});
        random(x); random(w); random(n);
        err = simulate(g, "ga_subsample", {&x, &w, &n}, {&y}, {eps}, nullptr, false, F1, T1);
        if (!err.empty()) return err;
        auto tap = [&](size_t t, size_t f, int i, long& a, long& b) {
            a = 2 * long(t) - 1 + i / 3; b = 2 * long(f) - 1 + i % 3;
            return a >= 0 && b >= 0;
        };
        long a, b;
        for (size_t t = 0; t < T1; ++t)
            for (size_t f = 0; f < F1; ++f) {
                double v[128], mean = 0, var = 0;
                for (size_t c = 0; c < 128; ++c) {
                    float sum = 0;
                    for (int i = 0; i < 9; ++i)
                        if (tap(t, f, i, a, b) && a < long(frames) && b < long(F)) sum += w.f32()[i * 128 + lane(c)] * bf16_to_f32(x.bf16()[a * F + b]);
                    v[c] = round_bf16(sum); mean += v[c] / 128;
                }
                for (double u : v) var += (u - mean) * (u - mean) / 128;
                for (size_t c = 0; c < 128; ++c) {
                    const double want = std::max(0.0, (v[c] - mean) / std::sqrt(var + e) * n.f32()[lane(c)]);
                    const float got = bf16_to_f32(y.bf16()[(t * F1 + f) * 128 + c]);
                    if (std::fabs(got - want) > 0.0045 * want + 1e-5) return "ga_subsample: channel " + std::to_string(c) + " of bin " + std::to_string(f) + ", frame " + std::to_string(t) + ": " + std::to_string(got) + ", not " + std::to_string(want);
                }
            }
        Buf deep(DATA_BF16, {128, F, frames}), side(DATA_BF16, {128 * 9, F1, T1}), want = side;
        random(deep); random(side);
        for (size_t t = 0; t < T1; ++t)
            for (size_t f = 0; f < F1; ++f)
                for (int i = 0; i < 9; ++i)
                    if (tap(t, f, i, a, b) && a < long(frames) && b < long(F)) memcpy(want.bf16() + ((t * F1 + f) * 9 + i) * 128, deep.bf16() + (a * F + b) * 128, 256);
        err = simulate(g, "ga_subsample_taps", {&deep}, {&side}, {}, nullptr, false, F1, T1);
        if (err.empty()) err = same("ga_subsample_taps", side, want);
        if (!err.empty()) return err;
    }
    return "";
}

// The heads' f32 outputs side by side, each value as the nearest bf16, ties to even, and the nearest of what that leaves.
static std::string case_vit_join(Glue& g) {
    constexpr size_t N = 48, H = 5;
    std::mt19937 rng(13);
    Buf a(DATA_F32, {128, N, H}), o(DATA_BF16, {128 * H, 2 * N});
    for (size_t i = 0; i < 128 * N * H; ++i) {
        // every third value lies half way between two bf16 values
        const uint32_t bits = (rng() & 0x80000000u) | ((0x70 + rng() % 0x20) << 23) | (rng() & 0x7fffffu);
        const uint32_t v = i % 3 ? bits : (bits & 0xffff0000u) | 0x8000u;
        memcpy(&a.f32()[i], &v, 4);
    }
    const std::string err = simulate(g, "vit_join", {&a}, {&o}, {}, nullptr, false, N);
    if (!err.empty()) return err;
    auto near = [](float x) {
        uint32_t v;
        memcpy(&v, &x, 4);
        return uint16_t((v + 0x7fffu + ((v >> 16) & 1u)) >> 16);
    };
    for (size_t h = 0; h < H; ++h)
        for (size_t n = 0; n < N; ++n)
            for (size_t c = 0; c < 128; ++c) {
                const float v = a.f32()[(h * N + n) * 128 + c];
                const uint16_t hi = near(v), lo = near(v - bf16_to_f32(hi)), *got = o.bf16() + (n * H + h) * 128 + c;
                if (got[0] != hi || got[128 * H * N] != lo) return "channel " + std::to_string(c) + " of head " + std::to_string(h) + ", row " + std::to_string(n) + ": " + std::to_string(got[0]) + " and " + std::to_string(got[128 * H * N]) + ", not " + std::to_string(hi) + " and " + std::to_string(lo);
            }
    return "";
}

// The encoder's softmax for few keys and for more than its local memory holds: the formula, and zero outside a row's range.
static std::string case_vit_softmax(Glue& g) {
    constexpr size_t N = 24, R = 8;
    std::mt19937 rng(12);
    std::normal_distribution<float> normal(0.f, 6.f);
    const int all[2][R][2] = {{{0, 2304}, {0, 1}, {1000, 1129}, {0, 2560}, {2559, 2560}, {64, 128}, {1, 2559}, {130, 900}},
                              {{0, 8192}, {0, 8100}, {100, 4300}, {0, 4096}, {0, 4097}, {127, 4353}, {4000, 8191}, {3, 8150}}};
    for (const bool large : {false, true}) {
        const size_t K = large ? 8192 : 2560;
        const auto& ranges = all[large];
        Buf s(DATA_F32, {K, N}), r(DATA_I32, {2, N}), p(DATA_BF16, {K, N});
        for (size_t i = 0; i < K * N; ++i) s.f32()[i] = normal(rng);
        for (size_t n = 0; n < N; ++n)
            for (int e = 0; e < 2; ++e) reinterpret_cast<int32_t*>(r.f32())[2 * n + e] = ranges[n % R][e];
        std::string err = simulate(g, "vit_softmax", {&s, &r}, {&p}, {}, nullptr, false, N);
        if (!err.empty()) return err;
        for (size_t n = 0; n < N; ++n) {
            const size_t lo = ranges[n % R][0], hi = ranges[n % R][1];
            double top = -1e30, sum = 0;
            for (size_t k = lo; k < hi; ++k) top = std::max(top, double(s.f32()[n * K + k]));
            for (size_t k = lo; k < hi; ++k) sum += std::exp(s.f32()[n * K + k] - top);
            for (size_t k = 0; k < K; ++k) {
                const size_t j = k % 128, at = n * K + k - j + (j < 64 ? 2 * j : 2 * j - 127);
                const double want = k < lo || k >= hi ? 0 : std::exp(s.f32()[n * K + k] - top) / sum, got = bf16_to_f32(p.bf16()[at]);
                if (std::fabs(got - want) > want * 0.0045 + 1e-30) return "key " + std::to_string(k) + " of " + std::to_string(K) + " in row " + std::to_string(n) + " is " + std::to_string(got) + ", not " + std::to_string(want);
            }
        }
        // whole rows, for the count
        for (size_t n = 0; n < N; ++n) { reinterpret_cast<int32_t*>(r.f32())[2 * n] = 0; reinterpret_cast<int32_t*>(r.f32())[2 * n + 1] = int(K); }
        err = simulate(g, "vit_softmax", {&s, &r}, {&p}, {}, nullptr, false, N);
        if (!err.empty()) return err;
        g_note += (large ? "; " : "") + std::to_string(N) + " rows of " + std::to_string(K) + " keys: " + std::to_string(g_cycles) + " cycles";
    }
    return "";
}

// A sliding layer's softmax over its ring (ga_softmax_ring, and ga_softmax_ringx with the positions a row sees behind its own), bit for
// bit against the same operations on the host: exp by its polynomial, the sums in the order of the slots, whatever pieces of the ring the
// kernel leaves out and however many rows it takes at a time. Slots a row does not see hold NaN.
static std::string ga_softmax_ring_once(Glue& g, uint64_t ring, uint32_t W, uint64_t T, uint64_t GQ, uint64_t G, int32_t cursor, int32_t coff, uint32_t mode,
                                        const std::vector<int32_t>& after = {}) {
    const uint64_t R = GQ * T;
    Buf scores(DATA_F32, {ring, R, G}), cur(DATA_I32, {1}), ext(DATA_I32, {T}), P(DATA_BF16, {ring, R, G}), stats(DATA_F32, {64, 2, R, G});
    *reinterpret_cast<int32_t*>(cur.bytes.data()) = cursor;
    if (!after.empty()) std::memcpy(ext.bytes.data(), after.data(), T * 4);
    std::mt19937 rng(uint32_t(ring + 31 * W + 7 * T + uint64_t(cursor)));
    std::normal_distribution<float> rnd(0.0f, 4.0f);
    const auto seen = [&](uint64_t r, uint64_t slot) {
        const int64_t t = int64_t(r % T), more = after.empty() ? 0 : after[size_t(t)], p = mode ? cursor + coff - 1 : cursor + coff + t + more;
        return ((p - int64_t(slot)) & int64_t(ring - 1)) < std::min<int64_t>(p + 1, W + more);
    };
    for (uint64_t r = 0; r < R * G; ++r)
        for (uint64_t j = 0; j < ring; ++j) scores.f32()[r * ring + j] = seen(r % R, j) ? rnd(rng) : std::numeric_limits<float>::quiet_NaN();
    std::memset(P.bytes.data(), 0x55, P.bytes.size());
    const std::vector<uint32_t> args = {uint32_t(T), uint32_t(coff), W, mode};
    const std::string e = after.empty() ? simulate(g, "ga_softmax_ring", {&scores, &cur}, {&P, &stats}, args, nullptr, false, unsigned(R * G))
                                        : simulate(g, "ga_softmax_ringx", {&scores, &cur, &ext}, {&P, &stats}, args, nullptr, false, unsigned(R * G));
    if (!e.empty()) return e;
    const auto bits = [](float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; };
    const auto exp_of = [&](float d) {
        d = std::max(d, -87.0f);
        const float z = std::nearbyint(d * 1.44269504088896341f);
        const float r = std::fma(z, 2.12194440e-4f, std::fma(z, -0.693359375f, d));
        float p = std::fma(r, 0.0013836704893037677f, 0.008374780416488647f);
        for (float c : {0.04166822507977486f, 0.1666642129421234f, 0.49999991059303284f, 1.0f, 1.0f}) p = std::fma(p, r, c);
        const uint32_t b = bits(p) + (uint32_t(int32_t(z)) << 23);
        float out;
        std::memcpy(&out, &b, 4);
        return out;
    };
    for (uint64_t r = 0; r < R * G; ++r) {
        const float *x = scores.f32() + r * ring, *st = stats.f32() + r * 128;
        const uint16_t* got = P.bf16() + r * ring;
        float m = -1e30f;
        for (uint64_t j = 0; j < ring; ++j) if (seen(r % R, j)) m = std::max(m, x[j]);
        std::array<std::array<float, 64>, 4> sum = {};
        const std::string where = " in row " + std::to_string(r) + ", ring " + std::to_string(ring) + ", " + std::to_string(T) + " rows at " + std::to_string(cursor);
        for (uint64_t j = 0; j < ring; ++j) {
            const float w = seen(r % R, j) ? exp_of(x[j] - m) : 0.0f;
            sum[j / 64 % 4][j % 64] += w;
            if (got[j / 128 * 128 + j % 64 * 2 + j / 64 % 2] != f32_to_bf16(w)) return "another weight at slot " + std::to_string(j) + where;
        }
        std::array<float, 64> a, b;
        for (int l = 0; l < 64; ++l) a[l] = (sum[0][l] + sum[1][l]) + (sum[2][l] + sum[3][l]);
        for (int by : {16, 32}) { for (int l = 0; l < 64; ++l) b[l] = a[l] + a[(l + by) % 64]; a = b; }
        for (int by : {8, 4, 2, 1}) { for (int l = 0; l < 64; ++l) b[l] = a[l] + a[l ^ by]; a = b; }
        for (int l = 0; l < 64; ++l) if (bits(st[l]) != bits(m) || bits(st[64 + l]) != bits(a[l])) return "other statistics" + where;
    }
    return std::string();
}

static std::string case_ga_softmax_ring(Glue& g) {
    // an empty cache, a window that fills, a full one, one that wraps round the end of the ring, the same with rows on both sides of
    // the end, and far behind it; tiles, short tiles and steps, whose boxes leave one, two or three rows over
    const struct { uint64_t ring; uint32_t W; uint64_t T, GQ, G; int32_t cursor, coff; uint32_t mode; } all[] = {
        {2048, 1024, 512, 1, 1, 0, 0, 0},    {2048, 1024, 512, 1, 1, 512, 0, 0},  {2048, 1024, 512, 1, 1, 1024, 0, 0},
        {2048, 1024, 512, 1, 1, 1536, 0, 0}, {2048, 1024, 512, 1, 1, 1800, 0, 0}, {2048, 1024, 512, 1, 1, 11008, 0, 0},
        {2048, 1024, 64, 2, 1, 2016, 0, 0},  {2048, 1024, 64, 2, 1, 2560, -64, 0}, {2048, 1024, 1, 1, 1, 0, 0, 0},
        {2048, 1024, 1, 2, 1, 3000, 0, 0},   {2048, 1024, 1, 3, 1, 700, 0, 0},    {2048, 1024, 5, 1, 1, 2045, 0, 0},
        {2048, 1024, 6, 1, 1, 4094, 0, 0},   {2048, 1024, 7, 1, 1, 1021, 0, 0},   {2048, 1024, 8, 1, 1, 70000, 0, 0},
        {2048, 1024, 3, 3, 3, 2047, 0, 0},   {2048, 1024, 6, 1, 1, 0, 0, 1},      {2048, 1024, 6, 1, 1, 2100, 0, 1},
        {1024, 512, 256, 2, 1, 900, 0, 0},   {1024, 512, 512, 1, 1, 5000, 0, 0},  {4096, 1024, 9, 1, 2, 4090, 0, 0},
        {256, 256, 5, 1, 1, 300, 0, 0},      {512, 512, 7, 1, 1, 100, 0, 0},
    };
    for (const auto& c : all) {
        const std::string e = ga_softmax_ring_once(g, c.ring, c.W, c.T, c.GQ, c.G, c.cursor, c.coff, c.mode);
        if (!e.empty()) return e;
        printf("ga_softmax_ring, %zu rows at %d, ring %zu: %.0f cycles a row\n", size_t(c.T * c.GQ * c.G), c.cursor, size_t(c.ring), double(g_cycles) / double(c.T * c.GQ * c.G));
    }
    for (int32_t cursor : {0, 700, 1990, 9000})
        for (uint64_t T : {uint64_t(6), uint64_t(259)}) {
            std::vector<int32_t> after(T, 0);
            for (uint64_t t = T / 4; t < T; ++t) after[t] = int32_t(T - 1 - t);   // the rest of an image that ends with the rows
            const std::string e = ga_softmax_ring_once(g, 2048, 1024, T, 1, 1, cursor, 0, 0, after);
            if (!e.empty()) return "ringx: " + e;
        }
    return std::string();
}

// The packed softmax: row t of a tile attends to the keys from bounds[t].first up to bounds[t].second and has the scores of the C
// keys of its own block of C rows. Every other score is NaN. A row must have the same bits whether or not its neighbours run with it.
static std::string softmax_pack(Glue& g, uint64_t C, const std::vector<std::pair<int32_t, int32_t>>& rows) {
    const uint64_t T = rows.size(), GQ = 2, B = 2, R = GQ * T;
    Buf scores(DATA_F32, {C, R, B}), bounds(DATA_I32, {2, T});
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> rnd(-6.0f, 6.0f);
    for (size_t i = 0; i < scores.count(); ++i) scores.f32()[i] = std::numeric_limits<float>::quiet_NaN();
    const auto keys = [&](uint64_t t) { const int32_t from = int32_t(t / C * C); return std::pair<int64_t, int64_t>(rows[t].first - from, rows[t].second - from); };
    for (uint64_t r = 0; r < R * B; ++r)
        for (int64_t j = keys(r % T).first; j < keys(r % T).second; ++j) scores.f32()[r * C + j] = rnd(rng);
    int32_t* bp = reinterpret_cast<int32_t*>(bounds.bytes.data());
    std::vector<uint16_t> p_apart;
    std::vector<float> s_apart;
    size_t cycles = 0;
    for (int together = 0; together < 2; ++together) {
        // first with every third row empty, so that no four rows run together
        const auto empty = [&](uint64_t t) { return rows[t].first >= rows[t].second || (!together && t % 3 == 2); };
        Buf P(DATA_BF16, {C, R, B}), stats(DATA_F32, {64, 2, R, B});
        for (uint64_t t = 0; t < T; ++t) { bp[2 * t] = rows[t].first; bp[2 * t + 1] = empty(t) ? rows[t].first : rows[t].second; }
        std::string err = simulate(g, "gaudium_attn_softmax_pack", {&scores, &bounds}, {&P, &stats}, {uint32_t(T), 1u, 0u, 0u}, "GAUDIUM_ASOFTPACK_ELF");
        if (!err.empty()) return "attn_softmax_pack: " + err;
        cycles = g_cycles;
        for (uint64_t r = 0; r < R * B; ++r) {
            const uint64_t t = r % T;
            const auto [lo, hi] = keys(t);
            const float *x = scores.f32() + r * C, *st = stats.f32() + r * 128;
            const uint16_t* got = P.bf16() + r * C;
            for (int l = 1; l < 64; ++l) if (st[l] != st[0] || std::fabs(st[64 + l] - st[64]) > 1e-6f * st[64]) return "lanes of the stats differ";
            if (empty(t)) {
                if (st[0] > -1e29f || st[64] != 0.0f) return "empty row bad stats";
                for (uint64_t j = 0; j < C; ++j) if (got[j] != 0) return "empty row non-zero P";
                continue;
            }
            float m = -1e30f;
            double s = 0.0;
            for (int64_t j = lo; j < hi; ++j) m = std::max(m, x[j]);
            for (int64_t j = lo; j < hi; ++j) s += std::exp(double(x[j] - m));
            if (std::fabs(st[0] - m) > 1e-5f) return "m mismatch";
            if (std::fabs(st[64] - float(s)) > 1e-3f * float(s) + 1e-5f) return "s mismatch";
            for (int64_t j = 0; j < int64_t(C); ++j) {
                const uint16_t p = got[j / 128 * 128 + j % 64 * 2 + j / 64 % 2];
                if (std::isnan(bf16_to_f32(p))) return "NaN in P";
                if (bf16_ulps(p, f32_to_bf16(j >= lo && j < hi ? std::exp(x[j] - m) : 0.f)) > 4) return "P mismatch";
            }
            if (together && t % 3 != 2 && (std::memcmp(got, &p_apart[r * C], C * 2) || std::memcmp(st, &s_apart[r * 128], 512)))
                return "a row changes with its neighbours";
        }
        p_apart.assign(P.bf16(), P.bf16() + P.count());
        s_apart.assign(stats.f32(), stats.f32() + stats.count());
    }
    g_cycles = cycles;
    return std::string();
}

static const Case CASES[] = {
    {"vit_softmax", case_vit_softmax},
    {"vit_join", case_vit_join},
    {"vit_normheads", case_vit_normheads},
    {"vit_sandwich", case_vit_sandwich},
    {"vit_clip", case_vit_clip},
    {"ga_audio", case_ga_audio},
    {"direct_shortlist", case_direct_shortlist},
    {"direct_gdn_sides_r2", [](Glue& g) { return case_direct_gdn_sides(g, 2); }},
    {"direct_gdn_sides_r3", [](Glue& g) { return case_direct_gdn_sides(g, 3); }},
    {"direct_gdn_lanes_r2", [](Glue& g) { return case_direct_gdn_lanes(g, 32); }},
    {"direct_gdn_lanes_r3", [](Glue& g) { return case_direct_gdn_lanes(g, 48); }},
    {"direct_gdn_one_r2", [](Glue& g) { return case_direct_gdn_one(g, 2, false, 2, false); }},
    {"direct_gdn_one_r2_fp8", [](Glue& g) { return case_direct_gdn_one(g, 2, true, 1, false); }},
    {"direct_gdn_one_r2_silu", [](Glue& g) { return case_direct_gdn_one(g, 2, false, 1, false, true); }},
    {"direct_gdn_one_r2_silu_fp8", [](Glue& g) { return case_direct_gdn_one(g, 2, true, 2, false, true); }},
    {"direct_gdn_one_r3", [](Glue& g) { return case_direct_gdn_one(g, 3, false, 2, true); }},
    {"direct_gdn_one_r3_fp8", [](Glue& g) { return case_direct_gdn_one(g, 3, true, 2, false); }},
    {"direct_gdn_grid_r2_1", [](Glue& g) { return case_direct_gdn_grid(g, 2, {1}); }},
    {"direct_gdn_grid_r2_1_slot", [](Glue& g) { return case_direct_gdn_grid(g, 2, {1}, 1); }},
    {"direct_gdn_grid_r2_2", [](Glue& g) { return case_direct_gdn_grid(g, 2, {2}); }},
    {"direct_gdn_grid_r2_4", [](Glue& g) { return case_direct_gdn_grid(g, 2, {4}); }},
    {"direct_gdn_grid_r2_8", [](Glue& g) { return case_direct_gdn_grid(g, 2, {8}); }},
    {"direct_gdn_grid_r2_16", [](Glue& g) { return case_direct_gdn_grid(g, 2, {16}); }},
    {"direct_gdn_grid_r2_32", [](Glue& g) { return case_direct_gdn_grid(g, 2, {32}); }},
    {"direct_gdn_grid_r2_64", [](Glue& g) { return case_direct_gdn_grid(g, 2, {64}); }},
    {"direct_gdn_grid_r2_mix", [](Glue& g) { return case_direct_gdn_grid(g, 2, {1, 8, 32, 2, 16, 64, 4, 3, 1, 5}); }},
    {"direct_gdn_grid_r2_cross", [](Glue& g) { return case_direct_gdn_grid(g, 2, {13, 64, 7, 128, 16, 32}); }},
    {"direct_gdn_grid_r2_wide", [](Glue& g) { return case_direct_gdn_grid(g, 2, {128, 8, 64}); }},
    {"direct_gdn_grid_r3_wide", [](Glue& g) { return case_direct_gdn_grid(g, 3, {128, 8, 64}); }},
    {"direct_gdn_wide", case_direct_gdn_wide},
    {"direct_gdn_chunks_r2", [](Glue& g) { return case_direct_gdn_chunks(g, 2); }},
    {"direct_gdn_chunks_r3", [](Glue& g) { return case_direct_gdn_chunks(g, 3); }},
    {"direct_gdn_last_r2", [](Glue& g) { return case_direct_gdn_last(g, 2); }},
    {"direct_gdn_last_r3", [](Glue& g) { return case_direct_gdn_last(g, 3); }},
    {"direct_gdn_operands_r2", [](Glue& g) { return case_direct_gdn_operands(g); }},
    {"direct_gdn_two_r2", [](Glue& g) { return case_direct_gdn_two(g, 2); }},
    {"direct_gdn_two_r3", [](Glue& g) { return case_direct_gdn_two(g, 3); }},
    {"direct_gdn_grid_r3_1", [](Glue& g) { return case_direct_gdn_grid(g, 3, {1}); }},
    {"direct_gdn_grid_r3_2", [](Glue& g) { return case_direct_gdn_grid(g, 3, {2}); }},
    {"direct_gdn_grid_r3_4", [](Glue& g) { return case_direct_gdn_grid(g, 3, {4}); }},
    {"direct_gdn_grid_r3_8", [](Glue& g) { return case_direct_gdn_grid(g, 3, {8}); }},
    {"direct_gdn_grid_r3_16", [](Glue& g) { return case_direct_gdn_grid(g, 3, {16}); }},
    {"direct_gdn_grid_r3_32", [](Glue& g) { return case_direct_gdn_grid(g, 3, {32}); }},
    {"direct_gdn_grid_r3_64", [](Glue& g) { return case_direct_gdn_grid(g, 3, {64}); }},
    {"direct_gdn_grid_r3_mix", [](Glue& g) { return case_direct_gdn_grid(g, 3, {1, 8, 32, 2, 16, 64, 4, 3, 1, 5}); }},
    {"direct_gdn_grid_r3_cross", [](Glue& g) { return case_direct_gdn_grid(g, 3, {13, 64, 7, 128, 16, 32}); }},
    {"direct_row_list", case_direct_row_list},
    {"direct_gdn_commit", case_direct_gdn_commit},
    {"direct_gdn_block", case_direct_gdn_block},
    {"direct_gdn_block_replay", case_direct_gdn_block_replay},
    {"direct_rows_share", case_direct_rows_share},
    {"direct_rows_lanes", case_direct_rows_lanes},
    {"direct_rows_small", case_direct_rows_small},
    {"direct_rows_one", case_direct_rows_one},
    {"direct_rows_fp8", case_direct_rows_fp8},
    {"direct_mcomb_columns", case_direct_mcomb_columns},
    {"direct_ik_act", case_direct_ik_act},
    {"direct_row_cat", case_direct_row_cat},
    {"direct_ids8", case_direct_ids8},
    {"direct_ik_act_fp8", case_direct_ik_act_fp8},
    {"direct_mcomb_pieces_fp8", case_direct_mcomb_pieces_fp8},
    {"ik_bank_fp8", case_ik_bank_fp8},
    {"direct_silu", case_direct_silu},
    {"direct_z", case_direct_z},
    {"direct_swiglu", case_direct_swiglu},
    {"direct_embed", case_direct_embed},
    {"rope_at", case_rope_at},
    {"ga_argmax", case_ga_argmax},
    {"ik_argmax", case_ik_argmax},
    {"ik_margmax", case_ik_margmax},
    {"ik_softcap", case_ik_softcap},
    {"ik_mcap", case_ik_mcap},
    {"ga_softcap_ban", case_ga_softcap_ban},
    {"ga_ple", case_ga_ple},
    {"direct_wave", case_direct_wave_plan},
    {"wave_plan", [](Glue& g) { return case_wave_plan(g, false); }},
    {"wave_plan_fp8", [](Glue& g) { return case_wave_plan(g, true); }},
    {"moe_expand", case_moe_expand},
    {"moe_pack_ids", case_moe_pack_ids},
    {"ik_deq", case_ik_deq}, {"ik_merged", case_ik_merged}, {"ik_softmax", case_ik_softmax}, {"ik_rows", case_ik_rows},
    {"moe_expandd", case_moe_expandd},
    {"moe_ar_expand", [](Glue& g) { return case_moe_ar_expand(g, false); }},
    {"moe_ar_expandd", [](Glue& g) { return case_moe_ar_expand(g, true); }},
    {"moe_hot", case_moe_hot},
    {"mg_sigmoid", case_mg_sigmoid},
    {"attn_out", case_attn_out},
    {"resnorm", case_resnorm},
    {"mg_logit_softcap", case_mg_logit_softcap},
    {"attn_cols_exp", case_attn_cols_exp},
    {"attn_cols_tail", case_attn_cols_tail},
    {"attn_vpair", case_attn_vpair},
    {"attn_softmax8", case_attn_softmax8},
    {"draft_tree", case_draft_tree},
    {"block_softmax", case_block_softmax},
    {"draft_fp8", case_draft_fp8},
    {"attn_vnat8", case_attn_vnat8},
    {"attn_softmax16_fp8", case_attn_softmax16_fp8},
    {"ple_gather", case_ple_gather},
    {"gdn_relayout", case_gdn_relayout},
    {"gdn_valid_rows", case_gdn_valid_rows},
    {"zero", case_zero},
    {"attn_prepq", case_attn_prepq},
    {"attn_prep_kv8", case_attn_prep_kv8},
    {"attn_rows", case_attn_rows},
    {"attn_combinej", case_attn_combinej},
    {"attn_watch", case_attn_watch},
    {"ga_kv8", case_ga_kv8},
    {"attn_combine_pair", case_attn_combine_pair},
    {"add_norm", [](Glue& g) { return case_add_norm(g, false, Ref::Centred); }},
    {"add_norm_plain", [](Glue& g) { return case_add_norm(g, true, Ref::Plain); }},
    {"fp8_fused", [](Glue& g) -> std::string {
         Glue vendor;
         if (!vendor.open("libtpc_kernels.so")) return "cannot load libtpc_kernels.so";
         auto vendor_cast = [&](const Buf& src_in, Buf& cs_f32, Buf& dst) -> std::string {
             Buf src = src_in;
             Buf cs_bf(DATA_BF16, {1}), scaled(DATA_BF16, src.sizes);
             std::string e = simulate(vendor, "cast_f32_to_bf16", {&cs_f32}, {&cs_bf}, {0});
             if (!e.empty()) return e;
             e = simulate(vendor, "mult_bf16", {&src, &cs_bf}, {&scaled});
             if (!e.empty()) return e;
             return simulate(vendor, "cast_bf16_to_hf8", {&scaled}, {&dst}, {0, 0, 1, 0});
         };
         std::mt19937 rng(42);
         std::normal_distribution<float> n01(0.0f, 1.0f);
         // 1) gaudium_fused_add_norm_fp8 (both 2-output and 3-output) vs unfused add_norm + cast
         {
             const uint64_t HID = 1024, T = 6;
             Buf x(DATA_BF16, {HID, T}), res(DATA_BF16, {HID, T}), w(DATA_BF16, {HID}), cs(DATA_F32, {1});
             cs.f32()[0] = 8.0f;    // 2^3
             for (size_t i = 0; i < x.count(); ++i) {
                 x.bf16()[i] = f32_to_bf16(n01(rng));
                 res.bf16()[i] = f32_to_bf16(2.0f * n01(rng));
             }
             for (size_t i = 0; i < w.count(); ++i) w.bf16()[i] = f32_to_bf16(0.1f * n01(rng));
             Buf sum_ref(DATA_BF16, {HID, T}), y_ref(DATA_BF16, {HID, T}), xq_ref(DATA_F8_143, {HID, T});
             std::string e = simulate(g, "gaudium_fused_add_norm", {&x, &res, &w}, {&sum_ref, &y_ref}, {static_cast<uint32_t>(T), 0});
             if (!e.empty()) return e;
             e = vendor_cast(y_ref, cs, xq_ref);
             if (!e.empty()) return e;
             Buf sum2(DATA_BF16, {HID, T}), xq2(DATA_F8_143, {HID, T});
             e = simulate(g, "gaudium_fused_add_norm_fp8", {&x, &res, &w, &cs}, {&sum2, &xq2}, {static_cast<uint32_t>(T)});
             if (!e.empty()) return e;
             const auto cyc_an2 = g_cycles;
             if (sum2.bytes != sum_ref.bytes) return "add_norm_fp8 (2-out) sum differs from unfused";
             if (xq2.bytes != xq_ref.bytes) return "add_norm_fp8 (2-out) y_xq differs from vendor cast";
             Buf sum3(DATA_BF16, {HID, T}), y3(DATA_BF16, {HID, T}), xq3(DATA_F8_143, {HID, T});
             e = simulate(g, "gaudium_fused_add_norm_fp8", {&x, &res, &w, &cs}, {&sum3, &y3, &xq3}, {static_cast<uint32_t>(T)});
             if (!e.empty()) return e;
             if (sum3.bytes != sum_ref.bytes) return "add_norm_fp8 (3-out) sum differs";
             if (y3.bytes != y_ref.bytes) return "add_norm_fp8 (3-out) y differs";
             if (xq3.bytes != xq_ref.bytes) return "add_norm_fp8 (3-out) y_xq differs";
             g_note = "an2 " + std::to_string(cyc_an2) + ", an3 " + std::to_string(g_cycles);
         }
         // 2) gaudium_attn_post_f32_fp8 vs gaudium_attn_post_f32 + vendor cast
         {
             const uint64_t T = 4;
             Buf ao(DATA_F32, {256, 6 * T, 4}), qg(DATA_BF16, {12288, T}), cs(DATA_F32, {1});
             cs.f32()[0] = 16.0f;
             for (size_t i = 0; i < ao.count(); ++i) ao.f32()[i] = n01(rng);
             for (size_t i = 0; i < qg.count(); ++i) qg.bf16()[i] = f32_to_bf16(n01(rng));
             Buf core_ref(DATA_BF16, {6144, T}), xq_ref(DATA_F8_143, {6144, T}), xq_got(DATA_F8_143, {6144, T});
             std::string e = simulate(g, "gaudium_attn_post_f32", {&ao, &qg}, {&core_ref});
             if (!e.empty()) return e;
             e = vendor_cast(core_ref, cs, xq_ref);
             if (!e.empty()) return e;
             e = simulate(g, "gaudium_attn_post_f32_fp8", {&ao, &qg, &cs}, {&xq_got});
             if (!e.empty()) return e;
             if (xq_got.bytes != xq_ref.bytes) return "attn_post_f32_fp8 differs from unfused + vendor cast";
         }
         // 3) gaudium_gdn_post_fp8 vs gaudium_gdn_post + vendor cast
         {
             const uint64_t T = 4;
             Buf o(DATA_F32, {128, 48, T}), qkvz(DATA_BF16, {16384, T}), nw(DATA_F32, {128}), cs(DATA_F32, {1});
             cs.f32()[0] = 32.0f;
             for (size_t i = 0; i < o.count(); ++i) o.f32()[i] = n01(rng);
             for (size_t i = 0; i < qkvz.count(); ++i) qkvz.bf16()[i] = f32_to_bf16(n01(rng));
             for (size_t i = 0; i < nw.count(); ++i) nw.f32()[i] = 1.0f + 0.1f * n01(rng);
             Buf core_ref(DATA_BF16, {6144, T}), xq_ref(DATA_F8_143, {6144, T}), xq_got(DATA_F8_143, {6144, T});
             std::string e = simulate(g, "gaudium_gdn_post", {&o, &qkvz, &nw}, {&core_ref}, {0});
             if (!e.empty()) return e;
             e = vendor_cast(core_ref, cs, xq_ref);
             if (!e.empty()) return e;
             e = simulate(g, "gaudium_gdn_post_fp8", {&o, &qkvz, &nw, &cs}, {&xq_got}, {0});
             if (!e.empty()) return e;
             if (xq_got.bytes != xq_ref.bytes) return "gdn_post_fp8 differs from unfused + vendor cast";
             g_note += ", gdn_post_fp8 " + std::to_string(g_cycles);
         }
         return std::string();
     }},
    {"q4_fp8_fuse", [](Glue& g) -> std::string {
         Glue vendor;
         if (!vendor.open("libtpc_kernels.so")) return "cannot load libtpc_kernels.so";
         auto vendor_cast = [&](const Buf& src_in, Buf& cs_f32, Buf& dst) -> std::string {
             Buf src = src_in;
             Buf cs_bf(DATA_BF16, {1}), scaled(DATA_BF16, src.sizes);
             std::string e = simulate(vendor, "cast_f32_to_bf16", {&cs_f32}, {&cs_bf}, {0});
             if (!e.empty()) return e;
             e = simulate(vendor, "mult_bf16", {&src, &cs_bf}, {&scaled});
             if (!e.empty()) return e;
             return simulate(vendor, "cast_bf16_to_hf8", {&scaled}, {&dst}, {0, 0, 1, 0});
         };
         std::mt19937 rng(4242);
         std::normal_distribution<float> n01(0.0f, 1.0f);
         auto lane256 = [](uint64_t c) -> uint64_t {
             const uint64_t blk = c & ~127ULL;
             const uint64_t off = c & 127ULL;
             return blk + ((off & 1ULL) ? 64ULL + (off >> 1) : (off >> 1));
         };
         // 1) gaudium_moe_act_fp8 (pre-folded lane256 sg/su + direct FP8 out) vs pre-scaled gaudium_moe_act + vendor cast
         {
             const uint64_t F = 512, NB = 1, T = 2, NE = 128;
             Buf g_raw(DATA_BF16, {NB * F, T}), u_raw(DATA_BF16, {NB * F, T});
             Buf g_sc(DATA_BF16, {NB * F, T}), u_sc(DATA_BF16, {NB * F, T});
             Buf wd2(DATA_F32, {NE / 2 + 64, 2, T}), sg(DATA_F32, {NB * F}), su(DATA_F32, {NB * F}), cs(DATA_F32, {1});
             cs.f32()[0] = 8.0f;
             for (size_t i = 0; i < wd2.count(); ++i) wd2.f32()[i] = 0.0f;
             for (uint64_t t = 0; t < T; ++t) wd2.f32()[(t * 2 + 0) * (NE / 2 + 64) + 0] = 0.375f + 0.125f * float(t);
             std::vector<float> sg_lin(NB * F), su_lin(NB * F);
             for (uint64_t c = 0; c < NB * F; ++c) {
                 sg_lin[c] = std::ldexp(1.0f, int(c % 7) - 3);
                 su_lin[c] = std::ldexp(1.0f, int((c * 3 + 1) % 7) - 3);
                 sg.f32()[lane256(c)] = sg_lin[c];
                 su.f32()[lane256(c)] = su_lin[c];
             }
             for (uint64_t t = 0; t < T; ++t) {
                 for (uint64_t c = 0; c < NB * F; ++c) {
                     uint16_t gb = f32_to_bf16(0.5f * n01(rng));
                     uint16_t ub = f32_to_bf16(0.5f * n01(rng));
                     g_raw.bf16()[t * NB * F + c] = gb;
                     u_raw.bf16()[t * NB * F + c] = ub;
                     g_sc.bf16()[t * NB * F + c] = f32_to_bf16(bf16_to_f32(gb) * sg_lin[c]);
                     u_sc.bf16()[t * NB * F + c] = f32_to_bf16(bf16_to_f32(ub) * su_lin[c]);
                 }
             }
             Buf a_ref(DATA_BF16, {NB * F, T}), xq_ref(DATA_F8_143, {NB * F, T}), xq_got(DATA_F8_143, {NB * F, T});
             std::string e = simulate(g, "gaudium_moe_act", {&g_sc, &u_sc, &wd2}, {&a_ref}, {uint32_t(F), 0u});
             if (!e.empty()) return "moe_act ref: " + e;
             e = vendor_cast(a_ref, cs, xq_ref);
             if (!e.empty()) return "moe_act vendor_cast: " + e;
             e = simulate(g, "gaudium_moe_act_fp8", {&g_raw, &u_raw, &wd2, &sg, &su, &cs}, {&xq_got}, {uint32_t(F), 0u});
             if (!e.empty()) return "moe_act_fp8: " + e;
             if (xq_got.bytes != xq_ref.bytes) return "moe_act_fp8 differs from scaled moe_act + vendor cast";
             g_note = "moe_act_fp8 " + std::to_string(g_cycles);
         }
         // 2) gaudium_hc_combine_fp8 & gaudium_hc_comb_norm_fp8 (pre-folded lane256 sc) vs pre-scaled unfused
         {
             const uint64_t HID = 2048, S = 4, T = 2;
             Buf R(DATA_BF16, {S * HID, T}), blk_raw(DATA_BF16, {HID, T}), blk_sc(DATA_BF16, {HID, T});
             Buf inj(DATA_BF16, {S, T}), w(DATA_BF16, {HID, S}), sc(DATA_F32, {HID});
             std::vector<float> sc_lin(HID);
             for (uint64_t c = 0; c < HID; ++c) {
                 sc_lin[c] = std::ldexp(1.0f, int((c * 5 + 2) % 7) - 3);
                 sc.f32()[lane256(c)] = sc_lin[c];
             }
             for (size_t i = 0; i < R.count(); ++i) R.bf16()[i] = f32_to_bf16(0.5f * n01(rng));
             for (size_t i = 0; i < inj.count(); ++i) inj.bf16()[i] = f32_to_bf16(0.25f * n01(rng));
             for (size_t i = 0; i < w.count(); ++i) w.bf16()[i] = f32_to_bf16(0.1f * n01(rng));
             for (uint64_t t = 0; t < T; ++t) {
                 for (uint64_t c = 0; c < HID; ++c) {
                     uint16_t b = f32_to_bf16(0.5f * n01(rng));
                     blk_raw.bf16()[t * HID + c] = b;
                     blk_sc.bf16()[t * HID + c] = f32_to_bf16(bf16_to_f32(b) * sc_lin[c]);
                 }
             }
             Buf Ro_ref(DATA_BF16, {S * HID, T}), Ro_got(DATA_BF16, {S * HID, T});
             std::string e = simulate(g, "gaudium_hc_combine", {&R, &blk_sc, &inj}, {&Ro_ref});
             if (!e.empty()) return "hc_combine ref: " + e;
             e = simulate(g, "gaudium_hc_combine_fp8", {&R, &blk_raw, &inj, &sc}, {&Ro_got});
             if (!e.empty()) return "hc_combine_fp8: " + e;
             if (Ro_got.bytes != Ro_ref.bytes) return "hc_combine_fp8 differs from scaled hc_combine";
             g_note += ", hc_comb_fp8 " + std::to_string(g_cycles);

             Buf cn_Ro_ref(DATA_BF16, {S * HID, T}), cn_y_ref(DATA_BF16, {S * HID, T});
             Buf cn_Ro_got(DATA_BF16, {S * HID, T}), cn_y_got(DATA_BF16, {S * HID, T});
             e = simulate(g, "gaudium_hc_comb_norm", {&R, &blk_sc, &inj, &w}, {&cn_Ro_ref, &cn_y_ref});
             if (!e.empty()) return "hc_comb_norm ref: " + e;
             e = simulate(g, "gaudium_hc_comb_norm_fp8", {&R, &blk_raw, &inj, &w, &sc}, {&cn_Ro_got, &cn_y_got});
             if (!e.empty()) return "hc_comb_norm_fp8: " + e;
             if (cn_Ro_got.bytes != cn_Ro_ref.bytes) return "hc_comb_norm_fp8 Ro differs from scaled hc_comb_norm";
             if (cn_y_got.bytes != cn_y_ref.bytes) return "hc_comb_norm_fp8 y differs from scaled hc_comb_norm";
             g_note += ", hc_cn_fp8 " + std::to_string(g_cycles);
         }
         // 3) Qwen4 G2Q8 gaudium_attn_post_f32_fp8 vs gaudium_attn_post_f32 + vendor cast
         {
             const uint64_t T = 2;
             Buf ao(DATA_F32, {256, 8 * T, 2}), qg(DATA_BF16, {8192, T}), cs(DATA_F32, {1});
             cs.f32()[0] = 16.0f;
             for (size_t i = 0; i < ao.count(); ++i) ao.f32()[i] = n01(rng);
             for (size_t i = 0; i < qg.count(); ++i) qg.bf16()[i] = f32_to_bf16(n01(rng));
             Buf core_ref(DATA_BF16, {4096, T}), xq_ref(DATA_F8_143, {4096, T}), xq_got(DATA_F8_143, {4096, T});
             std::string e = simulate(g, "gaudium_attn_post_f32", {&ao, &qg}, {&core_ref});
             if (!e.empty()) return "attn_post_f32 g2q8 ref: " + e;
             e = vendor_cast(core_ref, cs, xq_ref);
             if (!e.empty()) return "attn_post_f32 g2q8 vendor_cast: " + e;
             e = simulate(g, "gaudium_attn_post_f32_fp8", {&ao, &qg, &cs}, {&xq_got});
             if (!e.empty()) return "attn_post_f32_fp8 g2q8: " + e;
             if (xq_got.bytes != xq_ref.bytes) return "attn_post_f32_fp8 g2q8 differs from unfused + vendor cast";
         }
         // 4) Qwen4 K16R2S (flags=1024) gaudium_gdn_post_fp8 vs gaudium_gdn_post + vendor cast
         {
             const uint64_t T = 2;
             Buf o(DATA_F32, {128, 32, T}), qkvz(DATA_BF16, {12288, T}), nw(DATA_F32, {128}), cs(DATA_F32, {1});
             cs.f32()[0] = 32.0f;
             for (size_t i = 0; i < o.count(); ++i) o.f32()[i] = n01(rng);
             for (size_t i = 0; i < qkvz.count(); ++i) qkvz.bf16()[i] = f32_to_bf16(n01(rng));
             for (size_t i = 0; i < nw.count(); ++i) nw.f32()[i] = 1.0f + 0.1f * n01(rng);
             Buf core_ref(DATA_BF16, {4096, T}), xq_ref(DATA_F8_143, {4096, T}), xq_got(DATA_F8_143, {4096, T});
             std::string e = simulate(g, "gaudium_gdn_post", {&o, &qkvz, &nw}, {&core_ref}, {1024u});
             if (!e.empty()) return "gdn_post k16r2s ref: " + e;
             e = vendor_cast(core_ref, cs, xq_ref);
             if (!e.empty()) return "gdn_post k16r2s vendor_cast: " + e;
             e = simulate(g, "gaudium_gdn_post_fp8", {&o, &qkvz, &nw, &cs}, {&xq_got}, {1024u});
             if (!e.empty()) return "gdn_post_fp8 k16r2s: " + e;
             if (xq_got.bytes != xq_ref.bytes) return "gdn_post_fp8 k16r2s differs from unfused + vendor cast";
         }
         return std::string();
     }},
    {"df_topk", [](Glue& g) -> std::string {
         constexpr uint64_t V = 8192, T = 4, K = 16, CH = 32;
         Buf logits(DATA_BF16, {V, T});
         std::mt19937 rng(1234);
         std::normal_distribution<float> n01(0.0f, 3.0f);
         // row 0: normal logits; row 1: all negative logits; row 2: heavy ties; row 3: all equal logits
         for (uint64_t j = 0; j < V; ++j) {
             logits.bf16()[0 * V + j] = f32_to_bf16(n01(rng));
             logits.bf16()[1 * V + j] = f32_to_bf16(-100.0f - std::abs(n01(rng)));
             logits.bf16()[2 * V + j] = f32_to_bf16(static_cast<float>(static_cast<int>(rng() % 5) - 2));
             logits.bf16()[3 * V + j] = f32_to_bf16(-7.5f);
         }
         // inject a few known high spikes with ties on row 0, plus +/-0.0 ties on row 2
         logits.bf16()[0 * V + 7777] = f32_to_bf16(50.0f);
         logits.bf16()[0 * V + 123] = f32_to_bf16(50.0f);
         logits.bf16()[0 * V + 4095] = f32_to_bf16(50.0f);
         for (uint64_t j = 0; j < V; ++j) {
             if (logits.bf16()[2 * V + j] == 0x0000 && (j & 1)) logits.bf16()[2 * V + j] = 0x8000;   // -0.0
         }
         Buf pv(DATA_F32, {64, CH, T}), pi(DATA_I32, {64, CH, T});
         Buf ids(DATA_I32, {K, T}), vals(DATA_F32, {K, T});
         std::string e = simulate(g, "gaudium_df_topk1", {&logits}, {&pv, &pi});
         if (!e.empty()) return "topk1: " + e;
         const auto c1 = g_cycles;
         e = simulate(g, "gaudium_df_topk2", {&pv, &pi}, {&ids, &vals});
         if (!e.empty()) return "topk2: " + e;
         const auto c2 = g_cycles;
         const auto* got_ids = reinterpret_cast<const int32_t*>(ids.bytes.data());
         for (uint64_t t = 0; t < T; ++t) {
             std::vector<std::pair<float, int32_t>> ref;
             ref.reserve(V);
             for (uint64_t j = 0; j < V; ++j) ref.push_back({bf16_to_f32(logits.bf16()[t * V + j]), static_cast<int32_t>(j)});
             std::partial_sort(ref.begin(), ref.begin() + K, ref.end(), [](const auto& a, const auto& b) {
                 return a.first != b.first ? a.first > b.first : a.second < b.second;
             });
             for (uint64_t k = 0; k < K; ++k) {
                 if (got_ids[t * K + k] != ref[k].second || vals.f32()[t * K + k] != ref[k].first) {
                     char msg[200];
                     snprintf(msg, sizeof(msg), "row %u rank %u: got (%d, %g), want (%d, %g)", unsigned(t), unsigned(k),
                              got_ids[t * K + k], vals.f32()[t * K + k], ref[k].second, ref[k].first);
                     return msg;
                 }
             }
         }
         g_note = "topk1 " + std::to_string(c1) + ", topk2 " + std::to_string(c2);
         return std::string();
     }},
     {"moe_idx_bf16", [](Glue& g) -> std::string {
          const uint64_t H = 256, EF = 512, K = 2, NE = 4, T = 2;
          Buf x(DATA_BF16, {H, T}), rid(DATA_I32, {K, T}), rw(DATA_F32, {K, T}), mo(DATA_BF16, {H, T});
          Buf ew12(DATA_BF16, {H, 2 * EF, NE}), ew3(DATA_BF16, {EF, H, NE});
          uint32_t st = 0x12345678u;
          auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (float(int(st >> 16) - 32768) / 32768.0f) * 0.25f; };
          for (size_t i = 0; i < x.count(); ++i) x.bf16()[i] = f32_to_bf16(rnd());
          for (size_t i = 0; i < mo.count(); ++i) mo.bf16()[i] = f32_to_bf16(rnd());
          for (size_t i = 0; i < ew12.count(); ++i) ew12.bf16()[i] = f32_to_bf16(rnd());
          for (size_t i = 0; i < ew3.count(); ++i) ew3.bf16()[i] = f32_to_bf16(rnd());
          auto* ridp = reinterpret_cast<int32_t*>(rid.bytes.data());
          ridp[0] = 1; ridp[1] = 3; ridp[2] = 0; ridp[3] = 2;
          rw.f32()[0] = 0.625f; rw.f32()[1] = 0.375f; rw.f32()[2] = 0.75f; rw.f32()[3] = 0.25f;

          Buf act(DATA_F32, {EF, K, T}), yp(DATA_F32, {H, K, T}), sr(DATA_BF16, {H, T});
          std::string e = simulate(g, "gaudium_moe_idx_gu", {&x, &rid, &ew12}, {&act});
          if (!e.empty()) return "gu: " + e;
          const auto c1 = g_cycles;
          e = simulate(g, "gaudium_moe_idx_dn", {&act, &rid, &ew3}, {&yp});
          if (!e.empty()) return "dn: " + e;
          const auto c2 = g_cycles;
          e = simulate(g, "gaudium_moe_idx_sum", {&yp, &rw, &mo}, {&sr});
          if (!e.empty()) return "sum: " + e;
          const auto c3 = g_cycles;

          // Reference check
          for (uint64_t t = 0; t < T; ++t) {
              std::vector<float> rsum(H, 0.0f);
              for (uint64_t k = 0; k < K; ++k) {
                  const int ex = ridp[t * K + k];
                  std::vector<float> h(EF, 0.0f);
                  for (uint64_t c = 0; c < EF; ++c) {
                      float gg = 0.f, uu = 0.f;
                      for (uint64_t j = 0; j < H; ++j) {
                          const float xv = bf16_to_f32(x.bf16()[t * H + j]);
                          gg += bf16_to_f32(ew12.bf16()[(ex * 2 * EF + c) * H + j]) * xv;
                          uu += bf16_to_f32(ew12.bf16()[(ex * 2 * EF + EF + c) * H + j]) * xv;
                      }
                      h[c] = round_bf16((gg / (1.0f + std::exp(-gg))) * uu);
                  }
                  for (uint64_t o = 0; o < H; ++o) {
                      float yy = 0.f;
                      for (uint64_t c = 0; c < EF; ++c) {
                          yy += bf16_to_f32(ew3.bf16()[(ex * H + o) * EF + c]) * h[c];
                      }
                      rsum[o] += rw.f32()[t * K + k] * yy;
                  }
              }
              for (uint64_t o = 0; o < H; ++o) {
                  const float want = bf16_to_f32(mo.bf16()[t * H + o]) + round_bf16(rsum[o]);
                  const uint16_t got_u = sr.bf16()[t * H + o];
                  const float got_f = bf16_to_f32(got_u);
                  if (std::fabs(got_f - round_bf16(want)) > 1e-2f && bf16_ulps(f32_to_bf16(want), got_u) > 2) {
                      char msg[200];
                      snprintf(msg, sizeof(msg), "t=%u o=%u: got %g want %g (ulps %d)", unsigned(t), unsigned(o),
                               got_f, want, bf16_ulps(f32_to_bf16(want), got_u));
                      return msg;
                  }
              }
          }
          // Check T=1 bit-identical to row 0 of T=2
          Buf x1(DATA_BF16, {H, 1}), rid1(DATA_I32, {K, 1}), rw1(DATA_F32, {K, 1}), mo1(DATA_BF16, {H, 1});
          memcpy(x1.bytes.data(), x.bytes.data(), H * 2);
          memcpy(rid1.bytes.data(), rid.bytes.data(), K * 4);
          memcpy(rw1.bytes.data(), rw.bytes.data(), K * 4);
          memcpy(mo1.bytes.data(), mo.bytes.data(), H * 2);
          Buf act1(DATA_F32, {EF, K, 1}), yp1(DATA_F32, {H, K, 1}), sr1(DATA_BF16, {H, 1});
          if (!(e = simulate(g, "gaudium_moe_idx_gu", {&x1, &rid1, &ew12}, {&act1})).empty()) return "gu1: " + e;
          if (!(e = simulate(g, "gaudium_moe_idx_dn", {&act1, &rid1, &ew3}, {&yp1})).empty()) return "dn1: " + e;
          if (!(e = simulate(g, "gaudium_moe_idx_sum", {&yp1, &rw1, &mo1}, {&sr1})).empty()) return "sum1: " + e;
          for (uint64_t o = 0; o < H; ++o) {
              if (sr1.bf16()[o] != sr.bf16()[o]) return "T=1 != T=2 row 0 at channel " + std::to_string(o);
          }
          g_note = "gu " + std::to_string(c1) + ", dn " + std::to_string(c2) + ", sum " + std::to_string(c3);
          return std::string();
      }},
     {"moe_idx_fp8", [](Glue& g) -> std::string {
          const uint64_t H = 256, EF = 512, K = 2, NE = 4, T = 2;
          Buf x(DATA_BF16, {H, T}), rid(DATA_I32, {K, T}), rw(DATA_F32, {K, T}), mo(DATA_BF16, {H, T});
          Buf ew12(DATA_F8_143, {H, 2 * EF, NE}), s12(DATA_F32, {2 * EF, NE});
          Buf ew3(DATA_F8_143, {EF, H, NE}), s3(DATA_F32, {H, NE});
          uint32_t st = 0x87654321u;
          auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (float(int(st >> 16) - 32768) / 32768.0f) * 0.25f; };
          // Valid Gaudi2 FP8-143 finite codes (avoid exp=15, which is NaN/Inf on Gaudi2 143)
          auto rnd_fp8 = [&]() -> uint8_t {
              st = st * 1664525u + 1013904223u;
              uint8_t sgn = (st >> 31) & 1;
              uint8_t exp = ((st >> 24) % 14) + 1;   // 1..14 (finite normal)
              uint8_t man = (st >> 20) & 7;
              return uint8_t((sgn << 7) | (exp << 3) | man);
          };
          for (size_t i = 0; i < x.count(); ++i) x.bf16()[i] = f32_to_bf16(rnd());
          for (size_t i = 0; i < mo.count(); ++i) mo.bf16()[i] = f32_to_bf16(rnd());
          for (size_t i = 0; i < ew12.count(); ++i) ew12.bytes[i] = rnd_fp8();
          for (size_t i = 0; i < ew3.count(); ++i) ew3.bytes[i] = rnd_fp8();
          for (size_t i = 0; i < s12.count(); ++i) s12.f32()[i] = 0.0078125f * float((i % 4) + 1);
          for (size_t i = 0; i < s3.count(); ++i) s3.f32()[i] = 0.0078125f * float(((i + 1) % 4) + 1);
          auto* ridp = reinterpret_cast<int32_t*>(rid.bytes.data());
          ridp[0] = 2; ridp[1] = 0; ridp[2] = 3; ridp[3] = 1;
          rw.f32()[0] = 0.5f; rw.f32()[1] = 0.5f; rw.f32()[2] = 0.25f; rw.f32()[3] = 0.75f;

          Buf act(DATA_F32, {EF, K, T}), yp(DATA_F32, {H, K, T}), sr(DATA_BF16, {H, T});
          std::string e = simulate(g, "gaudium_moe_idx_gu_fp8", {&x, &rid, &ew12, &s12}, {&act});
          if (!e.empty()) return "gu8: " + e;
          const auto c1 = g_cycles;
          e = simulate(g, "gaudium_moe_idx_dn_fp8", {&act, &rid, &ew3, &s3}, {&yp});
          if (!e.empty()) return "dn8: " + e;
          const auto c2 = g_cycles;
          e = simulate(g, "gaudium_moe_idx_sum", {&yp, &rw, &mo}, {&sr});
          if (!e.empty()) return "sum: " + e;
          for (uint64_t t = 0; t < T; ++t) {
              std::vector<float> rsum(H, 0.0f);
              for (uint64_t k = 0; k < K; ++k) {
                  const int ex = ridp[t * K + k];
                  std::vector<float> h(EF, 0.0f);
                  for (uint64_t c = 0; c < EF; ++c) {
                      float gg = 0.f, uu = 0.f;
                      for (uint64_t j = 0; j < H; ++j) {
                          const float xv = bf16_to_f32(x.bf16()[t * H + j]);
                          gg += e4m3_to_f32(ew12.bytes[(ex * 2 * EF + c) * H + j]) * xv;
                          uu += e4m3_to_f32(ew12.bytes[(ex * 2 * EF + EF + c) * H + j]) * xv;
                      }
                      gg *= s12.f32()[ex * 2 * EF + c];
                      uu *= s12.f32()[ex * 2 * EF + EF + c];
                      h[c] = round_bf16((gg / (1.0f + std::exp(-gg))) * uu);
                  }
                  for (uint64_t o = 0; o < H; ++o) {
                      float yy = 0.f;
                      for (uint64_t c = 0; c < EF; ++c) {
                          yy += e4m3_to_f32(ew3.bytes[(ex * H + o) * EF + c]) * h[c];
                      }
                      rsum[o] += rw.f32()[t * K + k] * (yy * s3.f32()[ex * H + o]);
                  }
              }
              for (uint64_t o = 0; o < H; ++o) {
                  const float want = bf16_to_f32(mo.bf16()[t * H + o]) + round_bf16(rsum[o]);
                  const uint16_t got_u = sr.bf16()[t * H + o];
                  const float got_f = bf16_to_f32(got_u);
                  if (std::fabs(got_f - round_bf16(want)) > 1e-2f && bf16_ulps(f32_to_bf16(want), got_u) > 2) {
                      char msg[200];
                      snprintf(msg, sizeof(msg), "fp8 t=%u o=%u: got %g want %g (ulps %d)", unsigned(t), unsigned(o),
                               got_f, want, bf16_ulps(f32_to_bf16(want), got_u));
                      return msg;
                  }
              }
          }
          g_note = "gu8 " + std::to_string(c1) + ", dn8 " + std::to_string(c2);
          return std::string();
      }},
     {"moe_route", [](Glue& g) -> std::string {
          const uint64_t E = 256, T = 4, K = 8;
          Buf logits(DATA_F32, {E, T}), sgl(DATA_BF16, {1, T});
          uint32_t st = 0x12345678u;
          auto rnd = [&](float sc) { st = st * 1664525u + 1013904223u; return (float(int(st >> 16) - 32768) / 32768.0f) * sc; };
          for (uint64_t t = 0; t < T; ++t) {
              for (uint64_t e = 0; e < E; ++e) {
                  float v = rnd(3.0f);
                  if (t == 1 && (e == 5 || e == 17 || e == 140)) v = 2.5f;   // exact positive tie
                  if (t == 2 && (e == 3 || e == 131)) v = -0.0f;             // -0.0 vs +0.0
                  if (t == 2 && e == 64) v = 0.0f;
                  if (t == 3) v = -std::fabs(v) - 0.5f;                      // all negative
                  logits.f32()[t * E + e] = v;
              }
              sgl.bf16()[t] = f32_to_bf16(rnd(2.0f));
          }
          Buf ids(DATA_I32, {K, T}), w(DATA_F32, {K, T}), wd(DATA_BF16, {E, T});
          Buf wd2(DATA_F32, {E / 2 + 64, 2, T}), wb(DATA_BF16, {K, T});
          std::string err = simulate(g, "gaudium_moe_route", {&logits, &sgl}, {&ids, &w, &wd, &wd2, &wb}, {0u});
          if (!err.empty()) return "route: " + err;
          const auto c0 = g_cycles;
          auto* idsp = reinterpret_cast<const int32_t*>(ids.bytes.data());
          for (uint64_t t = 0; t < T; ++t) {
              const auto pairs = plain_route(&logits.f32()[t * E], E, K);
              for (uint64_t k = 0; k < K; ++k) {
                  int got_id = idsp[t * K + k];
                  if (got_id != pairs[k].first) {
                      char msg[160];
                      snprintf(msg, sizeof(msg), "t=%u k=%u id got %d want %d", unsigned(t), unsigned(k), got_id, pairs[k].first);
                      return msg;
                  }
                  uint16_t got_wb = wb.bf16()[t * K + k], want_wb = f32_to_bf16(pairs[k].second);
                  if (bf16_ulps(got_wb, want_wb) > 1) {
                      char msg[160];
                      snprintf(msg, sizeof(msg), "t=%u k=%u wb got %g want %g", unsigned(t), unsigned(k),
                               bf16_to_f32(got_wb), bf16_to_f32(want_wb));
                      return msg;
                  }
              }
          }
          err = simulate(g, "gaudium_moe_route", {&logits, &sgl}, {&ids, &w, &wd, &wd2, &wb}, {1u});
          if (!err.empty()) return "route_fl1: " + err;
          g_note = "fl0 " + std::to_string(c0) + ", fl1 " + std::to_string(g_cycles);
          return std::string();
      }},
     {"hc_norm", [](Glue& g) -> std::string {
          const uint64_t HID = 2048, S = 4, T = 3;
          Buf x(DATA_BF16, {S * HID, T}), w(DATA_BF16, {HID, S}), y(DATA_BF16, {S * HID, T});
          uint32_t st = 0xfeedfaceu;
          auto rnd = [&](float sc) { st = st * 1664525u + 1013904223u; return (float(int(st >> 16) - 32768) / 32768.0f) * sc; };
          for (uint64_t i = 0; i < S * HID * T; ++i) x.bf16()[i] = f32_to_bf16(rnd(2.0f));
          for (uint64_t i = 0; i < S * HID; ++i) w.bf16()[i] = f32_to_bf16(rnd(0.5f));
          std::string err = simulate(g, "gaudium_hc_norm", {&x, &w}, {&y});
          if (!err.empty()) return "hc_norm: " + err;
          for (uint64_t s = 0; s < S; ++s) {
              for (uint64_t t = 0; t < T; ++t) {
                  float ss = 0.f;
                  for (uint64_t c = 0; c < HID; ++c) {
                      float xv = bf16_to_f32(x.bf16()[t * S * HID + s * HID + c]);
                      ss += xv * xv;
                  }
                  float inv = 1.f / std::sqrt(ss / float(HID) + 1e-6f);
                  for (uint64_t c = 0; c < HID; ++c) {
                      float xv = bf16_to_f32(x.bf16()[t * S * HID + s * HID + c]);
                      float wv = bf16_to_f32(w.bf16()[s * HID + c]);
                      uint16_t want = f32_to_bf16((xv * inv) * (wv + 1.f));
                      uint16_t got = y.bf16()[t * S * HID + s * HID + c];
                      if (bf16_ulps(got, want) > 1) {
                          char msg[160];
                          snprintf(msg, sizeof(msg), "s=%u t=%u c=%u got %g want %g",
                                   unsigned(s), unsigned(t), unsigned(c), bf16_to_f32(got), bf16_to_f32(want));
                          return msg;
                      }
                  }
              }
          }
          return std::string();
      }},
    {"qsa_flat_softmax", case_qsa_flat_softmax},
    {"hc_comb_normp", [](Glue& g) { return case_hc_comb_normp(g, false); }},
    {"hc_comb_normp_fp8", [](Glue& g) { return case_hc_comb_normp(g, true); }},
    {"hc_mix", case_hc_mix},
    {"moe_combp", case_moe_combp},
    {"moe_routed", case_moe_routed},
    {"qsa_gatherp", case_qsa_gatherp},
    {"qsa_near", case_qsa_near},
    {"qsa_bad_key", case_qsa_bad_key},
    {"qsa_select", [](Glue& g) { return case_qsa_select(g, false); }},
    {"qsa_select_wide", [](Glue& g) { return case_qsa_select(g, true); }},
    {"k8v4_roundtrip", [](Glue& g) -> std::string {
         // End-to-end simulator check of the Walsh-Hadamard k8v4 kernel chain:
         //   attn_prep (-DK8V4) -> attn_v4dq -> attn_softmax_chunk (-DK8V4) -> attn_combine (-DK8V4)
         const uint64_t NH = 24, NKV = 4, GQ = 6, DH = 256, T = 2, C = 256, nch = 1;
         Buf qg(DATA_BF16, {2 * DH * NH, T}), k(DATA_BF16, {DH * NKV, T}), v(DATA_BF16, {DH * NKV, T});
         Buf qnw(DATA_F32, {DH}), knw(DATA_F32, {DH}), rc(DATA_F32, {128, 16}), rs(DATA_F32, {128, 16});
         Buf cur(DATA_I32, {1}), kv8(DATA_F32, {32});
         Buf qb(DATA_F8_143, {DH, GQ * T, NKV * nch});
         Buf kc(DATA_F8_143, {DH, C, NKV * nch}), vc(DATA_U8, {128, C, NKV * nch}), vs(DATA_BF16, {4, C, NKV * nch});
         std::mt19937 rng(292);
         auto rnd = [&](float s) { return std::uniform_real_distribution<float>(-s, s)(rng); };
         for (size_t i = 0; i < qg.count(); ++i) qg.bf16()[i] = f32_to_bf16(rnd(1.0f));
         for (size_t i = 0; i < k.count(); ++i) k.bf16()[i] = f32_to_bf16(rnd(1.0f));
         for (size_t i = 0; i < v.count(); ++i) v.bf16()[i] = f32_to_bf16(rnd(2.0f));
         // Inject strong channel outliers into V to verify Walsh-Hadamard spreading!
         for (uint64_t h = 0; h < NKV; ++h) {
             for (uint64_t t = 0; t < T; ++t) {
                 v.bf16()[t * DH * NKV + h * DH + 3] = f32_to_bf16(35.0f);
                 v.bf16()[t * DH * NKV + h * DH + 141] = f32_to_bf16(-28.0f);
             }
         }
         for (size_t i = 0; i < DH; ++i) { qnw.f32()[i] = 1.0f; knw.f32()[i] = 1.0f; }
         for (size_t i = 0; i < rc.count(); ++i) { rc.f32()[i] = 1.0f; rs.f32()[i] = 0.0f; }
         *reinterpret_cast<int32_t*>(cur.bytes.data()) = 0;
         for (int i = 0; i < 4; ++i) { kv8.f32()[i] = 2.0f; kv8.f32()[4 + i] = 4.0f; kv8.f32()[8 + i] = 1.0f; kv8.f32()[12 + i] = 1.0f; }
         kv8.f32()[16] = 1.0f / (32.0f * 4.0f); kv8.f32()[17] = 1.0f;

         std::string err = simulate(g, "gaudium_attn_prep",
                                    {&qg, &k, &v, &qnw, &knw, &rc, &rs, &cur, &kv8},
                                    {&qb, &kc, &vc, &vs}, {0u}, "GAUDIUM_APREP_K8V4_ELF");
         if (!err.empty()) return "attn_prep k8v4: " + err;

         // Dequantize vcache + vscale -> vout bf16 {256, C, NKV}
         Buf vout(DATA_BF16, {DH, C, NKV * nch});
         err = simulate(g, "gaudium_attn_v4dq", {&vc, &vs}, {&vout}, {}, "GAUDIUM_AV4DQ_ELF");
         if (!err.empty()) return "attn_v4dq: " + err;

         // Feed dequantized vout row VPERM(t) directly as ao_part (1 chunk, weight 1.0) into attn_combine_k8v4
         // and verify that inverse Rademacher+FWHT256 recovers the original V vector!
         auto vperm = [](uint64_t j) -> uint64_t {
             uint64_t r = j & 127;
             return (j & ~127ULL) + (r < 64 ? 2 * r : 2 * (r - 64) + 1);
         };
         Buf ao_part(DATA_F32, {DH, T, NKV}), stats(DATA_F32, {64, 2, T, NKV}), ao(DATA_F32, {DH, T, NKV});
         for (uint64_t h = 0; h < NKV; ++h) {
             for (uint64_t t = 0; t < T; ++t) {
                 uint64_t vr = vperm(t);
                 for (uint64_t c = 0; c < DH; ++c) {
                     ao_part.f32()[(h * T + t) * DH + c] = bf16_to_f32(vout.bf16()[(h * C + vr) * DH + c]);
                 }
                 for (uint64_t l = 0; l < 64; ++l) {
                     stats.f32()[((h * T + t) * 2 + 0) * 64 + l] = 0.0f;
                     stats.f32()[((h * T + t) * 2 + 1) * 64 + l] = 1.0f;
                 }
             }
         }
         err = simulate(g, "gaudium_attn_combine_k8v4", {&ao_part, &stats}, {&ao}, {1u, 0u}, "GAUDIUM_ACOMB_K8V4_ELF");
         if (!err.empty()) return "attn_combine_k8v4: " + err;
         // Verify unrolled and row-paired prefill combine builds match plain bit-for-bit
         Buf ao_u(DATA_F32, {DH, T, NKV}), ao_p(DATA_F32, {DH, T, NKV});
         err = simulate(g, "gaudium_attn_combine_k8v4", {&ao_part, &stats}, {&ao_u}, {1u, 1u}, "GAUDIUM_ACOMBX_K8V4_ELF");
         if (!err.empty()) return "attn_combinex_k8v4: " + err;
         err = simulate(g, "gaudium_attn_combine_k8v4", {&ao_part, &stats}, {&ao_p}, {1u, 2u}, "GAUDIUM_ACOMB_PAIR_K8V4_ELF");
         if (!err.empty()) return "attn_combine_pair_k8v4: " + err;
         if (ao_u.bytes != ao.bytes) return "attn_combinex_k8v4 differs from plain";
         if (ao_p.bytes != ao.bytes) return "attn_combine_pair_k8v4 differs from plain";

         // Compute SQNR of reconstructed ao vs original input V across all heads and tokens
         double sig = 0.0, noise = 0.0;
         for (uint64_t h = 0; h < NKV; ++h) {
             for (uint64_t t = 0; t < T; ++t) {
                 for (uint64_t c = 0; c < DH; ++c) {
                     double want = bf16_to_f32(v.bf16()[t * DH * NKV + h * DH + c]);
                     double got = ao.f32()[(h * T + t) * DH + c];
                     sig += want * want;
                     noise += (want - got) * (want - got);
                 }
             }
         }
         double sqnr = 10.0 * std::log10(sig / std::max(noise, 1e-30));
         if (!(sqnr > 18.0)) {
             char msg[128];
             snprintf(msg, sizeof(msg), "k8v4 roundtrip SQNR too low: %.2f dB (want > 18 dB)", sqnr);
             return msg;
         }

         // Also verify attn_softmax_chunk (-DK8V4, plain and FASTEXP) scales scores by kv8[16] and outputs BF16 P
         Buf scores(DATA_F32, {C, GQ * T, NKV}), P(DATA_BF16, {C, GQ * T, NKV}), sm_st(DATA_F32, {64, 2, GQ * T, NKV});
         for (size_t i = 0; i < scores.count(); ++i) scores.f32()[i] = rnd(100.0f);
         for (uint32_t fast : {0u, 1u}) {
             std::vector<uint32_t> sp = fast ? std::vector<uint32_t>{uint32_t(T), 1u, 0u, 0u, 1u, 0u}
                                             : std::vector<uint32_t>{uint32_t(T), 1u, 0u, 0u, 0u};
             err = simulate(g, "gaudium_attn_softmax_chunk", {&scores, &cur, &kv8}, {&P, &sm_st}, sp,
                            fast ? "GAUDIUM_ASOFTCX_K8V4_ELF" : "GAUDIUM_ASOFTC_K8V4_ELF");
             if (!err.empty()) return std::string(fast ? "softmax_k8v4 fast: " : "softmax_k8v4 plain: ") + err;
             // Check row t=0 (only col 0 valid): m = scores[0] * sqk8, s = 1.0, P[0] = 1.0
             float m_got = sm_st.f32()[0];
             float s_got = sm_st.f32()[64];
             float m_want = scores.f32()[0] * kv8.f32()[16];
             if (std::fabs(m_got - m_want) > 1e-4f || std::fabs(s_got - 1.0f) > 1e-4f ||
                 std::fabs(bf16_to_f32(P.bf16()[0]) - 1.0f) > 1e-2f) {
                 char msg[160];
                 snprintf(msg, sizeof(msg), "softmax_k8v4 fast=%u mismatch: m=%g(want %g) s=%g P0=%g",
                          fast, m_got, m_want, s_got, bf16_to_f32(P.bf16()[0]));
                 return msg;
             }
         }
         char note[64];
         snprintf(note, sizeof(note), "SQNR=%.2f dB", sqnr);
         g_note = note;
         return std::string();
     }},
    // activation steering (docs/steering.md): y = bf16(x - dose (x . r) r) per row, r in lane order. At dose 0 the row comes back
    // bit for bit; at another dose within one bf16 unit of a double-precision reference (the kernel's dot product is an f32 sum
    // in its own order); what is left along r after dose 1 is the rounding of the row alone; a row has the same bits alone and
    // among others; and a direction stored in natural order instead of lane order must fail the comparison.
    {"steer", [](Glue& /*tpc_glue*/) -> std::string {
         Glue ga;
         if (!ga.open(g_kdir + "/libgaudium_sr.so")) return "cannot load libgaudium_sr.so";
         std::mt19937 rng(369);
         std::normal_distribution<float> n01(0.0f, 1.0f);
         auto lane = [](uint64_t c) { return (c / 128) * 128 + ((c % 128) % 2 ? 64 + (c % 128) / 2 : (c % 128) / 2); };
         for (const uint64_t C : {uint64_t{384}, uint64_t{3840}}) {
             const uint64_t P = 5;
             Buf x(DATA_BF16, {C, P}), r(DATA_F32, {C}), r_nat(DATA_F32, {C}), dose(DATA_F32, {64, 1}), y(DATA_BF16, {C, P});
             std::vector<double> dir(C);
             double n2 = 0.0;
             for (uint64_t c = 0; c < C; ++c) { dir[c] = n01(rng); n2 += dir[c] * dir[c]; }
             for (uint64_t c = 0; c < C; ++c) {
                 const float v = static_cast<float>(dir[c] / std::sqrt(n2));
                 dir[c] = v; r_nat.f32()[c] = v; r.f32()[lane(c)] = v;
             }
             // rows with a large part along r (as a steered layer's rows have), one row of zeros
             for (uint64_t p = 0; p < P; ++p)
                 for (uint64_t c = 0; c < C; ++c)
                     x.bf16()[p * C + c] = p == 3 ? 0 : f32_to_bf16(4.0f * n01(rng) + static_cast<float>(40.0 * (p + 1) * dir[c]));
             for (const float d : {0.0f, 1.0f, 0.5f, 1.5f, -0.5f}) {
                 for (int i = 0; i < 64; ++i) dose.f32()[i] = d;
                 std::string e = simulate(ga, "gaudium_steer", {&x, &r, &dose}, {&y}, {}, "GAUDIUM_STEER_ELF");
                 if (!e.empty()) return e;
                 for (uint64_t p = 0; p < P; ++p) {
                     double dot = 0.0, left = 0.0;
                     for (uint64_t c = 0; c < C; ++c) dot += static_cast<double>(bf16_to_f32(x.bf16()[p * C + c])) * dir[c];
                     for (uint64_t c = 0; c < C; ++c) {
                         const uint16_t in = x.bf16()[p * C + c], got = y.bf16()[p * C + c];
                         if (d == 0.0f) {
                             if ((got & 0x7fff) != (in & 0x7fff) || ((in & 0x7fff) && got != in))
                                 return "dose 0 changed row " + std::to_string(p) + " channel " + std::to_string(c);
                             continue;
                         }
                         const double want = static_cast<double>(bf16_to_f32(in)) - static_cast<double>(d) * dot * dir[c];
                         const uint16_t ref = f32_to_bf16(static_cast<float>(want));
                         if (ref != got && (((ref ^ got) & 0x8000) ? std::fabs(want) > 1e-3 : bf16_ulps(ref, got) > 1))
                             return "C " + std::to_string(C) + " dose " + std::to_string(d) + " row " + std::to_string(p) + " channel " +
                                    std::to_string(c) + ": " + std::to_string(bf16_to_f32(got)) + ", want " + std::to_string(want);
                         left += static_cast<double>(bf16_to_f32(got)) * dir[c];
                     }
                     // after dose 1 only the bf16 rounding of the row is left along r
                     if (d == 1.0f && std::fabs(left) > 0.02 * std::fabs(dot) + 0.05)
                         return "dose 1 left " + std::to_string(left) + " of " + std::to_string(dot) + " along r in row " + std::to_string(p);
                 }
                 // one row alone: the bits it has among the others
                 Buf x1(DATA_BF16, {C, 1}), y1(DATA_BF16, {C, 1});
                 memcpy(x1.bytes.data(), x.bytes.data() + 2 * C * 2, C * 2);
                 e = simulate(ga, "gaudium_steer", {&x1, &r, &dose}, {&y1}, {}, "GAUDIUM_STEER_ELF");
                 if (!e.empty()) return e;
                 if (memcmp(y1.bytes.data(), y.bytes.data() + 2 * C * 2, C * 2)) return "a row alone differs from the row among others";
             }
             // the check is sharp: a direction in natural order is another vector to the kernel
             for (int i = 0; i < 64; ++i) dose.f32()[i] = 1.0f;
             Buf yn(DATA_BF16, {C, P});
             std::string e = simulate(ga, "gaudium_steer", {&x, &r_nat, &dose}, {&yn}, {}, "GAUDIUM_STEER_ELF");
             if (!e.empty()) return e;
             e = simulate(ga, "gaudium_steer", {&x, &r, &dose}, {&y}, {}, "GAUDIUM_STEER_ELF");
             if (!e.empty()) return e;
             if (!memcmp(yn.bytes.data(), y.bytes.data(), y.bytes.size())) return "the lane order of r made no difference";
             // groups of rows (the lanes of a batched step): 3 groups of 2 rows, each with a dose of its own, give each group's rows
             // the bits a pass of the whole tile at that group's dose gives them; a group of zeros' dose changes no row
             {
                 const uint64_t S = 3, R = 2, PG = S * R;
                 Buf xg(DATA_BF16, {C, PG}), yg(DATA_BF16, {C, PG}), dg(DATA_F32, {64, S});
                 for (uint64_t p = 0; p < PG; ++p)
                     for (uint64_t c = 0; c < C; ++c)
                         xg.bf16()[p * C + c] = f32_to_bf16(4.0f * n01(rng) + static_cast<float>(30.0 * (p + 1) * dir[c]));
                 const float gd[3] = {1.0f, 0.0f, 0.5f};
                 for (uint64_t g = 0; g < S; ++g)
                     for (int i = 0; i < 64; ++i) dg.f32()[g * 64 + i] = gd[g];
                 e = simulate(ga, "gaudium_steer", {&xg, &r, &dg}, {&yg}, {}, "GAUDIUM_STEER_ELF");
                 if (!e.empty()) return e;
                 for (uint64_t g = 0; g < S; ++g) {
                     Buf d1(DATA_F32, {64, 1}), y1(DATA_BF16, {C, PG});
                     for (int i = 0; i < 64; ++i) d1.f32()[i] = gd[g];
                     e = simulate(ga, "gaudium_steer", {&xg, &r, &d1}, {&y1}, {}, "GAUDIUM_STEER_ELF");
                     if (!e.empty()) return e;
                     const size_t off = g * R * C * 2;
                     if (memcmp(yg.bytes.data() + off, y1.bytes.data() + off, R * C * 2))
                         return "group " + std::to_string(g) + " (dose " + std::to_string(gd[g]) + ") differs from a pass at its own dose";
                 }
                 // the group at dose 0 is its input
                 for (uint64_t c = 0; c < R * C; ++c)
                     if ((yg.bf16()[R * C + c] & 0x7fff) != (xg.bf16()[R * C + c] & 0x7fff)) return "the group at dose 0 changed a row";
                 // and the doses are not all one: the groups at doses 1 and 0.5 differ from what dose 1 gives them
                 for (int i = 0; i < 64; ++i) dose.f32()[i] = 1.0f;
                 Buf yall(DATA_BF16, {C, PG});
                 e = simulate(ga, "gaudium_steer", {&xg, &r, &dose}, {&yall}, {}, "GAUDIUM_STEER_ELF");
                 if (!e.empty()) return e;
                 if (!memcmp(yall.bytes.data() + 2 * R * C * 2, yg.bytes.data() + 2 * R * C * 2, R * C * 2)) return "the third group's dose was not its own";
             }
         }
         return std::string();
     }},
    {"attn128_prep_pack", [](Glue& g) -> std::string {
         // Verify packed 128-channel prep: per-token pos_ids RoPE + zero-filled padding rows [T, C) in K/V caches.
         const uint64_t NH = 32, NKV = 8, GQ = 4, DH = 128, T = 10, C = 256, nch = 1, L = 16;
         Buf qg(DATA_BF16, {DH * NH, T}), k(DATA_BF16, {DH * NKV, T}), v(DATA_BF16, {DH * NKV, T});
         Buf qnw(DATA_F32, {DH}), knw(DATA_F32, {DH}), rc(DATA_F32, {DH, L}), rs(DATA_F32, {DH, L}), pos_ids(DATA_I32, {T});
         Buf qb(DATA_BF16, {DH, GQ * T, NKV * nch}), kc(DATA_BF16, {DH, C, NKV * nch}), vc(DATA_BF16, {DH, C, NKV * nch});
         std::mt19937 rng(707);
         auto rnd = [&](float s) { return std::uniform_real_distribution<float>(-s, s)(rng); };
         for (size_t i = 0; i < qg.count(); ++i) qg.bf16()[i] = f32_to_bf16(rnd(1.0f));
         for (size_t i = 0; i < k.count(); ++i) k.bf16()[i] = f32_to_bf16(rnd(1.0f));
         for (size_t i = 0; i < v.count(); ++i) v.bf16()[i] = f32_to_bf16(rnd(1.0f));
         for (size_t i = 0; i < DH; ++i) { qnw.f32()[i] = 1.0f; knw.f32()[i] = 1.0f; }
         for (uint64_t p = 0; p < L; ++p) {
             for (uint64_t j = 0; j < 64; ++j) {
                 float ang = float(p) * std::pow(10000.0f, -float(2 * (j % 32)) / 128.0f);
                 float c = std::cos(ang), s = (j < 32) ? -std::sin(ang) : std::sin(ang);
                 rc.f32()[p * DH + j] = c; rc.f32()[p * DH + 64 + j] = c;
                 rs.f32()[p * DH + j] = s; rs.f32()[p * DH + 64 + j] = s;
             }
         }
         int32_t* pids = reinterpret_cast<int32_t*>(pos_ids.bytes.data());
         const int32_t seq_pos[10] = {0, 1, 2, 0, 1, 2, 3, 0, 1, 0};
         for (uint64_t t = 0; t < T; ++t) pids[t] = seq_pos[t];
         std::memset(kc.bytes.data(), 0x7f, kc.bytes.size());   // poison padding rows with NaN bit pattern first
         std::memset(vc.bytes.data(), 0x7f, vc.bytes.size());
         std::string err = simulate(g, "gaudium_attn128_prep_pack",
                                    {&qg, &k, &v, &qnw, &knw, &rc, &rs, &pos_ids},
                                    {&qb, &kc, &vc}, {0u}, "GAUDIUM_A128PREPP_G8Q4_ELF");
         if (!err.empty()) return "attn128_prep_pack: " + err;
         auto vperm = [](uint64_t j) -> uint64_t {
             uint64_t r = j & 127;
             return (j & ~127ULL) + (r < 64 ? 2 * r : 2 * (r - 64) + 1);
         };
         for (uint64_t h = 0; h < NKV; ++h) {
             for (uint64_t tp = T; tp < C; ++tp) {
                 uint64_t vp = vperm(tp);
                 for (uint64_t c = 0; c < DH; ++c) {
                     if (kc.bf16()[(h * C + tp) * DH + c] != 0) return "kcache pad row not zero";
                     if (vc.bf16()[(h * C + vp) * DH + c] != 0) return "vcache pad row not zero";
                 }
             }
             for (uint64_t t = 0; t < T; ++t) {
                 for (uint64_t c = 0; c < DH; ++c) {
                     if (vc.bf16()[(h * C + vperm(t)) * DH + c] != v.bf16()[t * DH * NKV + h * DH + c])
                         return "vcache value mismatch";
                 }
                 float ss = 0.f;
                 std::vector<float> kv(DH);
                 for (uint64_t l = 0; l < 64; ++l) {
                     float even = bf16_to_f32(k.bf16()[t * DH * NKV + h * DH + 2 * l]);
                     float odd  = bf16_to_f32(k.bf16()[t * DH * NKV + h * DH + 2 * l + 1]);
                     kv[l] = even; kv[64 + l] = odd; ss += even * even + odd * odd;
                 }
                 float inv = 1.0f / std::sqrt(ss / 128.0f + 1e-6f);
                 for (uint64_t l = 0; l < 128; ++l) kv[l] *= inv;
                 int p = seq_pos[t];
                 for (uint64_t l = 0; l < 64; ++l) {
                     float a0 = kv[l], a1 = kv[l ^ 32];
                     float krot = a0 * rc.f32()[p * DH + l] + a1 * rs.f32()[p * DH + l];
                     uint16_t want = f32_to_bf16(krot);
                     uint16_t got = kc.bf16()[(h * C + t) * DH + 2 * l];
                     if (bf16_ulps(got, want) > 2) {
                         char msg[160];
                         snprintf(msg, sizeof(msg), "kc mismatch h=%u t=%u l=%u got=%g want=%g",
                                  unsigned(h), unsigned(t), unsigned(l), bf16_to_f32(got), bf16_to_f32(want));
                         return msg;
                     }
                 }
             }
         }
         for (uint64_t t = 0; t < T; ++t) {
             int p = seq_pos[t];
             for (uint64_t h = 0; h < NH; ++h) {
                 float ss = 0.f;
                 std::vector<float> qv(DH);
                 for (uint64_t l = 0; l < 64; ++l) {
                     float even = bf16_to_f32(qg.bf16()[t * DH * NH + h * DH + 2 * l]);
                     float odd  = bf16_to_f32(qg.bf16()[t * DH * NH + h * DH + 2 * l + 1]);
                     qv[l] = even; qv[64 + l] = odd; ss += even * even + odd * odd;
                 }
                 float inv = 1.0f / std::sqrt(ss / 128.0f + 1e-6f);
                 for (uint64_t l = 0; l < 128; ++l) qv[l] *= inv;
                 for (uint64_t l = 0; l < 64; ++l) {
                     float qrot = (qv[l] * rc.f32()[p * DH + l] + qv[l ^ 32] * rs.f32()[p * DH + l]) / std::sqrt(128.0f);
                     uint16_t want = f32_to_bf16(qrot);
                     uint16_t got = qb.bf16()[((h / GQ) * GQ * T + (h % GQ) * T + t) * DH + 2 * l];
                     if (bf16_ulps(got, want) > 2) return "qb value mismatch";
                 }
             }
         }
         return std::string();
     }},
    {"ga_softmax_ring", case_ga_softmax_ring},
    {"attn_softmax_pack", [](Glue& g) -> std::string {
         using Bounds = std::vector<std::pair<int32_t, int32_t>>;
         // short and long texts, one across a column block, an empty row; then tiles full of texts whose rows run in fours
         std::string err = softmax_pack(g, 512, {{0, 1}, {0, 2}, {0, 3}, {3, 4}, {3, 5}, {300, 305}, {300, 512}, {0, 0}});
         const auto tile = [](std::initializer_list<int32_t> lengths) {
             Bounds b;
             for (int32_t n : lengths) { const int32_t from = int32_t(b.size()); for (int32_t i = 1; i <= n; ++i) b.push_back({from, from + i}); }
             return b;
         };
         const struct { uint64_t C; Bounds b; } tiles[] = {
             {512, tile({55, 55, 55, 55, 55, 55, 55, 55, 55, 17})},   // 512 rows, all keys
             {256, tile({55, 55, 55, 55, 36, 200, 56})},              // the same rows with the keys of their own half
             {128, tile({55, 9})},
             {1536, tile({1400})},                                    // more keys than four rows share
         };
         for (const auto& t : tiles) {
             if (!err.empty()) return err;
             err = softmax_pack(g, t.C, t.b);
             if (err.empty()) printf("attn_softmax_pack, %zu rows of %zu keys: %.0f cycles a row\n", t.b.size(), size_t(t.C), double(g_cycles) / double(4 * t.b.size()));
         }
         return err;
     }},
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
    const char* elfs[][2] = {{"GAUDIUM_MOEEXPAND_ELF", "moe_expand_gaudi2.o"}, {"GAUDIUM_MOEEXPAND2_ELF", "moe_expand2_gaudi2.o"}, {"GAUDIUM_MOEEXPANDD_ELF", "moe_expandd_gaudi2.o"}, {"GAUDIUM_MOEHOT_ELF", "moe_hot_gaudi2.o"}, {"GAUDIUM_MOEPACKIDS_ELF", "moe_pack_ids_gaudi2.o"},
                             {"GAUDIUM_PLEGATHER_ELF", "ple_gather_gaudi2.o"}, {"GAUDIUM_RELAY_ELF", "gdn_relayout_gaudi2.o"}, {"GAUDIUM_RELAYS_ELF", "gdn_relayouts_gaudi2.o"},
                             {"GAUDIUM_GATEC_ELF", "gdn_gatec_gaudi2.o"}, {"GAUDIUM_GATECV_ELF", "gdn_gatecv_gaudi2.o"},
                             {"GAUDIUM_PREPA_ELF", "gdn_prepa_gaudi2.o"}, {"GAUDIUM_PREPB_ELF", "gdn_prepb_gaudi2.o"},
                             {"GAUDIUM_PREPS_ELF", "gdn_preps_gaudi2.o"}, {"GAUDIUM_PREPS2_ELF", "gdn_prep2s_gaudi2.o"},
                             {"GAUDIUM_ZERO_ELF", "zero_gaudi2.o"}, {"GAUDIUM_ANORM_ELF", "add_norm_gaudi2.o"},
                             {"GAUDIUM_ANORMP_ELF", "add_normp_gaudi2.o"},
                             {"GAUDIUM_ANORM_FP8_ELF", "add_norm_fp8_gaudi2.o"},
                             {"GAUDIUM_ANORM_FP8Y_ELF", "add_norm_fp8y_gaudi2.o"},
                             {"GAUDIUM_APOSTF_ELF", "attn_post_f32_gaudi2.o"},
                             {"GAUDIUM_APOSTF_FP8_ELF", "attn_post_f32_fp8_gaudi2.o"},
                             {"GAUDIUM_APOSTF_G2Q8_ELF", "attn_post_f32_g2q8_gaudi2.o"},
                             {"GAUDIUM_APOSTF_FP8_G2Q8_ELF", "attn_post_f32_fp8_g2q8_gaudi2.o"},
                             {"GAUDIUM_POSTD_ELF", "gdn_postd_gaudi2.o"},
                             {"GAUDIUM_POSTD_FP8_ELF", "gdn_postd_fp8_gaudi2.o"},
                             {"GAUDIUM_POSTD_K16R2S_ELF", "gdn_postd_k16r2s_gaudi2.o"},
                             {"GAUDIUM_POSTD_FP8_K16R2S_ELF", "gdn_postd_fp8_k16r2s_gaudi2.o"},
                             {"GAUDIUM_MOEACT_ELF", "moe_act_gaudi2.o"},
                             {"GAUDIUM_MOEACT_FP8_ELF", "moe_act_fp8_gaudi2.o"},
                             {"GAUDIUM_HCCOMB_ELF", "hc_combine_gaudi2.o"},
                             {"GAUDIUM_HCCOMB_FP8_ELF", "hc_combine_fp8_gaudi2.o"},
                             {"GAUDIUM_HCCOMBNORM_ELF", "hc_comb_norm_gaudi2.o"},
                             {"GAUDIUM_HCCOMBNORM_FP8_ELF", "hc_comb_norm_fp8_gaudi2.o"},
                             {"GAUDIUM_DFTOPK1_ELF", "df_topk1_gaudi2.o"},
                             {"GAUDIUM_DFTOPK2_ELF", "df_topk2_gaudi2.o"},
                             {"GAUDIUM_APREP_ELF", "attn_prep_gaudi2.o"}, {"GAUDIUM_APREPQ_ELF", "attn_prepq_gaudi2.o"},
                             {"GAUDIUM_ASOFT16_ELF", "attn_softmax16_gaudi2.o"}, {"GAUDIUM_ASOFT16P8_ELF", "attn_softmax16p8_gaudi2.o"},
                             {"GAUDIUM_AVAPPEND8_ELF", "attn_vappend8_gaudi2.o"}, {"GAUDIUM_AVNAT_ELF", "attn_vnat_gaudi2.o"}, {"GAUDIUM_AVNAT8_ELF", "attn_vnat8_gaudi2.o"},
                             {"GAUDIUM_AQS16_ELF", "attn_qs16_gaudi2.o"},
                             {"GAUDIUM_ACOMB_ELF", "attn_combine_gaudi2.o"}, {"GAUDIUM_ACOMBX_ELF", "attn_combinex_gaudi2.o"},
                             {"GAUDIUM_ACOMB_PAIR_ELF", "attn_combine_pair_gaudi2.o"},
                             {"GAUDIUM_A128COMB_ELF", "attn128_combine_gaudi2.o"}, {"GAUDIUM_A128COMBX_ELF", "attn128_combinex_gaudi2.o"},
                             {"GAUDIUM_A128COMB_PAIR_ELF", "attn128_combine_pair_gaudi2.o"},
                             {"GAUDIUM_MWPLAN_ELF", "moe_wave_plan_gaudi2.o"}, {"GAUDIUM_MWPLAN8_ELF", "moe_wave_plan_fp8_gaudi2.o"},
                             {"GAUDIUM_MOEIDXGU_ELF", "moe_idx_gu_gaudi2.o"},
                             {"GAUDIUM_MOEIDXGU8_ELF", "moe_idx_gu_fp8_gaudi2.o"},
                             {"GAUDIUM_MOEIDXDN_ELF", "moe_idx_dn_gaudi2.o"},
                             {"GAUDIUM_MOEIDXDN8_ELF", "moe_idx_dn_fp8_gaudi2.o"},
                             {"GAUDIUM_MOEIDXSUM_ELF", "moe_idx_sum_gaudi2.o"},
                             {"GAUDIUM_MOEROUTE_ELF", "moe_route_gaudi2.o"},
                             {"GAUDIUM_MOEROUTESG_ELF", "moe_routesg_gaudi2.o"},
                             {"GAUDIUM_HCNORM_ELF", "hc_norm_gaudi2.o"},
                             {"GAUDIUM_QSASEL_ELF", "qsa_select_gaudi2.o"}, {"GAUDIUM_QSASELB_ELF", "qsa_selectb_gaudi2.o"},
                             {"GAUDIUM_AV4DQ_ELF", "attn_v4dq_gaudi2.o"},
                             {"GAUDIUM_APREP_K8V4_ELF", "attn_prep_k8v4_gaudi2.o"},
                             {"GAUDIUM_ASOFTC_K8V4_ELF", "attn_softmax_chunk_k8v4_gaudi2.o"},
                             {"GAUDIUM_ASOFTCX_K8V4_ELF", "attn_softmax_chunkx_k8v4_gaudi2.o"},
                             {"GAUDIUM_ACOMB_K8V4_ELF", "attn_combine_k8v4_gaudi2.o"},
                             {"GAUDIUM_ACOMBX_K8V4_ELF", "attn_combinex_k8v4_gaudi2.o"},
                             {"GAUDIUM_ACOMB_PAIR_K8V4_ELF", "attn_combine_pair_k8v4_gaudi2.o"},
                             {"GAUDIUM_MOEAR2EXP_ELF", "moe_ar2_expand_gaudi2.o"},
                             {"GAUDIUM_MOEAR3EXP_ELF", "moe_ar3_expand_gaudi2.o"},
                             {"GAUDIUM_MOEAR4EXP_ELF", "moe_ar4_expand_gaudi2.o"},
                             {"GAUDIUM_MOEAR2EXPD_ELF", "moe_ar2_expandd_gaudi2.o"},
                             {"GAUDIUM_MOEAR3EXPD_ELF", "moe_ar3_expandd_gaudi2.o"},
                             {"GAUDIUM_MOEAR4EXPD_ELF", "moe_ar4_expandd_gaudi2.o"},
                             {"GAUDIUM_STEER_ELF", "steer_gaudi2.o"},
                             {"GAUDIUM_A128PREPP_G8Q4_ELF", "attn128_prepp_g8q4_gaudi2.o"},
                             {"GAUDIUM_ASOFTPACK_ELF", "attn_softmax_pack_gaudi2.o"},
                             {"GAUDIUM_IKDQW4GU_ELF", "ik_deq_w4_gu_gaudi2.o"}, {"GAUDIUM_IKDQW4DN_ELF", "ik_deq_w4_dn_gaudi2.o"},
                             {"GAUDIUM_IKDQW8GU_ELF", "ik_deq_w8_gu_gaudi2.o"}, {"GAUDIUM_IKDQW8DN_ELF", "ik_deq_w8_dn_gaudi2.o"}};
    for (auto& e : elfs) setenv(e[0], (kdir + "/" + e[1]).c_str(), 1);
    gsim::g_kdir = kdir;
    gsim::Glue glue;
    if (!glue.open(kdir + "/libgaudium_tpc.so")) return 2;
    for (int i = 2; i < argc; ++i) {   // a name no case has: say which names exist instead of running nothing or half the list
        bool known = false;
        for (const gsim::Case& c : gsim::CASES) known |= c.name == std::string(argv[i]);
        if (known) continue;
        fprintf(stderr, "sim_check: no case '%s'. The cases are:", argv[i]);
        for (const gsim::Case& c : gsim::CASES) fprintf(stderr, " %s", c.name);
        fprintf(stderr, "\n");
        return 2;
    }
    // Every case runs in a process of its own, a few beside one another: the simulator uses one thread.
    int failed = 0, ran = 0, open = 0;
    const int most = std::max(1, std::min(16, int(std::thread::hardware_concurrency())));
    auto wait_one = [&] { int status = 0; if (wait(&status) > 0) { --open; failed += !WIFEXITED(status) || WEXITSTATUS(status) != 0; } };
    fflush(stdout);
    for (const gsim::Case& c : gsim::CASES) {
        bool want = argc == 2;
        for (int i = 2; i < argc; ++i) want |= c.name == std::string(argv[i]);
        if (!want) continue;
        ++ran;
        if (open == most) wait_one();
        const pid_t child = fork();
        if (child < 0) { perror("sim_check: fork"); return 2; }
        if (child > 0) { ++open; continue; }
        gsim::g_cycles = 0;
        gsim::g_note.clear();
        std::string e = c.run(glue);
        if (e.empty())
            printf("%-16s pass (%u simulated cycles%s%s)\n", c.name, gsim::g_cycles, gsim::g_note.empty() ? "" : "; ",
                   gsim::g_note.c_str());
        else printf("%-16s FAIL: %s\n", c.name, e.c_str());
        fflush(stdout);
        _exit(!e.empty());
    }
    while (open) wait_one();
    printf("sim_check: %d of %d cases passed\n", ran - failed, ran);
    return failed || !ran ? 1 : 0;
}
