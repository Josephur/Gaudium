// Graph-compiler glue of the speculation kernels added after the step glue library was installed: its own plugin library,
// libgaudium_sp.so, beside the other glue libraries in GC_KERNEL_PATH, so the recipes of the older libraries' kernels keep their
// recipe-cache keys.
//   gaudium_df_softr   block softmax over a context ring and the whole block, both directions (ds_softr_gaudi2.c -DBIDIR)
//                                                                                                                  ELF: GAUDIUM_DFSOFTR_ELF
//   gaudium_df_convb   the DFlash2 convolution over several draft blocks side by side (df_conv_gaudi2.c -DBLOCKS)     ELF: GAUDIUM_DFCONVB_ELF
// The graph compiler needs the GetShapeInference and GetLibVersion entry points or it skips the library.
#include "tpc_kernel_lib_interface.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

using namespace tpc_lib_api;

// ELF cache: the graph compiler may call this glue from several threads; one mutex covers every access (lookup / insert, the
// file read, the size check and the copy), as in libgaudium_tpc.so.
static std::mutex& elf_mu() { static std::mutex mu; return mu; }
static std::vector<unsigned char>& elf_locked(const char* env) {   // caller holds elf_mu()
    static std::map<std::string, std::vector<unsigned char>> cache;   // keyed by variable AND path
    const char* p = getenv(env);
    std::vector<unsigned char>& e = cache[std::string(env) + "=" + (p ? p : "")];
    if (e.empty()) {
        FILE* f = p ? fopen(p, "rb") : nullptr;
        if (!f) { fprintf(stderr, "gaudium glue (speculation): cannot open %s=%s\n", env, p ? p : "(null)"); return e; }
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        e.resize(n); if (fread(e.data(), 1, n, f) != (size_t)n) e.clear(); fclose(f);
    }
    return e;
}
#include "elf_record.inc"   // which ELFs this library handed to the graph compiler
static GlueCodeReturn put_elf(HabanaKernelInstantiation* out, const char* env) {
    elf_note(env);
    std::lock_guard<std::mutex> lk(elf_mu());
    std::vector<unsigned char>& e = elf_locked(env);
    if (e.empty()) return GLUE_FAILED;
    uint32_t given = out->kernel.elfSize; out->kernel.elfSize = (uint32_t)e.size();
    if (given < e.size()) return GLUE_INSUFFICIENT_ELF_BUFFER;
    memcpy(out->kernel.kernelElf, e.data(), e.size()); return GLUE_SUCCESS;
}
// tensor dim `split_dim` maps 1:1 onto index-space dim 0; other dims whole (-1: every dim whole).
static void pattern(TensorAccessPattern& ap, const Tensor& t, int split_dim) {
    memset(&ap, 0, sizeof(ap));
    ap.allRequired = 1;
    for (uint32_t d = 0; d < t.geometry.dims; ++d) {
        ap.mapping[d].indexSpaceDim = 0;
        if ((int)d == split_dim) { ap.mapping[d].a = 1.f; ap.mapping[d].start_b = 0; ap.mapping[d].end_b = 0; }
        else { ap.mapping[d].a = 0; ap.mapping[d].start_b = 0; ap.mapping[d].end_b = (float)(t.geometry.maxSizes[d] - 1); ap.mapping[d].allRequired = true; }
    }
}
static bool all_dtype(const HabanaKernelParams* p, const TensorDataType* in, const TensorDataType* outt) {
    bool ok = true;
    for (uint32_t i = 0; i < p->inputTensorNr; ++i) if (p->inputTensors[i].geometry.dataType != in[i]) { p->inputTensors[i].geometry.dataType = in[i]; ok = false; }
    for (uint32_t i = 0; i < p->outputTensorNr; ++i) if (p->outputTensors[i].geometry.dataType != outt[i]) { p->outputTensors[i].geometry.dataType = outt[i]; ok = false; }
    return ok;
}
static uint32_t node_u32(const HabanaKernelParams* p, int i) {
    return (p->nodeParams.nodeParams && p->nodeParams.nodeParamsSize >= (uint32_t)(4 * (i + 1))) ? ((uint32_t*)p->nodeParams.nodeParams)[i] : 0;
}

extern "C" {
uint64_t GetLibVersion() { return 78813002322618477ULL; }   // the interface version libgaudium_tpc.so reports
GlueCodeReturn GetShapeInference(_IN_ DeviceId, _IN_ const ShapeInferenceParams*, _OUT_ ShapeInferenceOutput*) { return GLUE_SUCCESS; }

static const char* GUIDS[] = {"gaudium_df_softr", "gaudium_df_convb"};
GlueCodeReturn GetKernelGuids(_IN_ DeviceId deviceId, _INOUT_ uint32_t* kernelCount, _OUT_ GuidInfo* guids) {
    const uint32_t n = sizeof(GUIDS) / sizeof(GUIDS[0]);
    if (deviceId != DEVICE_ID_GAUDI2) { if (kernelCount) *kernelCount = 0; return GLUE_SUCCESS; }
    if (guids) { memset(guids, 0, n * sizeof(GuidInfo)); for (uint32_t i = 0; i < n; ++i) strcpy(guids[i].name, GUIDS[i]); }
    if (kernelCount) *kernelCount = n;
    return GLUE_SUCCESS;
}

GlueCodeReturn InstantiateTpcKernel(_IN_ HabanaKernelParams* p, _INOUT_ HabanaKernelInstantiation* out) {
    const std::string g = p->guid.name;
    if (g == "gaudium_df_softr") {
        // sc f32 {RG, R, 8}; sb f32 {128, R, 8}; cur i32 {1}; lim i32 {2} -> Pc bf16 {RG, R, 8}, Pb bf16 {128, R, 8}; node params: T, W
        if (p->inputTensorNr != 4) { p->inputTensorNr = 4; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
        if (p->outputTensorNr != 2) { p->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
        const TensorDataType in[4] = {DATA_F32, DATA_F32, DATA_I32, DATA_I32}, ot[2] = {DATA_BF16, DATA_BF16};
        if (!all_dtype(p, in, ot)) return GLUE_INCOMPATIBLE_DATA_TYPE;
        const Tensor& sc = p->inputTensors[0]; const Tensor& sb = p->inputTensors[1];
        const uint64_t RG = sc.geometry.maxSizes[0], R = sc.geometry.maxSizes[1], G = sc.geometry.maxSizes[2];
        const uint32_t T = node_u32(p, 0), W = node_u32(p, 1);
        // RG >= W + 256: the aligned sweeps of a wrapped window's two slot ranges never meet (ds_softr_gaudi2.c)
        if (sc.geometry.dims != 3 || T == 0 || T > 64 || R % T || W < 2 || RG < 128 || RG % 128 || RG < (uint64_t)W + 256) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (sb.geometry.maxSizes[0] != 128 || sb.geometry.maxSizes[1] != R || sb.geometry.maxSizes[2] != G) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        for (uint32_t i = 0; i < 2; ++i) {
            const Tensor& o = p->outputTensors[i];
            if (o.geometry.dims != 3 || o.geometry.maxSizes[0] != (i ? 128 : RG) || o.geometry.maxSizes[1] != R || o.geometry.maxSizes[2] != G) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        }
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = R * G;   // one (query row, kv group) per index-space point
        for (uint32_t i = 0; i < 4; ++i) pattern(out->inputTensorAccessPattern[i], p->inputTensors[i], -1);
        for (uint32_t i = 0; i < 2; ++i) pattern(out->outputTensorAccessPattern[i], p->outputTensors[i], -1);
        out->kernel.paramsNr = 3; out->kernel.scalarParams[0] = T; out->kernel.scalarParams[1] = (uint32_t)RG; out->kernel.scalarParams[2] = W;
        return put_elf(out, "GAUDIUM_DFSOFTR_ELF");
    }
    if (g == "gaudium_df_convb") {
        // x bf16 {H, T}; coef f32 {H/4, T}; base f32 {H, 2} -> y bf16 {H, T}; node params: foff, toff, blk (T = whole blocks)
        if (p->inputTensorNr != 3) { p->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
        if (p->outputTensorNr != 1) { p->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
        const TensorDataType in[3] = {DATA_BF16, DATA_F32, DATA_F32}, ot[1] = {DATA_BF16};
        if (!all_dtype(p, in, ot)) return GLUE_INCOMPATIBLE_DATA_TYPE;
        const Tensor& x = p->inputTensors[0]; const Tensor& y = p->outputTensors[0];
        const uint64_t H = x.geometry.maxSizes[0], T = x.geometry.maxSizes[1];
        const uint32_t foff = node_u32(p, 0), toff = node_u32(p, 1), blk = node_u32(p, 2);
        if (x.geometry.dims != 2 || H % 128 || T < 1 || blk < 1 || T % blk || toff == 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (p->inputTensors[1].geometry.maxSizes[1] != T || foff + 2 * (uint64_t)toff > p->inputTensors[1].geometry.maxSizes[0]) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (p->inputTensors[2].geometry.maxSizes[0] != H || p->inputTensors[2].geometry.maxSizes[1] != 2) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (y.geometry.maxSizes[0] != H || y.geometry.maxSizes[1] != T) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = H / 128;   // 128-channel blocks, every row
        for (uint32_t i = 0; i < 3; ++i) pattern(out->inputTensorAccessPattern[i], p->inputTensors[i], -1);
        pattern(out->outputTensorAccessPattern[0], y, -1);
        out->kernel.paramsNr = 4; out->kernel.scalarParams[0] = (uint32_t)T; out->kernel.scalarParams[1] = foff; out->kernel.scalarParams[2] = toff; out->kernel.scalarParams[3] = blk;
        return put_elf(out, "GAUDIUM_DFCONVB_ELF");
    }
    return GLUE_NODE_NOT_FOUND;
}
}
