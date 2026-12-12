// Graph-compiler glue of the activation-steering kernel (docs/steering.md): its own plugin library, libgaudium_sr.so, beside the
// other glue libraries in GC_KERNEL_PATH. A separate library keeps the others the same binaries, so the recipes of a load
// without steering keep their recipe-cache keys, and the kernel serves every model family (a row of BF16 hidden values).
//   gaudium_steer      y = bf16(x - dose (x . r) r) per row, in f32, each group of rows' dose read from a tensor (steer_gaudi2.c)
//                      ELF: GAUDIUM_STEER_ELF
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
        if (!f) { fprintf(stderr, "gaudium glue (steering): cannot open %s=%s\n", env, p ? p : "(null)"); return e; }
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

extern "C" {
uint64_t GetLibVersion() { return 78813002322618477ULL; }   // the interface version libgaudium_tpc.so reports
GlueCodeReturn GetShapeInference(_IN_ DeviceId, _IN_ const ShapeInferenceParams*, _OUT_ ShapeInferenceOutput*) { return GLUE_SUCCESS; }

static const char* GUIDS[] = {"gaudium_steer"};
GlueCodeReturn GetKernelGuids(_IN_ DeviceId deviceId, _INOUT_ uint32_t* kernelCount, _OUT_ GuidInfo* guids) {
    const uint32_t n = sizeof(GUIDS) / sizeof(GUIDS[0]);
    if (deviceId != DEVICE_ID_GAUDI2) { if (kernelCount) *kernelCount = 0; return GLUE_SUCCESS; }
    if (guids) { memset(guids, 0, n * sizeof(GuidInfo)); for (uint32_t i = 0; i < n; ++i) strcpy(guids[i].name, GUIDS[i]); }
    if (kernelCount) *kernelCount = n;
    return GLUE_SUCCESS;
}

GlueCodeReturn InstantiateTpcKernel(_IN_ HabanaKernelParams* p, _INOUT_ HabanaKernelInstantiation* out) {
    const std::string g = p->guid.name;
    if (g == "gaudium_steer") {   // x bf16 {C, P}, r f32 {C} (lane order), dose f32 {64, S} -> y bf16 {C, P}; C a multiple of 128, P = R S;
                                  // index {R, S}: a row is one member, group s (rows s R .. s R + R - 1) takes dose column s
        if (p->inputTensorNr != 3) { p->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
        if (p->outputTensorNr != 1) { p->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
        const TensorDataType in[3] = {DATA_BF16, DATA_F32, DATA_F32}, ot[1] = {DATA_BF16};
        if (!all_dtype(p, in, ot)) return GLUE_INCOMPATIBLE_DATA_TYPE;
        const Tensor& x = p->inputTensors[0]; const Tensor& r = p->inputTensors[1]; const Tensor& d = p->inputTensors[2]; const Tensor& y = p->outputTensors[0];
        const uint64_t C = x.geometry.maxSizes[0], P = x.geometry.maxSizes[1];
        if (x.geometry.dims != 2 || C == 0 || C % 128 || P == 0 || r.geometry.dims != 1 || r.geometry.maxSizes[0] != C) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        const uint64_t S = d.geometry.dims == 2 ? d.geometry.maxSizes[1] : 0;
        if (d.geometry.dims != 2 || d.geometry.maxSizes[0] != 64 || S == 0 || P % S) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (y.geometry.dims != 2 || y.geometry.maxSizes[0] != C || y.geometry.maxSizes[1] != P) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        out->indexSpaceRank = 2; out->indexSpaceGeometry[0] = P / S; out->indexSpaceGeometry[1] = S;
        for (uint32_t i = 0; i < 3; ++i) pattern(out->inputTensorAccessPattern[i], p->inputTensors[i], -1);
        pattern(out->outputTensorAccessPattern[0], y, -1);
        out->kernel.paramsNr = 0;
        return put_elf(out, "GAUDIUM_STEER_ELF");
    }
    return GLUE_NODE_NOT_FOUND;
}
}
