// Graph-compiler glue of the Wave MME routed-MoE kernels (`libgaudium_mme.so`), a standalone
// plugin library beside the other glue libraries in `GC_KERNEL_PATH` so recipes not using Wave
// MME keep their existing recipe-cache keys untouched.
//   gaudium_moe_wave_plan    rid i32 {K, T}, meta i32 {8}, rtr_in i32 {RTR_I32}
//                            -> pos i32 {K, T}, rtr_out i32 {RTR_I32}, slot_cnt i32 {S}
//                            node params: [NE, C]                             ELF: GAUDIUM_MWPLAN_ELF
//   gaudium_moe_wave_swiglu  gu bf16 {2*EF, C, B}, slot_cnt i32 {B}
//                            -> act bf16 {EF, C, B}                           ELF: GAUDIUM_MWSWIGLU_ELF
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

static std::mutex& elf_mu() { static std::mutex mu; return mu; }
static std::vector<unsigned char>& elf_locked(const char* env) {
    static std::map<std::string, std::vector<unsigned char>> cache;
    const char* p = getenv(env);
    std::vector<unsigned char>& e = cache[std::string(env) + "=" + (p ? p : "")];
    if (e.empty()) {
        FILE* f = p ? fopen(p, "rb") : nullptr;
        if (!f) { fprintf(stderr, "gaudium glue (mme): cannot open %s=%s\n", env, p ? p : "(null)"); return e; }
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        e.resize(n); if (fread(e.data(), 1, n, f) != (size_t)n) e.clear(); fclose(f);
    }
    return e;
}
#include "elf_record.inc"
static GlueCodeReturn put_elf(HabanaKernelInstantiation* out, const char* env) {
    elf_note(env);
    std::lock_guard<std::mutex> lk(elf_mu());
    std::vector<unsigned char>& e = elf_locked(env);
    if (e.empty()) return GLUE_FAILED;
    uint32_t given = out->kernel.elfSize; out->kernel.elfSize = (uint32_t)e.size();
    if (given < e.size()) return GLUE_INSUFFICIENT_ELF_BUFFER;
    memcpy(out->kernel.kernelElf, e.data(), e.size()); return GLUE_SUCCESS;
}
static void pattern(TensorAccessPattern& ap, const Tensor& t, int split_dim) {
    memset(&ap, 0, sizeof(ap));
    ap.allRequired = 1;
    for (uint32_t d = 0; d < t.geometry.dims; ++d) {
        ap.mapping[d].indexSpaceDim = 0;
        if ((int)d == split_dim) { ap.mapping[d].a = 1.f; ap.mapping[d].start_b = 0; ap.mapping[d].end_b = 0; }
        else { ap.mapping[d].a = 0; ap.mapping[d].start_b = 0; ap.mapping[d].end_b = (float)(t.geometry.maxSizes[d] - 1); ap.mapping[d].allRequired = true; }
    }
}
// Set `allRequired = 1` on every 2-D Wave MME combine access pattern so Synapse's graph-level
// SRAM slicer keeps `gaudium_moe_wave_comb_fp8` as a single HBM-backed TPC activation (matching
// `pattern()` used by `mw_plan`, `mw_gather_fp8`, `mw_swiglu_fp8`, and BF16 `gaudium_moe_mcomb`)
// while TPC work distribution still spreads `{H/128, T}` across all 24 TPCs.
static void pattern2d_h128_t(TensorAccessPattern& ap) {
    memset(&ap, 0, sizeof(ap));
    ap.allRequired = 1;
    ap.mapping[0].indexSpaceDim = 0; ap.mapping[0].a = 128.f; ap.mapping[0].start_b = 0; ap.mapping[0].end_b = 127.f;
    ap.mapping[1].indexSpaceDim = 1; ap.mapping[1].a = 1.f;   ap.mapping[1].start_b = 0; ap.mapping[1].end_b = 0;
}
static void pattern2d_h128_full(TensorAccessPattern& ap, const Tensor& t) {
    memset(&ap, 0, sizeof(ap));
    ap.allRequired = 1;
    ap.mapping[0].indexSpaceDim = 0; ap.mapping[0].a = 128.f; ap.mapping[0].start_b = 0; ap.mapping[0].end_b = 127.f;
    ap.mapping[1].indexSpaceDim = 1; ap.mapping[1].a = 0; ap.mapping[1].start_b = 0; ap.mapping[1].end_b = (float)(t.geometry.maxSizes[1] - 1); ap.mapping[1].allRequired = true;
}
static void pattern2d_full_t(TensorAccessPattern& ap, const Tensor& t) {
    memset(&ap, 0, sizeof(ap));
    ap.allRequired = 1;
    ap.mapping[0].indexSpaceDim = 0; ap.mapping[0].a = 0; ap.mapping[0].start_b = 0; ap.mapping[0].end_b = (float)(t.geometry.maxSizes[0] - 1); ap.mapping[0].allRequired = true;
    ap.mapping[1].indexSpaceDim = 1; ap.mapping[1].a = 1.f; ap.mapping[1].start_b = 0; ap.mapping[1].end_b = 0;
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
uint64_t GetLibVersion() { return 78813002322618477ULL; }
GlueCodeReturn GetShapeInference(_IN_ DeviceId, _IN_ const ShapeInferenceParams*, _OUT_ ShapeInferenceOutput*) { return GLUE_SUCCESS; }

static const char* GUIDS[] = {
    "gaudium_moe_wave_plan",
    "gaudium_moe_wave_swiglu",
    "gaudium_moe_wave_plan_fp8",
    "gaudium_moe_wave_gather_fp8",
    "gaudium_moe_wave_swiglu_fp8",
    "gaudium_moe_wave_comb_fp8",
};
GlueCodeReturn GetKernelGuids(_IN_ DeviceId deviceId, _INOUT_ uint32_t* kernelCount, _OUT_ GuidInfo* guids) {
    const uint32_t n = sizeof(GUIDS) / sizeof(GUIDS[0]);
    if (deviceId != DEVICE_ID_GAUDI2) { if (kernelCount) *kernelCount = 0; return GLUE_SUCCESS; }
    if (guids) { memset(guids, 0, n * sizeof(GuidInfo)); for (uint32_t i = 0; i < n; ++i) strcpy(guids[i].name, GUIDS[i]); }
    if (kernelCount) *kernelCount = n;
    return GLUE_SUCCESS;
}

GlueCodeReturn InstantiateTpcKernel(_IN_ HabanaKernelParams* p, _INOUT_ HabanaKernelInstantiation* out) {
    const std::string g = p->guid.name;
    if (g == "gaudium_moe_wave_plan") {
        if (p->inputTensorNr != 3) { p->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
        if (p->outputTensorNr != 3) { p->outputTensorNr = 3; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
        const TensorDataType in[3] = {DATA_I32, DATA_I32, DATA_I32};
        const TensorDataType ot[3] = {DATA_I32, DATA_I32, DATA_I32};
        if (!all_dtype(p, in, ot)) return GLUE_INCOMPATIBLE_DATA_TYPE;
        const Tensor& rid = p->inputTensors[0];
        const Tensor& meta = p->inputTensors[1];
        const Tensor& rtr_in = p->inputTensors[2];
        const Tensor& pos = p->outputTensors[0];
        const Tensor& rtr = p->outputTensors[1];
        const Tensor& scnt = p->outputTensors[2];
        if (rid.geometry.dims != 2 || meta.geometry.dims != 1 || rtr_in.geometry.dims != 1) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (pos.geometry.dims != 2 || rtr.geometry.dims != 1 || scnt.geometry.dims != 1) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        const uint64_t K = rid.geometry.maxSizes[0], T = rid.geometry.maxSizes[1];
        const uint64_t S = scnt.geometry.maxSizes[0];
        const uint32_t NE = node_u32(p, 0), C = node_u32(p, 1);
        if (K == 0 || K > 16 || T == 0 || T > 65536 || NE == 0 || NE > 512 || C == 0 || C > 128 || S == 0 || S > 512) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (S * (uint64_t)C > 65536) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        const uint64_t kt = K * T;
        const uint64_t u = ((uint64_t)NE < kt) ? (uint64_t)NE : kt;
        const uint64_t min_s = u + (kt - u) / (uint64_t)C;
        if (S < min_s) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (meta.geometry.maxSizes[0] != 8) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (pos.geometry.maxSizes[0] != K || pos.geometry.maxSizes[1] != T || rtr.geometry.maxSizes[0] == 0 || (rtr.geometry.maxSizes[0] > 32768 && rtr.geometry.maxSizes[0] != 131072) || rtr_in.geometry.maxSizes[0] != rtr.geometry.maxSizes[0]) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        for (uint32_t i = 0; i < 3; ++i) pattern(out->inputTensorAccessPattern[i], p->inputTensors[i], -1);
        for (uint32_t i = 0; i < 3; ++i) pattern(out->outputTensorAccessPattern[i], p->outputTensors[i], -1);
        // Bind `rtr_out` in-place onto `rtr_in` (same persistent router buffer, sparse RMW update).
        out->outputTensorAccessPattern[1].inputsReusability = (1u << 2);
        out->outputTensorAccessPattern[1].inputReusabilityBinding = 1;
        out->outputTensorAccessPattern[1].sparseAccess = 1;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 1;
        out->kernel.paramsNr = 5;
        out->kernel.scalarParams[0] = (uint32_t)K;
        out->kernel.scalarParams[1] = (uint32_t)T;
        out->kernel.scalarParams[2] = NE;
        out->kernel.scalarParams[3] = C;
        out->kernel.scalarParams[4] = (uint32_t)S;
        return put_elf(out, "GAUDIUM_MWPLAN_ELF");
    }
    if (g == "gaudium_moe_wave_swiglu") {
        if (p->inputTensorNr != 2) { p->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
        if (p->outputTensorNr != 1) { p->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
        const TensorDataType in[2] = {DATA_BF16, DATA_I32};
        const TensorDataType ot[1] = {DATA_BF16};
        if (!all_dtype(p, in, ot)) return GLUE_INCOMPATIBLE_DATA_TYPE;
        const Tensor& gu = p->inputTensors[0];
        const Tensor& scnt = p->inputTensors[1];
        const Tensor& act = p->outputTensors[0];
        if (gu.geometry.dims != 3 || scnt.geometry.dims != 1 || act.geometry.dims != 3) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        const uint64_t G0 = gu.geometry.maxSizes[0], C = gu.geometry.maxSizes[1], B = gu.geometry.maxSizes[2];
        if (G0 == 0 || G0 > 131072 || (G0 % 256) != 0 || C == 0 || C > 128 || B == 0 || B > 64 || scnt.geometry.maxSizes[0] != B) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (act.geometry.maxSizes[0] != G0 / 2 || act.geometry.maxSizes[1] != C || act.geometry.maxSizes[2] != B) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        pattern(out->inputTensorAccessPattern[0], gu, 2);
        pattern(out->inputTensorAccessPattern[1], scnt, 0);
        pattern(out->outputTensorAccessPattern[0], act, 2);
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = (uint32_t)B;
        out->kernel.paramsNr = 0;
        return put_elf(out, "GAUDIUM_MWSWIGLU_ELF");
    }
    if (g == "gaudium_moe_wave_plan_fp8") {
        if (p->inputTensorNr != 3) { p->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
        if (p->outputTensorNr != 4) { p->outputTensorNr = 4; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
        const TensorDataType in[3] = {DATA_I32, DATA_I32, DATA_I32};
        const TensorDataType ot[4] = {DATA_I32, DATA_I32, DATA_I32, DATA_I32};
        if (!all_dtype(p, in, ot)) return GLUE_INCOMPATIBLE_DATA_TYPE;
        const Tensor& rid = p->inputTensors[0];
        const Tensor& meta = p->inputTensors[1];
        const Tensor& rtr_in = p->inputTensors[2];
        const Tensor& pos = p->outputTensors[0];
        const Tensor& rtr = p->outputTensors[1];
        const Tensor& scnt = p->outputTensors[2];
        const Tensor& sexp = p->outputTensors[3];
        if (rid.geometry.dims != 2 || meta.geometry.dims != 1 || rtr_in.geometry.dims != 1) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (pos.geometry.dims != 2 || rtr.geometry.dims != 1 || scnt.geometry.dims != 1 || sexp.geometry.dims != 1) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        const uint64_t K = rid.geometry.maxSizes[0], T = rid.geometry.maxSizes[1];
        const uint64_t S = scnt.geometry.maxSizes[0];
        const uint32_t NE = node_u32(p, 0), C = node_u32(p, 1);
        if (K == 0 || K > 16 || T == 0 || T > 65536 || NE == 0 || NE > 512 || C == 0 || C > 128 || S == 0 || S > 512) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (S * (uint64_t)C > 65536) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        const uint64_t kt = K * T;
        const uint64_t u = ((uint64_t)NE < kt) ? (uint64_t)NE : kt;
        const uint64_t min_s = u + (kt - u) / (uint64_t)C;
        if (S < min_s) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (meta.geometry.maxSizes[0] != 8) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (pos.geometry.maxSizes[0] != K || pos.geometry.maxSizes[1] != T || rtr.geometry.maxSizes[0] == 0 || (rtr.geometry.maxSizes[0] > 32768 && rtr.geometry.maxSizes[0] != 131072) || rtr_in.geometry.maxSizes[0] != rtr.geometry.maxSizes[0] || sexp.geometry.maxSizes[0] != S) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        for (uint32_t i = 0; i < 3; ++i) pattern(out->inputTensorAccessPattern[i], p->inputTensors[i], -1);
        for (uint32_t i = 0; i < 4; ++i) pattern(out->outputTensorAccessPattern[i], p->outputTensors[i], -1);
        out->outputTensorAccessPattern[1].inputsReusability = (1u << 2);
        out->outputTensorAccessPattern[1].inputReusabilityBinding = 1;
        out->outputTensorAccessPattern[1].sparseAccess = 1;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 1;
        out->kernel.paramsNr = 5;
        out->kernel.scalarParams[0] = (uint32_t)K;
        out->kernel.scalarParams[1] = (uint32_t)T;
        out->kernel.scalarParams[2] = NE;
        out->kernel.scalarParams[3] = C;
        out->kernel.scalarParams[4] = (uint32_t)S;
        return put_elf(out, "GAUDIUM_MWPLAN8_ELF");
    }
    if (g == "gaudium_moe_wave_gather_fp8") {
        if (p->inputTensorNr != 2) { p->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
        if (p->outputTensorNr != 2) { p->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
        const TensorDataType in[2] = {DATA_BF16, DATA_I32};
        const TensorDataType ot[2] = {DATA_F8_143, DATA_F32};
        if (!all_dtype(p, in, ot)) return GLUE_INCOMPATIBLE_DATA_TYPE;
        const Tensor& x = p->inputTensors[0];
        const Tensor& pos = p->inputTensors[1];
        const Tensor& xg = p->outputTensors[0];
        const Tensor& xs = p->outputTensors[1];
        if (x.geometry.dims != 2 || pos.geometry.dims != 2) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (xg.geometry.dims != 2 || xs.geometry.dims != 2) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        const uint64_t H = x.geometry.maxSizes[0], T = x.geometry.maxSizes[1];
        const uint64_t K = pos.geometry.maxSizes[0], R = xg.geometry.maxSizes[1];
        if (H == 0 || H > 4096 || (H % 256) != 0 || T == 0 || T > 65536 || K == 0 || K > 16 || pos.geometry.maxSizes[1] != T) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (xg.geometry.maxSizes[0] != H || R == 0 || R > 65536 || xs.geometry.maxSizes[0] != 1 || xs.geometry.maxSizes[1] != R) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        pattern(out->inputTensorAccessPattern[0], x, 1);
        pattern(out->inputTensorAccessPattern[1], pos, 1);
        pattern(out->outputTensorAccessPattern[0], xg, -1);
        pattern(out->outputTensorAccessPattern[1], xs, -1);
        out->outputTensorAccessPattern[0].sparseAccess = 1;
        out->outputTensorAccessPattern[1].sparseAccess = 1;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = (uint32_t)T;
        out->kernel.paramsNr = 1;
        out->kernel.scalarParams[0] = (uint32_t)K;
        return put_elf(out, "GAUDIUM_MWGATHER8_ELF");
    }
    if (g == "gaudium_moe_wave_swiglu_fp8") {
        if (p->inputTensorNr != 5) { p->inputTensorNr = 5; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
        if (p->outputTensorNr != 2) { p->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
        const TensorDataType in[5] = {DATA_BF16, DATA_F32, DATA_F32, DATA_I32, DATA_I32};
        const TensorDataType ot[2] = {DATA_F8_143, DATA_F32};
        if (!all_dtype(p, in, ot)) return GLUE_INCOMPATIBLE_DATA_TYPE;
        const Tensor& gu = p->inputTensors[0];
        const Tensor& s12 = p->inputTensors[1];
        const Tensor& xs = p->inputTensors[2];
        const Tensor& scnt = p->inputTensors[3];
        const Tensor& sexp = p->inputTensors[4];
        const Tensor& act = p->outputTensors[0];
        const Tensor& as = p->outputTensors[1];
        if (gu.geometry.dims != 3 || s12.geometry.dims != 2 || xs.geometry.dims != 3 || scnt.geometry.dims != 1 || sexp.geometry.dims != 1) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (act.geometry.dims != 3 || as.geometry.dims != 3) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        const uint64_t G0 = gu.geometry.maxSizes[0], C = gu.geometry.maxSizes[1], B = gu.geometry.maxSizes[2];
        const uint64_t EF = G0 / 2;
        const uint64_t NE = s12.geometry.maxSizes[1];
        if (G0 == 0 || (G0 % 512) != 0 || EF > 2048 || C == 0 || C > 128 || B == 0 || B > 64 || NE == 0 || NE > 512) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (s12.geometry.maxSizes[0] != G0 || xs.geometry.maxSizes[0] != 1 || xs.geometry.maxSizes[1] != C || xs.geometry.maxSizes[2] != B || scnt.geometry.maxSizes[0] != B || sexp.geometry.maxSizes[0] != B) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (act.geometry.maxSizes[0] != EF || act.geometry.maxSizes[1] != C || act.geometry.maxSizes[2] != B || as.geometry.maxSizes[0] != 1 || as.geometry.maxSizes[1] != C || as.geometry.maxSizes[2] != B) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        pattern(out->inputTensorAccessPattern[0], gu, 2);
        pattern(out->inputTensorAccessPattern[1], s12, -1);
        pattern(out->inputTensorAccessPattern[2], xs, 2);
        pattern(out->inputTensorAccessPattern[3], scnt, 0);
        pattern(out->inputTensorAccessPattern[4], sexp, 0);
        pattern(out->outputTensorAccessPattern[0], act, 2);
        pattern(out->outputTensorAccessPattern[1], as, 2);
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = (uint32_t)B;
        out->kernel.paramsNr = 0;
        return put_elf(out, "GAUDIUM_MWSWIGLU8_ELF");
    }
    if (g == "gaudium_moe_wave_comb_fp8") {
        if (p->inputTensorNr != 7) { p->inputTensorNr = 7; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
        if (p->outputTensorNr != 1) { p->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
        const TensorDataType in[7] = {DATA_BF16, DATA_F32, DATA_F32, DATA_I32, DATA_I32, DATA_F32, DATA_BF16};
        const TensorDataType ot[1] = {DATA_BF16};
        if (!all_dtype(p, in, ot)) return GLUE_INCOMPATIBLE_DATA_TYPE;
        const Tensor& yb = p->inputTensors[0];
        const Tensor& s3 = p->inputTensors[1];
        const Tensor& as = p->inputTensors[2];
        const Tensor& pos = p->inputTensors[3];
        const Tensor& rid = p->inputTensors[4];
        const Tensor& rw = p->inputTensors[5];
        const Tensor& mo = p->inputTensors[6];
        const Tensor& sr = p->outputTensors[0];
        if (yb.geometry.dims != 2 || s3.geometry.dims != 2 || as.geometry.dims != 2 || pos.geometry.dims != 2 || rid.geometry.dims != 2 || rw.geometry.dims != 2 || mo.geometry.dims != 2) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (sr.geometry.dims != 2) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        const uint64_t H = sr.geometry.maxSizes[0], T = sr.geometry.maxSizes[1];
        const uint64_t K = pos.geometry.maxSizes[0], R = yb.geometry.maxSizes[1], NE = s3.geometry.maxSizes[1];
        if (H == 0 || H > 65536 || (H % 128) != 0 || T == 0 || T > 65536 || K == 0 || K > 16 || R == 0 || R > 65536 || NE == 0 || NE > 512) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (yb.geometry.maxSizes[0] != H || s3.geometry.maxSizes[0] != H || as.geometry.maxSizes[0] != 1 || as.geometry.maxSizes[1] != R || pos.geometry.maxSizes[1] != T || rid.geometry.maxSizes[0] != K || rid.geometry.maxSizes[1] != T || rw.geometry.maxSizes[0] != K || rw.geometry.maxSizes[1] != T || mo.geometry.maxSizes[0] != H || mo.geometry.maxSizes[1] != T) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        pattern2d_h128_full(out->inputTensorAccessPattern[0], yb);
        pattern2d_h128_full(out->inputTensorAccessPattern[1], s3);
        pattern(out->inputTensorAccessPattern[2], as, -1);
        pattern2d_full_t(out->inputTensorAccessPattern[3], pos);
        pattern2d_full_t(out->inputTensorAccessPattern[4], rid);
        pattern2d_full_t(out->inputTensorAccessPattern[5], rw);
        pattern2d_h128_t(out->inputTensorAccessPattern[6]);
        pattern2d_h128_t(out->outputTensorAccessPattern[0]);
        out->indexSpaceRank = 2;
        out->indexSpaceGeometry[0] = (uint32_t)(H / 128);
        out->indexSpaceGeometry[1] = (uint32_t)T;
        out->kernel.paramsNr = 1;
        out->kernel.scalarParams[0] = (uint32_t)K;
        return put_elf(out, "GAUDIUM_MWCOMB8_ELF");
    }
    return GLUE_NODE_NOT_FOUND;
}
}
