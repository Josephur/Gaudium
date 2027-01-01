// -DGATE_SIGMOID build (qwen4_exp / Qwen3.8-Flash-Next): the output gate is sigmoid(z) instead of silu(z) = z * sigmoid(z)
#ifdef GATE_SIGMOID
#define GATE(z) v_sigmoid_f32(z)
#else
#define GATE(z) ((z) * v_sigmoid_f32(z))
#endif
#include "gdn_shape.h"   // GDN_HK, GDN_REP, GDN_HV, GDN_QKV: compile-time head counts (issue #7); the defaults are Qwen3.8-27B's

// Decode can receive just the dense Z projection. The ordinary object
// still sees the original [Q K V Z] tensor and uses its original offset.
#if defined(GDN_PACKED_Z)
#if !defined(DECODE) || defined(FP8_OUT) || defined(GATE_SIGMOID)
#error GDN_PACKED_Z requires the BF16 decode build
#endif
#define GDN_Z_BASE 0
#else
#define GDN_Z_BASE GDN_QKV
#endif
// The Direct batch stores 64 rows for each head before the next head.
#ifdef GDN_BATCHED
#define POST_COORD(h, t) {0, (t) & 63, (h), (t) >> 6, 0}
#else
#define POST_COORD(h, t) {0, (h), (t), 0, 0}
#endif
// gaudium_gdn_post: gated RMSNorm per value head and re-layout to the bf16 {6144, T} row the out_proj GEMM reads.
//   core[h] = rmsnorm(o[h]) * w * silu(z[h]),  z[h] = channels 10240 + 128h .. of qkvz
//  in0 o f32 {128, 48, T}   in1 qkvz bf16 {16384, T}   in2 norm_w f32 {128}   out0 core bf16 {6144, T}   scalar: T, flags
//  flags bit5: o is the chunked X {128, 2C, 48, NCH} of the MME prefill path (C = flags >> 16): row t at {., t % C, h, t / C}
//  one index-space point = one head (48); loops over T.
#include "gdn_ops.h"
#if !defined(DECODE) || (defined(GDN_BATCHED) && defined(GDN_PROMPT))
// The sum of squares is replicated in each group of 16 lanes. Use four
// lanes per group for four independent rows. Compute the inverse norms
// for up to 64 rows before switching to the sigmoid table.
__local__ float64 post_inv[16];
static inline void post_rows(tensor o, tensor qkvz, tensor core, int h, int end,
                             int chunked, int CH, float64 wa, float64 wb,
                             uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    const int64 slot = (int64)read_lane_id_4b_b() & 3;
    for (int tb = 0; tb < end; tb += 64) {
        const int limit = tb + 64 < end ? tb + 64 : end;
        for (int base = tb; base < limit; base += 4) {
            float64 packed = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = base + j < limit ? base + j : limit - 1;
                int5 oc = {0, chunked ? t % CH : h, chunked ? h : t, chunked ? t / CH : 0, 0};
                const float64 a = v_f32_ld_tnsr_b(oc, o);
                oc[0] = 64;
                const float64 b = v_f32_ld_tnsr_b(oc, o);
                const float64 ss = REDUCE64(a * a + b * b, P8, P4, P2, P1);
                packed = v_f32_sel_eq_i32_b(slot, j, ss, packed);
            }
            post_inv[(base - tb) >> 2] = v_rsqrt_f32(packed * (1.f / 128.f) + 1e-6f);
        }
        for (int base = tb; base < limit; base += 4) {
            const float64 inv = post_inv[(base - tb) >> 2];
#ifndef GDN_BATCHED
            #pragma unroll
#endif
            for (int j = 0; j < 4; ++j) {
                const int t = base + j;
                int5 oc = {0, chunked ? t % CH : h, chunked ? h : t, chunked ? t / CH : 0, 0};
                const float64 a = v_f32_ld_tnsr_b(oc, o, 0, 0, t < limit);
                oc[0] = 64;
                const float64 b = v_f32_ld_tnsr_b(oc, o, 0, 0, t < limit);
                const float64 r = v_f32_shuffle_b(inv, (uchar256)(0x80 | j), 0, inv);
                const int5 zc = {GDN_Z_BASE + 128 * h, t, 0, 0, 0};
                const float128 z = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz, 0, 0, t < limit));
                float128 res;
                res.v1 = (a * r) * wa * GATE(z.v1);
                res.v2 = (b * r) * wb * GATE(z.v2);
                const int5 cc = {128 * h, t, 0, 0, 0};
                v_bf16_st_tnsr(cc, core, v_convert_f32_to_bf16_all_b(res), 0, t < limit);
            }
        }
    }
}
#endif

#ifdef DECODE
__local__ float64 RV[32];   // a kernel that uses special functions has 16 KB of vector memory for static data and spills together
#ifdef FP8_OUT
__local__ bfloat128 B0[16]; // 4 KB + 8 KB RV = 12 KB static VLM; splits head pair so neither pass spills VRF
#endif
#endif
// -DSCALED (with DECODE, FP8_OUT): qkvz is a raw FP8 product and `rs` {Z} its BF16 scale per channel, as in gdn_prep_dec_gaudi2.c.
#ifdef SCALED
#define RS tensor rs,
#define LDZ(c_, s_) v_bf16_mul_b(v_bf16_ld_tnsr_b(c_, qkvz), s_)
#else
#define RS
#define LDZ(c_, s_) v_bf16_ld_tnsr_b(c_, qkvz)
#endif
#ifdef FP8_OUT
void main(tensor o, tensor qkvz, tensor norm_w, tensor cs, RS tensor core, int T, int flags)
#else
void main(tensor o, tensor qkvz, tensor norm_w, tensor core, int T, int flags)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const float eps = 1e-6f, inv_n = 1.0f / 128.0f;
    int5 wc = {0, 0, 0, 0, 0};
    float64 wa = v_f32_ld_tnsr_b(wc, norm_w); wc[0] = 64; float64 wb = v_f32_ld_tnsr_b(wc, norm_w);
#ifdef FP8_OUT
    // Load scalar cast multiplier through the L2-cached tensor load path (avoids multi-TPC scalar ld_g contention).
    float64 cs0 = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, cs);
    cs0 = v_f32_shuffle_b(cs0, (uchar256)0x80, 0, cs0);
    cs0 = MOVDG_ALL(cs0, 0, 0, 0, 0, cs0);
    float128 cs_pair; cs_pair.v1 = cs0; cs_pair.v2 = cs0;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);
#endif

#ifdef DECODE   // decode / verify build (row-major o, T <= 32; integration): the chunked-X code and the unroll compiled out
    const int chunked = 0, CH = 1; (void)CH; (void)flags;
#else
    const int chunked = flags & 32, CH = chunked ? (flags >> 16) : 1;
#endif
#if defined(DECODE) && defined(FP8_OUT)
    // One index-space point = one pair of adjacent value heads (256 channels -> one FP8 store).
    // Two LUT passes per 16-row tile so rsqrt and sigmoid never thrash the single TPC LUT table.
    for (int hp = idx[0]; hp < idx[0] + isz[0]; ++hp) {
        const int h0 = 2 * hp, h1 = 2 * hp + 1;
#ifdef SCALED
        const bfloat128 rs0 = v_bf16_ld_tnsr_b((int5){GDN_Z_BASE + 128 * h0, 0, 0, 0, 0}, rs), rs1 = v_bf16_ld_tnsr_b((int5){GDN_Z_BASE + 128 * h1, 0, 0, 0, 0}, rs);
#endif
        for (int tb = 0; tb < T; tb += 16) {
            const int te = tb + 16 < T ? tb + 16 : T;
            for (int p = 0; p < 2; ++p) {
                const int h = h0 + p;
ROW_LOOP
                for (int t = tb; t < te; ++t) {
                    int5 oc = POST_COORD(h, t);
                    float64 oa = v_f32_ld_tnsr_b(oc, o); oc[0] = 64; float64 ob = v_f32_ld_tnsr_b(oc, o);
                    float64 ss = REDUCE64(oa * oa + ob * ob, P8, P4, P2, P1);
                    RV[p * 16 + (t - tb)] = v_rsqrt_f32(ss * inv_n + eps);
                }
            }
ROW_LOOP
            for (int t = tb; t < te; ++t) {
                int5 oc0 = POST_COORD(h0, t);
                float64 oa0 = v_f32_ld_tnsr_b(oc0, o); oc0[0] = 64; float64 ob0 = v_f32_ld_tnsr_b(oc0, o);
                float64 r0 = RV[t - tb];
                int5 zc0 = {GDN_Z_BASE + 128 * h0, t, 0, 0, 0};
                float128 z0 = v_convert_bf16_to_f32_all_b(LDZ(zc0, rs0));
                float128 res0;
                res0.v1 = (oa0 * r0) * wa * GATE(z0.v1);
                res0.v2 = (ob0 * r0) * wb * GATE(z0.v2);
                B0[t - tb] = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(res0), cs_v);
            }
ROW_LOOP
            for (int t = tb; t < te; ++t) {
                int5 oc1 = POST_COORD(h1, t);
                float64 oa1 = v_f32_ld_tnsr_b(oc1, o); oc1[0] = 64; float64 ob1 = v_f32_ld_tnsr_b(oc1, o);
                float64 r1 = RV[16 + (t - tb)];
                int5 zc1 = {GDN_Z_BASE + 128 * h1, t, 0, 0, 0};
                float128 z1 = v_convert_bf16_to_f32_all_b(LDZ(zc1, rs1));
                float128 res1;
                res1.v1 = (oa1 * r1) * wa * GATE(z1.v1);
                res1.v2 = (ob1 * r1) * wb * GATE(z1.v2);
                bfloat256 qp;
                qp.v1 = B0[t - tb];
                qp.v2 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(res1), cs_v);
                int5 cc = {256 * hp, t, 0, 0, 0};
                v_f8_st_tnsr(cc, core, convert_bfloat256_to_minifloat256(qp, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            }
        }
    }
#elif defined(GDN_BATCHED) && defined(GDN_PROMPT)
    for (int h = idx[0]; h < idx[0] + isz[0]; ++h)
        post_rows(o, qkvz, core, h, T, 1, 64, wa, wb, P8, P4, P2, P1);
#elif defined(DECODE)
    // ONE special-function table at a time (2026-11-11, level-1 traces): rsqrt and sigmoid are LUT functions and a TPC holds one table;
    // alternating them per row cost this kernel 0.81 ms per 16-row step (0.13 with one table) plus ~8 us of idle time after the node.
    // Per group of heads: every row's rsqrt first (kept in local memory), then every row's gate. Same operations per element, bit-identical.
#if defined(GDN_PROMPT)
    // Direct prompt tiles contain 64, 128 or 256 rows. The final tile
    // includes finite padding. Keep 32 inverse RMS values in local memory
    // before switching from rsqrt to sigmoid for this group.
    for (int h = idx[0]; h < idx[0] + isz[0]; ++h) {
        for (int tb = 0; tb < T; tb += 32) {
ROW_LOOP
            for (int t = tb; t < tb + 32; ++t) {
                int5 oc = POST_COORD(h, t);
                float64 oa = v_f32_ld_tnsr_b(oc, o); oc[0] = 64; float64 ob = v_f32_ld_tnsr_b(oc, o);
                float64 ss = REDUCE64(oa * oa + ob * ob, P8, P4, P2, P1);
                RV[t - tb] = v_rsqrt_f32(ss * inv_n + eps);
            }
ROW_LOOP
            for (int t = tb; t < tb + 32; ++t) {
                int5 oc = POST_COORD(h, t);
                float64 oa = v_f32_ld_tnsr_b(oc, o); oc[0] = 64; float64 ob = v_f32_ld_tnsr_b(oc, o);
                float64 r = RV[t - tb];
                int5 zc = {GDN_Z_BASE + 128 * h, t, 0, 0, 0};
                float128 z = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz));
                float128 res;
                res.v1 = (oa * r) * wa * GATE(z.v1);
                res.v2 = (ob * r) * wb * GATE(z.v2);
                int5 cc = {128 * h, t, 0, 0, 0};
                v_bf16_st_tnsr(cc, core, v_convert_f32_to_bf16_all_b(res));
            }
        }
    }
#else
    const int HG = 32 / (T > 0 ? T : 1) > 0 ? 32 / (T > 0 ? T : 1) : 1;
    for (int hb = idx[0]; hb < idx[0] + isz[0]; hb += HG) {
        const int he = hb + HG < idx[0] + isz[0] ? hb + HG : idx[0] + isz[0];
        for (int h = hb; h < he; ++h)
ROW_LOOP
        for (int t = 0; t < T; ++t) {
            int5 oc = POST_COORD(h, t);
            float64 oa = v_f32_ld_tnsr_b(oc, o); oc[0] = 64; float64 ob = v_f32_ld_tnsr_b(oc, o);
            float64 ss = REDUCE64(oa * oa + ob * ob, P8, P4, P2, P1);
            RV[(h - hb) * T + t] = v_rsqrt_f32(ss * inv_n + eps);
        }
        for (int h = hb; h < he; ++h)
ROW_LOOP
        for (int t = 0; t < T; ++t) {
            int5 oc = POST_COORD(h, t);
            float64 oa = v_f32_ld_tnsr_b(oc, o); oc[0] = 64; float64 ob = v_f32_ld_tnsr_b(oc, o);
            float64 r = RV[(h - hb) * T + t];
            int5 zc = {GDN_Z_BASE + 128 * h, t, 0, 0, 0};
            float128 z = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz));
            float128 res;
            res.v1 = (oa * r) * wa * GATE(z.v1);
            res.v2 = (ob * r) * wb * GATE(z.v2);
            int5 cc = {128 * h, t, 0, 0, 0};
            v_bf16_st_tnsr(cc, core, v_convert_f32_to_bf16_all_b(res));
        }
    }
#endif
#else
    for (int h = idx[0]; h < idx[0] + isz[0]; ++h)
        post_rows(o, qkvz, core, h, T, chunked, CH, wa, wb, P8, P4, P2, P1);
#endif
}
