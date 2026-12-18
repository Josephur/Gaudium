// Complete two adjacent heads per FP8 store. The ratio tensor is FP32.
// core[t, 256 hp + i] = fp8(bf16(((o * r) * w) * (g * sigmoid(g))) * bf16(cs)) for heads 2 hp and 2 hp + 1, g = bf16 gate from qkvz.
//
// Software-pipelined form of the per-row kernel, bit-identical to it. Every lane gets the same floating-point operations in the
// same order; only the schedule changes:
//  - The sigmoid is v_sigmoid_f32 (tpc-special.h) written out for both 64-lane halves of a head, using the x2 VPU forms where an
//    operation covers both halves. It is split in two stages: stage A (|x|, the LUT lookups and the two polynomial steps) runs for
//    row t + 1 while stage B (selections, sign, final 0.5 + 0.5 tanh) and the product of row t run, and the raw z of row t + 2 is
//    loaded in the same iteration, so the lookup latency of one row hides behind the arithmetic of the previous one.
//  - Three selections of v_sigmoid_f32 are written in an equivalent form (no arithmetic change; all 65536 bf16 gate inputs give
//    bit-identical sigmoid and gate * sigmoid in the simulator):
//      (exponent(x) < 0) is tested as (|x| < 1);
//      (|x| >= 8 ? (|x| < 9 ? K : r) : r) followed by (|x| >= 9 ? 1 : .) is (|x| >= 8 ? K : r) followed by the same 1 selection;
//      the sign for form_fp_num comes from g instead of g * 0.5 (equal for every non-NaN lane; NaN lanes are replaced at the end).
#include "gdn_shape.h"
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))

static inline float128 pair64(float64 a, float64 b) { float128 r; r.v1 = a; r.v2 = b; return r; }

// sigmoid stage A for both halves of one head: input -> (|x|, polynomial r), x = input * 0.5
struct sig2_mid { float128 ax, r; };
static inline sig2_mid sig2_a(float128 in)
{
    const float64 h05 = 0.5f;
    const float128 x = v_f32_mul_x2_b(in, h05, h05);
    const float64 ax1 = v_f32_abs_b(x.v1, 0, 0, 1, 0), ax2 = v_f32_abs_b(x.v2, 0, 0, 1, 0);
    const uint64_float64_pair_t t1 = v_f32_get_lut_entry_and_interval_start_b(ax1, 17, e_func_variant_tanh << 13,
                                                                              (uint64_float64_pair_t){0}, 1, 0);
    const uint64_float64_pair_t t2 = v_f32_get_lut_entry_and_interval_start_b(ax2, 17, e_func_variant_tanh << 13,
                                                                              (uint64_float64_pair_t){0}, 1, 0);
    const float128 val = v_f32_sub_x2_b(pair64(ax1, ax2), t1.v2, t2.v2);                   // |x| - interval start
    const float64 c0a = v_f32_lookup_1c(t1.v1, e_fp32_tanh, SW_BV32, 0, 1, 0);
    const float64 c0b = v_f32_lookup_1c(t2.v1, e_fp32_tanh, SW_BV32, 0, 1, 0);
    const float64_pair_t c12a = v_f32_lookup_2c(t1.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0);
    const float64_pair_t c12b = v_f32_lookup_2c(t2.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0);
    const float64 ra = v_f32_mac_b(c12a.v2, val.v1, c12a.v1, 0, 1, 0);                    // C1 + C2 * v
    const float64 rb = v_f32_mac_b(c12b.v2, val.v2, c12b.v1, 0, 1, 0);
    sig2_mid out;
    out.r = v_f32_mac_x2_b(pair64(ra, rb), val.v1, val.v2, pair64(c0a, c0b), 0, 1, 0);    // C0 + r * v
    out.ax = pair64(ax1, ax2);
    return out;
}
// the selections after the polynomial, for one half (r already has the |x| < 1 scaling applied)
static inline float64 tanh_tail(float64 r, float64 ax, float64 sign_src)
{
    r = v_f32_sel_geq_f32_b(ax, 8.0f, 0.999999881f, r, 0, 0, 1, 0);
    r = v_f32_sel_geq_f32_b(ax, 9.0f, 1.0f, r, 0, 0, 1, 0);
    r = v_f32_form_fp_num_b(r, sign_src, r, 0x0, 0, 1, 0);
    const uint64 nan_bits = 0x7fffffff;
    return v_f32_sel_grt_u32_b(*((uint64*)&ax), 0x7f800000, *((float64*)&nan_bits), r, 0, 0, 1, 0);
}
// sigmoid stage B: (input, |x|, r) -> 0.5 + 0.5 tanh(x)
static inline float128 sig2_b(float128 in, float128 ax, float128 r)
{
    const float64 h05 = 0.5f;
    const float128 m = v_f32_mul_x2_b(r, ax.v1, ax.v2);                                    // r * |x|, kept where |x| < 1
    float64 r1 = v_f32_sel_less_f32_b(ax.v1, 1.0f, m.v1, r.v1, 0, 0, 1, 0);
    float64 r2 = v_f32_sel_less_f32_b(ax.v2, 1.0f, m.v2, r.v2, 0, 0, 1, 0);
    r1 = tanh_tail(r1, ax.v1, in.v1);
    r2 = tanh_tail(r2, ax.v2, in.v2);
    return v_f32_mac_x2_b(pair64(r1, r2), h05, h05, pair64(h05, h05), 0, 1, 0);          // 0.5 + tanh * 0.5
}
// ((o * r) * w) * gs for one head, cast to bf16 and scaled by the cast multiplier
static inline bfloat128 finish(tensor o, tensor r, float64 wa, float64 wb, bfloat128 scale, float128 gs, int h, int t)
{
    int5 oc = {0, t & 63, h, t >> 6, 0};
    float64 a = v_f32_ld_tnsr_b(oc, o);
    oc[0] = 64;
    float64 b = v_f32_ld_tnsr_b(oc, o);
    int5 rc = {0, t, h, 0, 0};
    float64 inv = v_f32_ld_tnsr_b(rc, r);
    float128 ab; ab.v1 = a; ab.v2 = b;
    float128 value = v_f32_mul_x2_b(v_f32_mul_x2_b(v_f32_mul_x2_b(ab, inv, inv), wa, wb), gs.v1, gs.v2);
    return v_bf16_mul_b(v_convert_f32_to_bf16_all_b(value), scale);
}
void main(tensor o, tensor qkvz, tensor norm_w, tensor cs, tensor r, tensor core, int T)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    int5 wc = {0, 0, 0, 0, 0};
    float64 wa = v_f32_ld_tnsr_b(wc, norm_w); wc[0] = 64; float64 wb = v_f32_ld_tnsr_b(wc, norm_w);

    // Load scalar cast multiplier through the L2-cached tensor load path (avoids multi-TPC scalar ld_g contention).
    float64 cs0 = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, cs);
    cs0 = v_f32_shuffle_b(cs0, (uchar256)0x80, 0, cs0);
    cs0 = MOVDG_ALL(cs0, 0, 0, 0, 0, cs0);
    float128 cs_pair; cs_pair.v1 = cs0; cs_pair.v2 = cs0;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);

    for (int hp = idx[0]; hp < idx[0] + isz[0]; ++hp) {
        if (T <= 0) continue;
        // row 0 through stage A
        int5 zc = {GDN_QKV + 256 * hp, 0, 0, 0, 0};
        float128 g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz));
        zc[0] += 128;
        float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz));
        sig2_mid m0 = sig2_a(g0), m1 = sig2_a(g1);
        // raw z of row 1 (loads past the last row are clamped to it)
        zc[1] = (T > 1) ? 1 : 0;
        bfloat128 zb1 = v_bf16_ld_tnsr_b(zc, qkvz);
        zc[0] -= 128;
        bfloat128 zb0 = v_bf16_ld_tnsr_b(zc, qkvz);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const int tnn = (t + 2 < T) ? t + 2 : T - 1;
            const float128 ng0 = v_convert_bf16_to_f32_all_b(zb0), ng1 = v_convert_bf16_to_f32_all_b(zb1);   // row t + 1
            int5 zn = {GDN_QKV + 256 * hp, tnn, 0, 0, 0};
            zb0 = v_bf16_ld_tnsr_b(zn, qkvz);
            zn[0] += 128;
            zb1 = v_bf16_ld_tnsr_b(zn, qkvz);
            const sig2_mid n0 = sig2_a(ng0), n1 = sig2_a(ng1);
            const float128 s0 = sig2_b(g0, m0.ax, m0.r), s1 = sig2_b(g1, m1.ax, m1.r);
            bfloat256 qp;
            qp.v1 = finish(o, r, wa, wb, cs_v, v_f32_mul_x2_b(g0, s0.v1, s0.v2), 2 * hp, t);
            qp.v2 = finish(o, r, wa, wb, cs_v, v_f32_mul_x2_b(g1, s1.v1, s1.v2), 2 * hp + 1, t);
            int5 cc = {256 * hp, t, 0, 0, 0};
            v_f8_st_tnsr(cc, core, convert_bfloat256_to_minifloat256(qp, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            g0 = ng0; g1 = ng1; m0 = n0; m1 = n1;
        }
    }
}
