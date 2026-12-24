// The soft-capped SwiGLU of the Inkling 2 experts over routed slots (Direct): one row of a slot is one row of one expert.
//   a[i] = bf16( cap(g, cg) sigmoid(g) cap(u, cu) ),   cap(x, c) = c tanh(x / c)
// The route weight is not here: the combine applies it to the down product, so a row's activation does not depend on its slot.
//  in0 gu  bf16 {2 F / P, C, B, P}   both halves of the gate-up product in P pieces: piece q holds the gate channels q F / P ..,
//                                    then the same up channels
//  in1 cnt i32 {B}                   live rows of each slot
//  out0 a  bf16 {F, C, B}            rows from cnt[b] on are left as they are
//  index space {24}: point g takes the g-th of 24 equal runs of the live rows, wherever their slots are, so the few slots that hold
//  most rows occupy every core.   scalars: cg, cu (f32 bits)
// -DFP8: the products ran on codes. value of a row's channel = gu * xs[row] * ws[channel of the slot's expert]; the result is
//   FP8 codes with one scale a row, amax / 240:
//  in0 gu   bf16 {2 F / P, C, B, P}   piece q in blocks of 256 channels: 128 gate channels and then the same up channels
//  in1 cnt  i32 {B}    in2 words i32 {B}   the expert of a slot in the low half
//  in3 xs   f32 {1, C, B}             in4 ws bf16 {2 F / P, NE, P}, powers of two
//  out0 a   fp8 {F, C, B}             out1 as f32 {1, C, B}
#include "mg_sigmoid.h"
#ifdef FP8
#include "moe_w4_common.h"
#endif
#define SHARES 24
#define PIECES 3
#define MAX_SLOTS 64
// tanh(x k): 2 sigmoid(2 x k) - 1, and the odd series below 1/8, where that would cancel
static inline float128 tanh_of(const float128 x, const float k)
{
    float128 a, n, one, r;
    a.v1 = v_f32_abs_b(x.v1); a.v2 = v_f32_abs_b(x.v2);
    a = v_f32_mul_x2_b(a, k, k);
    n = v_f32_mul_x2_b(a, -2.0f, -2.0f);
    n.v1 = v_f32_max_b(n.v1, -87.0f); n.v2 = v_f32_max_b(n.v2, -87.0f);
    one.v1 = 1.0f; one.v2 = 1.0f;
    const float128 s = mg_sigmoid_at(n, one), big = v_f32_add_x2_b(v_f32_mul_x2_b(s, 2.0f, 2.0f), -1.0f, -1.0f);
    const float128 a2 = v_f32_mul_x2_b(a, a.v1, a.v2);
    float128 q = v_f32_add_x2_b(v_f32_mul_x2_b(a2, 0.13333333333f, 0.13333333333f), -0.33333333333f, -0.33333333333f);
    q = v_f32_add_x2_b(v_f32_mul_x2_b(q, a2.v1, a2.v2), 1.0f, 1.0f);
    q = v_f32_mul_x2_b(q, a.v1, a.v2);
    r.v1 = v_f32_sel_less_f32_b(a.v1, 0.125f, q.v1, big.v1); r.v2 = v_f32_sel_less_f32_b(a.v2, 0.125f, q.v2, big.v2);
    a = v_f32_mul_x2_b(r, -1.0f, -1.0f);
    r.v1 = v_f32_sel_less_f32_b(x.v1, 0.0f, a.v1, r.v1); r.v2 = v_f32_sel_less_f32_b(x.v2, 0.0f, a.v2, r.v2);
    return r;
}
__local__ int LIVE[MAX_SLOTS];

#ifdef FP8
#define MAX_VECTORS 16
__local__ float64 SG[2 * MAX_VECTORS], SU[2 * MAX_VECTORS], HV[2 * MAX_VECTORS];
#define MAX64(a_, P8_, P4_, P2_, P1_) ({                  \
    float64 _m = DGMAX((a_), P8_, P4_, P2_, P1_);         \
    _m = v_f32_max_b(_m, MOVDG_F(_m, 1, 0, 3, 2));        \
    _m = v_f32_max_b(_m, MOVDG_F(_m, 2, 3, 0, 1));        \
    _m; })
void main(tensor gu, tensor cnt, tensor words, tensor xs, tensor ws, tensor a, tensor as, int cg_bits, int cu_bits)
#else
void main(tensor gu, tensor cnt, tensor a, int cg_bits, int cu_bits)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const float cg = *(float*)&cg_bits, cu = *(float*)&cu_bits, icg = 1.0f / cg, icu = 1.0f / cu;
    const float cc = cg * cu;
    const int C = get_dim_size(a, 1), W = get_dim_size(gu, 0) / 2, B = get_dim_size(cnt, 0);
    if (B > MAX_SLOTS || get_dim_size(gu, 3) != PIECES) return;
    int total = 0;
    __global__ int* in = (__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), cnt);
    for (int b = 0; b < B; ++b) {
        int n = s_i32_ld_g_inc(&in, 0, 0, 1, 0);
        n = s_i32_min(s_i32_max(n, 0), C);
        LIVE[b] = n;
        total += n;
    }
    // TODO(rusty-bends-overhaul): the runs [total g / 24, total (g + 1) / 24) cover every live row once.
    const int lo = (int)((unsigned)(total * off[0]) / SHARES), hi = (int)((unsigned)(total * (off[0] + sz[0])) / SHARES);
#ifdef FP8
    const int NV = PIECES * W >> 7, VP = W >> 7, NE = get_dim_size(ws, 1);
    if (NV >= MAX_VECTORS) return;
    HV[2 * NV] = 0.0f; HV[2 * NV + 1] = 0.0f;   // (an odd last vector is stored as half a code vector)
    const uchar256 P8 = xor_pat16(8), P4 = xor_pat16(4), P2 = xor_pat16(2), P1 = xor_pat16(1);
#endif
    int first = 0;   // live rows before slot b
#pragma nounroll
    for (int b = 0; b < B && first < hi; ++b) {
        const int n = LIVE[b], from = s_i32_max(lo - first, 0), to = s_i32_min(hi - first, n);
        first += n;
#ifdef FP8
        if (from >= to) continue;
        int e = s_i32_ld_g(gen_addr(((int5){b, 0, 0, 0, 0}), words)) & 0xffff;
        if (e >= NE) e = 0;
#pragma nounroll
        for (int v = 0; v < NV; ++v) {
            const int at = 256 * (v % VP), q = v / VP;
            const float128 sg = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(((int5){at, e, q, 0, 0}), ws), SW_LINEAR);
            const float128 su = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(((int5){at + 128, e, q, 0, 0}), ws), SW_LINEAR);
            SG[2 * v] = sg.v1; SG[2 * v + 1] = sg.v2; SU[2 * v] = su.v1; SU[2 * v + 1] = su.v2;
        }
#pragma nounroll
        for (int c = from; c < to; ++c) {
            const float64 x = s_f32_ld_g(gen_addr(((int5){0, c, b, 0, 0}), xs));
            float64 top = 0.0f;
#pragma nounroll
            for (int v = 0; v < NV; ++v) {
                const int at = 256 * (v % VP), q = v / VP;
                float128 g = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(((int5){at, c, b, q, 0}), gu), SW_LINEAR);
                float128 u = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(((int5){at + 128, c, b, q, 0}), gu), SW_LINEAR);
                g = v_f32_mul_x2_b(g, x * SG[2 * v], x * SG[2 * v + 1]);
                u = v_f32_mul_x2_b(u, x * SU[2 * v], x * SU[2 * v + 1]);
                float128 d;
                d.v1 = v_f32_max_b(-v_f32_abs_b(g.v1), -87.0f); d.v2 = v_f32_max_b(-v_f32_abs_b(g.v2), -87.0f);
                const float128 tu = tanh_of(u, icu), si = mg_sigmoid_at(d, g);
                float128 r = tanh_of(g, icg);
                r = v_f32_mul_x2_b(v_f32_mul_x2_b(r, si.v1, si.v2), tu.v1, tu.v2);
                r = v_f32_mul_x2_b(r, cc, cc);
                HV[2 * v] = r.v1; HV[2 * v + 1] = r.v2;
                top = v_f32_max_b(top, v_f32_max_b(v_f32_abs_b(r.v1), v_f32_abs_b(r.v2)));
            }
            const float64 amax = MAX64(top, P8, P4, P2, P1);
            const float64 inv = v_f32_sel_grt_f32_b(amax, W4_AMIN, RECIP(amax) * 240.0f, 0.0f);
#pragma nounroll
            for (int v = 0; v < NV; v += 2) {
                float256 q;
                q.v1 = HV[2 * v] * inv; q.v2 = HV[2 * v + 1] * inv; q.v3 = HV[2 * v + 2] * inv; q.v4 = HV[2 * v + 3] * inv;
                v_f8_st_tnsr(((int5){128 * v, c, b, 0, 0}), a, convert_float256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            }
            v_f32_st_tnsr(((int5){0, c, b, 0, 0}), as, v_f32_sel_grt_f32_b(amax, W4_AMIN, amax * (1.0f / 240.0f), 1.0f));
        }
#else
#pragma nounroll
        for (int c = from; c < to; ++c) {
#pragma nounroll
            for (int i = 0; i < W; i += 128) {
#pragma nounroll   // (three at a time spill: slower)
                for (int q = 0; q < PIECES; ++q) {
                    const bfloat128 gb = v_bf16_ld_tnsr_b(((int5){i, c, b, q, 0}), gu);
                    const float128 g = v_convert_bf16_to_f32_all_b(gb), u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){W + i, c, b, q, 0}), gu));
                    const float128 tu = tanh_of(u, icu), si = mg_sigmoid(gb, g);
                    float128 r = tanh_of(g, icg);
                    r = v_f32_mul_x2_b(v_f32_mul_x2_b(r, si.v1, si.v2), tu.v1, tu.v2);
                    r = v_f32_mul_x2_b(r, cc, cc);
                    v_bf16_st_tnsr(((int5){q * W + i, c, b, 0, 0}), a, v_convert_f32_to_bf16_all_b(r, SW_RHNE));
                }
            }
        }
#endif
    }
}
