// Sigmoid and SiLU of BF16 vectors from the function tables, shared by the Muse Glimmer activation, attention-gate and
// attention-output kernels. (mg_sigmoid.h has a sigmoid without tables, for kernels that need the large local memory.)
//   sigmoid(g) = (1 + tanh(g / 2)) / 2,   silu(g) = (g + |g| tanh(|g| / 2)) / 2
// tanh comes from the function table of the special function unit, which holds tanh(x) / x below 1 and tanh(x) from 1 to 8, 64
// intervals an octave: a line through each interval is enough, because a BF16 x lies on the start of an interval or halfway into it.
//   tanh(x) = min(x, 1) r(x),  x = min(|g| / 2, 7.97)
// The halves stay on the exponents, where a power of two that comes with the gate (FP8 products) goes too.
// A loop takes the function in two stages, so that the lookups of the next vectors run beside the products of these:
//   SIG_A(i, g, h)  leaves m_i = min(x, 1) and r_i of vector i, x = |g| h with h half the factor on the gate;
//   SIG_W(i)        1 + sign tanh = 2 sigmoid, once SIG_SIGN(i, g) has given m_i the sign of g;
//   SIG_SILU(i, g)  g + |g| tanh = silu(2 h g) / h.
// Both results are rounded to BF16. Where |g| > 16 the smaller tail stays at 1.2e-7 of the larger one.
// TODO(rusty-bends-overhaul): for every BF16 g the BF16 rounding of sigmoid(g) and of g * sigmoid(g)
// is a fixed table (the simulator case pins a digest of both over all 65536 encodings and bounds the
// distance from the correctly rounded value).
#ifndef SIGMOID_LUT_H
#define SIGMOID_LUT_H
#define SIG_XMAX 7.96875f          // the largest BF16 number below 8, where the table ends
static inline float128 sig_pair(const float64 a, const float64 b) { float128 r; r.v1 = a; r.v2 = b; return r; }
#define SIG_ENTRY(x_) v_f32_get_lut_entry_and_interval_start_b(x_, 17, e_func_variant_tanh << 13, (uint64_float64_pair_t){0}, 1, 0)
static inline float128 sig_r(const bfloat128 x)
{
    const float128 f = v_convert_bf16_to_f32_all_b(x);
    const uint64_float64_pair_t e1 = SIG_ENTRY(f.v1), e2 = SIG_ENTRY(f.v2);
    const float128 d = v_f32_sub_x2_b(f, e1.v2, e2.v2);
    const float64 a1 = v_f32_lookup_1c(e1.v1, e_fp32_tanh, SW_BV32, 0, 1, 0), a2 = v_f32_lookup_1c(e2.v1, e_fp32_tanh, SW_BV32, 0, 1, 0);
    const float64_pair_t c1 = v_f32_lookup_2c(e1.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0);
    const float64_pair_t c2 = v_f32_lookup_2c(e2.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0);
    return sig_pair(v_f32_mac_b(c1.v1, d.v1, a1, 0, 1, 0), v_f32_mac_b(c2.v1, d.v2, a2, 0, 1, 0));
}
#define SIG_A(i_, g_, h_) { const bfloat128 _x = v_bf16_min_b(v_bf16_mul_b(v_bf16_abs_b(g_), h_), (bfloat128)SIG_XMAX); \
    m##i_ = v_bf16_min_b(_x, (bfloat128)1.0f); r##i_ = sig_r(_x); }
#define SIG_SIGN(i_, g_) m##i_ = v_bf16_form_fp_num_b(m##i_, g_, m##i_, 0);
#define SIG_W(i_) v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b( \
    v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(m##i_), r##i_.v1, r##i_.v2, sig_pair(1.0f, 1.0f), 0, 1, 0)))
#define SIG_SILU(i_, g_) v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(v_bf16_mul_acc32_b(v_bf16_abs_b(g_), m##i_), r##i_.v1, r##i_.v2, \
    v_convert_bf16_to_f32_all_b(g_), 0, 1, 0))
// bf16(sigmoid(g)) as F32 values.
static inline float128 mg_gate(const bfloat128 gb)
{
    bfloat128 m0;
    float128 r0;
    SIG_A(0, gb, (bfloat128)0.5f)
    SIG_SIGN(0, gb)
    return v_f32_mul_x2_b(SIG_W(0), 0.5f, 0.5f);
}
#endif
