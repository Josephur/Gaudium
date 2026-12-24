// Sigmoid of a BF16 vector in F32, shared by the Muse Glimmer activation and attention-gate kernels.
// Zero SFU LUTs: no table lookup, so the kernels keep the large local memory.
//
//   e = exp(-|g|) (|g| clamped to 87), sigmoid = 1 / (1 + e) for g >= 0 and e / (1 + e) for g < 0.
//
// The work is arranged so that almost every step is one dual instruction over both F32 halves of
// the vector (mul x2, mac x2, add x2), with constants as immediates rather than as accumulators:
//   * the sign and the clamp are applied in BF16, on all 128 lanes at once;
//   * the power of two comes from adding 1.5 * 2^23: the sum is the rounded integer, and its low
//     mantissa bits shifted left by 23 are the exponent offset;
//   * the reduced argument u = d - z ln2 (two constants) has |u| <= 0.347, and exp(u) - 1 is summed
//     power by power, degree 6, onto u;
//   * 1 / a for a = 1 + e in (1, 2] starts from the quadratic of least relative error (1.02 %) and
//     takes two Newton steps y <- 2y - a y^2 (error to the fourth power, below F32 resolution).
// TODO(rusty-bends-overhaul): for every BF16 g the BF16 rounding of sigmoid(g) and of g * sigmoid(g)
// is a fixed table (the simulator case pins a digest of both over all 65536 encodings and bounds the
// distance from the correctly rounded value).
#ifndef MG_SIGMOID_H
#define MG_SIGMOID_H
#define MG_SIG_MAGIC 12582912.0f          // 1.5 * 2^23: one unit in the last place is 1.0
#define MG_SIG_K0 2.1212121212f
#define MG_SIG_K1 1.4545454545f
#define MG_SIG_K2 0.3232323232f
// exp(d) for d in [-87, 0].
static inline float128 mg_exp(const float128 d)
{
    const float128 t = v_f32_add_x2_b(v_f32_mul_x2_b(d, 1.44269504088896341f, 1.44269504088896341f), MG_SIG_MAGIC, MG_SIG_MAGIC);
    const int64 s1 = v_i32_shl_b(*(const int64*)&t.v1, 23, 0, 0, 1, 0);
    const int64 s2 = v_i32_shl_b(*(const int64*)&t.v2, 23, 0, 0, 1, 0);
    const float128 z = v_f32_add_x2_b(t, -MG_SIG_MAGIC, -MG_SIG_MAGIC);
    float128 u = v_f32_mac_x2_b(z, -0.693359375f, -0.693359375f, d, 0, 1, 0);
    u = v_f32_mac_x2_b(z, 2.12194440e-4f, 2.12194440e-4f, u, 0, 1, 0);
    float128 pw = v_f32_mul_x2_b(u, u.v1, u.v2);
    float128 q = v_f32_mac_x2_b(pw, 0.49999991059303284f, 0.49999991059303284f, u, 0, 1, 0);
    pw = v_f32_mul_x2_b(pw, u.v1, u.v2);
    q = v_f32_mac_x2_b(pw, 0.1666642129421234f, 0.1666642129421234f, q, 0, 1, 0);
    pw = v_f32_mul_x2_b(pw, u.v1, u.v2);
    q = v_f32_mac_x2_b(pw, 0.04166822507977486f, 0.04166822507977486f, q, 0, 1, 0);
    pw = v_f32_mul_x2_b(pw, u.v1, u.v2);
    q = v_f32_mac_x2_b(pw, 0.008374780416488647f, 0.008374780416488647f, q, 0, 1, 0);
    pw = v_f32_mul_x2_b(pw, u.v1, u.v2);
    q = v_f32_mac_x2_b(pw, 0.0013836704893037677f, 0.0013836704893037677f, q, 0, 1, 0);
    const float128 p = v_f32_add_x2_b(q, 1.0f, 1.0f);                             // exp(u)
    const int64 b1 = v_i32_add_b(*(const int64*)&p.v1, s1, 0, 0, 1, 0);
    const int64 b2 = v_i32_add_b(*(const int64*)&p.v2, s2, 0, 0, 1, 0);
    float128 e;
    e.v1 = *(const float64*)&b1;
    e.v2 = *(const float64*)&b2;
    return e;
}
// sigmoid(gf), given d = -min(|gf|, 87).
static inline float128 mg_sigmoid_at(const float128 d, const float128 gf)
{
    const float128 e = mg_exp(d);                                                 // exp(-|g|)
    const float128 an = v_f32_add_x2_b(v_f32_mul_x2_b(e, -1.0f, -1.0f), -1.0f, -1.0f);   // -(1 + e)
    float128 y = v_f32_mul_x2_b(an, MG_SIG_K1, MG_SIG_K1);
    y = v_f32_mac_x2_b(v_f32_mul_x2_b(an, an.v1, an.v2), MG_SIG_K2, MG_SIG_K2, y, 0, 1, 0);
    y = v_f32_add_x2_b(y, MG_SIG_K0, MG_SIG_K0);
    float128 w = v_f32_mul_x2_b(an, y.v1, y.v2);
    y = v_f32_mac_x2_b(y, w.v1, w.v2, v_f32_mul_x2_b(y, 2.0f, 2.0f), 0, 1, 0);
    w = v_f32_mul_x2_b(an, y.v1, y.v2);
    y = v_f32_mac_x2_b(y, w.v1, w.v2, v_f32_mul_x2_b(y, 2.0f, 2.0f), 0, 1, 0);    // 1 / (1 + e)
    float128 h;
    h.v1 = v_f32_sel_less_f32_b(gf.v1, 0.0f, e.v1, 1.0f, 0, 0, 1, 0);
    h.v2 = v_f32_sel_less_f32_b(gf.v2, 0.0f, e.v2, 1.0f, 0, 0, 1, 0);
    return v_f32_mul_x2_b(h, y.v1, y.v2);
}
// sigmoid(g): gb is the BF16 vector, gf the same values in F32.
static inline float128 mg_sigmoid(const bfloat128 gb, const float128 gf)
{
    const bfloat128 nb = v_bf16_max_b((bfloat128)v_i16_or_b((short128)gb, (short128)(short)0x8000), (bfloat128)-87.0f);
    return mg_sigmoid_at(v_convert_bf16_to_f32_all_b(nb), gf);                    // -min(|g|, 87)
}
// The F32 values of x after a rounding to BF16.
#define MG_RBF(x_) v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x_))
// bf16(sigmoid(g)) and bf16(g * sigmoid(g)), as F32 values.
static inline float128 mg_gate(const bfloat128 gb)
{
    return MG_RBF(mg_sigmoid(gb, v_convert_bf16_to_f32_all_b(gb)));
}
static inline float128 mg_silu(const bfloat128 gb)
{
    const float128 gf = v_convert_bf16_to_f32_all_b(gb);
    const float128 s = mg_sigmoid(gb, gf);
    return MG_RBF(v_f32_mul_x2_b(gf, s.v1, s.v2));
}
#endif
