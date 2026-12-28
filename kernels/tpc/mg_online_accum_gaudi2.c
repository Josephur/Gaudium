// gaudium_mg_online_accum: FlashAttention-2 normalized online merge of one 16384-key chunk's
// two 8192-key UNNORMALIZED BF16 PV halves (pv0 + pv1 = lc * O_chunk) into ping-pong F32 accumulators.
// EXPD uses a Cody-Waite reduction. The reciprocal uses the SFU.
// in0 pv0 bf16 {128, R, 2}, in1 pv1 bf16 {128, R, 2},
// in2 ml f32 {128, R, 2} (0..63 = m, 64..127 = l),
// in3 acc_o_in f32 {128, R, 2}, in4 acc_ml_in f32 {128, R, 2},
// out0 acc_o_out f32 {128, R, 2}, out1 acc_ml_out f32 {128, R, 2}.
// index space 1-D {2 * R}. scalars: R, first (1 = initialize from chunk 0, 0 = merge with acc_in).
#define EXPD(d_) ({ float64 _d = v_f32_max_b((d_), -87.0f); \
    float64 _z = v_f32_nearbyint_b(_d * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 _r = v_f32_mac_b(_z, -0.693359375f, _d, 0, 1, 0); _r = v_f32_mac_b(_z, 2.12194440e-4f, _r, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.04166822507977486f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)0.1666642129421234f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.49999991059303284f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })
#define RECIP(a_) ({ float64 _a = (a_); float64 _q = v_reciprocal_f32(_a); _q + _q * (1.0f - _a * _q); })

void main(
    tensor pv0, tensor pv1, tensor ml, tensor acc_o_in, tensor acc_ml_in,
    tensor acc_o_out, tensor acc_ml_out,
    int R, int first)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();

    // Pair independent rows so both paths share the same two reciprocal sites.
    // For an odd tail repeat the last valid loads and suppress its second store.
    const int end = idx[0] + isz[0];
    for (int pp = idx[0]; pp < end; pp += 2) {
        float64 m[2], l[2], old[2], cur[2], ml_m[2], alpha[2], beta[2], norm[2];
        float128 pv[2], prev[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = s_i32_min(pp + j, end - 1);
            const int g = i >= R;
            const int5 c = {0, i - g * R, g, 0, 0}, d = {64, i - g * R, g, 0, 0};
            const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, pv0));
            const float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, pv1));
            pv[j] = v_f32_add_x2_b(a, b.v1, b.v2);
            m[j] = v_f32_ld_tnsr_b(c, ml);
            l[j] = v_f32_ld_tnsr_b(d, ml);
            norm[j] = v_f32_max_b(l[j], 1e-30f);
        }
        if (!first) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = s_i32_min(pp + j, end - 1);
                const int g = i >= R;
                const int5 c = {0, i - g * R, g, 0, 0}, d = {64, i - g * R, g, 0, 0};
                prev[j].v1 = v_f32_ld_tnsr_b(c, acc_o_in);
                prev[j].v2 = v_f32_ld_tnsr_b(d, acc_o_in);
                old[j] = v_f32_ld_tnsr_b(c, acc_ml_in);
                cur[j] = v_f32_ld_tnsr_b(d, acc_ml_in);
                ml_m[j] = v_f32_max_b(old[j], m[j]);
                alpha[j] = cur[j] * EXPD(old[j] - ml_m[j]);
                beta[j] = EXPD(m[j] - ml_m[j]);
                norm[j] = alpha[j] + l[j] * beta[j];
            }
        }
        float64 inv[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) inv[j] = RECIP(norm[j]);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = pp + j, g = i >= R;
            const int5 c = {0, i - g * R, g, 0, 0}, d = {64, i - g * R, g, 0, 0};
            float128 o;
            if (first) {
                o = v_f32_mul_x2_b(pv[j], inv[j], inv[j]);
            } else {
                const float64 wp = alpha[j] * inv[j], wc = beta[j] * inv[j];
                const float64 ae = wp * prev[j].v1 + wc * pv[j].v1;
                const float64 ao = wp * prev[j].v2 + wc * pv[j].v2;
                // A masked chunk has l == 0 and retains the previous state.
                o.v1 = v_f32_sel_less_f32_b(l[j], 0.5f, prev[j].v1, ae);
                o.v2 = v_f32_sel_less_f32_b(l[j], 0.5f, prev[j].v2, ao);
                m[j] = v_f32_sel_less_f32_b(l[j], 0.5f, old[j], ml_m[j]);
                l[j] = v_f32_sel_less_f32_b(l[j], 0.5f, cur[j], norm[j]);
            }
            v_f32_st_tnsr(c, acc_o_out, o.v1, 0, i < end);
            v_f32_st_tnsr(d, acc_o_out, o.v2, 0, i < end);
            v_f32_st_tnsr(c, acc_ml_out, m[j], 0, i < end);
            v_f32_st_tnsr(d, acc_ml_out, l[j], 0, i < end);
        }
    }
}
