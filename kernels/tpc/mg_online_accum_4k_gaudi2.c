// gaudium_mg_online_accum_4k: FlashAttention-2 normalized online merge of one 4,096-key
// SRAM page's per-head UNNORMALIZED BF16 PV (pv_h0, pv_h1) into ping-pong F32 accumulators.
// Zero SFU LUTs (Cody-Waite EXPD).
// in0 pv_h0 bf16 {128, R}, in1 pv_h1 bf16 {128, R},
// in2 ml f32 {128, R, 2} (0..63 = m, 64..127 = l),
// in3 acc_o_in f32 {128, R, 2}, in4 acc_ml_in f32 {128, R, 2},
// out0 acc_o_out f32 {128, R, 2}, out1 acc_ml_out f32 {128, R, 2}.
// index space 1-D {2 * R}. scalars: R, first (1 = initialize, 0 = merge).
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
    tensor pv_h0, tensor pv_h1, tensor ml, tensor acc_o_in, tensor acc_ml_in,
    tensor acc_o_out, tensor acc_ml_out,
    int R, int first)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();

    for (int pp = idx[0]; pp < idx[0] + isz[0]; ++pp) {
        const int g = pp / R;
        const int row = pp - g * R;

        const float128 pvf = v_convert_bf16_to_f32_all_b(
            g == 0
                ? v_bf16_ld_tnsr_b(((int5){0, row, 0, 0, 0}), pv_h0)
                : v_bf16_ld_tnsr_b(((int5){0, row, 0, 0, 0}), pv_h1));
        const float64 pve = pvf.v1;
        const float64 pvo = pvf.v2;
        const float64 mc = v_f32_ld_tnsr_b(((int5){0, row, g, 0, 0}), ml);
        const float64 lc = v_f32_ld_tnsr_b(((int5){64, row, g, 0, 0}), ml);

        if (first) {
            const float64 inv_c = RECIP(v_f32_max_b(lc, 1e-30f));
            v_f32_st_tnsr(((int5){0, row, g, 0, 0}), acc_o_out, pve * inv_c);
            v_f32_st_tnsr(((int5){64, row, g, 0, 0}), acc_o_out, pvo * inv_c);
            v_f32_st_tnsr(((int5){0, row, g, 0, 0}), acc_ml_out, mc);
            v_f32_st_tnsr(((int5){64, row, g, 0, 0}), acc_ml_out, lc);
        } else {
            const float64 ae_in = v_f32_ld_tnsr_b(((int5){0, row, g, 0, 0}), acc_o_in);
            const float64 ao_in = v_f32_ld_tnsr_b(((int5){64, row, g, 0, 0}), acc_o_in);
            const float64 mp = v_f32_ld_tnsr_b(((int5){0, row, g, 0, 0}), acc_ml_in);
            const float64 lp = v_f32_ld_tnsr_b(((int5){64, row, g, 0, 0}), acc_ml_in);

            const float64 m_new = v_f32_max_b(mp, mc);
            const float64 a = lp * EXPD(mp - m_new);
            const float64 b_exp = EXPD(mc - m_new);
            const float64 l_new = a + lc * b_exp;
            const float64 inv = RECIP(l_new);
            const float64 wp = a * inv;
            const float64 wc = b_exp * inv;

            const float64 ae_upd = wp * ae_in + wc * pve;
            const float64 ao_upd = wp * ao_in + wc * pvo;

            const float64 ae_out = v_f32_sel_less_f32_b(lc, 0.5f, ae_in, ae_upd, 0, 0, 1, 0);
            const float64 ao_out = v_f32_sel_less_f32_b(lc, 0.5f, ao_in, ao_upd, 0, 0, 1, 0);
            const float64 m_out = v_f32_sel_less_f32_b(lc, 0.5f, mp, m_new, 0, 0, 1, 0);
            const float64 l_out = v_f32_sel_less_f32_b(lc, 0.5f, lp, l_new, 0, 0, 1, 0);

            v_f32_st_tnsr(((int5){0, row, g, 0, 0}), acc_o_out, ae_out);
            v_f32_st_tnsr(((int5){64, row, g, 0, 0}), acc_o_out, ao_out);
            v_f32_st_tnsr(((int5){0, row, g, 0, 0}), acc_ml_out, m_out);
            v_f32_st_tnsr(((int5){64, row, g, 0, 0}), acc_ml_out, l_out);
        }
    }
}
