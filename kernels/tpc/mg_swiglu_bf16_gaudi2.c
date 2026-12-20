// gaudium_mg_swiglu_bf16: Muse Glimmer SwiGLU activation in BF16 (silu(gate) * up).
// Zero SFU LUTs (Cody-Waite EXPD).
// in0 gate bf16 {I, T}, in1 up bf16 {I, T}, out0 out bf16 {I, T}.
// I is a multiple of 128 (19968 = 156 * 128). index space {I / 128, T}.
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
#define SIGMOID(x_) ({ float64 _x = (x_); float64 _ax = v_f32_abs_b(_x, 0, 0, 1, 0); \
    float64 _e = EXPD(-_ax); float64 _pos = RECIP(1.0f + _e); float64 _neg = _e * _pos; \
    v_f32_sel_less_f32_b(_x, 0.0f, _neg, _pos, 0, 0, 1, 0); })
#define RBF(a, b) ({ float128 _p; _p.v1 = (a); _p.v2 = (b); v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(_p)); })

void main(tensor gate, tensor up, tensor out)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t)
    for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
        const int5 c = {b * 128, t, 0, 0, 0};
        const float128 g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, gate));
        const float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, up));
        const float128 act = RBF(g.v1 * SIGMOID(g.v1), g.v2 * SIGMOID(g.v2));
        float128 o;
        o.v1 = act.v1 * u.v1;
        o.v2 = act.v2 * u.v2;
        v_bf16_st_tnsr(c, out, v_convert_f32_to_bf16_all_b(o));
    }
}
