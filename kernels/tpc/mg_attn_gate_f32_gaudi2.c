// gaudium_mg_attn_gate_f32: Muse Glimmer attention output un-grouping + sigmoid(gate_proj) gating
// directly from deinterleaved F32 online-softmax accumulator (0..63 = even, 64..127 = odd).
// Zero SFU LUTs (Cody-Waite EXPD).
// in0 ao f32 {128, 16*T, 2}, in1 gate bf16 {4096, T}, out0 out bf16 {4096, T}.
// index space {32, T}. scalar: T.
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

void main(tensor ao, tensor gate, tensor out, int T)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t)
    for (int h = idx[0]; h < idx[0] + isz[0]; ++h) {
        const int g = h >> 4;
        const int hl = h & 15;
        const int row = hl * T + t;
        const float64 ae = v_f32_ld_tnsr_b(((int5){0, row, g, 0, 0}), ao);
        const float64 ao_ = v_f32_ld_tnsr_b(((int5){64, row, g, 0, 0}), ao);
        const float128 gv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){h * 128, t, 0, 0, 0}), gate));
        const float128 sg = RBF(SIGMOID(gv.v1), SIGMOID(gv.v2));
        float128 o;
        o.v1 = ae * sg.v1;
        o.v2 = ao_ * sg.v2;
        v_bf16_st_tnsr(((int5){h * 128, t, 0, 0, 0}), out, v_convert_f32_to_bf16_all_b(o));
    }
}
