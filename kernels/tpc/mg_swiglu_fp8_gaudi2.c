// gaudium_mg_swiglu_fp8: Muse Glimmer SwiGLU with an FP8-143 output for the FP8 down_proj of the
// Direct-SCAL engine. The FP8 gate and up projections leave static power-of-two factors: the gate is
// rescaled by gs before silu, and the BF16 product is scaled by cs (cast scale over the up factor) and
// rounded to FP8 (RNE, clipped to +-240). Zero SFU LUTs (Cody-Waite EXPD).
//   act = bf16( f32(bf16(g * sigmoid(g))) * f32(up) ),  g = gs * f32(gate),  out = fp8( act * cs )
// in0 gate bf16 {I, T}, in1 up bf16 {I, T}, in2 sc f32 {64}, out0 out fp8 {I, T}.
// I is a multiple of 256 (19968 = 78 * 256). index space {I / 256, T}. scalars: gidx, cidx.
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


void main(tensor gate, tensor up, tensor sc, tensor out, int gidx, int cidx)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 gc_ = {gidx, 0, 0, 0, 0};
    const int5 cc_ = {cidx, 0, 0, 0, 0};
    const float gs = s_f32_ld_g(gen_addr(gc_, sc));
    const float cs = s_f32_ld_g(gen_addr(cc_, sc));
    float128 cs_pair; cs_pair.v1 = cs; cs_pair.v2 = cs;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t)
    for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
        bfloat256 q;
        {
            const int5 c = {b * 256, t, 0, 0, 0};
            const float128 g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, gate));
            const float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, up));
            const float64 g1 = g.v1 * gs, g2 = g.v2 * gs;
            const float128 act = RBF(g1 * SIGMOID(g1), g2 * SIGMOID(g2));
            float128 o;
            o.v1 = act.v1 * u.v1;
            o.v2 = act.v2 * u.v2;
            q.v1 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(o), cs_v);
        }
        {
            const int5 c = {b * 256 + 128, t, 0, 0, 0};
            const float128 g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, gate));
            const float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, up));
            const float64 g1 = g.v1 * gs, g2 = g.v2 * gs;
            const float128 act = RBF(g1 * SIGMOID(g1), g2 * SIGMOID(g2));
            float128 o;
            o.v1 = act.v1 * u.v1;
            o.v2 = act.v2 * u.v2;
            q.v2 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(o), cs_v);
        }
        v_f8_st_tnsr(((int5){b * 256, t, 0, 0, 0}), out,
                     convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
    }
}
