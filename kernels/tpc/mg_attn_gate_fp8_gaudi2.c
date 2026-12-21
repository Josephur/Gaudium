// gaudium_mg_attn_gate_fp8: Muse Glimmer attention output un-grouping + sigmoid(gate_proj) gating with an
// FP8-143 output for the FP8 o_proj of the Direct-SCAL engine. The FP8 projections leave a power-of-two
// factor on V and on the gate projection (static per layer): the gate is rescaled by gs before the sigmoid,
// and the gated BF16 row is scaled by cs (cast scale over the V factor) and rounded to FP8 (RNE, clipped):
//   o[t, h*128 + d] = bf16( f32(ao) * f32(bf16(sigmoid(gs * f32(gate[t, h*128 + d])))) )
//   out = fp8( o * cs ),  gs = sc[gidx], cs = sc[cidx]
// AO_F32 builds read the deinterleaved F32 online-softmax accumulator (0..63 even, 64..127 odd lanes).
// in0 ao {128, 16*T, 2} (bf16, or f32 with AO_F32), in1 gate bf16 {4096, T}, in2 sc f32 {64},
// out0 out fp8 {4096, T}. Two heads (256 channels, one FP8 vector) per point: index space {16, T}.
// scalars: T, gidx, cidx.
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


#ifdef AO_F32
#define LOAD_AO(row_, g_) ({ float128 _a; _a.v1 = v_f32_ld_tnsr_b(((int5){0, (row_), (g_), 0, 0}), ao); \
    _a.v2 = v_f32_ld_tnsr_b(((int5){64, (row_), (g_), 0, 0}), ao); _a; })
#else
#define LOAD_AO(row_, g_) v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, (row_), (g_), 0, 0}), ao))
#endif

void main(tensor ao, tensor gate, tensor sc, tensor out, int T, int gidx, int cidx)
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
    for (int hp = idx[0]; hp < idx[0] + isz[0]; ++hp) {
        bfloat256 q;
        {
            const int h = 2 * hp;
            const float128 a = LOAD_AO((h & 15) * T + t, h >> 4);
            const float128 gv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){h * 128, t, 0, 0, 0}), gate));
            const float128 sg = RBF(SIGMOID(gv.v1 * gs), SIGMOID(gv.v2 * gs));
            float128 o;
            o.v1 = a.v1 * sg.v1;
            o.v2 = a.v2 * sg.v2;
            q.v1 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(o), cs_v);
        }
        {
            const int h = 2 * hp + 1;
            const float128 a = LOAD_AO((h & 15) * T + t, h >> 4);
            const float128 gv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){h * 128, t, 0, 0, 0}), gate));
            const float128 sg = RBF(SIGMOID(gv.v1 * gs), SIGMOID(gv.v2 * gs));
            float128 o;
            o.v1 = a.v1 * sg.v1;
            o.v2 = a.v2 * sg.v2;
            q.v2 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(o), cs_v);
        }
        v_f8_st_tnsr(((int5){2 * hp * 128, t, 0, 0, 0}), out,
                     convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
    }
}
