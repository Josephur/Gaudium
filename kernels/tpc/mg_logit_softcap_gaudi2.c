// gaudium_mg_logit_softcap: Muse Glimmer output_multiplier + Gemma-style tanh softcap.
// Exact modeling_muse_glimmer.py rounding order:
//   x = bf16( f32(logits) * mult )
//   x = bf16( f32(x) / cap )
//   x = bf16( tanh(f32(x)) )
//   y = bf16( f32(x) * cap )
// Zero SFU LUTs (Cody-Waite EXPD).
// in0 x bf16 {N, T}: the columns [first, first + N) of the logits, out0 y bf16 {V, T}: the whole rows, of which only
// those columns are written. N and first multiples of 256 (V = 202240 padded).
// Columns >= vocab (if vocab > 0) are written as -1000.0 bf16 (finite and strictly below -cap)
// so on-card top-K kernels cannot select a padding slot.
// Non-finite values (NaN or +/-Inf) in valid columns < vocab always output quiet NaN (0x7FC0) so
// direct_row_list / host readers catch them instead of EXPD's v_f32_max_b(-87) turning them into +cap.
// index space {N / 256, T}. scalars: mult_bits, cap_bits, vocab, first.
#define RBF(a, b) ({ float128 _p; _p.v1 = (a); _p.v2 = (b); v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(_p)); })
#define QUOT(x_) ({ float64 _x = (x_); float64 _q = _x * rc; float64 _e = v_f32_mac_b(_q, ncap, _x, 0, 1, 0); v_f32_mac_b(_e, rc, _q, 0, 1, 0); })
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
#define TANH(d_) ({ float64 _d = (d_); float64 _a = v_f32_abs_b(_d, 0, 0, 1, 0); float64 _t = EXPD(_a * -2.0f); \
    float64 _big = (1.0f - _t) * RECIP(_t + 1.0f); float64 _d2 = _a * _a; \
    float64 _small = _a * ((_d2 * 0.13333333333f - 0.33333333333f) * _d2 + 1.0f); \
    float64 _m = v_f32_sel_less_f32_b(_a, 0.015625f, _small, _big, 0, 0, 1, 0); \
    v_f32_sel_less_f32_b(_d, 0.0f, _m * -1.0f, _m, 0, 0, 1, 0); })

void main(tensor x, tensor y, int mult_bits, int cap_bits, int vocab, int first)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const float mult = *(float*)&mult_bits;
    const float cap = *(float*)&cap_bits;
    const float64 rc = 1.0f / cap, ncap = -cap;
    for (int b = idx[0]; b < idx[0] + isz[0]; ++b)
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        const int from = b * 256, col0 = first + from;
        int5 c = {from, t, 0, 0, 0};
        const float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x)); c[0] += 128;
        const float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
        float128 p0; p0.v1 = x0.v1 * mult; p0.v2 = x0.v2 * mult;
        float128 p1; p1.v1 = x1.v1 * mult; p1.v2 = x1.v2 * mult;
        const bfloat128 mb0 = v_convert_f32_to_bf16_all_b(p0), mb1 = v_convert_f32_to_bf16_all_b(p1);
        const bool128 nf0 = v_i16_cmp_eq_b(v_i16_and_b(*(const short128*)&mb0, (short)0x7F80), (short)0x7F80);
        const bool128 nf1 = v_i16_cmp_eq_b(v_i16_and_b(*(const short128*)&mb1, (short)0x7F80), (short)0x7F80);
        const float128 m0 = v_convert_bf16_to_f32_all_b(mb0), m1 = v_convert_bf16_to_f32_all_b(mb1);
        const float128 d0 = RBF(QUOT(m0.v1), QUOT(m0.v2)), d1 = RBF(QUOT(m1.v1), QUOT(m1.v2));
        const float128 h0 = RBF(TANH(d0.v1), TANH(d0.v2)), h1 = RBF(TANH(d1.v1), TANH(d1.v2));
        float128 o0; o0.v1 = h0.v1 * cap; o0.v2 = h0.v2 * cap;
        float128 o1; o1.v1 = h1.v1 * cap; o1.v2 = h1.v2 * cap;
        bfloat128 raw0 = v_convert_f32_to_bf16_all_b(o0), raw1 = v_convert_f32_to_bf16_all_b(o1);
        short128 r0 = v_i16_mov_vb((short)0x7FC0, 0, *(const short128*)&raw0, nf0);
        short128 r1 = v_i16_mov_vb((short)0x7FC0, 0, *(const short128*)&raw1, nf1);
        bfloat128 y0 = *(const bfloat128*)&r0, y1 = *(const bfloat128*)&r1;
        if (vocab > 0 && col0 + 256 > vocab) {
            const ushort128 lane16 = read_lane_id_2b_b();
            const short128 pad_b = (short)0xC47A; // -1000.0 bf16
            const bfloat128 pad = *(const bfloat128*)&pad_b;
            const int rem0 = vocab - col0;
            const int n0 = rem0 < 0 ? 0 : (rem0 > 128 ? 128 : rem0);
            const int n1 = rem0 < 128 ? 0 : (rem0 > 256 ? 128 : rem0 - 128);
            y0 = v_bf16_sel_less_u16_b(lane16, (unsigned short)n0, y0, pad);
            y1 = v_bf16_sel_less_u16_b(lane16, (unsigned short)n1, y1, pad);
        }
        int5 oc = {col0, t, 0, 0, 0};
        v_bf16_st_tnsr(oc, y, y0); oc[0] += 128;
        v_bf16_st_tnsr(oc, y, y1);
    }
}
