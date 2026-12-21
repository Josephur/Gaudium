// gaudium_mg_rmsnorm_fp8: Muse Glimmer centered (1 + w) layer RMSNorm with an FP8-143 output for the
// FP8 dense projections of the Direct-SCAL engine. The BF16 row is the one mg_rmsnorm writes, then
// scaled by the layer's static power-of-two cast scale and rounded to FP8 (RNE, clipped to +-240):
//   y = fp8( bf16( f32(x) * rsqrt(mean(f32(x)^2) + eps) * (1 + f32(w)) ) * cs ),  cs = sc[sidx]
// in0 x bf16 {C, T}, in1 w bf16 {C}, in2 sc f32 {64} (the layer's scale slot), out0 y fp8 {C, T}.
// C is a multiple of 256 (6656 = 26 * 256). index space {T}. scalars: eps_bits, sidx.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }

void main(tensor x, tensor w, tensor sc, tensor y, int eps_bits, int sidx)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int C = get_dim_size(x, 0);
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)C;
    const int5 sc_c = {sidx, 0, 0, 0, 0};
    const float cs = s_f32_ld_g(gen_addr(sc_c, sc));
    float128 cs_pair; cs_pair.v1 = cs; cs_pair.v2 = cs;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);

    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        int5 c = {0, p, 0, 0, 0};
        float64 a1 = 0.f, a2 = 0.f;
        int k = 0;
        for (; k + 512 <= C; k += 512) {
            c[0] = k;       const bfloat128 x0 = v_bf16_ld_tnsr_b(c, x);
            c[0] = k + 128; const bfloat128 x1 = v_bf16_ld_tnsr_b(c, x);
            c[0] = k + 256; const bfloat128 x2 = v_bf16_ld_tnsr_b(c, x);
            c[0] = k + 384; const bfloat128 x3 = v_bf16_ld_tnsr_b(c, x);
            const float128 f0 = v_convert_bf16_to_f32_all_b(x0), f1 = v_convert_bf16_to_f32_all_b(x1);
            const float128 f2 = v_convert_bf16_to_f32_all_b(x2), f3 = v_convert_bf16_to_f32_all_b(x3);
            a1 = a1 + f0.v1 * f0.v1; a2 = a2 + f0.v2 * f0.v2;
            a1 = a1 + f1.v1 * f1.v1; a2 = a2 + f1.v2 * f1.v2;
            a1 = a1 + f2.v1 * f2.v1; a2 = a2 + f2.v2 * f2.v2;
            a1 = a1 + f3.v1 * f3.v1; a2 = a2 + f3.v2 * f3.v2;
        }
        for (; k < C; k += 128) {
            c[0] = k;
            const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            a1 = a1 + f.v1 * f.v1; a2 = a2 + f.v2 * f.v2;
        }
        const float64 s = v_rsqrt_f32(REDUCE64(a1 + a2, P8, P4, P2, P1) * invc + eps);
        int5 wc = {0, 0, 0, 0, 0};
        for (k = 0; k < C; k += 256) {
            bfloat256 q;
            c[0] = k; wc[0] = k;
            {
                const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
                const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
                float128 o;
                o.v1 = xf.v1 * s * (1.0f + wf.v1);
                o.v2 = xf.v2 * s * (1.0f + wf.v2);
                q.v1 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(o), cs_v);
            }
            c[0] = k + 128; wc[0] = k + 128;
            {
                const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
                const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
                float128 o;
                o.v1 = xf.v1 * s * (1.0f + wf.v1);
                o.v2 = xf.v2 * s * (1.0f + wf.v2);
                q.v2 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(o), cs_v);
            }
            c[0] = k;
            v_f8_st_tnsr(c, y, convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
    }
}
