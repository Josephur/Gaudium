// gaudium_fused_add_norm, FP8_OUT builds only (add_norm_fp8 = -DFP8_OUT, add_norm_fp8y = -DFP8_OUT -DWRITE_Y): residual add +
// full-row RMSNorm (zero-centred 1 + w) + FP8 quantize. Bit-identical to add_norm_gaudi2.c built with the same flags: every lane
// gets the same floating-point operations in the same order (including the block order of the four square-sum accumulators).
// Only the schedule changes: the paired adds, squares and (s * inv) * (1 + w) products use the Gaudi2 x2 forms, and both passes
// take four 256-channel blocks per iteration with all loads first, then the arithmetic, then the stores (a single-block loop
// finishes rows whose block count is not a multiple of four). The rounded sums still pass to the second pass through VLM.
//   in0 x bf16 {HID, T}  in1 res bf16 {HID, T}  in2 w bf16 {HID}  in3 cs f32 {1}
//   out0 sum bf16 {HID, T}  [WRITE_Y: out1 y bf16 {HID, T}]  out y_xq fp8 {HID, T}  scalar T.  One index-space point per row.
//   HID a multiple of 256, at most 6144 (24 blocks of VLM).
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, SHUF_INC(_a)); _a = _a + v_f32_shuffle_b(_a, P4, 0, SHUF_INC(_a)); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, SHUF_INC(_a)); _a = _a + v_f32_shuffle_b(_a, P1, 0, SHUF_INC(_a)); _a; })
// Every pattern byte has its enable bit (0x80) set, so no lane keeps the shuffle income: a constant income lets the
// compiler skip the register copy that a self-income forces in front of each shuffle (same result in every lane).
#define SHUF_INC(a_) ((float64)0.0f)
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#ifndef FP8_OUT
#error build with -DFP8_OUT
#endif

// -DSCALED: res is a raw FP8 product and `rs` {HID} its scale per channel. LDR is then the one BF16 multiplication of
// direct_chscale, so the bits are those of the two launches behind each other.
#ifdef SCALED
#define RS tensor rs,
#define LDR(c_) v_bf16_mul_b(v_bf16_ld_tnsr_b(c_, res), v_bf16_ld_tnsr_b((int5){c_[0], 0, 0, 0, 0}, rs))
#else
#define RS
#define LDR(c_) v_bf16_ld_tnsr_b(c_, res)
#endif

__local__ bfloat128 sv0[24], sv1[24];

#ifdef WRITE_Y
void main(tensor x, tensor res, tensor w, tensor cs, RS tensor sum, tensor y, tensor y_xq, int T)
#else
void main(tensor x, tensor res, tensor w, tensor cs, RS tensor sum, tensor y_xq, int T)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    if (idx[0] >= T) return;                          // a box past the rows: the core only keeps up with the launches
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int NB = get_dim_size(x, 0) / 256;
    const float eps = 1e-6f, inv_n = 1.f / ((float)NB * 256.f);
    float64 cs0 = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, cs);
    cs0 = v_f32_shuffle_b(cs0, (uchar256)0x80, 0, cs0);
    cs0 = MOVDG_ALL(cs0, 0, 0, 0, 0, cs0);
    float128 cs_pair; cs_pair.v1 = cs0; cs_pair.v2 = cs0;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);
    const float64 one = 1.f;
    const int NBU = NB - NB % 4;

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        float128 sq01, sq23; sq01.v1 = 0.f; sq01.v2 = 0.f; sq23.v1 = 0.f; sq23.v2 = 0.f;
        int b = 0;
        for (; b < NBU; b += 4) {
            int5 xc0 = {(b) * 256, t, 0, 0, 0};
            const bfloat128 xa0 = v_bf16_ld_tnsr_b(xc0, x), ra0 = LDR(xc0); xc0[0] += 128;
            const bfloat128 xb0 = v_bf16_ld_tnsr_b(xc0, x), rb0 = LDR(xc0);
            int5 xc1 = {(b + 1) * 256, t, 0, 0, 0};
            const bfloat128 xa1 = v_bf16_ld_tnsr_b(xc1, x), ra1 = LDR(xc1); xc1[0] += 128;
            const bfloat128 xb1 = v_bf16_ld_tnsr_b(xc1, x), rb1 = LDR(xc1);
            int5 xc2 = {(b + 2) * 256, t, 0, 0, 0};
            const bfloat128 xa2 = v_bf16_ld_tnsr_b(xc2, x), ra2 = LDR(xc2); xc2[0] += 128;
            const bfloat128 xb2 = v_bf16_ld_tnsr_b(xc2, x), rb2 = LDR(xc2);
            int5 xc3 = {(b + 3) * 256, t, 0, 0, 0};
            const bfloat128 xa3 = v_bf16_ld_tnsr_b(xc3, x), ra3 = LDR(xc3); xc3[0] += 128;
            const bfloat128 xb3 = v_bf16_ld_tnsr_b(xc3, x), rb3 = LDR(xc3);
            const bfloat128 pa0 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xa0), v_convert_bf16_to_f32_all_b(ra0).v1, v_convert_bf16_to_f32_all_b(ra0).v2));
            const bfloat128 pb0 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xb0), v_convert_bf16_to_f32_all_b(rb0).v1, v_convert_bf16_to_f32_all_b(rb0).v2));
            const bfloat128 pa1 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xa1), v_convert_bf16_to_f32_all_b(ra1).v1, v_convert_bf16_to_f32_all_b(ra1).v2));
            const bfloat128 pb1 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xb1), v_convert_bf16_to_f32_all_b(rb1).v1, v_convert_bf16_to_f32_all_b(rb1).v2));
            const bfloat128 pa2 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xa2), v_convert_bf16_to_f32_all_b(ra2).v1, v_convert_bf16_to_f32_all_b(ra2).v2));
            const bfloat128 pb2 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xb2), v_convert_bf16_to_f32_all_b(rb2).v1, v_convert_bf16_to_f32_all_b(rb2).v2));
            const bfloat128 pa3 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xa3), v_convert_bf16_to_f32_all_b(ra3).v1, v_convert_bf16_to_f32_all_b(ra3).v2));
            const bfloat128 pb3 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xb3), v_convert_bf16_to_f32_all_b(rb3).v1, v_convert_bf16_to_f32_all_b(rb3).v2));
            const float128 qa0 = v_convert_bf16_to_f32_all_b(pa0), qb0 = v_convert_bf16_to_f32_all_b(pb0);
            const float128 ma0 = v_f32_mul_x2_b(qa0, qa0.v1, qa0.v2), mb0 = v_f32_mul_x2_b(qb0, qb0.v1, qb0.v2);
            sq01 = v_f32_add_x2_b(sq01, ma0.v1, ma0.v2); sq23 = v_f32_add_x2_b(sq23, mb0.v1, mb0.v2);
            const float128 qa1 = v_convert_bf16_to_f32_all_b(pa1), qb1 = v_convert_bf16_to_f32_all_b(pb1);
            const float128 ma1 = v_f32_mul_x2_b(qa1, qa1.v1, qa1.v2), mb1 = v_f32_mul_x2_b(qb1, qb1.v1, qb1.v2);
            sq01 = v_f32_add_x2_b(sq01, ma1.v1, ma1.v2); sq23 = v_f32_add_x2_b(sq23, mb1.v1, mb1.v2);
            const float128 qa2 = v_convert_bf16_to_f32_all_b(pa2), qb2 = v_convert_bf16_to_f32_all_b(pb2);
            const float128 ma2 = v_f32_mul_x2_b(qa2, qa2.v1, qa2.v2), mb2 = v_f32_mul_x2_b(qb2, qb2.v1, qb2.v2);
            sq01 = v_f32_add_x2_b(sq01, ma2.v1, ma2.v2); sq23 = v_f32_add_x2_b(sq23, mb2.v1, mb2.v2);
            const float128 qa3 = v_convert_bf16_to_f32_all_b(pa3), qb3 = v_convert_bf16_to_f32_all_b(pb3);
            const float128 ma3 = v_f32_mul_x2_b(qa3, qa3.v1, qa3.v2), mb3 = v_f32_mul_x2_b(qb3, qb3.v1, qb3.v2);
            sq01 = v_f32_add_x2_b(sq01, ma3.v1, ma3.v2); sq23 = v_f32_add_x2_b(sq23, mb3.v1, mb3.v2);
            sv0[b] = pa0; sv1[b] = pb0;
            int5 sc0 = {(b) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(sc0, sum, pa0); sc0[0] += 128; v_bf16_st_tnsr(sc0, sum, pb0);
            sv0[b + 1] = pa1; sv1[b + 1] = pb1;
            int5 sc1 = {(b + 1) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(sc1, sum, pa1); sc1[0] += 128; v_bf16_st_tnsr(sc1, sum, pb1);
            sv0[b + 2] = pa2; sv1[b + 2] = pb2;
            int5 sc2 = {(b + 2) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(sc2, sum, pa2); sc2[0] += 128; v_bf16_st_tnsr(sc2, sum, pb2);
            sv0[b + 3] = pa3; sv1[b + 3] = pb3;
            int5 sc3 = {(b + 3) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(sc3, sum, pa3); sc3[0] += 128; v_bf16_st_tnsr(sc3, sum, pb3);
        }
        for (; b < NB; ++b) {
            int5 xc0 = {(b) * 256, t, 0, 0, 0};
            const bfloat128 xa0 = v_bf16_ld_tnsr_b(xc0, x), ra0 = LDR(xc0); xc0[0] += 128;
            const bfloat128 xb0 = v_bf16_ld_tnsr_b(xc0, x), rb0 = LDR(xc0);
            const bfloat128 pa0 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xa0), v_convert_bf16_to_f32_all_b(ra0).v1, v_convert_bf16_to_f32_all_b(ra0).v2));
            const bfloat128 pb0 = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(xb0), v_convert_bf16_to_f32_all_b(rb0).v1, v_convert_bf16_to_f32_all_b(rb0).v2));
            const float128 qa0 = v_convert_bf16_to_f32_all_b(pa0), qb0 = v_convert_bf16_to_f32_all_b(pb0);
            const float128 ma0 = v_f32_mul_x2_b(qa0, qa0.v1, qa0.v2), mb0 = v_f32_mul_x2_b(qb0, qb0.v1, qb0.v2);
            sq01 = v_f32_add_x2_b(sq01, ma0.v1, ma0.v2); sq23 = v_f32_add_x2_b(sq23, mb0.v1, mb0.v2);
            sv0[b] = pa0; sv1[b] = pb0;
            int5 sc0 = {(b) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(sc0, sum, pa0); sc0[0] += 128; v_bf16_st_tnsr(sc0, sum, pb0);
        }
        const float64 ss = REDUCE64((sq01.v1 + sq01.v2) + (sq23.v1 + sq23.v2), P8, P4, P2, P1);
        const float64 inv = v_rsqrt_f32(ss * inv_n + eps);
        int b2 = 0;
        for (; b2 < NBU; b2 += 4) {
            const bfloat128 sa0 = sv0[b2], sb0 = sv1[b2];
            int5 wc0 = {(b2) * 256, 0, 0, 0, 0};
            const bfloat128 wa0 = v_bf16_ld_tnsr_b(wc0, w); wc0[0] += 128; const bfloat128 wb0 = v_bf16_ld_tnsr_b(wc0, w);
            const bfloat128 sa1 = sv0[b2 + 1], sb1 = sv1[b2 + 1];
            int5 wc1 = {(b2 + 1) * 256, 0, 0, 0, 0};
            const bfloat128 wa1 = v_bf16_ld_tnsr_b(wc1, w); wc1[0] += 128; const bfloat128 wb1 = v_bf16_ld_tnsr_b(wc1, w);
            const bfloat128 sa2 = sv0[b2 + 2], sb2 = sv1[b2 + 2];
            int5 wc2 = {(b2 + 2) * 256, 0, 0, 0, 0};
            const bfloat128 wa2 = v_bf16_ld_tnsr_b(wc2, w); wc2[0] += 128; const bfloat128 wb2 = v_bf16_ld_tnsr_b(wc2, w);
            const bfloat128 sa3 = sv0[b2 + 3], sb3 = sv1[b2 + 3];
            int5 wc3 = {(b2 + 3) * 256, 0, 0, 0, 0};
            const bfloat128 wa3 = v_bf16_ld_tnsr_b(wc3, w); wc3[0] += 128; const bfloat128 wb3 = v_bf16_ld_tnsr_b(wc3, w);
            const float128 ia0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sa0), inv, inv), ib0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sb0), inv, inv);
            const float128 ga0 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wa0), one, one), gb0 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wb0), one, one);
            const bfloat128 ya0 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ia0, ga0.v1, ga0.v2));
            const bfloat128 yb0 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ib0, gb0.v1, gb0.v2));
            bfloat256 qp0; qp0.v1 = v_bf16_mul_b(ya0, cs_v); qp0.v2 = v_bf16_mul_b(yb0, cs_v);
            const minifloat256 f80 = convert_bfloat256_to_minifloat256(qp0, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            const float128 ia1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sa1), inv, inv), ib1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sb1), inv, inv);
            const float128 ga1 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wa1), one, one), gb1 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wb1), one, one);
            const bfloat128 ya1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ia1, ga1.v1, ga1.v2));
            const bfloat128 yb1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ib1, gb1.v1, gb1.v2));
            bfloat256 qp1; qp1.v1 = v_bf16_mul_b(ya1, cs_v); qp1.v2 = v_bf16_mul_b(yb1, cs_v);
            const minifloat256 f81 = convert_bfloat256_to_minifloat256(qp1, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            const float128 ia2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sa2), inv, inv), ib2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sb2), inv, inv);
            const float128 ga2 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wa2), one, one), gb2 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wb2), one, one);
            const bfloat128 ya2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ia2, ga2.v1, ga2.v2));
            const bfloat128 yb2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ib2, gb2.v1, gb2.v2));
            bfloat256 qp2; qp2.v1 = v_bf16_mul_b(ya2, cs_v); qp2.v2 = v_bf16_mul_b(yb2, cs_v);
            const minifloat256 f82 = convert_bfloat256_to_minifloat256(qp2, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            const float128 ia3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sa3), inv, inv), ib3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sb3), inv, inv);
            const float128 ga3 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wa3), one, one), gb3 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wb3), one, one);
            const bfloat128 ya3 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ia3, ga3.v1, ga3.v2));
            const bfloat128 yb3 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ib3, gb3.v1, gb3.v2));
            bfloat256 qp3; qp3.v1 = v_bf16_mul_b(ya3, cs_v); qp3.v2 = v_bf16_mul_b(yb3, cs_v);
            const minifloat256 f83 = convert_bfloat256_to_minifloat256(qp3, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
#ifdef WRITE_Y
            { int5 oc = {(b2) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(oc, y, ya0); oc[0] += 128; v_bf16_st_tnsr(oc, y, yb0); }
#endif
            { int5 qc = {(b2) * 256, t, 0, 0, 0}; v_f8_st_tnsr(qc, y_xq, f80); }
#ifdef WRITE_Y
            { int5 oc = {(b2 + 1) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(oc, y, ya1); oc[0] += 128; v_bf16_st_tnsr(oc, y, yb1); }
#endif
            { int5 qc = {(b2 + 1) * 256, t, 0, 0, 0}; v_f8_st_tnsr(qc, y_xq, f81); }
#ifdef WRITE_Y
            { int5 oc = {(b2 + 2) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(oc, y, ya2); oc[0] += 128; v_bf16_st_tnsr(oc, y, yb2); }
#endif
            { int5 qc = {(b2 + 2) * 256, t, 0, 0, 0}; v_f8_st_tnsr(qc, y_xq, f82); }
#ifdef WRITE_Y
            { int5 oc = {(b2 + 3) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(oc, y, ya3); oc[0] += 128; v_bf16_st_tnsr(oc, y, yb3); }
#endif
            { int5 qc = {(b2 + 3) * 256, t, 0, 0, 0}; v_f8_st_tnsr(qc, y_xq, f83); }
        }
        for (; b2 < NB; ++b2) {
            const bfloat128 sa0 = sv0[b2], sb0 = sv1[b2];
            int5 wc0 = {(b2) * 256, 0, 0, 0, 0};
            const bfloat128 wa0 = v_bf16_ld_tnsr_b(wc0, w); wc0[0] += 128; const bfloat128 wb0 = v_bf16_ld_tnsr_b(wc0, w);
            const float128 ia0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sa0), inv, inv), ib0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sb0), inv, inv);
            const float128 ga0 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wa0), one, one), gb0 = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wb0), one, one);
            const bfloat128 ya0 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ia0, ga0.v1, ga0.v2));
            const bfloat128 yb0 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ib0, gb0.v1, gb0.v2));
            bfloat256 qp0; qp0.v1 = v_bf16_mul_b(ya0, cs_v); qp0.v2 = v_bf16_mul_b(yb0, cs_v);
            const minifloat256 f80 = convert_bfloat256_to_minifloat256(qp0, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
#ifdef WRITE_Y
            { int5 oc = {(b2) * 256, t, 0, 0, 0}; v_bf16_st_tnsr(oc, y, ya0); oc[0] += 128; v_bf16_st_tnsr(oc, y, yb0); }
#endif
            { int5 qc = {(b2) * 256, t, 0, 0, 0}; v_f8_st_tnsr(qc, y_xq, f80); }
        }
    }
}
