// gaudium_df_conv: DFlash2 two-tap dynamic grouped convolution over the T rows of one draft block (block = the T rows).
// -DBLOCKS (gaudium_df_convb): T rows = draft blocks of blk rows side by side (one per lane); the second tap is absent on every
// block's first row.
//   y[t, c] = (base[0][c] + delta[t, 0, g]) * x[t, c] + (base[1][c] + delta[t, 1, g]) * x[t-1, c] * [t >= 1],   g = c / 16
//  in0 x    bf16 {H, T}             in1 coef f32 {H/4, T}: feature f = side*(H/8) + tap*toff + g, toff = H/16 (kernel_projection output;
//                                   H = 5120: 1280 features, side 640, toff 320; H = 2560 (Qwen3.8-Flash-Next drafter): 640, 320, 160)
//  in2 base f32 {5120, 2}: base_kernel[side][tap] in the deinterleaved lane order per 128-channel block
//  out0 y   bf16 {H, T}.   scalars: T, foff (= side * H/8), toff (= H/16).   index space: H/128 channel blocks.
//  Lane order: the bf16->f32 "all" conversion puts even channels in v1 and odd channels in v2; lane l of either vector is
//  channel c0 + 2l (+1), group (c0 + 2l) / 16 = 8b + l/8: the 8 group deltas of a block are expanded to 8 lanes each.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REP_GROUP(a, gs) MOVDG_ALL((a), gs, gs, gs, gs, (a))

#ifdef BLOCKS
void main(tensor x, tensor coef, tensor base, tensor y, int T, int foff, int toff, int blk)
#elif defined(FP8)
void main(tensor x, tensor coef, tensor base, tensor y, int T, int foff, int toff, int cs_bits)
#else
void main(tensor x, tensor coef, tensor base, tensor y, int T, int foff, int toff)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 lane = lid8 >> 2;                      // f32 lane 0..63
    const uchar256 l16 = lane & 15, grp = lane >> 4;      // lane in dual group, dual group 0..3
    // expansion pattern: lane (grp, l16) <- source lane 2*grp + l16/8 of its own dual group (after REP_GROUP(., 0))
    const uchar256 pat = (((grp << 1) + (l16 >> 3)) & 7) | 0x80;

#ifdef FP8
    const bfloat128 cs_v = (bfloat128)(short128)(short)((unsigned)cs_bits >> 16);
    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        const int b0_ = 2 * p, b1_ = 2 * p + 1;
        const int c0 = 128 * b0_, c1 = 128 * b1_;
        int5 bc = {c0, 0, 0, 0, 0};
        float64 b0a = v_f32_ld_tnsr_b(bc, base); bc[0] = c0 + 64; float64 b0b = v_f32_ld_tnsr_b(bc, base);
        bc[0] = c1; float64 b0c = v_f32_ld_tnsr_b(bc, base); bc[0] = c1 + 64; float64 b0d = v_f32_ld_tnsr_b(bc, base);
        bc[1] = 1; bc[0] = c0; float64 b1a = v_f32_ld_tnsr_b(bc, base); bc[0] = c0 + 64; float64 b1b = v_f32_ld_tnsr_b(bc, base);
        bc[0] = c1; float64 b1c = v_f32_ld_tnsr_b(bc, base); bc[0] = c1 + 64; float64 b1d = v_f32_ld_tnsr_b(bc, base);
        float64 pa = 0.f, pb = 0.f, pc = 0.f, pd = 0.f;
        #pragma unroll 4
        for (int t = 0; t < T; ++t) {
            int5 xc0 = {c0, t, 0, 0, 0}, xc1 = {c1, t, 0, 0, 0};
            float128 xf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc0, x));
            float128 xf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc1, x));
            int5 cc = {foff + 8 * b0_, t, 0, 0, 0};
            float64 d0_0 = v_f32_ld_tnsr_b(cc, coef); cc[0] = foff + toff + 8 * b0_; float64 d1_0 = v_f32_ld_tnsr_b(cc, coef);
            cc[0] = foff + 8 * b1_; float64 d0_1 = v_f32_ld_tnsr_b(cc, coef); cc[0] = foff + toff + 8 * b1_; float64 d1_1 = v_f32_ld_tnsr_b(cc, coef);
            d0_0 = v_f32_shuffle_b(REP_GROUP(d0_0, 0), pat, 0, d0_0);
            d1_0 = v_f32_shuffle_b(REP_GROUP(d1_0, 0), pat, 0, d1_0);
            d0_1 = v_f32_shuffle_b(REP_GROUP(d0_1, 0), pat, 0, d0_1);
            d1_1 = v_f32_shuffle_b(REP_GROUP(d1_1, 0), pat, 0, d1_1);
            float128 o0, o1;
            o0.v1 = (b0a + d0_0) * xf0.v1; o0.v2 = (b0b + d0_0) * xf0.v2;
            o1.v1 = (b0c + d0_1) * xf1.v1; o1.v2 = (b0d + d0_1) * xf1.v2;
            if (t >= 1) {
                o0.v1 = v_f32_mac_b(b1a + d1_0, pa, o0.v1); o0.v2 = v_f32_mac_b(b1b + d1_0, pb, o0.v2);
                o1.v1 = v_f32_mac_b(b1c + d1_1, pc, o1.v1); o1.v2 = v_f32_mac_b(b1d + d1_1, pd, o1.v2);
            }
            bfloat256 q;
            q.v1 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(o0), cs_v);
            q.v2 = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(o1), cs_v);
            v_f8_st_tnsr(xc0, y, convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            pa = xf0.v1; pb = xf0.v2; pc = xf1.v1; pd = xf1.v2;
        }
    }
#else
    for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
        const int c0 = 128 * b;
        int5 bc = {c0, 0, 0, 0, 0};
        float64 b0a = v_f32_ld_tnsr_b(bc, base); bc[0] = c0 + 64; float64 b0b = v_f32_ld_tnsr_b(bc, base);
        bc[1] = 1; bc[0] = c0; float64 b1a = v_f32_ld_tnsr_b(bc, base); bc[0] = c0 + 64; float64 b1b = v_f32_ld_tnsr_b(bc, base);
        float64 pa = 0.f, pb = 0.f;   // previous row
#ifdef BLOCKS
        int left = 0;                 // rows left in the current block
#endif
        #pragma unroll 4
        for (int t = 0; t < T; ++t) {
            int5 xc = {c0, t, 0, 0, 0};
            float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
            int5 cc = {foff + 8 * b, t, 0, 0, 0};
            float64 d0 = v_f32_ld_tnsr_b(cc, coef); cc[0] = foff + toff + 8 * b; float64 d1 = v_f32_ld_tnsr_b(cc, coef);
            d0 = v_f32_shuffle_b(REP_GROUP(d0, 0), pat, 0, d0);
            d1 = v_f32_shuffle_b(REP_GROUP(d1, 0), pat, 0, d1);
            float128 o;
            o.v1 = (b0a + d0) * xf.v1; o.v2 = (b0b + d0) * xf.v2;
#ifdef BLOCKS
            const int first = (left == 0);
            if (first) left = blk;
            left -= 1;
            if (!first) {
#else
            if (t >= 1) {
#endif
                o.v1 = v_f32_mac_b(b1a + d1, pa, o.v1); o.v2 = v_f32_mac_b(b1b + d1, pb, o.v2);
            }
            v_bf16_st_tnsr(xc, y, v_convert_f32_to_bf16_all_b(o));
            pa = xf.v1; pb = xf.v2;
        }
    }
#endif
}
