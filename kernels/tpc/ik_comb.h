// ik_comb.h: one block of 128 channels of the routed experts' weighted sum (ik_w4_comb_gaudi2.c and the merged ik_conv build).
//   r_ (float128, declared here) = sum over k < K_ of w[k] y[128 c_ .., k, t_] in ascending k; a zero weight adds nothing.
//   y_ f32 {H, K, T} deinterleaved per 128 channels;   wr_ the row's weights, lanes 0..15 in every dual group.
#define IK_FPAT(src) ((((src) & 7) | (((src) >> 3) << 5)) | 0x80)
#define IK_COMB_ROW(r_, y_, wr_, c_, t_, K_) float128 r_; { \
    float64 ae = 0.0f, ao = 0.0f; \
    _Pragma("unroll 4") for (int k = 0; k < (K_); ++k) { \
        const uchar256 pk = (unsigned char)(IK_FPAT(k)); \
        const float64 wk = v_f32_shuffle_b(wr_, pk, 0, wr_); \
        int5 yc = {128 * (c_), k, (t_), 0, 0}; \
        const float64 ye = v_f32_ld_tnsr_b(yc, y_); yc[0] += 64; \
        const float64 yo = v_f32_ld_tnsr_b(yc, y_); \
        float64 pe = wk * ye, po = wk * yo; \
        pe = v_f32_sel_eq_f32_b(wk, 0.0f, 0.0f, pe); \
        po = v_f32_sel_eq_f32_b(wk, 0.0f, 0.0f, po); \
        ae = ae + pe; ao = ao + po; \
    } \
    r_.v1 = ae; r_.v2 = ao; }
