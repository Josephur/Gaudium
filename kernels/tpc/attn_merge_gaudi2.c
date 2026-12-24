#include "attn_shape.h"   // ATT_DH
// attn128_combine_vp_acc, attn128_combine_vp_oct: fold pages of a chunked attention into its running sums, in one pass over the rows.
//  in0 part f32 {W, R, G nch}: the pages' sums of values, page after page. W = ATT_DH, or with -DVPAIR 256, of which entry g takes the
//      128 channels from 128 (g & 1) on
//  in1 stats f32 {64, 2, R, G nch}: [0] a row's reference m, [1] its sum of weights s, 64 equal lanes each
//  in/out acc f32 {ATT_DH, R, G}, stats_acc f32 {64, 2, R, G}: the running sums in the same form; not read if `first`
//  M = max m, w = e^(m - M), or with -DOCTAVES 2^(m - M) for whole numbers m: exact, and 0 from 127 octaves down.
//  M, the sum of w s and the sum of w part replace the running sums. These come first in both sums, then page 0, page 1, ...
//  index space {R, G}.  scalars: nch (1 .. 4), first
// Everything a row needs is loaded while the row before it is added up, so that the loads never stop. A row's running sums are
// stored behind every load of them (the last row's are loaded once more, for nothing, before its store).
#define V2 (ATT_DH == 256)
#ifdef VPAIR
#define OFF ((g & 1) * 128)
#else
#define OFF 0
#endif
#ifdef OCTAVES
// 2^x as a number is 127 + x in the exponent: the sum 2^23 (m + 127 - M), exact, converted to an integer
#define SCALE_ const float64 c = v_f32_mac_b(M, -8388608.f, (float64)1065353216.f);
#define WEIGHT(m_) ({ const int64 _n = v_convert_f32_to_i32_b(v_f32_max_b(v_f32_mac_b((m_), 8388608.f, c), 0.f), SW_RHNE); *(const float64*)&_n; })
#define ADD(a_, w_, x_) v_f32_mac_b((w_), (x_), (a_))
#else
// (the exponential of attn_combine, at most one unit off on [-87, 0])
#define SCALE_
#define WEIGHT(m_) ({ const float64 _d = v_f32_max_b((m_) - M, -87.0f); \
    const float64 _z = v_f32_nearbyint_b(_d * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 _r = v_f32_mac_b(_z, -0.693359375f, _d, 0, 1, 0); _r = v_f32_mac_b(_z, 2.12194440e-4f, _r, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.04166822507977486f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)0.1666642129421234f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.49999991059303284f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    const int64 _b = v_i32_add_b(*(int64*)&_p, v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0), 0, 0, 1, 0); *(const float64*)&_b; })
#define ADD(a_, w_, x_) ((a_) + (w_) * (x_))
#endif
// source k: its two tensors (TS and TP below name them again), the place of its row in the four or six streams, its registers
#define SOURCE(k_, st_, pt_, b_, off_) int5 im##k_ = {0, 0, r0, (b_), 0}, is##k_ = {0, 1, r0, (b_), 0}, ia##k_ = {(off_), r0, (b_), 0, 0}, ib##k_ = {(off_) + 64, r0, (b_), 0, 0}; \
    float64 m##k_ = v_f32_ld_tnsr_b(im##k_, st_), s##k_ = v_f32_ld_tnsr_b(is##k_, st_), a##k_ = v_f32_ld_tnsr_b(ia##k_, pt_), b##k_ = v_f32_ld_tnsr_b(ib##k_, pt_);
#define NEXT_M(k_) im##k_[2] += d; m##k_ = v_f32_ld_tnsr_b(im##k_, TS##k_);
#define NEXT(k_) is##k_[2] += d; s##k_ = v_f32_ld_tnsr_b(is##k_, TS##k_); ia##k_[1] += d; a##k_ = v_f32_ld_tnsr_b(ia##k_, TP##k_); \
    ib##k_[1] += d; b##k_ = v_f32_ld_tnsr_b(ib##k_, TP##k_);
#define TAKE(k_) S = ADD(S, w##k_, s##k_); A = ADD(A, w##k_, a##k_); B = ADD(B, w##k_, b##k_); NEXT(k_)
#define W_(k_) const float64 w##k_ = WEIGHT(m##k_);
#define EACH1(X_) X_(0)
#define EACH2(X_) X_(0) X_(1)
#define EACH3(X_) X_(0) X_(1) X_(2)
#define EACH4(X_) X_(0) X_(1) X_(2) X_(3)
#define EACH5(X_) X_(0) X_(1) X_(2) X_(3) X_(4)
#define MAX1 m0
#define MAX2 v_f32_max_b(m0, m1)
#define MAX3 v_f32_max_b(MAX2, m2)
#define MAX4 v_f32_max_b(MAX2, v_f32_max_b(m2, m3))
#define MAX5 v_f32_max_b(MAX4, m4)
// all rows of entry g over n_ sources
#define ROWS(n_) for (int row = r0; row < r1; ++row) { \
        const int d = row + 1 < r1; \
        const float64 M = MAX##n_; SCALE_ \
        EACH##n_(W_) EACH##n_(NEXT_M) \
        BEGIN \
        EACH##n_(TAKE) \
        int5 o = {0, 0, row, g, 0}; v_f32_st_tnsr(o, stats_acc, M); o[1] = 1; v_f32_st_tnsr(o, stats_acc, S); \
        int5 q = {0, row, g, 0, 0}; v_f32_st_tnsr(q, acc, A); q[0] = 64; v_f32_st_tnsr(q, acc, B); }
#if ATT_DH != 128
#error "two vectors a row"
#endif
void main(tensor part, tensor stats, tensor acc, tensor stats_acc, int nch, int first)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const int r0 = idx[0], r1 = idx[0] + isz[0], G = get_dim_size(acc, 2);
#define PAGE(k_, p_) SOURCE(k_, stats, part, (p_) * G + g, OFF)
#define BEGIN float64 S = 0.f, A = 0.f, B = 0.f;
#define TS0 stats
#define TP0 part
#define TS1 stats
#define TP1 part
#define TS2 stats
#define TP2 part
#define TS3 stats
#define TP3 part
#define TS4 stats
#define TP4 part
    for (int g = idx[1]; first && g < idx[1] + isz[1]; ++g) {
        if (nch == 4) { PAGE(0, 0) PAGE(1, 1) PAGE(2, 2) PAGE(3, 3) ROWS(4) }
        else if (nch == 3) { PAGE(0, 0) PAGE(1, 1) PAGE(2, 2) ROWS(3) }
        else if (nch == 2) { PAGE(0, 0) PAGE(1, 1) ROWS(2) }
        else { PAGE(0, 0) ROWS(1) }
    }
#undef TS0
#undef TP0
#define TS0 stats_acc
#define TP0 acc
    for (int g = idx[1]; !first && g < idx[1] + isz[1]; ++g) {
        SOURCE(0, stats_acc, acc, g, 0)
        if (nch == 4) { PAGE(1, 0) PAGE(2, 1) PAGE(3, 2) PAGE(4, 3) ROWS(5) }
        else if (nch == 3) { PAGE(1, 0) PAGE(2, 1) PAGE(3, 2) ROWS(4) }
        else if (nch == 2) { PAGE(1, 0) PAGE(2, 1) ROWS(3) }
        else { PAGE(1, 0) ROWS(2) }
    }
}
