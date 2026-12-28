// gdp_prep_wide_gaudi2.c: two-phase single-SFU-LUT-per-kernel wide prompt conv + SiLU + L2-norm + grid projection
// for NemoChonk GDP (runtime H even, <= 64, T multiple of 16). Bit-for-bit identical to gdp_prep_gaudi2.c (-DGDP_JOINT)!
//
// Why two kernels (following gdn_prepa + gdn_prepb):
//   Gaudi 2 TPC holds one SFU LUT in cache at a time. gdp_prepj alternated v_sigmoid_f32 and v_rsqrt_f32 every 16 rows
//   and ran 1D {11*H/2} with #pragma nounroll, costing 386.5 us per 256-token Flash wave (38% of wide GDP).
//   - PREPA (gdp_prepja): conv4 + SiLU ONLY (v_sigmoid_f32 LUT only, software-pipelined sig2_a/sig2_b on both 64-lane
//     halves via x2 VPU ops), 1D flat {(11*H/2) * ceil(T/RG)} (RG multiple of 16): stores V directly into chunk-16
//     v_out {64, 64, H, T/16}, Q/K SiLU outputs into y {128, T, 4*H}, and final conv state into cs_out {704*H, 3}.
//   - PREPB (gdp_prepjb): L2-norm + grid_product ONLY (v_rsqrt_f32 LUT only), 1D flat {4*H * ceil(T/RG)}:
//     folds each 16-row chunk with tree16 (1 v_rsqrt_f32 per 16 rows instead of 16, keeping the 16 rows in 8 KiB VLM so
//     y is read from HBM once), and stores kq_out {128, 64, H, T/16}.

#include "gdn_grid.h"

static inline float128 pair64(float64 a, float64 b) { float128 r; r.v1 = a; r.v2 = b; return r; }

#if defined(PREPA)
// Operands:
//   in0  qkv     bf16 {704*H, T}
//   in1  conv_w  bf16 {704*H, 4}
//   in2  cs_in   f32  {704*H, 3}
//   in3  slot    i32  {2}         ([_, nv]: Te = (nv > 0 && nv < T) ? nv : T)
//   out0 y       f32  {128, T, 4*H}
//   out1 v_out   f32  {64, 64, H, T/16}
//   out2 cs_out  f32  {704*H, 3}
// Scalars: T (multiple of 16), H (even <= 64), RG (multiple of 16, >= 16).
// Index space: {(11 * H / 2) * ceil(T / RG)}. Local memory: the conv weights and the last four rows of x (W, XH: 4 KiB).

// Split 128-ch (even in v1, odd in v2) into two 64-ch V sub-heads (matching gdp_prep / gdp_post).
static inline float64 vsub_lo(float64 ev, float64 od) {
    return v_f32_mov_dual_group_all_b(od, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), ev);
}
static inline float64 vsub_hi(float64 ev, float64 od) {
    return v_f32_mov_dual_group_all_b(ev, 0xFFFFFFFF, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), od);
}

// v_sigmoid_f32 of both 64-lane halves, cut into the parts a turn of the row loop does for three different rows (from
// gdn_post_wide_gaudi2.c; bit-identical for every input). The halves stay in registers of their own.
// The conv weights (4 taps x 2 halves) and the last four rows of x (2 halves each, row r in place r & 3): 4 KiB.
__local__ float64 W[8];
__local__ float64 XH[8];
#define LOCAL(arr_, i_) ((unsigned)&arr_[0] + 256u * (unsigned)(i_))
#define PAIR_AT(addr_) ({ const unsigned at_ = (addr_); pair64(v_f32_ld_l_v_b(at_), v_f32_ld_l_v_b(at_ + 256)); })

// One turn of the row loop, for the row a. Five rows are under way: row a is converted and gets its conv sum, row a - 1 the
// sigmoid's table entries, row a - 2 its polynomial, row a - 3 the sigmoid's end and the product, row a - 4 is stored. The row
// loaded here is a + 1. Every address and coordinate a turn uses is set by the turn before it (NEXT), so its store and its loads
// start at once; hA.. are the places in XH of the three rows before a, hD the place for a.
#define TURN(STORE, NEXT) { \
    STORE(s5) \
    const float64 x1a_ = v_f32_ld_l_v_b(hA), x1b_ = v_f32_ld_l_v_b(hA + 256); \
    const float64 x2a_ = v_f32_ld_l_v_b(hB), x2b_ = v_f32_ld_l_v_b(hB + 256); \
    const float64 x3a_ = v_f32_ld_l_v_b(hC), x3b_ = v_f32_ld_l_v_b(hC + 256); \
    const bfloat128 raw_ = raw; \
    raw = v_bf16_ld_tnsr_b(xc, qkv); \
    /* row a - 3: sigmoid's end, SiLU */ \
    r1 = v_f32_form_fp_num_b(r1, c4.v1, r1, 0x0, 0, 1, 0); r2 = v_f32_form_fp_num_b(r2, c4.v2, r2, 0x0, 0, 1, 0); \
    r1 = v_f32_sel_grt_u32_b(*((uint64*)&a4a), 0x7f800000, *((float64*)&nan_bits), r1, 0, 0, 1, 0); \
    r2 = v_f32_sel_grt_u32_b(*((uint64*)&a4b), 0x7f800000, *((float64*)&nan_bits), r2, 0, 0, 1, 0); \
    const float64 g1_ = v_f32_mac_b(r1, h05, h05, 0, 1, 0), g2_ = v_f32_mac_b(r2, h05, h05, 0, 1, 0); \
    s5 = v_f32_mul_x2_b(c4, g1_, g2_); \
    /* row a - 2: end of the polynomial, times |x / 2| below 1, the two limits */ \
    const float64 qa_ = v_f32_mac_b(pa, va, k0a, 0, 1, 0), qb_ = v_f32_mac_b(pb, vb, k0b, 0, 1, 0); \
    r1 = v_f32_sel_less_f32_b(a3a, 1.0f, qa_ * a3a, qa_, 0, 0, 1, 0); \
    r2 = v_f32_sel_less_f32_b(a3b, 1.0f, qb_ * a3b, qb_, 0, 0, 1, 0); \
    r1 = v_f32_sel_geq_f32_b(a3a, 8.0f, 0.999999881f, r1, 0, 0, 1, 0); r2 = v_f32_sel_geq_f32_b(a3b, 8.0f, 0.999999881f, r2, 0, 0, 1, 0); \
    r1 = v_f32_sel_geq_f32_b(a3a, 9.0f, 1.0f, r1, 0, 0, 1, 0); r2 = v_f32_sel_geq_f32_b(a3b, 9.0f, 1.0f, r2, 0, 0, 1, 0); \
    a4a = a3a; a4b = a3b; c4 = c3; \
    /* row a - 1: table entries, start of the polynomial */ \
    const float128 x_ = v_f32_mul_x2_b(c2, h05, h05); \
    a3a = v_f32_abs_b(x_.v1, 0, 0, 1, 0); a3b = v_f32_abs_b(x_.v2, 0, 0, 1, 0); \
    const uint64_float64_pair_t ta_ = v_f32_get_lut_entry_and_interval_start_b(a3a, 17, e_func_variant_tanh << 13, (uint64_float64_pair_t){0}, 1, 0); \
    const uint64_float64_pair_t tb_ = v_f32_get_lut_entry_and_interval_start_b(a3b, 17, e_func_variant_tanh << 13, (uint64_float64_pair_t){0}, 1, 0); \
    va = a3a - ta_.v2; vb = a3b - tb_.v2; \
    k0a = v_f32_lookup_1c(ta_.v1, e_fp32_tanh, SW_BV32, 0, 1, 0); k0b = v_f32_lookup_1c(tb_.v1, e_fp32_tanh, SW_BV32, 0, 1, 0); \
    const float64_pair_t la_ = v_f32_lookup_2c(ta_.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0); \
    const float64_pair_t lb_ = v_f32_lookup_2c(tb_.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0); \
    pa = v_f32_mac_b(la_.v2, va, la_.v1, 0, 1, 0); pb = v_f32_mac_b(lb_.v2, vb, lb_.v1, 0, 1, 0); \
    c3 = c2; \
    /* row a: convert, conv sum, and x into its place for the three rows behind it */ \
    const float128 xf_ = v_convert_bf16_to_f32_all_b(raw_); \
    float128 y_ = v_f32_mul_x2_b(PAIR_AT(LOCAL(W, 6)), xf_.v1, xf_.v2); \
    y_ = v_f32_mac_x2_b(PAIR_AT(LOCAL(W, 4)), x1a_, x1b_, y_, 0, 1, 0); \
    y_ = v_f32_mac_x2_b(PAIR_AT(LOCAL(W, 2)), x2a_, x2b_, y_, 0, 1, 0); \
    y_ = v_f32_mac_x2_b(PAIR_AT(LOCAL(W, 0)), x3a_, x3b_, y_, 0, 1, 0); \
    c2 = y_; \
    v_f32_st_l_v(hD, xf_.v1); v_f32_st_l_v(hD + 256, xf_.v2); \
    { const unsigned h_ = hC; hC = hB; hB = hA; hA = hD; hD = h_; } \
    xc[1] = a + 2 < tbe ? a + 2 : tbe - 1; \
    NEXT(a - 3) }

void main(tensor qkv, tensor conv_w, tensor cs_in, tensor slot,
          tensor y, tensor v_out, tensor cs_out, int T, int H, int RG)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 c1 = {1, 0, 0, 0, 0};
    const int nv = s_i32_ld_g(gen_addr(c1, slot));
    const int Te = (nv > 0 && nv < T) ? nv : T;
    const int NRG = (T + RG - 1) / RG;
    const int RGe = (Te - 1) / RG;
    const float64 z0 = 0.f;
    const float64 h05 = 0.5f;
    const uint64 nan_bits = 0x7fffffff;

    const int uend = idx[0] + isz[0];
    int u = idx[0];
    while (u < uend) {
        // All row groups of one block that this core has are one run of rows [ta, tb).
        const int jj = u / NRG;
        const int rg_lo = u - jj * NRG;
        const int cnt = (uend - u < NRG - rg_lo) ? (uend - u) : (NRG - rg_lo);
        const int rg_hi = rg_lo + cnt;
        u += cnt;
        const int pair_g = jj / 11;
        const int rem = jj - 11 * pair_g;
        int j;
        if (rem < 2)      j = 2 * pair_g + rem;                // Q: [0, H)
        else if (rem < 8) j = H + 6 * pair_g + (rem - 2);      // K: [H, 4*H)
        else              j = 4 * H + 3 * pair_g + (rem - 8);  // V: [4*H, 11*H/2)

        const int kind = (j < 4 * H) ? 0 : 2; // 0 = Q/K -> y, 2 = V -> v_out
        const int c0 = 128 * j;
        const int ta = rg_lo * RG;
        const int tb = (rg_hi * RG < T) ? (rg_hi * RG) : T;
        const int tbe = (tb < Te) ? tb : Te;

        const int v_blk = j - 4 * H;
        const int v_s0 = 2 * v_blk, v_s1 = v_s0 + 1;
        const int v_h0 = v_s0 / 3, v_m0 = v_s0 - 3 * v_h0;
        const int v_h1 = v_s1 / 3, v_m1 = v_s1 - 3 * v_h1;

        if (ta < tbe) {
            int5 wc = {c0, 0, 0, 0, 0};
            const float128 w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w)); wc[1] = 1;
            const float128 w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w)); wc[1] = 2;
            const float128 w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w)); wc[1] = 3;
            const float128 w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));

            // The three rows before ta (ta is a multiple of 4, so row ta - r has place 4 - r; row -1 is cs_in row 2).
            float64 x3a, x3b, x2a, x2b, x1a, x1b;
            if (ta == 0) {
                int5 sc = {c0, 0, 0, 0, 0};
                x3a = v_f32_ld_tnsr_b(sc, cs_in); sc[0] = c0 + 64; x3b = v_f32_ld_tnsr_b(sc, cs_in);
                sc[1] = 1; sc[0] = c0; x2a = v_f32_ld_tnsr_b(sc, cs_in); sc[0] = c0 + 64; x2b = v_f32_ld_tnsr_b(sc, cs_in);
                sc[1] = 2; sc[0] = c0; x1a = v_f32_ld_tnsr_b(sc, cs_in); sc[0] = c0 + 64; x1b = v_f32_ld_tnsr_b(sc, cs_in);
            } else {
                int5 hc = {c0, ta - 3, 0, 0, 0};
                const float128 h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, qkv)); hc[1] = ta - 2;
                const float128 h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, qkv)); hc[1] = ta - 1;
                const float128 h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, qkv));
                x3a = h3.v1; x3b = h3.v2; x2a = h2.v1; x2b = h2.v2; x1a = h1.v1; x1b = h1.v2;
            }
            int5 xc = {c0, ta, 0, 0, 0};
            bfloat128 raw = v_bf16_ld_tnsr_b(xc, qkv);
            W[0] = w0.v1; W[1] = w0.v2; W[2] = w1.v1; W[3] = w1.v2; W[4] = w2.v1; W[5] = w2.v2; W[6] = w3.v1; W[7] = w3.v2;
            XH[2] = x3a; XH[3] = x3b; XH[4] = x2a; XH[5] = x2b; XH[6] = x1a; XH[7] = x1b;

            // What the turns before row ta work on are zeros, stored nowhere; so are the rows behind the last one.
            float128 c2 = {z0, z0}, c3 = {z0, z0}, c4 = {z0, z0}, s5 = {z0, z0};
            float64 a3a = z0, a3b = z0, a4a = z0, a4b = z0, va = z0, vb = z0, r1 = z0, r2 = z0;
            float64 k0a = z0, k0b = z0, pa = z0, pb = z0;

            // The places in XH: row r has place r & 3, and ta is a multiple of 4.
            unsigned hA = LOCAL(XH, 6), hB = LOCAL(XH, 4), hC = LOCAL(XH, 2), hD = LOCAL(XH, 0);
            xc[1] = ta + 1 < tbe ? ta + 1 : tbe - 1;
            bool put = false;
            if (kind == 2) {
                int5 o0 = {0, v_m0, v_h0, ta >> 4, 0}, o1 = {0, v_m1, v_h1, ta >> 4, 0};
#define STORE_V(sl_) { \
                v_f32_st_tnsr(o0, v_out, vsub_lo(sl_.v1, sl_.v2), 0, put, 0); \
                v_f32_st_tnsr(o1, v_out, vsub_hi(sl_.v1, sl_.v2), 0, put, 0); }
#define NEXT_V(row_) { \
                put = (row_) >= ta && (row_) < tbe; const int t_ = put ? (row_) : ta; \
                const int r3_ = 3 * (t_ & 15), ch_ = t_ >> 4; \
                o0[1] = r3_ + v_m0; o0[3] = ch_; o1[1] = r3_ + v_m1; o1[3] = ch_; }
#pragma nounroll
                for (int a = ta; a < tbe + 4; ++a) TURN(STORE_V, NEXT_V)
            } else {
                int5 olo = {0, ta, j, 0, 0}, ohi = {64, ta, j, 0, 0};
#define STORE_Y(sl_) { v_f32_st_tnsr(olo, y, sl_.v1, 0, put, 0); v_f32_st_tnsr(ohi, y, sl_.v2, 0, put, 0); }
#define NEXT_Y(row_) { \
                put = (row_) >= ta && (row_) < tbe; const int t_ = put ? (row_) : ta; \
                olo[1] = t_; ohi[1] = t_; }
#pragma nounroll
                for (int a = ta; a < tbe + 4; ++a) TURN(STORE_Y, NEXT_Y)
            }

            if (rg_lo <= RGe && RGe < rg_hi) {
                // The conv state behind the last valid row: its three last rows of x (from cs_in where the tile has fewer).
                for (int r = 3; r >= 1; --r) {
                    const int p = tbe - r;
                    float64 xa, xb;
                    if (p >= 0) {
                        const int5 hc = {c0, p, 0, 0, 0};
                        const float128 hx = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, qkv));
                        xa = hx.v1; xb = hx.v2;
                    } else {
                        int5 sc = {c0, 3 + p, 0, 0, 0};
                        xa = v_f32_ld_tnsr_b(sc, cs_in); sc[0] = c0 + 64; xb = v_f32_ld_tnsr_b(sc, cs_in);
                    }
                    int5 sc = {c0, 3 - r, 0, 0, 0};
                    v_f32_st_tnsr(sc, cs_out, xa); sc[0] = c0 + 64; v_f32_st_tnsr(sc, cs_out, xb);
                }
            }
        }

        // Zero any padded rows [max(ta, Te), tb)
        const int tz0 = (ta > Te) ? ta : Te;
        for (int t = tz0; t < tb; ++t) {
            if (kind == 2) {
                const int ch = t >> 4, r = t & 15;
                v_f32_st_tnsr((int5){0, 3 * r + v_m0, v_h0, ch, 0}, v_out, z0);
                v_f32_st_tnsr((int5){0, 3 * r + v_m1, v_h1, ch, 0}, v_out, z0);
            } else {
                int5 oc = {0, t, j, 0, 0};
                v_f32_st_tnsr(oc, y, z0); oc[0] = 64; v_f32_st_tnsr(oc, y, z0);
            }
        }
        // Clear padded V rows 48..63 for chunks owned by this run (RG is a multiple of 16).
        if (kind == 2) {
            const int ch0 = ta >> 4, ch1 = tb >> 4;
            for (int ch = ch0; ch < ch1; ++ch) {
                if (v_m0 == 0) {
                    for (int r = 48; r < 64; ++r) v_f32_st_tnsr((int5){0, r, v_h0, ch, 0}, v_out, z0);
                }
                if (v_m1 == 0) {
                    for (int r = 48; r < 64; ++r) v_f32_st_tnsr((int5){0, r, v_h1, ch, 0}, v_out, z0);
                }
            }
        }
    }
}

#elif defined(PREPB)
// Operands:
//   in0  y      f32 {128, T, 4*H}
//   in1  slot   i32 {2}                ([_, nv]: Te = (nv > 0 && nv < T) ? nv : T)
//   out0 kq_out f32 {128, 64, H, T/16}
// Scalars: T (multiple of 16), H (even <= 64), RG (multiple of 16, >= 16).
// Index space: {4 * H * ceil(T / RG)}.
// Uses tree16 (gdn_norm_rows.h pattern) so each 16-row chunk executes ONE v_rsqrt_f32 instruction
// while staging the 16 rows in 8 KiB VLM (<= 16 KiB SFU limit) -> 1 HBM read of y, 100% bit-identical to gdp_prepj!

#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
static inline float64 dg2(float64 a) {
    float64 r = MOVDG_ALL(a, 1, 2, 3, 0, a); a = a + r;
    r = MOVDG_ALL(a, 2, 3, 0, 1, a); a = a + r;
    return a;
}
static inline float64 tstep(float64 A, float64 B, uint64 bit, uchar256 pat) {
    float64 p = v_f32_sel_eq_u32_b(bit, 0, A, B);
    float64 q = v_f32_sel_eq_u32_b(bit, 0, B, A);
    q = v_f32_shuffle_b(q, pat, 0, q);
    return p + q;
}

// Local memory: a chunk's 16 rows (2 halves each, 8 KiB) and, for each of its rows, the shuffle that takes the row's lane
// of the folded sums into every lane (4 KiB): 12 KiB. The compiler's own spill slots come on top (11 at present, 2.75 KiB);
// together they must stay within the 16 KiB a kernel with table functions has, or the build fails.
__local__ float64 YV[32];
__local__ uchar256 LP[16];
// the lane of row r in the folded sums: its bits in reverse
#define LANE4(r_) ((0x80u | (((r_) & 1u) << 5) | (((r_) & 2u) << 1) | (((r_) & 4u) >> 1) | (((r_) & 8u) >> 3)) * 0x01010101u)

static inline float64 load_and_sq(tensor y, int r, int t, int j) {
    int5 yc = {0, t, j, 0, 0};
    const float64 ya = v_f32_ld_tnsr_b(yc, y); yc[0] = 64;
    const float64 yb = v_f32_ld_tnsr_b(yc, y);
    YV[2 * r + 0] = ya;
    YV[2 * r + 1] = yb;
    return dg2(ya * ya + yb * yb);
}

static inline float64 tree16_load(tensor y, int tb, int j,
                                  uint64 b3, uint64 b2, uint64 b1, uint64 b0,
                                  uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    float64 a8_0 = tstep(load_and_sq(y,  0, tb +  0, j), load_and_sq(y,  1, tb +  1, j), b3, P8);
    float64 a8_1 = tstep(load_and_sq(y,  2, tb +  2, j), load_and_sq(y,  3, tb +  3, j), b3, P8);
    float64 a4_0 = tstep(a8_0, a8_1, b2, P4);
    float64 a8_2 = tstep(load_and_sq(y,  4, tb +  4, j), load_and_sq(y,  5, tb +  5, j), b3, P8);
    float64 a8_3 = tstep(load_and_sq(y,  6, tb +  6, j), load_and_sq(y,  7, tb +  7, j), b3, P8);
    float64 a4_1 = tstep(a8_2, a8_3, b2, P4);
    float64 a2_0 = tstep(a4_0, a4_1, b1, P2);
    float64 a8_4 = tstep(load_and_sq(y,  8, tb +  8, j), load_and_sq(y,  9, tb +  9, j), b3, P8);
    float64 a8_5 = tstep(load_and_sq(y, 10, tb + 10, j), load_and_sq(y, 11, tb + 11, j), b3, P8);
    float64 a4_2 = tstep(a8_4, a8_5, b2, P4);
    float64 a8_6 = tstep(load_and_sq(y, 12, tb + 12, j), load_and_sq(y, 13, tb + 13, j), b3, P8);
    float64 a8_7 = tstep(load_and_sq(y, 14, tb + 14, j), load_and_sq(y, 15, tb + 15, j), b3, P8);
    float64 a4_3 = tstep(a8_6, a8_7, b2, P4);
    float64 a2_1 = tstep(a4_2, a4_3, b1, P2);
    return tstep(a2_0, a2_1, b0, P1);
}

void main(tensor y, tensor slot, tensor kq_out, int T, int H, int RG)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 c1 = {1, 0, 0, 0, 0};
    const int nv = s_i32_ld_g(gen_addr(c1, slot));
    const int Te = (nv > 0 && nv < T) ? nv : T;
    const int NRG = (T + RG - 1) / RG;

    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const uint64 lid = read_lane_id_4b_b();
    const uint64 b3 = lid & 8, b2 = lid & 4, b1 = lid & 2, b0 = lid & 1;
    const float eps = 1e-6f, qscale = 0.08838834764831845f; // 1/sqrt(128)
    const float64 z0 = 0.f;

#define SET_LP(r_) { const uint64 l4_ = LANE4(r_); LP[r_] = *(const uchar256*)&l4_; }
    SET_LP(0u) SET_LP(1u) SET_LP(2u) SET_LP(3u) SET_LP(4u) SET_LP(5u) SET_LP(6u) SET_LP(7u)
    SET_LP(8u) SET_LP(9u) SET_LP(10u) SET_LP(11u) SET_LP(12u) SET_LP(13u) SET_LP(14u) SET_LP(15u)

    // The point of the index space: block j, row group rg of it.
    const int uend = idx[0] + isz[0];
    int j = idx[0] / NRG, rg = idx[0] - j * NRG;
    for (int u = idx[0]; u < uend; ++u) {
        const int is_q = (j < H);
        const int head = is_q ? j : ((j - H) / 3);
        const int k_step = is_q ? 0 : ((j - H) - 3 * head);
        const int t0 = rg * RG;
        const int t1 = (t0 + RG < T) ? (t0 + RG) : T;
        // row rt of a chunk is row row0 + step * rt of the head's 64
        const int row0 = is_q ? 48 : k_step, step = is_q ? 1 : 3;

        for (int tb = t0; tb < t1; tb += 16) {
            const int ch = tb >> 4;
            if (tb >= Te) {
                int5 za = {0, row0, head, ch, 0}, zb = {64, row0, head, ch, 0};
                int zrow = row0;
#pragma nounroll
                for (int rt = 0; rt < 16; ++rt) {
                    v_f32_st_tnsr(za, kq_out, z0); v_f32_st_tnsr(zb, kq_out, z0);
                    zrow += step; za[1] = zrow; zb[1] = zrow;
                }
                continue;
            }
            const float64 ss16 = tree16_load(y, tb, j, b3, b2, b1, b0, P8, P4, P2, P1);
            float64 rs16 = v_rsqrt_f32(ss16 + eps);
            if (is_q) rs16 = rs16 * qscale;
            // The chunk's rows, four in a turn (a loop of their own: in one piece with the fold the rows would stay in
            // registers). A row behind the last valid one is +0: its product is left out, and what is left of
            // ~(a b) = fma(a, b, c) - c is c - c.
            const int valid_in_ch = Te - tb;
            const float64 gc = GRID;
            int5 oa = {0, row0, head, ch, 0}, ob = {64, row0, head, ch, 0};
            int row = row0;
// (the loads of a turn come before its stores: a load behind a store in the source waits for it)
#define IN_ROW(n_, r_) const int n_##r = (r_); const uchar256 n_##p = LP[n_##r]; \
                const float64 n_##a = YV[2 * n_##r + 0], n_##b = YV[2 * n_##r + 1];
#define OUT_ROW(n_) { \
                const float64 rs_ = v_f32_shuffle_b(rs16, n_##p, 0, rs16); \
                float128 pr_ = v_f32_mac_x2_b(pair64(n_##a, n_##b), rs_, rs_, pair64(gc, gc), 0, n_##r < valid_in_ch, 0); \
                pr_.v1 = pr_.v1 - gc; pr_.v2 = pr_.v2 - gc; \
                v_f32_st_tnsr(oa, kq_out, pr_.v1); v_f32_st_tnsr(ob, kq_out, pr_.v2); \
                row += step; oa[1] = row; ob[1] = row; }
#pragma nounroll
            for (int r4 = 0; r4 < 16; r4 += 4) {
                IN_ROW(w0, r4) IN_ROW(w1, r4 + 1) IN_ROW(w2, r4 + 2) IN_ROW(w3, r4 + 3)
                OUT_ROW(w0) OUT_ROW(w1) OUT_ROW(w2) OUT_ROW(w3)
            }
        }
        ++rg;
        if (rg == NRG) { rg = 0; ++j; }
    }
}
#endif
