// gaudium_ga_rmsnorm: Gemma4RMSNorm with a weight over the C channels of one row, C any multiple of 128:
//   y = bf16( x (mean_c x^2 + eps)^-1/2 w )
// in f32 with one rounding: the reference's `_norm(x.float()) * weight.float()`, cast back once.
// One index-space member is one row, and a row's sum of squares is accumulated in one fixed order. So a row has the same values in
// a pass of one row, in a pass of several rows and in a prefill tile of any size. The vendor rms_norm_fwd_bf16 does not have that
// property: on the card its 1 / rms of one input row differed by one or two f32 steps between a pass of one row and a pass of five,
// a few outputs then round to the next bf16 value, and behind an FP8 activation cast
// that is a whole FP8 step: the K = 0 stream and the drafter's streams parted.
//  in0 x bf16 {C, P}   in1 w bf16 {C} (the checkpoint's order)   out0 y bf16 {C, P}.   index space {P}.
//  scalar: eps (f32 bits)
//  -DPADDED (ga_rmsnorm_pad): x and y are rows of C padded channels and w holds the N real ones (N <= C, a multiple of 128).
//  The mean and the stores take the first N channels exactly as above; channels N..C of y are written zero, so a reader of the
//  whole padded row (a matrix product over a padded K) sees one dense writer.
//  The weight is converted like the row (v_convert_bf16_to_f32_all_b puts the even channels of a block of 128 in v1 and the odd ones
//  in v2), so its lanes meet the row's by construction.
//  -DFP8 (with -DPADDED): y is fp8 {C, P}, the row above times the power of two sc[cidx] (sc f32 {64}, the layer's factors), rounded
//  half to even and clipped; C and N are multiples of 256.   scalars: eps, cidx
//  -DCLIP (without the others): y is held inside pair `at` of the table bounds f32 {64} (clip_bounds.h), read behind w.   scalar: at,
//  the last
#include "clip_bounds.h"
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }

static inline bfloat128 normalize_block(tensor x, tensor w, int5 c, float64 scale)
{
    const int5 wc = {c[0], 0, 0, 0, 0};
    const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
    const float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
    const float128 y = v_f32_mul_x2_b(a, scale, scale);
    return v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(y, b.v1, b.v2));
}

#ifdef FP8
#define TO_FP8(p_, q_) ({ bfloat256 _b; _b.v1 = (p_); _b.v2 = (q_); convert_bfloat256_to_minifloat256(_b, SW_LINEAR | SW_RHNE | SW_CLIP_FP); })
void main(tensor x, tensor w, tensor sc, tensor y, int eps_bits, int cidx)
#elif defined(CLIP)
void main(tensor x, tensor w, tensor bounds, tensor y, int eps_bits, int at)
#else
void main(tensor x, tensor w, tensor y, int eps_bits)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int C = get_dim_size(x, 0);
#ifdef PADDED
    const int N = get_dim_size(w, 0);
#else
    const int N = C;
#endif
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)N;
    CLIP_BOUNDS_BF16(y, at)
#ifdef FP8
    const int5 fc = {cidx, 0, 0, 0, 0};
    const float cs = s_f32_ld_g(gen_addr(fc, sc));
#endif
    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        int5 c = {0, p, 0, 0, 0};
        // Keep the even and odd sums independent and ordered across blocks.
        float128 acc;
        acc.v1 = 0.f;
        acc.v2 = 0.f;
#pragma unroll 8
        for (int i = 0; i < N / 128; ++i) {
            c[0] = 128 * i;
            const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            const float128 sq = v_f32_mul_x2_b(a, a.v1, a.v2);
            acc = v_f32_add_x2_b(acc, sq.v1, sq.v2);
        }
        const float64 s0 = v_rsqrt_f32(REDUCE64(acc.v1 + acc.v2, P8, P4, P2, P1) * invc + eps);
#ifdef FP8
        const float64 s = s0 * cs;
        const int step = 256;
#else
        const float64 s = s0;
        const int step = 128;
#endif
        const int stop = N / step;
        int i = 0;
        for (; i + 8 <= stop; i += 8) {
            bfloat128 lo[8];
#ifdef FP8
            bfloat128 hi[8];
#endif
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                c[0] = (i + j) * step;
                lo[j] = normalize_block(x, w, c, s);
#ifdef FP8
                c[0] += 128;
                hi[j] = normalize_block(x, w, c, s);
#endif
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                c[0] = (i + j) * step;
#ifdef FP8
                v_f8_st_tnsr(c, y, TO_FP8(lo[j], hi[j]));
#else
                v_bf16_st_tnsr(c, y, CLIP_TO_BF16(y, lo[j]));
#endif
            }
        }
        for (; i < stop; ++i) {
            c[0] = i * step;
            const bfloat128 lo = normalize_block(x, w, c, s);
#ifdef FP8
            int5 hi = c;
            hi[0] += 128;
            const bfloat128 upper = normalize_block(x, w, hi, s);
            v_f8_st_tnsr(c, y, TO_FP8(lo, upper));
#else
            v_bf16_st_tnsr(c, y, CLIP_TO_BF16(y, lo));
#endif
        }
#ifdef PADDED
        int k = N;
#endif
#ifdef FP8
        const minifloat256 zero = 0;
        for (; k < C; k += 256) { c[0] = k; v_f8_st_tnsr(c, y, zero); }
#elif defined(PADDED)
        const bfloat128 zero = 0;
        for (; k < C; k += 128) { c[0] = k; v_bf16_st_tnsr(c, y, zero); }
#endif
    }
}
