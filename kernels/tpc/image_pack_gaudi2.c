// One item converts a complete F32 row for the BF16 or FP8 MME.
// The latent has 64 channels and a zero-filled half vector in the MME.
#include "image_common.h"
#ifdef IMAGE_FP8
__local__ float64 rounded[192];
#endif
void main(tensor x, tensor codes, tensor scale)
{
    const int start = get_index_space_offset()[0], count = get_index_space_size()[0];
    const int width = get_dim_size(x, 0);
    LANE_PATTERNS
    for (int r = start; r < start + count; ++r) {
        float64 peak = 0.f;
        for (int j = 0; j < width; j += 128) {
            float128 a;
            a.v1 = READ(x,j,r);
            a.v2 = (j+64 < width) ? READ(x,j+64,r) : (float64)0.f;
            bfloat128 b = convert_float128_to_bfloat128(a, SW_LINEAR | SW_RHNE);
#ifdef IMAGE_FP8
            float128 f = convert_bfloat128_to_float128(b, SW_LINEAR);
            rounded[j/64] = f.v1;
            rounded[j/64+1] = f.v2;
            peak = v_f32_max_b(peak, v_f32_max_b(v_f32_abs_b(f.v1),v_f32_abs_b(f.v2)));
#else
            v_bf16_st_tnsr(AT(j,r), codes, b);
#endif
        }
#ifdef IMAGE_FP8
        // Round up to the least power of two whose 240 multiple covers
        // the BF16 peak. The host keeps scale one below 240 * 2^-60.
        float64 top = REDUCE_MAX(peak);
        int64 e = ((*(int64*)&top - 0x43700000) + 0x3fffffff) & 0x7f800000;
        float64 sc = v_f32_sel_less_f32_b(top, 240.f * 0x1p-60f, 1.f, *(float64*)&e);
        int64 ib = v_i32_sub_b(0x7f000000, *(int64*)&sc);
        float64 inv = *(float64*)&ib;
        v_f32_st_tnsr(AT(0,r), scale, sc);
        for (int j = 0; j < width; j += 256) {
            float256 q;
            q.v1 = rounded[j/64] * inv;
            q.v2 = rounded[j/64+1] * inv;
            q.v3 = (j+128 < width) ? rounded[j/64+2] * inv : (float64)0.f;
            q.v4 = (j+192 < width) ? rounded[j/64+3] * inv : (float64)0.f;
            minifloat256 v = convert_float256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
            if (width == 64) v_f8_st_tnsr_partial(AT(j,r), codes, v, 127, 0);
            else v_f8_st_tnsr(AT(j,r), codes, v);
        }
#else
        v_f32_st_tnsr(AT(0,r), scale, (float64)1.f);
#endif
    }
}
