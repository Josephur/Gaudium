// Per-head RMSNorm followed by adjacent-pair RoPE. One item per head per
// row. F32 x,out {4096,N}, w {128}, angles {256,N} = cos then signed sine.
#include "image_common.h"
void main(tensor x, tensor w, tensor angles, tensor out)
{
    const int first = get_index_space_offset()[0], count = get_index_space_size()[0];
    LANE_PATTERNS
    for (int i = first; i < first + count; ++i) {
        int n = i >> 5, c = (i & 31) * 128;
        float64 a = READ(x,c,n), b = READ(x,c+64,n);
        float64 inv = image_invroot(REDUCE_ADD(a*a + b*b) * (1.f/128) + 1.e-6f);
        a *= inv * READ(w,0,0);
        b *= inv * READ(w,64,0);
        v_f32_st_tnsr(AT(c,n), out, a * READ(angles,0,n) + v_f32_shuffle_b(a,P1,0,a) * READ(angles,128,n));
        v_f32_st_tnsr(AT(c+64,n), out, b * READ(angles,64,n) + v_f32_shuffle_b(b,P1,0,b) * READ(angles,192,n));
    }
}
