// F32 q,out {4096,N}, k,v {4096,K}, I32 end {N}. One item per query
// head. Online softmax with a running maximum, no square score buffer.
// The validated visibility end includes whole reference blocks.
#include "image_common.h"
void main(tensor q, tensor k, tensor v, tensor end, tensor out)
{
    const int first = get_index_space_offset()[0], count = get_index_space_size()[0];
    const int keys = get_dim_size(k,1);
    LANE_PATTERNS
    for (int i = first; i < first + count; ++i) {
        int n = i >> 5, c = (i & 31) * 128;
        int hi = s_i32_ld_g((__global__ int*)gen_addr(AT(n,0),end));
        hi = s_i32_max(1, s_i32_min(keys,hi));
        float64 a = READ(q,c,n) * 0.08838834764831844f;
        float64 b = READ(q,c+64,n) * 0.08838834764831844f;
        float64 l = 0.f, r = 0.f, sum = 0.f, m = -3.4028234e38f;
        for (int j = 0; j < hi; ++j) {
            float64 dot = REDUCE_ADD(a * READ(k,c,j) + b * READ(k,c+64,j));
            float64 top = v_f32_max_b(dot,m);
            float64 old = EXPD(m - top), fresh = EXPD(dot - top);
            l = l * old + READ(v,c,j) * fresh;
            r = r * old + READ(v,c+64,j) * fresh;
            sum = sum * old + fresh;
            m = top;
        }
        int64 bits = v_i32_sub_b(0x7ef311c7, *(int64*)&sum);
        float64 inv = *(float64*)&bits;
        for (int j = 0; j < 4; ++j) inv += inv * (1.f - sum * inv);
        v_f32_st_tnsr(AT(c,n), out, l * inv);
        v_f32_st_tnsr(AT(c+64,n), out, r * inv);
    }
}
