// Token-major F32 Q,K,V -> head-major BF16 for the two matrix products.
// A point owns one head of one padded key. The values follow the order
// in which the range softmax stores probabilities within each 128 keys.
#include "image_common.h"
static inline bfloat128 vector128(tensor x, int c, int r, float scale)
{
    float128 f;
    f.v1 = READ(x,c,r) * scale;
    f.v2 = READ(x,c+64,r) * scale;
    return convert_float128_to_bfloat128(f, SW_LINEAR | SW_RHNE);
}
void main(tensor q, tensor k, tensor v, tensor queries, tensor keys, tensor values)
{
    const int first = get_index_space_offset()[0], count = get_index_space_size()[0];
    const int rows = get_dim_size(q,1), valid = get_dim_size(k,1);
    const int padded = get_dim_size(keys,1) >> 5;
    for (int i = first; i < first+count; ++i) {
        int r = i >> 5, h = i & 31, c = h * 128;
        if (r < rows)
            v_bf16_st_tnsr(AT(0,h*rows+r), queries, vector128(q,c,r,0.08838834764831845f));
        bfloat128 key = 0, value = 0;
        if (r < valid) {
            key = vector128(k,c,r,1.f);
            value = vector128(v,c,r,1.f);
        }
        int lane = (r & ~127) + 2*(r & 63) + ((r >> 6) & 1);
        v_bf16_st_tnsr(AT(0,h*padded+r), keys, key);
        v_bf16_st_tnsr(AT(0,h*padded+lane), values, value);
    }
}
