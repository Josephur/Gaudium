// The projection following attention takes one F32 row per token.
// Index space is one point per token and head.
#include "image_common.h"
void main(tensor heads, tensor result)
{
    const int first = get_index_space_offset()[0], count = get_index_space_size()[0];
    const int rows = get_dim_size(result,1);
    for (int i = first; i < first+count; ++i) {
        int r = i >> 5, h = i & 31, at = h*rows+r;
        v_f32_st_tnsr(AT(128*h,r), result, READ(heads,0,at));
        v_f32_st_tnsr(AT(128*h+64,r), result, READ(heads,64,at));
    }
}
