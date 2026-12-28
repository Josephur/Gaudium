// Restore natural F32 channel order and multiply by row and channel
// scales. BF16 uses unit scales. Discard the padded half of a latent.
#include "image_common.h"
void main(tensor product, tensor scale, tensor channel, tensor y)
{
    const int start = get_index_space_offset()[0], count = get_index_space_size()[0];
    const int width = get_dim_size(y, 0);
    for (int r = start; r < start + count; ++r) {
        float64 s = READ(scale,0,r);
        for (int j = 0; j < width; j += 128) {
            float128 a = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(AT(j,r), product), SW_LINEAR);
            v_f32_st_tnsr(AT(j,r), y, a.v1 * (s * READ(channel,j,0)));
            if (j+64 < width)
                v_f32_st_tnsr(AT(j+64,r), y, a.v2 * (s * READ(channel,j+64,0)));
        }
    }
}
