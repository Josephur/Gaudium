// Time embedding SiLU, MLP SiLU(gate) * up or Euler latent update.
#include "image_common.h"
void main(tensor x, tensor y, tensor out, int mode, float delta)
{
    const int start = get_index_space_offset()[0], count = get_index_space_size()[0];
    const int width = get_dim_size(x, 0);
    for (int r = start; r < start + count; ++r) {
        for (int j = 0; j < width; j += 64) {
            float64 a = READ(x,j,r);
            if (mode == 2) {
                a += READ(y,j,r) * delta;
            } else {
                float64 e = EXPD(-v_f32_abs_b(a));
                float64 d = 1.f + e, inv = 1.5f - 0.5f * d;
                for (int k = 0; k < 4; ++k) inv += inv * (1.f - d * inv);
                a *= v_f32_sel_less_f32_b(a, 0.f, e * inv, inv);
                if (mode == 1) a *= READ(y,j,r);
            }
            v_f32_st_tnsr(AT(j,r), out, a);
        }
    }
}
