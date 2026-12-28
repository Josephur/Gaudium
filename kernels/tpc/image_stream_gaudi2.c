// F32 {4096,N} x,y,out and {4096} mod. Each item owns one complete row.
// mode 0: LayerNorm(x) (1+mod). Mode 1: x + y tanh(mod).
#include "image_common.h"
__local__ float64 row[64];
void main(tensor x, tensor y, tensor mod, tensor out, int mode)
{
    const int first = get_index_space_offset()[0], count = get_index_space_size()[0];
    LANE_PATTERNS
    for (int i = first; i < first + count; ++i) {
        if (mode) {
            for (int j = 0; j < 4096; j += 64) {
                float64 a = READ(mod,j,0);
                float64 e = EXPD(-2.f * v_f32_abs_b(a));
                // 1/(1+e), 0 <= e <= 1
                float64 d = 1.f + e, q = 1.5f - 0.5f * d;
                for (int k = 0; k < 4; ++k) q += q * (1.f - d * q);
                float64 g = (1.f - e) * q;
                g = v_f32_sel_less_f32_b(a, 0.f, -g, g);
                v_f32_st_tnsr(AT(j,i), out, READ(x,j,i) + READ(y,j,i) * g);
            }
        } else {
            float64 sum = 0.f;
            for (int j = 0; j < 64; ++j) {
                row[j] = READ(x,64*j,i);
                sum += row[j];
            }
            float64 mean = REDUCE_ADD(sum) * (1.f/4096);
            float64 ss = 0.f;
            for (int j = 0; j < 64; ++j) {
                row[j] -= mean;
                ss += row[j] * row[j];
            }
            float64 inv = image_invroot(REDUCE_ADD(ss) * (1.f/4096) + 1.e-6f);
            for (int j = 0; j < 64; ++j)
                v_f32_st_tnsr(AT(64*j,i), out, row[j] * inv * (1.f + READ(mod,64*j,0)));
        }
    }
}
