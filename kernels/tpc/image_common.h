// The flow transformer keeps natural-order F32 rows between projections.
// Use no SFU tables, including on generation-only sessions without H6.
#include "vit_common.h"
static inline float64 image_invroot(float64 x)
{
    int64 bits = v_i32_sub_b(0x5f375a86, v_i32_shr_b(*(int64*)&x, 1));
    float64 q = *(float64*)&bits;
    for (int i = 0; i < 4; ++i) q *= 1.5f - 0.5f * x * q * q;
    return q;
}
#define AT(c,r) ((int5){(c),(r),0,0,0})
#define READ(t,c,r) v_f32_ld_tnsr_b(AT(c,r), t)
