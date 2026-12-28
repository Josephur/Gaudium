// Direct: the sum of the FP32 parts of one result, rounded to BF16 once (nearest even), in
// element order. A matrix product whose reduction is longer than one MME pass stores one FP32
// part per slice of the reduction; this adds them in slice order, so an element has one result
// whatever the rows around it.
//   in0 parts f32  {L, S}   part s is row s
//   out0 sum  bf16 {L}
//   L a multiple of 128; one point is one block of 128 elements.   scalar: S (>= 1)
#include "direct_df_lanes.h"

void main(tensor parts, tensor sum, int count)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const df_lanes lanes = df_lanes_init();
    const int end = off[0] + size[0];
    // Interleave independent channel blocks, preserving slice order within each.
    for (int base = off[0]; base < end; base += 4) {
        float64 lo[4], hi[4];
        // Keep the first slice as a bitwise load, including for count == 1.
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = base + j;
            const int5 c = {128 * i, 0, 0, 0, 0}, d = {128 * i + 64, 0, 0, 0, 0};
            lo[j] = v_f32_ld_tnsr_b(c, parts, 0, 0, i < end);
            hi[j] = v_f32_ld_tnsr_b(d, parts, 0, 0, i < end);
        }
        for (int s = 1; s < count; ++s) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = base + j;
                const int5 c = {128 * i, s, 0, 0, 0}, d = {128 * i + 64, s, 0, 0, 0};
                const float64 a = v_f32_ld_tnsr_b(c, parts, 0, 0, i < end);
                const float64 b = v_f32_ld_tnsr_b(d, parts, 0, 0, i < end);
                lo[j] = lo[j] + a;
                hi[j] = hi[j] + b;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = base + j;
            const float64 first = lo[j], second = hi[j];
            // Every dual group: its even lanes in the lower group, its odd lanes in the upper group.
            const int64 p0 = df_part(*(const int64 *)&first, lanes), p1 = df_part(*(const int64 *)&second, lanes);
            const int64 s0 = df_swap(p0, lanes), s1 = df_swap(p1, lanes);
            const int64 even = DF_FOLD_HALF(p0, s0, p1, s1, 0b01, 0b10);
            const int64 odd = DF_FOLD_HALF(s0, p0, s1, p1, 0b01, 0b10);
            float128 f;
            f.v1 = *(const float64 *)&even;
            f.v2 = *(const float64 *)&odd;
            const int5 o = {128 * i, 0, 0, 0, 0};
            v_bf16_st_tnsr(o, sum, v_convert_f32_to_bf16_all_b(f, SW_RHNE), 0, i < end);
        }
    }
}
