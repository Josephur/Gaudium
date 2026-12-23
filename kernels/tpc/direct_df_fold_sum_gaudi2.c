// Direct DFlash2 drafter: the sum of the five FP32 parts of the folded
// context projection, rounded to BF16 once (nearest even), in element order.
// Each part is one matrix product over one tap with an FP32 store. The parts
// are added in tap order, so a row has one result whatever the step width.
// All six operands are bound as flat views of the same length, a multiple of
// 128. One point is one block of 128 elements.
#include "direct_df_lanes.h"

void main(tensor part0, tensor part1, tensor part2, tensor part3, tensor part4, tensor sum)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const df_lanes lanes = df_lanes_init();
    for (int i = off[0]; i < off[0] + size[0]; ++i) {
        const int5 c = {128 * i, 0, 0, 0, 0}, d = {128 * i + 64, 0, 0, 0, 0};
        float64 first = v_f32_ld_tnsr_b(c, part0), second = v_f32_ld_tnsr_b(d, part0);
        first = first + v_f32_ld_tnsr_b(c, part1);
        second = second + v_f32_ld_tnsr_b(d, part1);
        first = first + v_f32_ld_tnsr_b(c, part2);
        second = second + v_f32_ld_tnsr_b(d, part2);
        first = first + v_f32_ld_tnsr_b(c, part3);
        second = second + v_f32_ld_tnsr_b(d, part3);
        first = first + v_f32_ld_tnsr_b(c, part4);
        second = second + v_f32_ld_tnsr_b(d, part4);
        // Every dual group: its even lanes in the lower group, its odd lanes
        // in the upper group; `*_swapped` the other way round.
        const int64 p0 = df_part(*(const int64 *)&first, lanes), p1 = df_part(*(const int64 *)&second, lanes);
        const int64 s0 = df_swap(p0, lanes), s1 = df_swap(p1, lanes);
        const int64 even = DF_FOLD_HALF(p0, s0, p1, s1, 0b01, 0b10);
        const int64 odd = DF_FOLD_HALF(s0, p0, s1, p1, 0b01, 0b10);
        float128 f;
        f.v1 = *(const float64 *)&even;
        f.v2 = *(const float64 *)&odd;
        v_bf16_st_tnsr(c, sum, v_convert_f32_to_bf16_all_b(f, SW_RHNE));
    }
}
