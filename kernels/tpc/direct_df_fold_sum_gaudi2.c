// Direct DFlash2 drafter: the sum of the five FP32 parts of the folded
// context projection, rounded to BF16 once (nearest even), in element order.
// Each part is one matrix product over one tap with an FP32 store. The parts
// are added in tap order, so a row has one result whatever the step width.
// All six operands are bound as flat views of the same length, a multiple of
// 128. One point is one block of 128 elements.


void main(tensor part0, tensor part1, tensor part2, tensor part3, tensor part4, tensor sum)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    #pragma unroll 8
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
        // Linear conversion interleaves the two halves as it rounds.
        const float128 f = {first, second};
        v_bf16_st_tnsr(c, sum, convert_float128_to_bfloat128(f, SW_LINEAR | SW_RHNE));
    }
}
