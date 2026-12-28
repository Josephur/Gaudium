// Direct DFlash2 drafter: the BF16 sum of two tensors, one native BF16
// addition per element. All three operands are bound as flat views of the
// same length, a multiple of 128. One point is one block of 128 elements.
void main(tensor a, tensor b, tensor sum)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const int end = off[0] + size[0];
    const int full = off[0] + (size[0] & ~3);
    int5 c = {128 * off[0], 0, 0, 0, 0};
    const int5 step = {128, 0, 0, 0, 0};
    for (int base = off[0]; base < full; base += 4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v_bf16_st_tnsr(c, sum, v_bf16_ld_tnsr_b(c, a) + v_bf16_ld_tnsr_b(c, b));
            c += step;
        }
    }
    for (int i = full; i < end; ++i) {
        v_bf16_st_tnsr(c, sum, v_bf16_ld_tnsr_b(c, a) + v_bf16_ld_tnsr_b(c, b));
        c += step;
    }
}
