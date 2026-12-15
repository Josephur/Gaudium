// Direct DFlash2 drafter: the BF16 product of two tensors, one native BF16
// multiplication per element. All three operands are bound as flat views of
// the same length, a multiple of 128. One point is one block of 128 elements.
void main(tensor a, tensor b, tensor product)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    for (int i = off[0]; i < off[0] + size[0]; ++i) {
        const int5 c = {128 * i, 0, 0, 0, 0};
        v_bf16_st_tnsr(c, product, v_bf16_ld_tnsr_b(c, a) * v_bf16_ld_tnsr_b(c, b));
    }
}
