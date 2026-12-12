// Qwen4 hyper-connection SiLU. Preserve the BF16 rounding of the exponential,
// denominator, reciprocal and product in the reference projection. A fused
// sigmoid or a single FP32-to-BF16 conversion changes expert selection.
void main(tensor input, tensor output)
{
    const int5 off = get_index_space_offset();
    const int5 count = get_index_space_size();
    for (int i = off[0]; i < off[0] + count[0]; ++i) {
        int5 c = {128 * i, 0, 0, 0, 0};
        bfloat128 x = v_bf16_ld_tnsr_b(c, input);
        v_bf16_st_tnsr(c, output, x * reciprocal_bf16((bfloat128)1.0f + exp_bf16(-x)));
    }
}
