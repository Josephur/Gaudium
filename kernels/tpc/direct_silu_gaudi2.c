// Qwen4 hyper-connection SiLU. Preserve the BF16 rounding of the exponential,
// denominator, reciprocal and product in the reference projection. A fused
// sigmoid or a single FP32-to-BF16 conversion changes expert selection.
#ifdef WIDE_ROWS
// Direct prompt steps above 64 rows: `input` is the FP32 sum of the projection, which one matrix tile of up to 512 rows
// can only deliver unrounded. The conversion here is the rounding a BF16 projection ends with. Eight vectors in flight.
#define GROUP 8
void main(tensor input, tensor output)
{
    const int5 off = get_index_space_offset();
    const int5 count = get_index_space_size();
    const int end = off[0] + count[0];
    for (int i = off[0]; i < end; i += GROUP) {
        bfloat128 x[GROUP], e[GROUP];
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) {
            const int v = s_i32_min(i + j, end - 1);
            int5 c = {128 * v, 0, 0, 0, 0};
            float128 f;
            f.v1 = v_f32_ld_tnsr_b(c, input); c[0] += 64; f.v2 = v_f32_ld_tnsr_b(c, input);
            x[j] = convert_float128_to_bfloat128(f, SW_LINEAR | SW_RHNE);
        }
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) e[j] = (bfloat128)1.0f + exp_bf16(-x[j]);
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) x[j] = x[j] * reciprocal_bf16(e[j]);
        #pragma unroll
        for (int j = 0; j < GROUP; ++j) {
            const int v = s_i32_min(i + j, end - 1);
            int5 c = {128 * v, 0, 0, 0, 0};
            v_bf16_st_tnsr(c, output, x[j]);
        }
    }
}
#else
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
#endif
