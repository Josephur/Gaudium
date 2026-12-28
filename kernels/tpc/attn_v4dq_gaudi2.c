// gaudium_attn_v4dq: streaming INT4-V -> BF16 dequantization for `--kv-cache k8v4` (issue #292).
//
//  in0 vcache u8   {128, C, B}   packed 4-bit unsigned nibbles q in [0..15] representing symmetric
//                                midpoint levels (2*q - 15) * half_scale (VPERM 128-row order,
//                                4*l + g byte order for group g and lane l)
//  in1 vscale bf16 {4, C, B}     per-64-channel-group BF16 half-scales (amax / 15.0) at VPERM(pin)
//  out0 v_out bf16 {256, C, B}   dequantized rotated V rows in BF16 (interleaved order matching
//                                attn_prep / MME PV GEMM / attn_combine -DK8V4)
//
//  index space 2-D: dim0 = C / 128 (one 128-row block), dim1 = B (batch = chunks * nkv).
//  The four adjacent BF16 scales form two pairs in the interleaved output order.
void main(tensor vcache, tensor vscale, tensor v_out)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 FIFTEEN = 15;

    for (int b = idx[1]; b < idx[1] + isz[1]; ++b) {
        for (int blk = idx[0]; blk < idx[0] + isz[0]; ++blk) {
            const int r0 = blk * 128;
            #pragma unroll 8
            for (int r = 0; r < 128; ++r) {
                const int row = r0 + r;
                // Broadcast the first two packed scale pairs across all dual groups.
                const int5 sc = {0, row, b, 0, 0};
                const float64 packed = (float64)v_bf16_ld_tnsr_b(sc, vscale);
                const float64 both = v_f32_mov_dual_group_all_b(packed, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), packed);
                const bfloat128 s01 = (bfloat128)v_f32_shuffle_b(both, (uchar256)0x80, 0, both);
                const bfloat128 s23 = (bfloat128)v_f32_shuffle_b(both, (uchar256)0x81, 0, both);
                const uchar256 u = v_u8_ld_tnsr_b(sc, vcache, SW_UNPACK | SW_UNPCK_4_TO_8);
                // q in [0..15] -> signed odd integer (2*q - 15) in {-15, -13, ..., +15}
                const uchar256 q2 = (u << 1) - FIFTEEN;
                const char256 sv = (char256)q2;

                // Each odd level is exact in BF16 before the single rounded product.
                const float256 f = v_convert_i8_to_f32_all_b(sv);
                float128 lo, hi;
                lo.v1 = f.v1; lo.v2 = f.v2;
                hi.v1 = f.v3; hi.v2 = f.v4;
                int5 oc = {0, row, b, 0, 0};
                v_bf16_st_tnsr(oc, v_out, v_bf16_mul_b(v_convert_f32_to_bf16_all_b(lo, SW_RHNE), s01));
                oc[0] = 128;
                v_bf16_st_tnsr(oc, v_out, v_bf16_mul_b(v_convert_f32_to_bf16_all_b(hi, SW_RHNE), s23));
            }
        }
    }
}
