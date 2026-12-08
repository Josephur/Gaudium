// gaudium_attn_v4dq: streaming INT4-V -> BF16 dequantization for `--kv-cache k8v4` (issue #292).
//
//  in0 vcache u8   {128, C, B}   packed 4-bit unsigned nibbles q in [0..15] representing symmetric
//                                midpoint levels (2*q - 15) * half_scale (VPERM 128-row order,
//                                4*l + g byte order matching v_i8_mac_b(s, 1, 0))
//  in1 vscale bf16 {4, C, B}     per-64-channel-group BF16 half-scales (amax / 15.0) at VPERM(pin)
//  out0 v_out bf16 {256, C, B}   dequantized rotated V rows in BF16 (interleaved order matching
//                                attn_prep / MME PV GEMM / attn_combine -DK8V4)
//
//  index space 2-D: dim0 = C / 128 (one 128-row block), dim1 = B (batch = chunks * nkv).
//  Scalar loads of vscale overlap in the SPU with the VPU/LSU unpack + i8_mac + bf16 store loop.
void main(tensor vcache, tensor vscale, tensor v_out)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const char256 ONES = 1;
    const uchar256 FIFTEEN = 15;

    for (int b = idx[1]; b < idx[1] + isz[1]; ++b) {
        for (int blk = idx[0]; blk < idx[0] + isz[0]; ++blk) {
            const int r0 = blk * 128;
            #pragma unroll 4
            for (int r = 0; r < 128; ++r) {
                const int row = r0 + r;
                int5 sc = {0, row, b, 0, 0};
                const float s0 = s_convert_bf16_to_f32(s_bf16_ld_g(gen_addr(sc, vscale))); sc[0] = 1;
                const float s1 = s_convert_bf16_to_f32(s_bf16_ld_g(gen_addr(sc, vscale))); sc[0] = 2;
                const float s2 = s_convert_bf16_to_f32(s_bf16_ld_g(gen_addr(sc, vscale))); sc[0] = 3;
                const float s3 = s_convert_bf16_to_f32(s_bf16_ld_g(gen_addr(sc, vscale)));

                int5 vc = {0, row, b, 0, 0};
                const uchar256 u = v_u8_ld_tnsr_b(vc, vcache, SW_UNPACK | SW_UNPCK_4_TO_8);
                // q in [0..15] -> signed odd integer (2*q - 15) in {-15, -13, ..., +15}
                const uchar256 q2 = (u << 1) - FIFTEEN;
                const char256 sv = *(const char256*)&q2;

                int256 acc;
                acc.v1 = 0; acc.v2 = 0; acc.v3 = 0; acc.v4 = 0;
                acc = v_i8_mac_b(sv, ONES, acc);

                float128 lo, hi;
                lo.v1 = v_convert_i32_to_f32_b(acc.v1, SW_RHNE) * s0;
                lo.v2 = v_convert_i32_to_f32_b(acc.v2, SW_RHNE) * s1;
                hi.v1 = v_convert_i32_to_f32_b(acc.v3, SW_RHNE) * s2;
                hi.v2 = v_convert_i32_to_f32_b(acc.v4, SW_RHNE) * s3;

                int5 oc = {0, row, b, 0, 0};
                v_bf16_st_tnsr(oc, v_out, v_convert_f32_to_bf16_all_b(lo, SW_RHNE));
                oc[0] = 128;
                v_bf16_st_tnsr(oc, v_out, v_convert_f32_to_bf16_all_b(hi, SW_RHNE));
            }
        }
    }
}
