// gaudium_attn_vnat: the V chunks of a prefill attention layer in the key order of the half-width core's P (GAUDIUM_PREFILL_S16). The V
// cache holds key s of a 128-block at row VPERM(s), the order the f32 softmax's interleaving bf16 conversion gives its P.
// Cache traffic: 2 MB per kv group and chunk.
//  in0  vcache view bf16 {DH, C, B}   row p of a 128-block holds key VPERM^-1(p)
//  out0 vnat        bf16 {DH, C, B}   ord 0: row s holds key s (gaudium_attn_softmax16 stores bf16 P with lane = key)
//                                     ord 1: V / 2 in the byte order of the FP8 P (CONVERT of two bf16 vectors): rows 2i and 2i + 1 of
//                                            a 256-block hold keys i and 128 + i. The half keeps the FP8 cast of the result (the
//                                            vendor's convert_to_fp8_bf16 node, max 240) clear of V's calibrated maxima (122.5).
// index space 2-D: dim0 = C / 128 (128-key blocks), dim1 = B.   scalar: ord
void main(tensor vc, tensor vn, int ord)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int DHv = get_dim_size(vc, 0);
    for (int b = idx[1]; b < idx[1] + isz[1]; ++b)
        for (int blk = idx[0]; blk < idx[0] + isz[0]; ++blk)
            for (int d = 0; d < DHv; d += 128) {
                // Interleaved input row pairs become the two 64-key halves.
                const int start = ord ? (blk >> 1) * 256 + (blk & 1) : blk * 128;
                const int step = ord ? 2 : 1;
                const bfloat128 factor = 0.5f;
                #pragma unroll 4
                for (int s = 0; s < 64; ++s) {
                    const int row = blk * 128 + 2 * s;
                    const int5 i0 = {d, row, b, 0, 0}, i1 = {d, row + 1, b, 0, 0};
                    const int5 o0 = {d, start + step * s, b, 0, 0}, o1 = {d, start + step * (s + 64), b, 0, 0};
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(i0, vc), x1 = v_bf16_ld_tnsr_b(i1, vc);
                    v_bf16_st_tnsr(o0, vn, v_bf16_mul_b(x0, factor, 0, x0, ord != 0));
                    v_bf16_st_tnsr(o1, vn, v_bf16_mul_b(x1, factor, 0, x1, ord != 0));
                }
            }
}
