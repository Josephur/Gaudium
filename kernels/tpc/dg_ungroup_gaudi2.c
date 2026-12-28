// gaudium_dg_ungroup: DFlash2 attention output un-grouping (no gate).
// out[t, h*128 + d] = ao[d, gl*T + t, g] with h = g * 4 + gl.
// BF16: in0 ao bf16 {128, 4*T, 8}, out0 out bf16 {4096, T}. index space {32, T}. scalar: T.
// -DFP8: in0 ao bf16 {128, 4*T, 8}, out0 out fp8 {4096, T}. index space {16, T}. scalars: T, cs_bits.

#ifdef FP8
void main(tensor ao, tensor out, int T, int cs_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const bfloat128 cs_v = (bfloat128)(short128)(short)((unsigned)cs_bits >> 16);
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t)
    #pragma unroll 8
    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        const int h0 = p << 1, h1 = h0 + 1;
        const int g0 = h0 >> 2, gl0 = h0 & 3;
        const int g1 = h1 >> 2, gl1 = h1 & 3;
        bfloat256 q;
        q.v1 = v_bf16_mul_b(v_bf16_ld_tnsr_b(((int5){0, gl0 * T + t, g0, 0, 0}), ao), cs_v);
        q.v2 = v_bf16_mul_b(v_bf16_ld_tnsr_b(((int5){0, gl1 * T + t, g1, 0, 0}), ao), cs_v);
        v_f8_st_tnsr(((int5){p * 256, t, 0, 0, 0}), out, convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
    }
}
#else
void main(tensor ao, tensor out, int T)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t)
    #pragma unroll 8
    for (int h = idx[0]; h < idx[0] + isz[0]; ++h) {
        const int g = h >> 2;
        const int gl = h & 3;
        const bfloat128 a = v_bf16_ld_tnsr_b(((int5){0, gl * T + t, g, 0, 0}), ao);
        v_bf16_st_tnsr(((int5){h * 128, t, 0, 0, 0}), out, a);
    }
}
#endif
