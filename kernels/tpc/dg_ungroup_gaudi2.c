// gaudium_dg_ungroup: DFlash2 attention output un-grouping (no gate).
// out[t, h*128 + d] = ao[d, gl*T + t, g] with h = g * 4 + gl.
// in0 ao bf16 {128, 4*T, 8}, out0 out bf16 {4096, T}. index space {32, T}. scalar: T.

void main(tensor ao, tensor out, int T)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t)
    for (int h = idx[0]; h < idx[0] + isz[0]; ++h) {
        const int g = h >> 2;
        const int gl = h & 3;
        const bfloat128 a = v_bf16_ld_tnsr_b(((int5){0, gl * T + t, g, 0, 0}), ao);
        v_bf16_st_tnsr(((int5){h * 128, t, 0, 0, 0}), out, a);
    }
}
