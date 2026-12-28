// Dense 128x128 row-major matrices for 48 heads, bound as [64,256,48].
// Only the scalar gL entry selection depends on the chunk number.
void main(tensor s, tensor gL, tensor ab, tensor out, int which)
{
    int first = get_index_space_offset()[0];
    int end = first + get_index_space_size()[0];
    for (int h = first; h < end; ++h) {
        int5 index = {0, 0, h, which, 0};
        const float alpha = s_f32_ld_g(gen_addr(index, gL));
#pragma unroll 32
        for (int j = 0; j < 256; ++j) {
            int5 p = {0,j,h,0,0};
            const float64 x = v_f32_ld_tnsr_b(p,s);
            const float64 y = v_f32_ld_tnsr_b(p,ab);
            const float64 z = v_f32_mac_b(x,alpha,y);
            v_f32_st_tnsr(p,out,z);
        }
    }
}
