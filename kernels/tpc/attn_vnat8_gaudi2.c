// Convert the prefill V cache to the row and channel order consumed by FP8 PV.
// Cache row bits [7,6:1,0] hold token bits [7,5:0,6]. The FP8 P row needs
// [6,5:0,7], hence the exchange of row bits 0 and 7.
#ifdef RETAINED
void main(tensor cache, tensor tile, tensor out, float unit, int heads)
#else
void main(tensor cache, tensor out, float unit)
#endif
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const int dh = get_dim_size(cache, 0);
#ifdef RETAINED
    // The graph ends at this tile's final visible chunk. Rebuild all its rows,
    // including causal padding, from the first requested chunk through that end.
    int5 scalar = {1, 0, 0, 0, 0};
    int first = s_i32_ld_g(gen_addr(scalar, tile));
    int batches = get_dim_size(cache, 2);
    if (first < 0 || first >= batches / heads) return;
    for (int h = off[1]; h < off[1] + size[1]; ++h)
        for (int b = first * heads + h; b < batches; b += heads)
#else
    for (int b = off[1]; b < off[1] + size[1]; ++b)
#endif
        for (int block = off[0]; block < off[0] + size[0]; ++block) {
            int src_block = block * 16;
            int dst_block = (src_block & ~128) | ((src_block >> 7) & 1);
            for (int d = 0; d < dh; d += 256) {
                #pragma clang loop unroll_count(8)
                for (int lane = 0; lane < 16; ++lane) {
                    int5 src = {d, src_block + lane, b, 0, 0};
                    int5 dst = {d, dst_block + (lane & 14) + ((lane & 1) << 7), b, 0, 0};
                    bfloat256 value;
                    value.v1 = v_bf16_mul_b(v_bf16_ld_tnsr_b(src, cache), (bfloat128)0.5f);
                    // A final 128-channel half reuses a valid load. The tensor descriptor clips the output row.
                    src[0] = s_i32_min(d + 128, dh - 128);
                    value.v2 = v_bf16_mul_b(v_bf16_ld_tnsr_b(src, cache), (bfloat128)0.5f);
                    // The original cast multiplies the halved BF16 value by one.
                    // Passing the unit as a scalar preserves that multiply's treatment of subnormals.
                    value.v1 = v_bf16_mul_b(value.v1, (bfloat128)unit);
                    value.v2 = v_bf16_mul_b(value.v2, (bfloat128)unit);
                    v_f8_st_tnsr(dst, out, convert_bfloat256_to_minifloat256(value, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                }
            }
        }
}
