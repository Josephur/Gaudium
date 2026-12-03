// gaudium_gdn_relayout: DeltaNet state between the gdn_f32 kernel's group-interleaved blob {64, 256, HV} and the plain
// row-major matrix {128(v), 128(c), HV} the MME chunk path multiplies (S[c][v], c = k index, v = value lane, both in the
// deinterleaved lane order). Each index-space point converts one value head.
//   blob vector n = (p*8 + vb)*2 + half, lane l = 16*g + i  holds  S[c][v] with c = 64*half + 16*g + p, v = 16*vb + i
//   matrix row c, vector hv (= v >> 6), lane i' = v & 63
//   mode 0: blob -> matrix   (in0 S_in {64, 256, HV[, NS]} [+ in1 slot {1} int32 in the -DSLOT build], out0 {128, 128, HV})
//   mode 1: matrix -> blob   (in0 {128, 128, HV}, out0 {64, 256, HV})
// Each output keeps its diagonal group from one of the four input vectors. Fill
// the other three groups directly, with both 32-byte halves enabled.
#define PUT_GROUP(out, src, src_group, dst_group) \
    v_f32_mov_dual_group_all_b((src), 0xFFFFFFFF, src_group, src_group, src_group, src_group, \
                              MkWrA(3 * (dst_group == 0), 3 * (dst_group == 1), \
                                    3 * (dst_group == 2), 3 * (dst_group == 3)), (out))

#ifdef SLOT
void main(tensor src, tensor slot, tensor dst, int mode)
#else
void main(tensor src, tensor dst, int mode)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
#ifdef SLOT
    const int5 zc = {0, 0, 0, 0, 0};
    const int slot_in = s_i32_ld_g(gen_addr(zc, slot));
#else
    const int slot_in = 0;
#endif
    // Both directions transpose the same 4 by 4 block of dual groups. Blob
    // vectors are two rows apart, matrix vectors sixteen rows apart.
    const int src_stride = mode == 0 ? 2 : 16;
    const int dst_stride = mode == 0 ? 16 : 2;
    for (int h = idx[0]; h < idx[0] + isz[0]; ++h) {
        for (int p = 0; p < 16; ++p) {
            for (int value_half = 0; value_half < 2; ++value_half) {
                for (int key_half = 0; key_half < 2; ++key_half) {
                    int5 blob = {0, 16 * p + 8 * value_half + key_half, h, 0, 0};
                    int5 matrix = {64 * value_half, 64 * key_half + p, h, 0, 0};
                    int5 sc = mode == 0 ? blob : matrix;
                    sc[3] = mode == 0 ? slot_in : 0;
                    int5 dc = mode == 0 ? matrix : blob;

                    const float64 a = v_f32_ld_tnsr_b(sc, src); sc[1] += src_stride;
                    const float64 b = v_f32_ld_tnsr_b(sc, src); sc[1] += src_stride;
                    const float64 c = v_f32_ld_tnsr_b(sc, src); sc[1] += src_stride;
                    const float64 d = v_f32_ld_tnsr_b(sc, src);

                    float64 r0 = PUT_GROUP(a, b, 0, 1);
                    float64 r1 = PUT_GROUP(b, a, 1, 0);
                    float64 r2 = PUT_GROUP(c, a, 2, 0);
                    float64 r3 = PUT_GROUP(d, a, 3, 0);
                    r0 = PUT_GROUP(r0, c, 0, 2);
                    r1 = PUT_GROUP(r1, c, 1, 2);
                    r2 = PUT_GROUP(r2, b, 2, 1);
                    r3 = PUT_GROUP(r3, b, 3, 1);
                    r0 = PUT_GROUP(r0, d, 0, 3);
                    r1 = PUT_GROUP(r1, d, 1, 3);
                    r2 = PUT_GROUP(r2, d, 2, 3);
                    r3 = PUT_GROUP(r3, c, 3, 2);

                    v_f32_st_tnsr(dc, dst, r0); dc[1] += dst_stride;
                    v_f32_st_tnsr(dc, dst, r1); dc[1] += dst_stride;
                    v_f32_st_tnsr(dc, dst, r2); dc[1] += dst_stride;
                    v_f32_st_tnsr(dc, dst, r3);
                }
            }
        }
    }
}
