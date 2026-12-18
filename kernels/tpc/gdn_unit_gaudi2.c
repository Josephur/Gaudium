// gaudium_gdn_unit: identity seeds of the seeded Neumann rounds.
//  out0 A, out1 B   f32 {64, 64, HV, NCH}: every 64 x 64 block (head h, chunk j) is the identity, +0.0 off the diagonal
//  and 1.0 on it, the same bits as the Id output of gdn_solve.
//  Scalar: HV. Index space {HV * NCH}: point i -> (h = i % HV, j = i / HV).
// Each round adds its product to one of these blocks in memory (one FP32 add per element), which stores the value
// the separate addition of the identity stored.
void main(tensor A, tensor B, int HV)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const float64 zero = 0.f;
    const int end = idx[0] + isz[0];
    for (int i = idx[0]; i < end; ++i) {
        int5 c = {0, 0, i % HV, i / HV, 0};
#pragma unroll 4
        for (int t = 0; t < 64; ++t) {
            c[1] = t;
            const float64 row = v_f32_sel_eq_i32_b(lane, t, 1.f, zero);
            v_f32_st_tnsr(c, A, row);
            v_f32_st_tnsr(c, B, row);
        }
    }
}
