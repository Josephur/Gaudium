// gaudium_df_ids: the DFlash2 block input ids: out {T} = [tokens[0, a], mask, ..., mask]. scalar: mask id. One TPC.
void main(tensor tokens, tensor a_in, tensor out, int mask)
{
    int5 c = {0, 0, 0, 0, 0}, ct = {0, 0, 0, 0, 0};
    const int T = get_dim_size(out, 0);
    ct[1] = s_i32_ld_g(gen_addr(c, a_in));
    const int bonus = s_i32_ld_g(gen_addr(ct, tokens));
    // Lane zero is the bonus. Tensor bounds clip the final vector.
    const int64 lane = (int64)read_lane_id_4b_b();
    for (int j = 0; j < T; j += 64) {
        c[0] = j;
        v_i32_st_tnsr(c, out, v_i32_sel_eq_i32_b(lane + j, 0, (int64)bonus, (int64)mask));
    }
}
