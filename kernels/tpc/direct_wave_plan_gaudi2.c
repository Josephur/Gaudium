// Qwen4 BF16 K=0. A single point publishes eight one-row slots in router
// order, shared by the gathered row, W12, SwiGLU, W3 and the reduction.
void main(tensor rid, tensor pos, tensor compact_words, tensor scnt)
{
    const int5 base = {0, 0, 0, 0, 0};
    const uint64 id = (uint64)v_i32_ld_tnsr_b(base, rid);
    // TODO(rusty-bends-overhaul): Only IDs 0..255 enable a row. Invalid
    // signed IDs produce a null slot and a zero count in both projections.
    const uint64 word = v_u32_sel_less_u32_b(id, 256u, id | 0x10000u, 0u);
    v_i32_st_tnsr(base, pos, (int64)read_lane_id_4b_b());
    v_i32_st_tnsr(base, scnt, (int64)(word >> 16));
    // ST_TNSR partial size is element count minus one (Tier B, TPC Store).
    v_u32_st_tnsr_partial(base, compact_words, word, 7, 0);
    v_u32_st_tnsr_partial(((int5){8, 0, 0, 0, 0}), compact_words, word, 7, 0);
}
