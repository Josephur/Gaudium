// gaudium_moe_pack_ids: which experts a pass over a packed layer expands, each once, and where each assignment then finds its
// expert (the packed expert tier, gaudium/src/engine/moe.rs).
//   in0  rid i32 {K, T}   the router's expert ids of the T rows
//   in1  cid i32 {K, T}   where each assignment's codes are (the slot gate's indices, or rid again when the layer holds every expert)
//   out0 sid i32 {K, T}   the entry of the expanded matrices that holds the assignment's expert
//   out1 src i32 {K T}    where entry u's codes are: the u-th assignment's (row-major) when no earlier assignment named its
//                         expert, else -1 (that entry is not expanded and no assignment points at it)
//   out2 who i32 {K T}    the expert entry u holds (or -1)
// Only vector stores write the outputs. At most 128 assignments. Index space: one point.
#define MAXN 128
#define SET(vec, idx, val) vec = v_i32_sel_eq_i32_b(lane, (idx), (int64)(val), vec)

void main(tensor rid, tensor cid, tensor sid, tensor src, tensor who)
{
    const uint64 lu = read_lane_id_4b_b(); const int64 lane = *(int64*)&lu;
    const int K = get_dim_size(rid, 0), T = get_dim_size(rid, 1);
    const int n = K * T;
    int ids[MAXN], cs[MAXN], at[MAXN];
    for (int t = 0, i = 0; t < T; ++t)
        for (int k = 0; k < K; ++k, ++i) {
            ids[i] = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
            cs[i] = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), cid));
        }
    for (int c0 = 0; c0 < n; c0 += 64) {
        int64 v = -1, w = -1;
        for (int j = 0; j < 64 && c0 + j < n; ++j) {
            const int i = c0 + j, e = ids[i];
            int a = i;
            for (int q = 0; q < i; ++q) if (ids[q] == e) { a = q; break; }
            at[i] = a;
            if (a == i) { SET(v, j, cs[i]); SET(w, j, e); }
        }
        v_i32_st_tnsr(((int5){c0, 0, 0, 0, 0}), src, v);
        v_i32_st_tnsr(((int5){c0, 0, 0, 0, 0}), who, w);
    }
    for (int t = 0, i = 0; t < T; ++t) {
        int64 v = 0;
        for (int k = 0; k < K; ++k, ++i) SET(v, k, at[i]);
        v_i32_st_tnsr(((int5){0, t, 0, 0, 0}), sid, v);
    }
}
