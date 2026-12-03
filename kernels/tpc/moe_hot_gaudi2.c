// gaudium_moe_hot: the BF16 slots of a packed layer's hot experts (the packed expert tier, gaudium/src/engine/moe_pack.rs). The layer
// keeps every expert's codes on the card and S slots of expanded experts between passes; this kernel turns the router's expert ids
// into slots, gives each expert of the pass that has none a slot, and says which expert is to be expanded into which slot
// (gaudium_moe_expandd). The table lives on the card and no host is involved: a pass never waits.
//   in0  rid   i32 {K, T}   the router's expert ids of the T rows
//   out0 sid   i32 {K, T}   the slot of every assignment
//   out1 src   i32 {K T}    the expert to expand, or -1 (the u-th assignment's, when it is the first of its expert and had no slot)
//   out2 dst   i32 {K T}    the slot it is expanded into (or 0)
//   out3 state i32 {64 (4 + 4 + 1)}   kept between passes, read and written here: [0, 256) the slot of each expert or -1, [256, 512) the
//                           expert of each slot or -1, [512] the hand, [520, 528) one reference bit per slot
//   scalar: S slots, K T <= S <= 256 (the plan holds one pass's experts, so a slot the pass uses is never given away in it)
// A victim is chosen by the second-chance rule: the hand passes the slots this pass uses, takes the reference bit of those used since it
// came by last, and stops at the first without. Which slot an expert is in changes no value (an expansion is exact).
// Only vector stores write the outputs (a scalar store into a chunk that a vector store also writes can be lost). At most 128
// assignments and 256 experts. Index space: one point.
#define MAXN 128
#define SET(vec, idx, val) vec = v_i32_sel_eq_i32_b(lane, (idx), (int64)(val), vec)
#define LDS(i) s_i32_ld_g(gen_addr(((int5){(i), 0, 0, 0, 0}), state))
#define BIT(w, i) (((w)[(i) >> 5] >> ((i) & 31)) & 1)
#define PUT(w, i) (w)[(i) >> 5] = (w)[(i) >> 5] | (1u << ((i) & 31))
#define CLR(w, i) (w)[(i) >> 5] = (w)[(i) >> 5] & ~(1u << ((i) & 31))

void main(tensor rid, tensor sid, tensor src, tensor dst, tensor state, int S)
{
    const uint64 lu = read_lane_id_4b_b(); const int64 lane = *(int64*)&lu;
    const int K = get_dim_size(rid, 0), T = get_dim_size(rid, 1);
    const int n = K * T;
    int ids[MAXN], at[MAXN];                     // at[i]: the slot of assignment i
    unsigned used[8], ref[8];
    int64 tab[4], own[4];
    cache_invalidate(SW_D);
    for (int j = 0; j < 8; ++j) { used[j] = 0; ref[j] = (unsigned)LDS(520 + j); }
    for (int j = 0; j < 4; ++j) {
        tab[j] = v_i32_ld_tnsr_b(((int5){64 * j, 0, 0, 0, 0}), state);
        own[j] = v_i32_ld_tnsr_b(((int5){256 + 64 * j, 0, 0, 0, 0}), state);
    }
    int hand = LDS(512), missing = 0;
    if (hand < 0 || hand >= S) hand = 0;
    // the slots the pass already has (-2: the expert of an earlier assignment)
    for (int t = 0, i = 0; t < T; ++t)
        for (int k = 0; k < K; ++k, ++i) {
            int e = s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid));
            if (e < 0 || e >= 256) e = 0;        // a row of NaN logits routes to no expert: expert 0 rather than outside the table
            ids[i] = e;
            const int s = LDS(e);
            at[i] = (s >= 0 && s < S) ? s : -1;
            if (at[i] >= 0) { PUT(used, s); PUT(ref, s); }
            else missing = missing + 1;
        }
    // the missing experts, each once
    for (int c0 = 0; c0 < n; c0 += 64) {
        int64 vs = -1, vd = 0;
        if (missing > 0)
            for (int j = 0; j < 64 && c0 + j < n; ++j) {
                const int i = c0 + j, e = ids[i];
                if (at[i] >= 0) continue;
                int q = 0;
                while (q < i && ids[q] != e) q = q + 1;
                if (q < i) { at[i] = at[q]; continue; }
                for (int step = 0; step < 2 * S + 1; ++step) {
                    if (!BIT(used, hand)) {
                        if (!BIT(ref, hand)) break;
                        CLR(ref, hand);
                    }
                    hand = hand + 1 == S ? 0 : hand + 1;
                }
                const int old = LDS(256 + hand);
                if (old >= 0 && old < 256) SET(tab[old >> 6], old & 63, -1);
                SET(tab[e >> 6], e & 63, hand);
                SET(own[hand >> 6], hand & 63, e);
                PUT(used, hand); PUT(ref, hand);
                at[i] = hand;
                SET(vs, j, e); SET(vd, j, hand);
                hand = hand + 1 == S ? 0 : hand + 1;
            }
        v_i32_st_tnsr(((int5){c0, 0, 0, 0, 0}), src, vs);
        v_i32_st_tnsr(((int5){c0, 0, 0, 0, 0}), dst, vd);
    }
    for (int t = 0, i = 0; t < T; ++t) {
        int64 v = 0;
        for (int k = 0; k < K; ++k, ++i) SET(v, k, at[i]);
        v_i32_st_tnsr(((int5){0, t, 0, 0, 0}), sid, v);
    }
    if (missing > 0)
        for (int j = 0; j < 4; ++j) {
            v_i32_st_tnsr(((int5){64 * j, 0, 0, 0, 0}), state, tab[j]);
            v_i32_st_tnsr(((int5){256 + 64 * j, 0, 0, 0, 0}), state, own[j]);
        }
    int64 meta = 0;
    SET(meta, 0, hand);
    for (int j = 0; j < 8; ++j) SET(meta, 8 + j, (int)ref[j]);
    v_i32_st_tnsr(((int5){512, 0, 0, 0, 0}), state, meta);
}
