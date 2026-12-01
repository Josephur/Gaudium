// gaudium_moe_slot_gate: the slot gate of a routed-expert layer whose experts do not all live on the card (the expert slot
// cache, gaudium/src/engine/moe_slots.rs). The layer's stacked expert tensors hold S slots instead of E experts; the host keeps
// the table of which expert each slot holds. This kernel sits between the router and the expert-select node: it turns the
// router's expert ids into slot indices, and when an id has no slot it stops the step until the host has copied the expert into
// a slot and named it in the table.
//   in0  rid    i32 {K, T}   the router's expert ids of the T rows (K per row)
//   in1  table  i32 {E}      host-written: the slot of expert e, or -1 when no slot holds it. Read with scalar loads after a
//                            scalar-cache invalidate, so every read sees what the host's copies left in HBM
//   in2  ctl    i32 {64}     host-written: [0] == GATE_RELEASE lets every waiting gate go (the host is going down; the step's
//                            tokens are dropped)
//   out0 sid    i32 {K, T}   the slot of every assignment (what the expert-select node reads instead of rid); 0 for an
//                            assignment that is still missing when the gate gives up or is released
//   out1 blk    i32 {64 + CAP}  the layer's gate block, written on every run. [0, 64): the flag vector: [0] state (0 = every
//                            expert was in a slot, 1 = waiting for the host, 2 = served after a wait, -1 = gave up, -2 =
//                            released); [1] polls; [2] n = K T; [3] misses at the first look. [64, 64 + n): the n expert ids,
//                            row-major (k + K t), for the host to serve a wait and to keep its recency. The host reads the
//                            blocks of every gate in one copy; the ids are stored before the flag
//   scalars: K, T, E, S (slots: a table entry >= S counts as missing, so a bad entry stops the step instead of reading past the
//   stacked tensor), maxp (polls before giving up; 0 = never: the gate then leaves only when served or released, so
//   a pass never reads a slot the host may still be filling. The host releases the gates only once it has stopped
//   filling, and drops the tokens of every step after that)
// Only vector stores write the outputs (a scalar store into a chunk that a vector store also writes can be lost). Index space:
// one point.
#define GATE_RELEASE 0x7FFFFFFF
#define LD1(tn, c0) s_i32_ld_g(gen_addr(((int5){(c0), 0, 0, 0, 0}), tn))
#define LD2(tn, c0, c1) s_i32_ld_g(gen_addr(((int5){(c0), (c1), 0, 0, 0}), tn))
#define SET(vec, idx, val) vec = v_i32_sel_eq_i32_b(lane, (idx), (int64)(val), vec)

// the slot of expert id, or -1 when it has none (or the table names a slot outside [0, S))
static inline int slot_of(tensor table, int id, int E, int S) {
    if (id < 0 || id >= E) return 0;   // the router never writes one; read slot 0 rather than outside the table
    const int s = LD1(table, id);
    return (s >= 0 && s < S) ? s : -1;
}

// misses among the n assignments, from a fresh look at the table
static inline int count_missing(tensor rid, tensor table, int K, int T, int E, int S) {
    int miss = 0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k)
            if (slot_of(table, LD2(rid, k, t), E, S) < 0) miss = miss + 1;
    return miss;
}

void main(tensor rid, tensor table, tensor ctl, tensor sid, tensor blk, int K, int T, int E, int S, int maxp)
{
    const uint64 lu = read_lane_id_4b_b(); const int64 lane = *(int64*)&lu;
    const int5 z = {0, 0, 0, 0, 0};
    const int n = K * T;
    cache_invalidate(SW_D);
    // the ids, for the host: 64 per vector store
    for (int c0 = 0; c0 < n; c0 += 64) {
        int64 v = 0;
        for (int j = 0; j < 64 && c0 + j < n; ++j) { const int i = c0 + j; SET(v, j, LD2(rid, i % K, i / K)); }
        int5 c = {64 + c0, 0, 0, 0, 0};
        v_i32_st_tnsr(c, blk, v);
    }
    const int miss0 = count_missing(rid, table, K, T, E, S);
    int state = 0, polls = 0;
    if (miss0 > 0) {
        int64 fv = 0;
        SET(fv, 0, 1); SET(fv, 2, n); SET(fv, 3, miss0);
        v_i32_st_tnsr(z, blk, fv);                     // the request: the host polls this
        state = -1;
        while (maxp == 0 || polls < maxp) {
            if (polls < 0x7FFFFFFF) polls = polls + 1;
            cache_invalidate(SW_D);
            if (LD1(ctl, 0) == GATE_RELEASE) { state = -2; break; }
            if (count_missing(rid, table, K, T, E, S) == 0) { state = 2; break; }
        }
        cache_invalidate(SW_D);
    }
    // the slots, from the last look at the table (every entry of this gate's ids is in [0, S) unless it gave up)
    for (int t = 0; t < T; ++t) {
        int64 v = 0;
        for (int k = 0; k < K; ++k) {
            const int s = slot_of(table, LD2(rid, k, t), E, S);
            SET(v, k, s < 0 ? 0 : s);
        }
        int5 c = {0, t, 0, 0, 0};
        v_i32_st_tnsr(c, sid, v);
    }
    int64 fv = 0;
    SET(fv, 0, state); SET(fv, 1, polls); SET(fv, 2, n); SET(fv, 3, miss0);
    v_i32_st_tnsr(z, blk, fv);
}
