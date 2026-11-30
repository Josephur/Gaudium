// gaudium_pld_tailx: prompt-lookup rows, part 2 of 2 (one member), for gaudium_pld_scanx. A file of its own, so gaudium_pld_tail
// keeps its bytes and its recipes.
// Takes the longest match of the scan (most recent among the longest, over its members) and lays out the next step's ids:
//   next_ids = chain[0..=c] ++ the tokens that followed the match, S[p+1..] (periodic beyond E: a repeat continues itself)
// where c (the drafts of the block the key included) and E are derived as in pld_scanx_gaudi2.c. When the lookup rows are not used
// (no match long enough, or mode 0 after a cut chain) the layout is the block's own: chain ++ its last draft repeated.
// Any content of the rows is lossless: the verify accepts a row only when it equals the target's own token.
// Vision: the history holds -1 at image positions. The scan never matches across one; a continuation that reaches a slot < 0 is
// cut there: an image position (or the sentinel) is never proposed, never gathered as an embedding id, and never a valid row.
//  in0 part int32 {2, NM}   in1 hist_in {Lmax}   in2 cursor {1}   in3 a_in {1} = [a] (-DGATE: {4} = [a, valid rows, the rows the
//      walk trusts, 0], ds_gwalk_gaudi2.c)
//  in4 ids {Tv}   in5 chain {K+1}
//  out0 hist_out int32 {Lmax}: hist_in[0..cur], then S[cur+1..cur+a+1] (= accepted drafts and tokens[a] at cursor').
//       The WHOLE history is rewritten every step, although hist_out already held most of it two steps ago: hist_out is an
//       output-only persistent tensor, and the graph compiler may use the buffer of such a tensor for its own intermediates
//       before the node that writes it runs (measured at context 262144: a 557,056-byte intermediate of a 16-row step
//       landed in the first half of the 1 MiB history, and a tail that copied only the last positions lost every match
//       there). The copy is 64 tokens per vector instruction: under 0.1 ms for a full context.
//  out1 next_ids int32 {W}, W > K + 1
//  -DGATE: out2 a_next int32 {4} = [a, valid rows of the next step, the rows the walk trusts, lookup rows laid out]. Valid rows:
//          the root, the c drafts kept and the lookup rows laid out (all >= 0) when the lookup rows are used, else the walk's own
//          valid rows. Never above W, never below 1. The walk cut its chain when it trusts fewer rows than the block has (the
//          valid rows are a longer prefix: a row the walk does not trust is still computed until it is almost surely wrong).
//  -DGATE: in6 cfg f32 {4} (the gated walk's thresholds, ds_gwalk_gaudi2.c): entry 3 > 0 replaces nmin_b. The host moves it
//          between a strict and a low value as the lookup rows at a cut chain are accepted or not; any value is only a proposal.
//  scalars: mode (as in pld_scanx_gaudi2.c), nmin_t (match tokens needed after a whole block), nmin_b (needed at a cut chain),
//           lcap (most lookup rows at a cut chain; 0 = as many as the step has rows)
#define LDH(i) s_i32_ld_g(gen_addr(((int5){(i), 0, 0, 0, 0}), hist_in))
#define SEQ(i) ((i) <= cur ? LDH(i) : ((i) <= cur + a ? s_i32_ld_g(gen_addr(((int5){(i) - cur, 0, 0, 0, 0}), ids)) \
                                                       : s_i32_ld_g(gen_addr(((int5){(i) - cur - a - 1, 0, 0, 0, 0}), chain))))
#ifdef GATE
void main(tensor part, tensor hist_in, tensor cursor, tensor a_in, tensor ids, tensor chain, tensor cfg, tensor hist_out, tensor next_ids, tensor a_next,
          int mode, int nmin_t, int nmin_b, int lcap)
#else
void main(tensor part, tensor hist_in, tensor cursor, tensor a_in, tensor ids, tensor chain, tensor hist_out, tensor next_ids,
          int mode, int nmin_t, int nmin_b, int lcap)
#endif
{
    int5 z = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(z, cursor));
    const int a = s_i32_ld_g(gen_addr(z, a_in));
    const int K = get_dim_size(chain, 0) - 1;
    const int W = get_dim_size(next_ids, 0);
    const int NM = get_dim_size(part, 1);
    int vw = K + 1, cf = K + 1;   // valid rows of the chain; rows the walk trusts
    int nb = nmin_b;              // match tokens needed at a cut chain
#ifdef GATE
    { int5 o = {3, 0, 0, 0, 0}; const int v = (int)s_f32_ld_g(gen_addr(o, cfg)); if (v > 0) nb = v; }
    { int5 o = {1, 0, 0, 0, 0}; vw = s_i32_ld_g(gen_addr(o, a_in)); if (vw < 1) vw = 1; if (vw > K + 1) vw = K + 1; }
    { int5 o = {2, 0, 0, 0, 0}; cf = s_i32_ld_g(gen_addr(o, a_in)); if (cf < 1) cf = 1; if (cf > K + 1) cf = K + 1; }
#endif
    const int whole = cf >= K + 1;
    int c = K;
    if (mode != 0 && !whole) c = (mode == 2) ? 0 : cf - 1;
    const int E = cur + a + 1 + c;
    int n = 0, p = -1;
    for (int m = 0; m < NM; ++m) {
        int5 o = {0, m, 0, 0, 0};
        const int nm = s_i32_ld_g(gen_addr(o, part));
        o[0] = 1; const int pm = s_i32_ld_g(gen_addr(o, part));
        if (nm > n || (nm == n && pm > p)) { n = nm; p = pm; }
    }
    int R = W - 1 - c;                                        // rows after the kept chain
    if (!whole && lcap > 0 && R > lcap) R = lcap;
    int use = (whole || mode != 0) && p >= 0 && n >= (whole ? nmin_t : nb) && R > 0;
    if (use) { int q = p + 1; while (q > E) q -= E - p; if (SEQ(q) < 0) use = 0; }
    int5 cc = {0, 0, 0, 0, 0};
    int valid = vw, laid = 0;
    if (use) {
        int last = 0;
        for (int j = 0; j <= c; ++j) { cc[0] = j; last = s_i32_ld_g(gen_addr(cc, chain)); s_i32_st_g(gen_addr(cc, next_ids), last); }
        int g = 0, cut = 0;
        for (int i = 0; c + 1 + i < W; ++i) {
            if (!cut && i < R) {
                int q = p + 1 + i; while (q > E) q -= E - p;
                const int v = SEQ(q);
                if (v < 0) cut = 1; else { last = v; g = i + 1; }
            }
            cc[0] = c + 1 + i; s_i32_st_g(gen_addr(cc, next_ids), last);   // past the lookup rows: the last one again (not valid)
        }
        valid = c + 1 + g; laid = g;
    } else {
        int last = 0;
        for (int j = 0; j < W; ++j) {
            if (j <= K) { cc[0] = j; last = s_i32_ld_g(gen_addr(cc, chain)); }
            cc[0] = j; s_i32_st_g(gen_addr(cc, next_ids), last);
        }
    }
#ifdef GATE
    { int5 o = {0, 0, 0, 0, 0}; s_i32_st_g(gen_addr(o, a_next), a); o[0] = 1; s_i32_st_g(gen_addr(o, a_next), valid);
      o[0] = 2; s_i32_st_g(gen_addr(o, a_next), cf); o[0] = 3; s_i32_st_g(gen_addr(o, a_next), laid); }
#endif
    // history: vector copy of the full 64-element blocks below cur+1, scalar copy of the rest, then the new tokens
    const int B = ((cur + 1) / 64) * 64;
    for (int i = 0; i < B; i += 64) { int5 vc = {i, 0, 0, 0, 0}; int64 v = v_i32_ld_tnsr_b(vc, hist_in); v_i32_st_tnsr(vc, hist_out, v); }
    for (int i = B; i <= cur; ++i) { cc[0] = i; s_i32_st_g(gen_addr(cc, hist_out), LDH(i)); }
    // (c >= 0, so E >= cur + a + 1: the tokens the step confirmed are in S whatever the key's end)
    for (int i = cur + 1; i <= cur + a + 1; ++i) { cc[0] = i; s_i32_st_g(gen_addr(cc, hist_out), SEQ(i)); }
}
