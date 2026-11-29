// gaudium_pld_scanx: prompt-lookup search on the device with a longer match and a movable key end, part 1 of 2 (index space NM
// members, scalar code). A file of its own, so gaudium_pld_scan keeps its bytes and its recipes.
// The sequence S the key ends in is virtual (no tensor is written and read back in one kernel):
//   S[i] = hist_in[i]              i <= cur                  (confirmed history; hist_in[cur] = this step's ids[0])
//        = ids[i - cur]            cur < i <= cur + a        (the drafts this step accepted)
//        = chain[i - cur - a - 1]  cur + a + 1 <= i <= E     (the next step's root tokens[a], then its first c drafts)
// with E = cur + a + 1 + c, where c = the drafts of the next block the key includes:
//   mode 0: c = K, every draft of the block (the lookup rows follow the block);
//   mode 1: c = the drafts the walk trusts (its count - 1) when it cut its chain, else K (the lookup rows start where the walk
//           stops trusting its drafts);
//   mode 2: c = 0 when the walk cut its chain, else K (the lookup rows start at the verified token).
// gaudium_pld_tailx derives the same c from the same inputs.
//  in0 hist_in int32 {Lmax}   in1 cursor int32 {1}   in2 a_in int32 {1} = [a], or {4} = [a, valid rows, the rows the walk trusts, 0]
//      (ds_gwalk_gaudi2.c): the walk cut its chain when it trusts fewer rows than the block has
//  in3 ids int32 {Tv}   in4 chain int32 {K+1}
//  out0 part int32 {2, NM}: part[0][m] = n, part[1][m] = p: the longest suffix of S[..E] (n tokens, at most ncap) that also ends at
//       an earlier position p of member m's slice of [1, E-1], S[p-n+1..p] == S[E-n+1..E]; among equally long ones the largest p.
//       n = 0, p = -1: none. The continuation of a match is S[p+1..]: gaudium_pld_tailx picks it.
//  scalars: ncap (tokens of the longest match counted, 1..16), mode
// Vision: the history holds -1 at image positions (written by the host). A key token below 0 ends the match there, and a matched
// token equals a key token, so no match reaches into an image span from either side.
// Speed: a member's slice of the history is walked 16 positions at a time. The 16 scalar loads of a block are issued together (no
// branch between them), and a block that does not hold the key's last token is passed with one test; only a block that holds it is
// walked position by position. Same matches as the one-position walk, in the same (descending) order.
#define LDH(i) s_i32_ld_g(gen_addr(((int5){(i), 0, 0, 0, 0}), hist_in))
#define SEQ(i) ((i) <= cur ? LDH(i) : ((i) <= cur + a ? s_i32_ld_g(gen_addr(((int5){(i) - cur, 0, 0, 0, 0}), ids)) \
                                                       : s_i32_ld_g(gen_addr(((int5){(i) - cur - a - 1, 0, 0, 0, 0}), chain))))
void main(tensor hist_in, tensor cursor, tensor a_in, tensor ids, tensor chain, tensor part, int ncap, int mode)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    int5 z = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(z, cursor));
    const int a = s_i32_ld_g(gen_addr(z, a_in));
    const int K = get_dim_size(chain, 0) - 1;
    const int NM = get_dim_size(part, 1);
    int c = K;
    if (mode != 0 && get_dim_size(a_in, 0) >= 3) {
        int5 o = {2, 0, 0, 0, 0};
        int vw = s_i32_ld_g(gen_addr(o, a_in));
        if (vw < 1) vw = 1;
        if (vw < K + 1) c = (mode == 2) ? 0 : vw - 1;
    }
    const int E = cur + a + 1 + c;
    const int k1 = SEQ(E);
    const int span = E - 1;                       // candidate p in [1, E-1]
    const int chunk = (span + NM - 1) / NM;
    for (int m = idx[0]; m < idx[0] + isz[0]; ++m) {
        int lo = 1 + m * chunk, hi = 1 + (m + 1) * chunk;   // [lo, hi)
        if (hi > E) hi = E;
        int bn = 0, bp = -1;
        if (k1 >= 0) {
            int p = hi - 1, fine = 0;   // fine: positions of a block that holds k1, still to walk one by one
            while (p >= lo) {
                if (fine == 0 && p <= cur && p - 15 >= lo) {
#define T(j) const int t##j = LDH(p - (j));
                    T(0) T(1) T(2) T(3) T(4) T(5) T(6) T(7) T(8) T(9) T(10) T(11) T(12) T(13) T(14) T(15)
#undef T
#define Q(j) (t##j == k1)
                    const int any = Q(0) | Q(1) | Q(2) | Q(3) | Q(4) | Q(5) | Q(6) | Q(7) | Q(8) | Q(9) | Q(10) | Q(11) | Q(12) | Q(13) | Q(14) | Q(15);
#undef Q
                    if (!any) { p -= 16; continue; }
                    fine = 16;
                }
                if (fine > 0) --fine;
                if (SEQ(p) == k1) {
                    int n = 1;
                    while (n < ncap && p - n >= 0) {
                        const int kv = SEQ(E - n);
                        if (kv < 0 || SEQ(p - n) != kv) break;
                        ++n;
                    }
                    if (n > bn) { bn = n; bp = p; if (bn >= ncap) break; }   // descending: the first of a length is its most recent
                }
                --p;
            }
        }
        int5 o = {0, m, 0, 0, 0};
        s_i32_st_g(gen_addr(o, part), bn);
        o[0] = 1; s_i32_st_g(gen_addr(o, part), bp);
    }
}
