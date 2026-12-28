// gaudium_df_next: next verify ids {N} = [tokens[0, a], drafts[0..S-1], alts[0..L-1]] with L = N - 1 - S (tree leaves, rank 2;
// for N - 1 - S > S the rest come from alts2: rank-3 leaves). One TPC. scalar Sc: the chain length when it is shorter than the drafted
// block (feature/dspine: a DSpine tree verifies Sc <= 15 chain drafts + leaves); 0 = the whole block (DFlash2).
void main(tensor tokens, tensor a_in, tensor drafts, tensor alts, tensor alts2, tensor next_ids, int Sc)
{
    int5 c = {0, 0, 0, 0, 0}, ct = {0, 0, 0, 0, 0};
    const int N = get_dim_size(next_ids, 0), S = Sc > 0 ? Sc : get_dim_size(drafts, 0);
    ct[1] = s_i32_ld_g(gen_addr(c, a_in));
    const int t0 = s_i32_ld_g(gen_addr(ct, tokens));
    c[0] = 0; s_i32_st_g(gen_addr(c, next_ids), t0);
    // The chain may end inside a vector. Keep each run inside its own
    // destination range, including the optional second set of tree leaves.
    for (int base = 1; base < N && S > 0; base += S) {
        const int count = N - base < S ? N - base : S;
        for (int j = 0; j < count; j += 64) {
            c[0] = j;
            const int64 ids = base == 1 ? v_i32_ld_tnsr_b(c, drafts)
                : base == S + 1 ? v_i32_ld_tnsr_b(c, alts) : v_i32_ld_tnsr_b(c, alts2);
            c[0] = base + j;
            const int n = count - j < 64 ? count - j : 64;
            v_i32_st_tnsr_partial(c, next_ids, ids, n - 1, 0);
        }
    }
}
