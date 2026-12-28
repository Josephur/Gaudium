#include "accept_three.h"

// gaudium_accept_t: speculative acceptance on the device for a draft TREE (chain + single-node leaves), one TPC, scalar.
//  Rows: 0 = root (last emitted token), 1..S = the chain (row j has parent j-1, depth j), rows > S = leaves (parent[t] = chain
//  row depth[t]-1, depth[t] = parent depth + 1). The accepted path is the longest chain prefix; when the chain breaks at depth
//  d+1, a leaf of depth d+1 whose id equals tokens[chain row d] extends the path by one (first such leaf wins).
//  in0 ids {N}  in1 tokens {1, N} (verify argmax per row)  in2 cursor {1}  in3 parent {N}  in4 depth {N}
//  out0 a {1}: row of the last accepted node (checkpoint slot to resume from, bonus = tokens[a])
//  out1 cursor_out {1} = cursor + accepted depth + 1   out2 emitted {N}: accepted draft ids in path order, tokens[a], then -1 (entry N - 1 = -2 when a leaf was accepted)
//  out3 fix {2} = (cursor + leaf row, cursor + leaf depth) when a leaf was accepted, else (-1, -1): the next step's attention
//       prep and context kernels move that KV row to its chain slot before writing new rows.
#ifdef NV
// -DNV (gaudium_accept_tn, a chain step whose recurrent rows are gated): in5 a_in int32 {>= 2} = [previous a, valid rows nv, ..]. Rows
// >= nv were not computed, so at most nv - 1 drafts are accepted (the bonus token comes from row a < nv) and no leaf is tried.
void main(tensor ids, tensor tokens, tensor cursor, tensor parent, tensor depth, tensor a_in, tensor a_out, tensor cursor_out, tensor emitted, tensor fix)
#else
void main(tensor ids, tensor tokens, tensor cursor, tensor parent, tensor depth, tensor a_out, tensor cursor_out, tensor emitted, tensor fix)
#endif
{
    int5 c = {0, 0, 0, 0, 0}, ct = {0, 0, 0, 0, 0};
    const int N = get_dim_size(ids, 0);
    const int cur = s_i32_ld_g(gen_addr(c, cursor));
#ifdef NV
    const int valid = s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, a_in));
#else
    const int valid = N;
#endif
    if (N == 4 && valid >= 4 &&
        s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, parent)) == 0 &&
        s_i32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, parent)) == 1 &&
        s_i32_ld_g(gen_addr((int5){3, 0, 0, 0, 0}, parent)) == 2) {
        const int accepted = accept_three(ids, tokens, emitted);
        s_i32_st_g(gen_addr(c, a_out), accepted);
        s_i32_st_g(gen_addr(c, cursor_out), cur + accepted + 1);
        s_i32_st_g(gen_addr(c, fix), -1);
        s_i32_st_g(gen_addr((int5){1, 0, 0, 0, 0}, fix), -1);
        return;
    }
    int S = 0;   // chain length = number of rows t >= 1 with parent[t] == t - 1 in sequence
    for (int t = 1; t < N; ++t) { c[0] = t; if (s_i32_ld_g(gen_addr(c, parent)) == t - 1) S = t; else break; }
#ifdef NV
    S = s_i32_min(S, s_i32_max(1, valid) - 1);
#endif
    int d = 0, last = 0, ok = 1;
    for (int j = 1; j <= S; ++j) {
        ct[1] = j - 1; c[0] = j;
        ok = ok & (s_i32_ld_g(gen_addr(ct, tokens)) == s_i32_ld_g(gen_addr(c, ids)));
        if (ok) { d = j; last = j; }
    }
    int fsrc = -1, fdst = -1;
#ifndef NV
    if (d < S) {   // chain broke at depth d + 1: try the leaves of that depth
        ct[1] = d; const int want = s_i32_ld_g(gen_addr(ct, tokens));
        for (int t = S + 1; t < N; ++t) {
            c[0] = t;
            if (s_i32_ld_g(gen_addr(c, depth)) == d + 1 && s_i32_ld_g(gen_addr(c, ids)) == want) {
                last = t; fsrc = cur + t; fdst = cur + d + 1; d = d + 1; break;
            }
        }
    }
#endif
    // Each accepted ID equals the token at its chain parent, including a leaf.
    __global__ int *out = (__global__ int *)gen_addr((int5){0}, emitted);
#pragma unroll 4
    for (int i = 0; i < d; ++i)
        s_i32_st_g_inc(&out, s_i32_ld_g(gen_addr((int5){0, i, 0, 0, 0}, tokens)));
    s_i32_st_g_inc(&out, s_i32_ld_g(gen_addr((int5){0, last, 0, 0, 0}, tokens)));
#pragma unroll 4
    for (int i = d + 1; i < N; ++i) s_i32_st_g_inc(&out, -1);
    if (fsrc >= 0) { c[0] = N - 1; s_i32_st_g(gen_addr(c, emitted), -2); }   // leaf accept marker (entry N - 1 is past the terminator: d + 1 <= S + 1 < N); the mixed policy's host statistics
    c[0] = 0;
    s_i32_st_g(gen_addr(c, a_out), last);
    s_i32_st_g(gen_addr(c, cursor_out), cur + d + 1);
    s_i32_st_g(gen_addr(c, fix), fsrc); c[0] = 1; s_i32_st_g(gen_addr(c, fix), fdst);
}
