// gaudium_ds_gwalk: DSpine's greedy serial walk (gaudium_df_walk: same choices, same ties) that also says how sure it is of its
// drafts. One TPC.
//
// A draft only counts when every draft before it was right. The walk knows how sure it is of each choice: with
// y_k = score[s, j, k] / rms_{s+1} (the refined row's logits up to a ratio near 1, as in ds_cwalk_gaudi2.c) the first choice has
// probability
//   p_s = 1 / sum_k exp(y_k - max_k y_k)                       over the row's 16 candidates,
// and the chain is right up to draft s with probability about surv_s = p_0 p_1 .. p_s. surv never grows along the block. Two counts
// leave the kernel, each the root plus a prefix of the drafts:
//   valid = 1 + max(smin, #{s : surv_s > pskip})   rows the next step computes. Its recurrent rows past `valid` are skipped (the
//           slot input of the gdn kernels) and its accept never takes a draft from a row that was not computed (accept_t -DNV).
//           A skipped row saves the recurrent kernels only (the row's attention still runs), so pskip is meant to be low: a row
//           is given up only when its draft is almost surely wrong.
//   conf  = 1 + #{s : surv_s > pcut}               rows the walk trusts. It decides nothing here: the lookup tail takes it to
//           choose between the block's drafts and lookup rows (pld_tailx_gaudi2.c), and the host's width policy reads it.
// Drafts are proposals either way. The thresholds are read from a tensor, so one recipe serves every setting.
//  in0 scores f32 {16, 16, S}  in1 cand i32 {16, T}  in2 rms f32 {64, T}  in3 a i32 {1} (this step's accepted row, handed on)
//  in4 cfg f32 {4} = [pskip, pcut, smin, 0]
//  out0 drafts i32 {S}  out1 alts i32 {S}  out2 alts2 i32 {S}  out3 a_next i32 {4} = [a, valid, conf, 0]
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_F(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define MOVDG_I(a, s0, s1, s2, s3, inc) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_F(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_F(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_F(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
#define REDUCE_MAX_F(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_F(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_F(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE_MIN_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_min_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_min_b(_a, _r); \
    _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE_MAX_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_max_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_max_b(_a, _r); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define NEG (-3.0e38f)

void main(tensor scores, tensor cand, tensor rms, tensor a_in, tensor cfg, tensor drafts, tensor alts, tensor alts2, tensor a_next)
{
    int5 z0 = {0, 0, 0, 0, 0}, z1 = {1, 0, 0, 0, 0}, z2 = {2, 0, 0, 0, 0};
    const float pskip = s_f32_ld_g(gen_addr(z0, cfg));
    const float pcut = s_f32_ld_g(gen_addr(z1, cfg));
    const int smin = (int)s_f32_ld_g(gen_addr(z2, cfg));
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int S = get_dim_size(scores, 2);
    const float64 pskipv = pskip, pcutv = pcut;
    const int64 one = 1, zero = 0;
    int64 prev = 0;
    float64 surv = 1.0f;
    int64 valid = 1, conf = 1;   // the root row
    for (int s = 0; s < S; ++s) {
        float64 R = NEG;
        for (int p = 0; p < 16; ++p) { int5 c = {0, p, s, 0, 0}; float64 row = v_f32_ld_tnsr_b(c, scores); R = v_f32_sel_eq_i32_b(prev, p, row, R); }
        R = v_f32_sel_less_i32_b(lane, 16, R, NEG);
        int5 cc = {0, s + 1, 0, 0, 0};
        int64 cv = v_i32_ld_tnsr_b(cc, cand);
        // how sure the first choice is: its share of the 16 candidates' probability
        {
            float64 y = R * v_reciprocal_f32(v_f32_ld_tnsr_b(cc, rms));
            y = v_f32_sel_less_i32_b(lane, 16, y, NEG);
            float64 m = REDUCE_MAX_F(y, P8, P4, P2, P1);
            float64 e = v_exp_f32(v_f32_max_b(y - m, -30.0f));
            e = v_f32_sel_less_i32_b(lane, 16, e, 0.0f);
            float64 z = REDUCE_F(e, P8, P4, P2, P1);
            surv = surv * v_reciprocal_f32(z);
            int64 inc = v_i32_sel_grt_f32_b(surv, pskipv, one, zero);
            if (s < smin) inc = one;
            valid = valid + inc;
            conf = conf + v_i32_sel_grt_f32_b(surv, pcutv, one, zero);
        }
        int64 w = 0;
        for (int rank = 0; rank < 3; ++rank) {
            float64 m = REDUCE_MAX_F(R, P8, P4, P2, P1);
            int64 ix = v_i32_sel_eq_f32_b(R, m, lane, 0x7fffffff);
            w = REDUCE_MIN_I(ix, P8, P4, P2, P1);
            int64 tok = REDUCE_MAX_I(v_i32_sel_eq_i32_b(lane, w, cv, -1), P8, P4, P2, P1);
            int5 oc = {s, 0, 0, 0, 0};
            if (rank == 0) { v_i32_st_tnsr(oc, drafts, tok); prev = w; }
            else if (rank == 1) v_i32_st_tnsr(oc, alts, tok);
            else v_i32_st_tnsr(oc, alts2, tok);
            R = v_f32_sel_eq_i32_b(lane, w, NEG, R);
        }
    }
    // [a, valid, conf, 0]: one vector store from entry 1 (lane 0 = valid, lane 1 = conf, the rest 0; it reaches past the tensor's
    // end, where nothing is written), then the scalar at entry 0. No element is written twice.
    const int a = s_i32_ld_g(gen_addr(z0, a_in));
    const int64 tail = v_i32_sel_eq_i32_b(lane, 0, valid, v_i32_sel_eq_i32_b(lane, 1, conf, zero));
    v_i32_st_tnsr(z1, a_next, tail);
    s_i32_st_g(gen_addr(z0, a_next), a);
}
