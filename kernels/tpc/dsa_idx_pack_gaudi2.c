// Compact selected positions in ascending order with aligned 64-element stores.
// The two-pass indexer loads a vector per selected block. Extract sparse results
// one lane at a time and batch the rank calculations of denser blocks in pairs.
// The single-pass indexer computes four sets of position ranks together.
//
// Builds:
//   default (PACK0, single-stage L <= 65,536):
//     in0 bm i32 {64, NG, 1, T}, in1 cursor i32 {1} -> out0 out_pos i32 {K, T}
//     scalars: K, coff, NS.  Index space 2D: {T, NS}.
//   -DPACK_STAGE1 (1M Stage 1 chunked by chunk_len <= 32,768):
//     in0 bm i32 {64, NG, n_chunks, T}, in1 ukey i32 {chunk_len, n_chunks, T}, in2 cursor i32 {1}
//     -> out0 cand_ukey i32 {K, n_chunks_total, T}, out1 cand_pos i32 {K, n_chunks_total, T}
//     scalars: K, coff, chunk_off, chunk_len, NS.  Index space 2D: {n_chunks * NS, T}.
//   -DPACK_STAGE2 (1M Stage 2 merge):
//     in0 bm i32 {64, NG, 1, T}, in1 cand_pos i32 {N_cand, T}, in2 cursor i32 {1}
//     -> out0 out_pos i32 {K, T}
//     scalars: K, coff, NS.  Index space 2D: {T, NS}.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALLI(a, s0, s1, s2, s3) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))
// Each bitmap group occupies two cache lines. Limit lookahead on the two-pass path.
#define BM_PREFETCH_WIN 8

static inline int64 selected_lane(int64 rank, unsigned lo, unsigned hi, int nlo) {
    const uchar256 z8 = 0;
    int64 index = v_i32_sel_less_i32_b(rank, nlo, 0, 32);
    int64 word  = v_i32_sel_less_i32_b(rank, nlo, (int)lo, (int)hi);
    rank        = v_i32_sel_less_i32_b(rank, nlo, rank, rank - nlo);
    {
        const uchar256 pop = v_i32_popcnt_b(word & 0xFFFF, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + 16);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, 16));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
    {
        const uchar256 pop = v_i32_popcnt_b(word & 0xFF, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + 8);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, 8));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
    {
        const uchar256 pop = v_i32_popcnt_b(word & 0xF, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + 4);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, 4));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
    {
        const uchar256 pop = v_i32_popcnt_b(word & 0x3, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + 2);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, 2));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
    return v_i32_sel_less_i32_b(rank, word & 1, index, index + 1);
}

#define SEL_STEP_PAIR(s_, m_) do { \
    const uchar256 _pa = v_i32_popcnt_b(wa & (m_), SW_COUNT_ONES, z8); \
    const uchar256 _pb = v_i32_popcnt_b(wb & (m_), SW_COUNT_ONES, z8); \
    const int64 _na = *(const int64*)&_pa, _nb = *(const int64*)&_pb; \
    ia = v_i32_sel_less_i32_b(ra, _na, ia, ia + (s_)); \
    ib = v_i32_sel_less_i32_b(rb, _nb, ib, ib + (s_)); \
    wa = v_i32_sel_less_i32_b(ra, _na, wa, v_i32_shr_b(wa, s_)); \
    wb = v_i32_sel_less_i32_b(rb, _nb, wb, v_i32_shr_b(wb, s_)); \
    ra = v_i32_sel_less_i32_b(ra, _na, ra, ra - _na); \
    rb = v_i32_sel_less_i32_b(rb, _nb, rb, rb - _nb); \
} while (0)

#define SELECTED_LANE_PAIR(ra_in_, loA_, hiA_, nloA_, rb_in_, loB_, hiB_, nloB_, outA_, outB_) do { \
    const uchar256 z8 = 0; \
    int64 ra = (ra_in_), rb = (rb_in_); \
    int64 ia = v_i32_sel_less_i32_b(ra, (nloA_), 0, 32); \
    int64 ib = v_i32_sel_less_i32_b(rb, (nloB_), 0, 32); \
    int64 wa = v_i32_sel_less_i32_b(ra, (nloA_), (int)(loA_), (int)(hiA_)); \
    int64 wb = v_i32_sel_less_i32_b(rb, (nloB_), (int)(loB_), (int)(hiB_)); \
    ra = v_i32_sel_less_i32_b(ra, (nloA_), ra, ra - (nloA_)); \
    rb = v_i32_sel_less_i32_b(rb, (nloB_), rb, rb - (nloB_)); \
    SEL_STEP_PAIR(16, 0xFFFF); \
    SEL_STEP_PAIR(8,  0xFF); \
    SEL_STEP_PAIR(4,  0xF); \
    SEL_STEP_PAIR(2,  0x3); \
    outA_ = v_i32_sel_less_i32_b(ra, wa & 1, ia, ia + 1); \
    outB_ = v_i32_sel_less_i32_b(rb, wb & 1, ib, ib + 1); \
} while (0)

#if !defined(PACK_STAGE1) && !defined(PACK_STAGE2)
// 4-chunk lockstep rank select: fills ALL 4 cycles of Gaudi 2 VPU popcnt/sel_less latency!
#define SEL_STEP_QUAD(s_, m_) do { \
    const uchar256 _p0 = v_i32_popcnt_b(w0_ & (m_), SW_COUNT_ONES, z8); \
    const uchar256 _p1 = v_i32_popcnt_b(w1_ & (m_), SW_COUNT_ONES, z8); \
    const uchar256 _p2 = v_i32_popcnt_b(w2_ & (m_), SW_COUNT_ONES, z8); \
    const uchar256 _p3 = v_i32_popcnt_b(w3_ & (m_), SW_COUNT_ONES, z8); \
    const int64 _n0 = *(const int64*)&_p0, _n1 = *(const int64*)&_p1; \
    const int64 _n2 = *(const int64*)&_p2, _n3 = *(const int64*)&_p3; \
    i0_ = v_i32_sel_less_i32_b(r0_, _n0, i0_, i0_ + (s_)); \
    i1_ = v_i32_sel_less_i32_b(r1_, _n1, i1_, i1_ + (s_)); \
    i2_ = v_i32_sel_less_i32_b(r2_, _n2, i2_, i2_ + (s_)); \
    i3_ = v_i32_sel_less_i32_b(r3_, _n3, i3_, i3_ + (s_)); \
    w0_ = v_i32_sel_less_i32_b(r0_, _n0, w0_, v_i32_shr_b(w0_, s_)); \
    w1_ = v_i32_sel_less_i32_b(r1_, _n1, w1_, v_i32_shr_b(w1_, s_)); \
    w2_ = v_i32_sel_less_i32_b(r2_, _n2, w2_, v_i32_shr_b(w2_, s_)); \
    w3_ = v_i32_sel_less_i32_b(r3_, _n3, w3_, v_i32_shr_b(w3_, s_)); \
    r0_ = v_i32_sel_less_i32_b(r0_, _n0, r0_, r0_ - _n0); \
    r1_ = v_i32_sel_less_i32_b(r1_, _n1, r1_, r1_ - _n1); \
    r2_ = v_i32_sel_less_i32_b(r2_, _n2, r2_, r2_ - _n2); \
    r3_ = v_i32_sel_less_i32_b(r3_, _n3, r3_, r3_ - _n3); \
} while (0)

#define SELECTED_LANE_QUAD(r0i_, lo0_, hi0_, nlo0_, r1i_, lo1_, hi1_, nlo1_, \
                           r2i_, lo2_, hi2_, nlo2_, r3i_, lo3_, hi3_, nlo3_, \
                           out0_, out1_, out2_, out3_) do { \
    const uchar256 z8 = 0; \
    int64 r0_ = (r0i_), r1_ = (r1i_), r2_ = (r2i_), r3_ = (r3i_); \
    int64 i0_ = v_i32_sel_less_i32_b(r0_, (nlo0_), 0, 32); \
    int64 i1_ = v_i32_sel_less_i32_b(r1_, (nlo1_), 0, 32); \
    int64 i2_ = v_i32_sel_less_i32_b(r2_, (nlo2_), 0, 32); \
    int64 i3_ = v_i32_sel_less_i32_b(r3_, (nlo3_), 0, 32); \
    int64 w0_ = v_i32_sel_less_i32_b(r0_, (nlo0_), (int)(lo0_), (int)(hi0_)); \
    int64 w1_ = v_i32_sel_less_i32_b(r1_, (nlo1_), (int)(lo1_), (int)(hi1_)); \
    int64 w2_ = v_i32_sel_less_i32_b(r2_, (nlo2_), (int)(lo2_), (int)(hi2_)); \
    int64 w3_ = v_i32_sel_less_i32_b(r3_, (nlo3_), (int)(lo3_), (int)(hi3_)); \
    r0_ = v_i32_sel_less_i32_b(r0_, (nlo0_), r0_, r0_ - (nlo0_)); \
    r1_ = v_i32_sel_less_i32_b(r1_, (nlo1_), r1_, r1_ - (nlo1_)); \
    r2_ = v_i32_sel_less_i32_b(r2_, (nlo2_), r2_, r2_ - (nlo2_)); \
    r3_ = v_i32_sel_less_i32_b(r3_, (nlo3_), r3_, r3_ - (nlo3_)); \
    SEL_STEP_QUAD(16, 0xFFFF); \
    SEL_STEP_QUAD(8,  0xFF); \
    SEL_STEP_QUAD(4,  0xF); \
    SEL_STEP_QUAD(2,  0x3); \
    out0_ = v_i32_sel_less_i32_b(r0_, w0_ & 1, i0_, i0_ + 1); \
    out1_ = v_i32_sel_less_i32_b(r1_, w1_ & 1, i1_, i1_ + 1); \
    out2_ = v_i32_sel_less_i32_b(r2_, w2_ & 1, i2_, i2_ + 1); \
    out3_ = v_i32_sel_less_i32_b(r3_, w3_ & 1, i3_, i3_ + 1); \
} while (0)
#endif

#if defined(PACK_STAGE1) || defined(PACK_STAGE2)
// Single-shuffle quarter-word-guarded gather: bit 5 of each shuffle byte selects upper/lower
// 8-lane group inside the 16-lane dual group (same encoding as dsa_idx_select xor_pat and
// draft_groups HITS), halving VPU shuffles and eliminating the inner b8 select.
static inline int64 gather_masked(int64 x, int64 index, unsigned lo, unsigned hi) {
    int64 p = (index & 7) | v_i32_shl_b(index & 8, 2) | 0x80;
    p = p | v_i32_shl_b(p, 8);
    p = p | v_i32_shl_b(p, 16);
    const int64 group = index >> 4;
    int64 out = 0;
#define PICK(g, qw) if (qw) { \
    const int64 d = MOVDG_ALLI(x, g, g, g, g); \
    const int64 a = v_i32_shuffle_b(d, *(const uchar256*)&p, 0, 0); \
    out = v_i32_sel_eq_i32_b(group, g, a, out); \
}
    PICK(0, lo & 0xFFFFu)
    PICK(1, lo >> 16)
    PICK(2, hi & 0xFFFFu)
    PICK(3, hi >> 16)
#undef PICK
    return out;
}
#endif

#ifdef PACK_STAGE1
// At most six positions and enough space to append them without flushing the buffer.
#define EMIT_SMALL_QW(q_, word_) do { \
    unsigned _m = (word_); \
    if (_m != 0u) { \
        const int64 _dg = MOVDG_ALLI(uvec, q_, q_, q_, q_); \
        do { \
            const int _l = (int)s_u32_find_first(_m, SW_FIND_ONE | SW_LSB); \
            _m = _m & (_m - 1u); \
            const uchar256 _pat = (unsigned char)(((_l & 7) | ((_l >> 3) << 5)) | 0x80); \
            const int64 _e = v_i32_shuffle_b(_dg, _pat, 0, _dg); \
            v_uk  = v_i32_sel_eq_i32_b(lane, nbuf, _e, v_uk); \
            v_pos = v_i32_sel_eq_i32_b(lane, nbuf, orig_base + base + (16 * (q_) + _l), v_pos); \
            ++nbuf; \
        } while (_m != 0u); \
    } \
} while (0)
#define DRAIN_PENDING() do { \
    const int64 _rankA = (lane - nbuf) & 63; \
    const int64 _srcA  = selected_lane(_rankA, p_lo, p_hi, p_nlo); \
    const int64 _ruA   = gather_masked(p_vec, _srcA, p_lo, p_hi); \
    const int64 _rpA   = _srcA + (orig_base + p_base); \
    v_uk  = v_i32_sel_geq_i32_b(lane, nbuf, _ruA, v_uk); \
    v_pos = v_i32_sel_geq_i32_b(lane, nbuf, _rpA, v_pos); \
    nbuf += p_pc; \
    if (nbuf >= 64) { \
        const int5 _oc = {out_r, out_ch, t, 0, 0}; \
        v_i32_st_tnsr(_oc, cand_ukey, v_uk); \
        v_i32_st_tnsr(_oc, cand_pos,  v_pos); \
        out_r += 64; nbuf -= 64; v_uk = _ruA; v_pos = _rpA; \
    } \
    have_p = 0; \
} while (0)
#elif defined(PACK_STAGE2)
#define EMIT_SMALL_QW(q_, word_) do { \
    unsigned _m = (word_); \
    if (_m != 0u) { \
        const int64 _dg = MOVDG_ALLI(pvec, q_, q_, q_, q_); \
        do { \
            const int _l = (int)s_u32_find_first(_m, SW_FIND_ONE | SW_LSB); \
            _m = _m & (_m - 1u); \
            const uchar256 _pat = (unsigned char)(((_l & 7) | ((_l >> 3) << 5)) | 0x80); \
            const int64 _e = v_i32_shuffle_b(_dg, _pat, 0, _dg); \
            v_pos = v_i32_sel_eq_i32_b(lane, nbuf, _e, v_pos); \
            ++nbuf; \
        } while (_m != 0u); \
    } \
} while (0)
#define DRAIN_PENDING() do { \
    const int64 _rankA = (lane - nbuf) & 63; \
    const int64 _srcA  = selected_lane(_rankA, p_lo, p_hi, p_nlo); \
    const int64 _rpA   = gather_masked(p_vec, _srcA, p_lo, p_hi); \
    v_pos = v_i32_sel_geq_i32_b(lane, nbuf, _rpA, v_pos); \
    nbuf += p_pc; \
    if (nbuf >= 64) { \
        v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, v_pos); \
        out_r += 64; nbuf -= 64; v_pos = _rpA; \
    } \
    have_p = 0; \
} while (0)
#else
#define EMIT_SCALAR_BIT(bit_) do { \
    const int _bi = (bit_); \
    v_pos = v_i32_sel_eq_i32_b(lane, nbuf, base + _bi, v_pos); \
    if (++nbuf == 64) { \
        v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, v_pos); \
        out_r += 64; nbuf = 0; \
    } \
} while (0)
#define DRAIN_PENDING() do { \
    const int64 _rankA = (lane - nbuf) & 63; \
    const int64 _srcA  = selected_lane(_rankA, p_lo, p_hi, p_nlo); \
    const int64 _rpA   = _srcA + p_base; \
    v_pos = v_i32_sel_geq_i32_b(lane, nbuf, _rpA, v_pos); \
    nbuf += p_pc; \
    if (nbuf >= 64) { \
        v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, v_pos); \
        out_r += 64; nbuf -= 64; v_pos = _rpA; \
    } \
    have_p = 0; \
} while (0)
#endif

#define APPEND_POS_VEC(rp_, pc_) do { \
    v_pos = v_i32_sel_geq_i32_b(lane, nbuf, (rp_), v_pos); \
    nbuf += (pc_); \
    if (nbuf >= 64) { \
        v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, v_pos); \
        out_r += 64; nbuf -= 64; v_pos = (rp_); \
    } \
} while (0)

#ifdef PACK_STAGE1
void main(tensor bm, tensor ukey, tensor cursor, tensor cand_ukey, tensor cand_pos,
          int K, int coff, int chunk_off, int chunk_len, int NS)
#elif defined(PACK_STAGE2)
void main(tensor bm, tensor cand_pos, tensor cursor, tensor out_pos,
          int K, int coff, int NS)
#else
void main(tensor bm, tensor cursor, tensor out_pos,
          int K, int coff, int NS)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int NG = get_dim_size(bm, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int nvec = K >> 6;
#ifdef PACK_STAGE1
    const int ukey_len = get_dim_size(ukey, 0);
    const int cur = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, cursor)) + coff;
#else
    (void)cursor;
    (void)coff;
#endif

#ifdef PACK_STAGE1
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        for (int p0 = idx[0]; p0 < idx[0] + isz[0]; ++p0) {
            const int ch = p0 / NS;
            const int s = p0 - ch * NS;
            const int out_ch = chunk_off + ch;
            const int orig_base = out_ch * chunk_len;
#else
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            const int ch = 0;
#endif
            const int r0 = ((s * nvec) / NS) << 6;
            const int r1 = (((s + 1) * nvec) / NS) << 6;
            if (r0 >= r1) continue;

#ifdef PACK_STAGE1
            // Match dsa_idx_select(mode=1) compute_nb exactly:
            //   nb <= 0: empty chunk strictly past cur+t (skip all bm/ukey loads).
            //   0 < nb <= K: contiguous [0, nb) selected (direct vector copy, skip all bm loads).
            //   nb > K: clamp bitmap scan to ng_eff = ceil(nb / 2048) <= NG.
            const int rem_k = (cur + t + 1) - orig_base;
            int nb = (rem_k <= 0) ? 0 : ((rem_k < chunk_len) ? rem_k : chunk_len);
            if (nb > ukey_len) nb = ukey_len;
            if (nb <= K) {
                int out_r = r0;
                const int copy_end = (nb < r1) ? nb : r1;
                for (; out_r + 64 <= copy_end; out_r += 64) {
                    const int5 oc = {out_r, out_ch, t, 0, 0};
                    v_i32_st_tnsr(oc, cand_ukey, v_i32_ld_tnsr_b((int5){out_r, ch, t, 0, 0}, ukey, SW_L0CS));
                    v_i32_st_tnsr(oc, cand_pos,  lane + (orig_base + out_r));
                }
                if (out_r < copy_end) {
                    const int rem_v = copy_end - out_r;
                    const int64 u = v_i32_ld_tnsr_b((int5){out_r, ch, t, 0, 0}, ukey, SW_L0CS);
                    const int5 oc = {out_r, out_ch, t, 0, 0};
                    v_i32_st_tnsr(oc, cand_ukey, v_i32_sel_less_i32_b(lane, rem_v, u, 0));
                    v_i32_st_tnsr(oc, cand_pos,  v_i32_sel_less_i32_b(lane, rem_v, lane + (orig_base + out_r), -1));
                    out_r += 64;
                }
                const int64 zm1 = -1;
                const int64 z0 = 0;
                for (; out_r < r1; out_r += 64) {
                    const int5 oc = {out_r, out_ch, t, 0, 0};
                    v_i32_st_tnsr(oc, cand_ukey, z0);
                    v_i32_st_tnsr(oc, cand_pos,  zm1);
                }
                continue;
            }
            const int ng_act = (nb + 2047) >> 11;
            const int ng_eff = (ng_act < NG) ? ng_act : NG;
#elif defined(PACK_STAGE2)
            const int ng_eff = NG;
#endif
#if defined(PACK_STAGE1) || defined(PACK_STAGE2)
            const int pf_init = (ng_eff < BM_PREFETCH_WIN) ? ng_eff : BM_PREFETCH_WIN;
            for (int gs = 0; gs < pf_init; ++gs) {
#else
            for (int gs = 0; gs < NG; ++gs) {
#endif
                int5 pc = {0, gs, ch, t, 0}; prefetch((__global__ void*)gen_addr(pc, bm));
                pc[0] = 32; prefetch((__global__ void*)gen_addr(pc, bm));
            }

            int cnt = 0;
            int out_r = r0;
            int nbuf = 0;
#ifdef PACK_STAGE1
            int64 v_uk = 0;
#endif
            int64 v_pos = -1;

            int have_p = 0;
            unsigned p_lo = 0u, p_hi = 0u;
            int p_nlo = 0, p_pc = 0;
#ifndef PACK_STAGE2
            int p_base = 0;
#endif
#if defined(PACK_STAGE1) || defined(PACK_STAGE2)
            int64 p_vec = 0;
#endif

#if defined(PACK_STAGE1) || defined(PACK_STAGE2)
            for (int gs = 0; gs < ng_eff && cnt < r1; ++gs) {
                if (gs + BM_PREFETCH_WIN < ng_eff) {
                    int5 pc = {0, gs + BM_PREFETCH_WIN, ch, t, 0};
                    prefetch((__global__ void*)gen_addr(pc, bm));
                    pc[0] = 32;
                    prefetch((__global__ void*)gen_addr(pc, bm));
                }
#else
            for (int gs = 0; gs < NG && cnt < r1; ++gs) {
#endif
                __global__ unsigned* plo = (__global__ unsigned*)gen_addr((int5){0, gs, ch, t, 0}, bm);
                __global__ unsigned* phi = (__global__ unsigned*)gen_addr((int5){32, gs, ch, t, 0}, bm);

#if defined(PACK_STAGE1) || defined(PACK_STAGE2)
                // Count two blocks at once so empty pairs need no lane selection.
                for (int ib = 0; ib < 32 && cnt < r1; ib += 2) {
                    const unsigned w0 = s_u32_ld_g_inc(&plo), w1 = s_u32_ld_g_inc(&phi);
                    const unsigned w2 = s_u32_ld_g_inc(&plo), w3 = s_u32_ld_g_inc(&phi);
                    if ((w0 | w1 | w2 | w3) == 0u) continue;

                    const int nlo0 = (int)s_u32_popcnt(w0, SW_COUNT_ONES);
                    const int nhi0 = (int)s_u32_popcnt(w1, SW_COUNT_ONES);
                    const int nlo1 = (int)s_u32_popcnt(w2, SW_COUNT_ONES);
                    const int nhi1 = (int)s_u32_popcnt(w3, SW_COUNT_ONES);
                    const int pc0 = nlo0 + nhi0, pc1 = nlo1 + nhi1;
                    const int pcs = pc0 + pc1;
                    if (cnt + pcs <= r0) { cnt += pcs; continue; }

                    for (int u = 0; u < 2 && cnt < r1; ++u) {
                        const int pc = (u == 0) ? pc0 : pc1;
                        if (pc == 0) continue;
                        if (cnt + pc <= r0) { cnt += pc; continue; }
                        const unsigned wlo = (u == 0) ? w0 : w2;
                        const unsigned whi = (u == 0) ? w1 : w3;
                        const int nlo = (u == 0) ? nlo0 : nlo1;
                        const int base = 2048 * gs + 64 * (ib + u);
                        const int drop = (cnt < r0) ? (r0 - cnt) : 0;
                        const int end  = (cnt + pc < r1) ? (cnt + pc) : r1;
                        const int take = end - (cnt + drop);

                        if (drop == 0 && take == pc && pc > 6 && pc < 64) {
                            if (!have_p) {
                                have_p = 1; p_lo = wlo; p_hi = whi; p_nlo = nlo; p_pc = pc;
#ifdef PACK_STAGE1
                                p_base = base;
                                p_vec = v_i32_ld_tnsr_b((int5){base, ch, t, 0, 0}, ukey, SW_L0CS);
#else
                                p_vec = v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, cand_pos, SW_L0CS);
#endif
                                cnt += pc;
                                continue;
                            }
                            const int nbufA = nbuf;
                            const int nbufB = (nbufA + p_pc) & 63;
                            const int64 rankA = (lane - nbufA) & 63;
                            const int64 rankB = (lane - nbufB) & 63;
#ifdef PACK_STAGE1
                            const int64 uvecB = v_i32_ld_tnsr_b((int5){base, ch, t, 0, 0}, ukey, SW_L0CS);
#else
                            const int64 pvecB = v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, cand_pos, SW_L0CS);
#endif
                            int64 srcA, srcB;
                            SELECTED_LANE_PAIR(rankA, p_lo, p_hi, p_nlo, rankB, wlo, whi, nlo, srcA, srcB);
#ifdef PACK_STAGE1
                            const int64 ruA = gather_masked(p_vec, srcA, p_lo, p_hi);
                            const int64 rpA = srcA + (orig_base + p_base);
                            const int64 ruB = gather_masked(uvecB, srcB, wlo, whi);
                            const int64 rpB = srcB + (orig_base + base);
                            v_uk  = v_i32_sel_geq_i32_b(lane, nbuf, ruA, v_uk);
                            v_pos = v_i32_sel_geq_i32_b(lane, nbuf, rpA, v_pos);
                            nbuf += p_pc;
                            if (nbuf >= 64) {
                                const int5 oc = {out_r, out_ch, t, 0, 0};
                                v_i32_st_tnsr(oc, cand_ukey, v_uk);
                                v_i32_st_tnsr(oc, cand_pos,  v_pos);
                                out_r += 64; nbuf -= 64; v_uk = ruA; v_pos = rpA;
                            }
                            v_uk  = v_i32_sel_geq_i32_b(lane, nbuf, ruB, v_uk);
                            v_pos = v_i32_sel_geq_i32_b(lane, nbuf, rpB, v_pos);
                            nbuf += pc;
                            if (nbuf >= 64) {
                                const int5 oc = {out_r, out_ch, t, 0, 0};
                                v_i32_st_tnsr(oc, cand_ukey, v_uk);
                                v_i32_st_tnsr(oc, cand_pos,  v_pos);
                                out_r += 64; nbuf -= 64; v_uk = ruB; v_pos = rpB;
                            }
#else
                            const int64 rpA = gather_masked(p_vec, srcA, p_lo, p_hi);
                            const int64 rpB = gather_masked(pvecB, srcB, wlo, whi);
                            APPEND_POS_VEC(rpA, p_pc);
                            APPEND_POS_VEC(rpB, pc);
#endif
                            have_p = 0;
                            cnt += pc;
                            continue;
                        }

                        if (have_p) { DRAIN_PENDING(); }

                        // Sparse fast path (pc <= 6, ~80-90% of Stage-1/2 non-empty blocks):
                        // zero s_i32_ld_g, zero selected_lane, zero stores inside quarter-word loops.
                        if (drop == 0 && take == pc && pc <= 6 && nbuf + pc <= 64) {
#ifdef PACK_STAGE1
                            const int64 uvec = v_i32_ld_tnsr_b((int5){base, ch, t, 0, 0}, ukey, SW_L0CS);
#else
                            const int64 pvec = v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, cand_pos, SW_L0CS);
#endif
                            EMIT_SMALL_QW(0, wlo & 0xFFFFu);
                            EMIT_SMALL_QW(1, wlo >> 16);
                            EMIT_SMALL_QW(2, whi & 0xFFFFu);
                            EMIT_SMALL_QW(3, whi >> 16);
                            if (nbuf == 64) {
#ifdef PACK_STAGE1
                                const int5 oc = {out_r, out_ch, t, 0, 0};
                                v_i32_st_tnsr(oc, cand_ukey, v_uk);
                                v_i32_st_tnsr(oc, cand_pos,  v_pos);
#else
                                v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, v_pos);
#endif
                                out_r += 64;
                                nbuf = 0;
                            }
                            cnt += pc;
                            continue;
                        }

                        if (take == 64 && nbuf == 0) {
#ifdef PACK_STAGE1
                            const int5 oc = {out_r, out_ch, t, 0, 0};
                            v_i32_st_tnsr(oc, cand_ukey, v_i32_ld_tnsr_b((int5){base, ch, t, 0, 0}, ukey, SW_L0CS));
                            v_i32_st_tnsr(oc, cand_pos,  lane + (orig_base + base));
#else
                            v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, cand_pos, SW_L0CS));
#endif
                            out_r += 64;
                            cnt += pc;
                            continue;
                        }

                        const int64 rank = ((lane - nbuf) & 63) + drop;
                        const int64 src = (pc == 64) ? rank : selected_lane(rank, wlo, whi, nlo);
#ifdef PACK_STAGE1
                        const int64 uvec = v_i32_ld_tnsr_b((int5){base, ch, t, 0, 0}, ukey, SW_L0CS);
                        const int64 ru = gather_masked(uvec, src, wlo, whi);
                        const int64 rp = src + (orig_base + base);
                        v_uk  = v_i32_sel_geq_i32_b(lane, nbuf, ru, v_uk);
                        v_pos = v_i32_sel_geq_i32_b(lane, nbuf, rp, v_pos);
                        nbuf += take;
                        if (nbuf >= 64) {
                            const int5 oc = {out_r, out_ch, t, 0, 0};
                            v_i32_st_tnsr(oc, cand_ukey, v_uk);
                            v_i32_st_tnsr(oc, cand_pos,  v_pos);
                            out_r += 64; nbuf -= 64; v_uk = ru; v_pos = rp;
                        }
#else
                        const int64 pvec = v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, cand_pos, SW_L0CS);
                        const int64 rp = gather_masked(pvec, src, wlo, whi);
                        APPEND_POS_VEC(rp, take);
#endif
                        cnt += pc;
                    }
                }
#else
                for (int ib = 0; ib < 32 && cnt < r1; ib += 4) {
                    const unsigned w0 = s_u32_ld_g_inc(&plo), w1 = s_u32_ld_g_inc(&phi);
                    const unsigned w2 = s_u32_ld_g_inc(&plo), w3 = s_u32_ld_g_inc(&phi);
                    const unsigned w4 = s_u32_ld_g_inc(&plo), w5 = s_u32_ld_g_inc(&phi);
                    const unsigned w6 = s_u32_ld_g_inc(&plo), w7 = s_u32_ld_g_inc(&phi);

                    const int nlo0 = (int)s_u32_popcnt(w0, SW_COUNT_ONES);
                    const int nhi0 = (int)s_u32_popcnt(w1, SW_COUNT_ONES);
                    const int nlo1 = (int)s_u32_popcnt(w2, SW_COUNT_ONES);
                    const int nhi1 = (int)s_u32_popcnt(w3, SW_COUNT_ONES);
                    const int nlo2 = (int)s_u32_popcnt(w4, SW_COUNT_ONES);
                    const int nhi2 = (int)s_u32_popcnt(w5, SW_COUNT_ONES);
                    const int nlo3 = (int)s_u32_popcnt(w6, SW_COUNT_ONES);
                    const int nhi3 = (int)s_u32_popcnt(w7, SW_COUNT_ONES);
                    const int pc0 = nlo0 + nhi0, pc1 = nlo1 + nhi1;
                    const int pc2 = nlo2 + nhi2, pc3 = nlo3 + nhi3;
                    const int pcs = (pc0 + pc1) + (pc2 + pc3);
                    if (pcs == 0 || cnt + pcs <= r0) { cnt += pcs; continue; }

                    if (pcs == 256 && !have_p && nbuf == 0 && ((cnt & 63) == 0 || cnt + pcs >= r1)) {
                        const int start = 2048 * gs + 64 * ib - cnt;
                        const int end = (cnt + pcs < r1) ? (cnt + pcs) : r1;
                        for (; out_r < end; out_r += 64)
                            v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, lane + (start + out_r));
                        cnt += pcs;
                        continue;
                    }
                    // 4-chunk lockstep fast path for PACK0: when all 4 chunks are strictly interior
                    // (2..63 bits) and inside [r0, r1], execute SELECTED_LANE_QUAD with 0 SLM spills!
                    const int min_pc = s_i32_min(s_i32_min(pc0, pc1), s_i32_min(pc2, pc3));
                    const int max_pc = s_i32_max(s_i32_max(pc0, pc1), s_i32_max(pc2, pc3));
                    if (!have_p && cnt >= r0 && cnt + pcs <= r1 && min_pc >= 2 && max_pc < 64) {
                        const int b0 = 2048 * gs + 64 * ib;
                        const int nb0 = nbuf;
                        const int nb1 = (nb0 + pc0) & 63;
                        const int nb2 = (nb1 + pc1) & 63;
                        const int nb3 = (nb2 + pc2) & 63;
                        int64 s0, s1, s2, s3;
                        SELECTED_LANE_QUAD(
                            (lane - nb0) & 63, w0, w1, nlo0,
                            (lane - nb1) & 63, w2, w3, nlo1,
                            (lane - nb2) & 63, w4, w5, nlo2,
                            (lane - nb3) & 63, w6, w7, nlo3,
                            s0, s1, s2, s3);
                        APPEND_POS_VEC(s0 + (b0 + 0),   pc0);
                        APPEND_POS_VEC(s1 + (b0 + 64),  pc1);
                        APPEND_POS_VEC(s2 + (b0 + 128), pc2);
                        APPEND_POS_VEC(s3 + (b0 + 192), pc3);
                        cnt += pcs;
                        continue;
                    }
                    const unsigned w[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
                    const int nlos[4] = {nlo0, nlo1, nlo2, nlo3};
                    const int pcs4[4] = {pc0, pc1, pc2, pc3};

                    for (int u = 0; u < 4 && cnt < r1; ++u) {
                        const int pc = pcs4[u];
                        if (pc == 0) continue;
                        if (cnt + pc <= r0) { cnt += pc; continue; }
                        const unsigned wlo = w[2 * u], whi = w[2 * u + 1];
                        const int nlo = nlos[u];
                        const int base = 2048 * gs + 64 * (ib + u);
                        const int drop = (cnt < r0) ? (r0 - cnt) : 0;
                        const int end  = (cnt + pc < r1) ? (cnt + pc) : r1;
                        const int take = end - (cnt + drop);

                        if (drop == 0 && take == pc && pc == 1) {
                            if (have_p) { DRAIN_PENDING(); }
                            const int b = (wlo != 0u)
                                ? (int)s_u32_find_first(wlo, SW_FIND_ONE | SW_LSB)
                                : (32 + (int)s_u32_find_first(whi, SW_FIND_ONE | SW_LSB));
                            EMIT_SCALAR_BIT(b);
                            cnt += 1;
                            continue;
                        }

                        if (drop == 0 && take == pc && pc < 64) {
                            if (!have_p) {
                                have_p = 1; p_lo = wlo; p_hi = whi; p_nlo = nlo; p_pc = pc;
                                p_base = base;
                                cnt += pc;
                                continue;
                            }
                            const int nbufA = nbuf;
                            const int nbufB = (nbufA + p_pc) & 63;
                            const int64 rankA = (lane - nbufA) & 63;
                            const int64 rankB = (lane - nbufB) & 63;
                            int64 srcA, srcB;
                            SELECTED_LANE_PAIR(rankA, p_lo, p_hi, p_nlo, rankB, wlo, whi, nlo, srcA, srcB);
                            const int64 rpA = srcA + p_base;
                            const int64 rpB = srcB + base;
                            APPEND_POS_VEC(rpA, p_pc);
                            APPEND_POS_VEC(rpB, pc);
                            have_p = 0;
                            cnt += pc;
                            continue;
                        }

                        if (have_p) { DRAIN_PENDING(); }

                        if (take == 64 && nbuf == 0) {
                            v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, lane + base);
                            out_r += 64;
                            cnt += pc;
                            continue;
                        }

                        const int64 rank = ((lane - nbuf) & 63) + drop;
                        const int64 src = (pc == 64) ? rank : selected_lane(rank, wlo, whi, nlo);
                        const int64 rp = src + base;
                        APPEND_POS_VEC(rp, take);
                        cnt += pc;
                    }
                }
#endif
            }

            if (have_p) { DRAIN_PENDING(); }

            if (nbuf > 0 && out_r < r1) {
                const int64 vp = v_i32_sel_less_i32_b(lane, nbuf, v_pos, -1);
#ifdef PACK_STAGE1
                const int64 vu = v_i32_sel_less_i32_b(lane, nbuf, v_uk, 0);
                const int5 oc = {out_r, out_ch, t, 0, 0};
                v_i32_st_tnsr(oc, cand_ukey, vu);
                v_i32_st_tnsr(oc, cand_pos,  vp);
#else
                v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, vp);
#endif
                out_r += 64;
            }
            const int64 zm1 = -1;
#ifdef PACK_STAGE1
            const int64 z0 = 0;
#endif
            for (; out_r < r1; out_r += 64) {
#ifdef PACK_STAGE1
                const int5 oc = {out_r, out_ch, t, 0, 0};
                v_i32_st_tnsr(oc, cand_ukey, z0);
                v_i32_st_tnsr(oc, cand_pos,  zm1);
#else
                v_i32_st_tnsr((int5){out_r, t, 0, 0, 0}, out_pos, zm1);
#endif
            }
        }
    }
}
#ifdef EMIT_SMALL_QW
#undef EMIT_SMALL_QW
#endif
#ifdef EMIT_SCALAR_BIT
#undef EMIT_SCALAR_BIT
#endif
#undef DRAIN_PENDING
#undef APPEND_POS_VEC
#undef BM_PREFETCH_WIN
