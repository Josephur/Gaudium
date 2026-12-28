// dsa_idx_select_gaudi2.c: exact 32-bit unsigned bit-plane top-K selector for NemoChonk DSA indexer
// (up to 65,536 candidates per invocation in 80 KiB VLM, zero SFU LUTs, zero partialStore/rmwStore/scalarSt/sqz).
//
// Operands:
//   in0 ukey   i32 {N_cand, n_chunks, T}: monotonic 32-bit unsigned sort keys (dsa_idx_score or Stage 1 pack)
//   in1 cursor i32 {1}
//   out0 bm    i32 {64, NG, n_chunks, T}: transposed 32x32 selection bitmap per chunk & token,
//              where NG = ((N_cand + 8191) >> 13) << 2 <= 32 (4-group aligned, each group = 2,048 items).
//              In group g, lane i (0..31) holds items 2048*g + 64*i + (0..31) and
//              lane 32+i holds items 2048*g + 64*i + (32..63) in ascending index order.
//
// Modes (scalar `mode`):
//   0: single-stage (L <= 65,536, n_chunks = 1): selects top-K of [0, min(p+1, N_cand)).
//   1: Stage 1 (1M context chunked by chunk_len <= 32,768): chunk c covers [base, base + chunk_len) where
//      base = (chunk_off + c) * chunk_len; selects top-K of [0, clamp(p+1 - base, 0, chunk_len)).
//   2: Stage 2 (merge <= 32 * 2,048 = 65,536 already-pos-sorted candidates, n_chunks = 1):
//      if p + 1 <= K selects [0, p+1), else selects top-K of all N_cand candidates (ukey=0 sentinels lose).
//
// Optimizations (100% bit-exact vs global sort including ties and causal bounds):
//   - Exact active group count ng_act = (nb + 2047) >> 11 (eliminates 2x wasted work at N=4096 and 25% at 6K).
//   - Zero-income v_i32_popcnt_b(..., (uchar256)0) eliminates redundant `& 255` masking in every tally.
//   - Zero-branch 2-stage 11-bit intra-group tie-break (SLM mask table for bits 10..6 + hardware loop 5..0).
//   - 2-row lockstep interleaved radix + tie-break for ng_act <= 4 (P4096 / P8192), with VRF-resident
//     CAND+WIN and VLM-cached ukey (1 HBM read vs 5) for ngp <= 2.
//   - Single-row ng_act <= 4 caches all ng_act*32 <= 128 ukey vectors in VLM (1 HBM read vs 5 for
//     both 4K and 8K!), with specialized 2-group VRF-resident bit-loop for ng_act <= 2 (D1@4K).
//   - Single-pass `at_prev` fusion + zero-income popcnt + exact ng_act + unroll-4 5th pass for
//     ng_act > 4 (S1 32K, S2 64K).
//
// Scalars: K, coff, chunk_off, chunk_len, mode. Index space 2D: {n_chunks, T}.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALLI(a, s0, s1, s2, s3) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))

static inline uchar256 xor_pat(uchar256 l16, int s) {
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

// 288 vectors = 73,728 B <= 80 KiB Large VLM (zero SFU lookups):
__local__ int64 KV[288];
// 20 B SLM table for zero-branch bits 10..6 intra-group tie-break:
__local__ int TB_MASK5[5];

#define CAND_G   256
#define U_A      0
#define U_B      64
#define PL_A     128
#define PL_B     160
#define WIN_A    192
#define WIN_B    196
#define CAND_A   200
#define CAND_B   204

#define UPTO(B_, g_) ({ const int64 _n = v_i32_min_b(v_i32_max_b(((B_) + (64 - lane)) - 2048 * (g_), 0), 2048) >> 6; \
    v_i32_sel_eq_i32_b(_n, 32, -1, v_i32_shl_b(one32, _n) - 1); })

#define BYTES_TNSR(row_, g0_, r_, w_, sw_) uchar256 w_ = 0; { int5 _c = {(g0_) + 64 * (r_), ch, (row_), 0, 0}; \
    const int64 _s0 = v_i32_ld_tnsr_b(_c, ukey, sw_); _c[0] += 512; \
    const int64 _s1 = v_i32_ld_tnsr_b(_c, ukey, sw_); _c[0] += 512; \
    const int64 _s2 = v_i32_ld_tnsr_b(_c, ukey, sw_); _c[0] += 512; \
    const int64 _s3 = v_i32_ld_tnsr_b(_c, ukey, sw_); \
    w_ = v_u8_shuffle_b(*(const uchar256*)&_s0, B0, 0, w_); w_ = v_u8_shuffle_b(*(const uchar256*)&_s1, B1, 0, w_); \
    w_ = v_u8_shuffle_b(*(const uchar256*)&_s2, B2, 0, w_); w_ = v_u8_shuffle_b(*(const uchar256*)&_s3, B3, 0, w_); } \
    int64 v##w_ = *(const int64*)&w_;

#define BYTES_VLM(off_, r_, w_) uchar256 w_ = 0; { const int _base = (off_) + (r_); \
    const int64 _s0 = KV[_base];      const int64 _s1 = KV[_base + 8]; \
    const int64 _s2 = KV[_base + 16]; const int64 _s3 = KV[_base + 24]; \
    w_ = v_u8_shuffle_b(*(const uchar256*)&_s0, B0, 0, w_); w_ = v_u8_shuffle_b(*(const uchar256*)&_s1, B1, 0, w_); \
    w_ = v_u8_shuffle_b(*(const uchar256*)&_s2, B2, 0, w_); w_ = v_u8_shuffle_b(*(const uchar256*)&_s3, B3, 0, w_); } \
    int64 v##w_ = *(const int64*)&w_;

#define SWAPB(a_, b_, s_, m_) { const int64 _x = (v_i32_shr_b(a_, s_) ^ b_) & (m_); b_ = b_ ^ _x; a_ = a_ ^ v_i32_shl_b(_x, s_); }

#define TRANSPOSE8_STORE(base_, stride_, g_) do { \
    SWAPB(vw0, vw4, 4, 0x0F0F0F0F) SWAPB(vw1, vw5, 4, 0x0F0F0F0F) SWAPB(vw2, vw6, 4, 0x0F0F0F0F) SWAPB(vw3, vw7, 4, 0x0F0F0F0F) \
    SWAPB(vw0, vw2, 2, 0x33333333) SWAPB(vw1, vw3, 2, 0x33333333) SWAPB(vw4, vw6, 2, 0x33333333) SWAPB(vw5, vw7, 2, 0x33333333) \
    SWAPB(vw0, vw1, 1, 0x55555555) SWAPB(vw2, vw3, 1, 0x55555555) SWAPB(vw4, vw5, 1, 0x55555555) SWAPB(vw6, vw7, 1, 0x55555555) \
    KV[(base_) + 0 * (stride_) + (g_)] = vw0; KV[(base_) + 1 * (stride_) + (g_)] = vw1; \
    KV[(base_) + 2 * (stride_) + (g_)] = vw2; KV[(base_) + 3 * (stride_) + (g_)] = vw3; \
    KV[(base_) + 4 * (stride_) + (g_)] = vw4; KV[(base_) + 5 * (stride_) + (g_)] = vw5; \
    KV[(base_) + 6 * (stride_) + (g_)] = vw6; KV[(base_) + 7 * (stride_) + (g_)] = vw7; \
} while (0)

#define POPCNT_I32(x_) ({ const uchar256 _c = v_i32_popcnt_b((x_), SW_COUNT_ONES, (uchar256)0); *(const int64*)&_c; })

#define REDUCE64(h_) do { \
    (h_) = (h_) + MOVDG_ALLI((h_), 1, 2, 3, 0); \
    (h_) = (h_) + MOVDG_ALLI((h_), 2, 3, 0, 1); \
    (h_) = (h_) + v_i32_shuffle_b((h_), P8, 0, 0); \
    (h_) = (h_) + v_i32_shuffle_b((h_), P4, 0, 0); \
    (h_) = (h_) + v_i32_shuffle_b((h_), P2, 0, 0); \
    (h_) = (h_) + v_i32_shuffle_b((h_), P1, 0, 0); \
} while (0)

#define REDUCE64_PAIR(ha_, hb_) do { \
    (ha_) = (ha_) + MOVDG_ALLI((ha_), 1, 2, 3, 0); (hb_) = (hb_) + MOVDG_ALLI((hb_), 1, 2, 3, 0); \
    (ha_) = (ha_) + MOVDG_ALLI((ha_), 2, 3, 0, 1); (hb_) = (hb_) + MOVDG_ALLI((hb_), 2, 3, 0, 1); \
    (ha_) = (ha_) + v_i32_shuffle_b((ha_), P8, 0, 0); (hb_) = (hb_) + v_i32_shuffle_b((hb_), P8, 0, 0); \
    (ha_) = (ha_) + v_i32_shuffle_b((ha_), P4, 0, 0); (hb_) = (hb_) + v_i32_shuffle_b((hb_), P4, 0, 0); \
    (ha_) = (ha_) + v_i32_shuffle_b((ha_), P2, 0, 0); (hb_) = (hb_) + v_i32_shuffle_b((hb_), P2, 0, 0); \
    (ha_) = (ha_) + v_i32_shuffle_b((ha_), P1, 0, 0); (hb_) = (hb_) + v_i32_shuffle_b((hb_), P1, 0, 0); \
} while (0)

#define TSTEP(x_, y_, s_, m_) { const int64 _y = (y_); const int64 _up = v_i32_shl_b(_y & (m_), s_), _dn = v_i32_shr_b(_y, s_) & (m_); \
    const int64 _bt = lane & (s_); x_ = v_i32_sel_eq_i32_b(_bt, 0, (x_ & (m_)) | _up, (x_ & ~(m_)) | _dn); }

#define TRANSPOSE_STORE_1(x_, g_, row_) do { \
    int64 _tx = (x_); \
    TSTEP(_tx, MOVDG_ALLI(_tx, 1, 0, 3, 2), 16, 0x0000FFFF) \
    TSTEP(_tx, v_i32_shuffle_b(_tx, P8, 0, 0), 8, 0x00FF00FF) \
    TSTEP(_tx, v_i32_shuffle_b(_tx, P4, 0, 0), 4, 0x0F0F0F0F) \
    TSTEP(_tx, v_i32_shuffle_b(_tx, P2, 0, 0), 2, 0x33333333) \
    TSTEP(_tx, v_i32_shuffle_b(_tx, P1, 0, 0), 1, 0x55555555) \
    v_i32_st_tnsr((int5){0, (g_), ch, (row_), 0}, bm, _tx); \
} while (0)

static inline int compute_nb(int p, int N_cand, int K, int ch, int chunk_off, int chunk_len, int mode) {
    if (mode == 0) {
        return (p + 1 < N_cand) ? (p + 1) : N_cand;
    } else if (mode == 1) {
        const int base = (chunk_off + ch) * chunk_len;
        const int rem = (p + 1) - base;
        int nb = (rem <= 0) ? 0 : ((rem < chunk_len) ? rem : chunk_len);
        return (nb > N_cand) ? N_cand : nb;
    } else {
        return (p + 1 <= K) ? (p + 1) : N_cand;
    }
}

void main(tensor ukey, tensor cursor, tensor bm, int K, int coff, int chunk_off, int chunk_len, int mode)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 one32 = 1;
    const int N_cand = get_dim_size(ukey, 0);
    const int NG = get_dim_size(bm, 1);
    const int cur = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, cursor)) + coff;
    const int t_end = idx[1] + isz[1];
    int tb_init = 0;

    for (int ch = idx[0]; ch < idx[0] + isz[0]; ++ch) {
        for (int t = idx[1]; t < t_end; ++t) {
            const int nb = compute_nb(cur + t, N_cand, K, ch, chunk_off, chunk_len, mode);

            if (nb <= K) {
                const int64 start = v_i32_shl_b(lane & 31, 6) + (lane & 32);
                for (int g = 0; g < NG; ++g) {
                    const int64 n = v_i32_min_b(v_i32_max_b((int64)(nb - 2048 * g) - start, 0), 32);
                    const int64 x = v_i32_sel_eq_i32_b(n, 32, -1, v_i32_shl_b(one32, n) - 1);
                    v_i32_st_tnsr((int5){0, g, ch, t, 0}, bm, x);
                }
                continue;
            }

            if (!tb_init) {
                TB_MASK5[0] = 0x55555555; TB_MASK5[1] = 0x33333333;
                TB_MASK5[2] = 0x0F0F0F0F; TB_MASK5[3] = 0x00FF00FF; TB_MASK5[4] = 0x0000FFFF;
                tb_init = 1;
            }

            const int ng_act = (nb + 2047) >> 11;

            // =========================================================================
            // PATH 1: 2-row lockstep for ng_act <= 4 (P4096 & P8192)
            // =========================================================================
            if (ng_act <= 4 && t + 1 < t_end) {
                const int nbB = compute_nb(cur + t + 1, N_cand, K, ch, chunk_off, chunk_len, mode);
                const int ngB = (nbB + 2047) >> 11;
                if (nbB > K && ngB <= 4) {
                    const uchar256 lid8 = read_lane_id_1b_b();
                    const uchar256 l16 = (lid8 >> 2) & 15;
                    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
                    const int tb_idx = t + 1;
                    const int ngp = (ng_act > ngB) ? ng_act : ngB;
                    if (ngp <= 2) {
#pragma nounroll
                        for (int v = 0; v < 64; v += 2) {
                            int5 ca = {64 * v, ch, t, 0, 0}, cb = {64 * v, ch, tb_idx, 0, 0};
                            KV[U_A + v + 0] = v_i32_ld_tnsr_b(ca, ukey, SW_L0CS); ca[0] += 64;
                            KV[U_B + v + 0] = v_i32_ld_tnsr_b(cb, ukey, SW_L0CS); cb[0] += 64;
                            KV[U_A + v + 1] = v_i32_ld_tnsr_b(ca, ukey, SW_L0CS);
                            KV[U_B + v + 1] = v_i32_ld_tnsr_b(cb, ukey, SW_L0CS);
                        }
                    }

                    int64 ka0 = UPTO(nb - 1, 0),  ka1 = UPTO(nb - 1, 1);
                    int64 ka2 = (ng_act > 2) ? UPTO(nb - 1, 2) : 0;
                    int64 ka3 = (ng_act > 3) ? UPTO(nb - 1, 3) : 0;
                    int64 kb0 = UPTO(nbB - 1, 0), kb1 = UPTO(nbB - 1, 1);
                    int64 kb2 = (ngB > 2) ? UPTO(nbB - 1, 2) : 0;
                    int64 kb3 = (ngB > 3) ? UPTO(nbB - 1, 3) : 0;
                    int64 wa0 = 0, wa1 = 0, wb0 = 0, wb1 = 0;
                    const int64 z0 = 0;
                    v_i32_st_l_v((unsigned)&KV[WIN_A + 2], z0); v_i32_st_l_v((unsigned)&KV[WIN_A + 3], z0);
                    v_i32_st_l_v((unsigned)&KV[WIN_B + 2], z0); v_i32_st_l_v((unsigned)&KV[WIN_B + 3], z0);
                    int64 kra = K, krb = K;

#pragma nounroll
                    for (int n = 3; n >= 0; --n) {
                        const uchar256 at = (lid8 & 0x3C) + (unsigned char)n;
                        const uchar256 on = at | 0x80;
                        const uchar256 B0 = v_u8_sel_eq_u8_b(lid8 & 3, 0, on, at);
                        const uchar256 B1 = v_u8_sel_eq_u8_b(lid8 & 3, 1, on, at);
                        const uchar256 B2 = v_u8_sel_eq_u8_b(lid8 & 3, 2, on, at);
                        const uchar256 B3 = v_u8_sel_eq_u8_b(lid8 & 3, 3, on, at);

#pragma nounroll
                        for (int ri = 0; ri < 2; ++ri) {
                            const int r_row = (ri == 0) ? t : tb_idx;
                            const int pl_base = (ri == 0) ? PL_A : PL_B;
                            const int u_base = (ri == 0) ? U_A : U_B;
                            if (ngp <= 2) {
#pragma nounroll
                                for (int g = 0; g < 2; ++g) {
                                    BYTES_VLM(u_base + 32 * g, 0, w0) BYTES_VLM(u_base + 32 * g, 1, w1)
                                    BYTES_VLM(u_base + 32 * g, 2, w2) BYTES_VLM(u_base + 32 * g, 3, w3)
                                    BYTES_VLM(u_base + 32 * g, 4, w4) BYTES_VLM(u_base + 32 * g, 5, w5)
                                    BYTES_VLM(u_base + 32 * g, 6, w6) BYTES_VLM(u_base + 32 * g, 7, w7)
                                    TRANSPOSE8_STORE(pl_base, 4, g);
                                }
                            } else {
#pragma nounroll
                                for (int g = 0; g < ngp; ++g) {
                                    const int g0 = 2048 * g;
                                    BYTES_TNSR(r_row, g0, 0, w0, SW_L0CS) BYTES_TNSR(r_row, g0, 1, w1, SW_L0CS)
                                    BYTES_TNSR(r_row, g0, 2, w2, SW_L0CS) BYTES_TNSR(r_row, g0, 3, w3, SW_L0CS)
                                    BYTES_TNSR(r_row, g0, 4, w4, SW_L0CS) BYTES_TNSR(r_row, g0, 5, w5, SW_L0CS)
                                    BYTES_TNSR(r_row, g0, 6, w6, SW_L0CS) BYTES_TNSR(r_row, g0, 7, w7, SW_L0CS)
                                    TRANSPOSE8_STORE(pl_base, 4, g);
                                }
                            }
                        }

                        if (ngp <= 2) {
#pragma nounroll
                            for (int b = 7; b >= 0; --b) {
                                const int ab = 4 * b;
                                const int64 xa0 = ka0 & KV[PL_A + ab + 0], xb0 = kb0 & KV[PL_B + ab + 0];
                                const int64 xa1 = ka1 & KV[PL_A + ab + 1], xb1 = kb1 & KV[PL_B + ab + 1];
                                int64 ha = POPCNT_I32(xa0) + POPCNT_I32(xa1);
                                int64 hb = POPCNT_I32(xb0) + POPCNT_I32(xb1);
                                REDUCE64_PAIR(ha, hb);
                                const int64 inva = v_i32_sel_geq_i32_b(ha, kra, 0, -1);
                                const int64 invb = v_i32_sel_geq_i32_b(hb, krb, 0, -1);
                                wa0 = wa0 | (xa0 & inva); wb0 = wb0 | (xb0 & invb);
                                wa1 = wa1 | (xa1 & inva); wb1 = wb1 | (xb1 & invb);
                                ka0 = v_i32_sel_geq_i32_b(ha, kra, xa0, ka0 ^ xa0);
                                kb0 = v_i32_sel_geq_i32_b(hb, krb, xb0, kb0 ^ xb0);
                                ka1 = v_i32_sel_geq_i32_b(ha, kra, xa1, ka1 ^ xa1);
                                kb1 = v_i32_sel_geq_i32_b(hb, krb, xb1, kb1 ^ xb1);
                                kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                                krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                            }
                        } else {
#pragma nounroll
                            for (int b = 7; b >= 0; --b) {
                                const int ab = 4 * b;
                                const int64 xa0 = ka0 & KV[PL_A + ab + 0], xb0 = kb0 & KV[PL_B + ab + 0];
                                const int64 xa1 = ka1 & KV[PL_A + ab + 1], xb1 = kb1 & KV[PL_B + ab + 1];
                                const int64 xa2 = ka2 & KV[PL_A + ab + 2], xb2 = kb2 & KV[PL_B + ab + 2];
                                const int64 xa3 = ka3 & KV[PL_A + ab + 3], xb3 = kb3 & KV[PL_B + ab + 3];
                                int64 ha = (POPCNT_I32(xa0) + POPCNT_I32(xa1)) + (POPCNT_I32(xa2) + POPCNT_I32(xa3));
                                int64 hb = (POPCNT_I32(xb0) + POPCNT_I32(xb1)) + (POPCNT_I32(xb2) + POPCNT_I32(xb3));
                                REDUCE64_PAIR(ha, hb);
                                const int64 inva = v_i32_sel_geq_i32_b(ha, kra, 0, -1);
                                const int64 invb = v_i32_sel_geq_i32_b(hb, krb, 0, -1);
                                wa0 = wa0 | (xa0 & inva); wb0 = wb0 | (xb0 & invb);
                                wa1 = wa1 | (xa1 & inva); wb1 = wb1 | (xb1 & invb);
                                KV[WIN_A + 2] = KV[WIN_A + 2] | (xa2 & inva); KV[WIN_B + 2] = KV[WIN_B + 2] | (xb2 & invb);
                                KV[WIN_A + 3] = KV[WIN_A + 3] | (xa3 & inva); KV[WIN_B + 3] = KV[WIN_B + 3] | (xb3 & invb);
                                ka0 = v_i32_sel_geq_i32_b(ha, kra, xa0, ka0 ^ xa0); kb0 = v_i32_sel_geq_i32_b(hb, krb, xb0, kb0 ^ xb0);
                                ka1 = v_i32_sel_geq_i32_b(ha, kra, xa1, ka1 ^ xa1); kb1 = v_i32_sel_geq_i32_b(hb, krb, xb1, kb1 ^ xb1);
                                ka2 = v_i32_sel_geq_i32_b(ha, kra, xa2, ka2 ^ xa2); kb2 = v_i32_sel_geq_i32_b(hb, krb, xb2, kb2 ^ xb2);
                                ka3 = v_i32_sel_geq_i32_b(ha, kra, xa3, ka3 ^ xa3); kb3 = v_i32_sel_geq_i32_b(hb, krb, xb3, kb3 ^ xb3);
                                kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                                krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                            }
                        }
                    }

                    int64 ata = 0, atb = 0;
                    int64 ca0 = ka0, ca1 = ka1, cb0 = kb0, cb1 = kb1;
                    if (ngp > 2) {
                        int64 ha = POPCNT_I32(ka0) + POPCNT_I32(ka1);
                        int64 hb = POPCNT_I32(kb0) + POPCNT_I32(kb1);
                        REDUCE64_PAIR(ha, hb);
                        const int64 ga = v_i32_sel_geq_i32_b(ha, kra, -1, 0);
                        const int64 gb = v_i32_sel_geq_i32_b(hb, krb, -1, 0);
                        ata = v_i32_sel_geq_i32_b(ha, kra, 0, 4096);
                        atb = v_i32_sel_geq_i32_b(hb, krb, 0, 4096);
                        ca0 = v_i32_sel_eq_i32_b(ga, -1, ka0, ka2); ca1 = v_i32_sel_eq_i32_b(ga, -1, ka1, ka3);
                        cb0 = v_i32_sel_eq_i32_b(gb, -1, kb0, kb2); cb1 = v_i32_sel_eq_i32_b(gb, -1, kb1, kb3);
                        kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                        krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                    }
                    int64 ca, cb;
                    {
                        int64 ha = POPCNT_I32(ca0), hb = POPCNT_I32(cb0);
                        REDUCE64_PAIR(ha, hb);
                        ata = v_i32_sel_geq_i32_b(ha, kra, ata, ata | 2048);
                        atb = v_i32_sel_geq_i32_b(hb, krb, atb, atb | 2048);
                        ca  = v_i32_sel_geq_i32_b(ha, kra, ca0, ca1);
                        cb  = v_i32_sel_geq_i32_b(hb, krb, cb0, cb1);
                        kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                        krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                    }
#pragma nounroll
                    for (int b = 4; b >= 0; --b) {
                        const int zm = TB_MASK5[b];
                        const int64 xa = ca & zm, xb = cb & zm;
                        int64 ha = POPCNT_I32(xa), hb = POPCNT_I32(xb);
                        REDUCE64_PAIR(ha, hb);
                        const int bit = 1 << (b + 6);
                        ata = v_i32_sel_geq_i32_b(ha, kra, ata, ata | bit);
                        atb = v_i32_sel_geq_i32_b(hb, krb, atb, atb | bit);
                        ca  = v_i32_sel_geq_i32_b(ha, kra, xa, ca ^ xa);
                        cb  = v_i32_sel_geq_i32_b(hb, krb, xb, cb ^ xb);
                        kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                        krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                    }
#pragma nounroll
                    for (int b = 5; b >= 0; --b) {
                        const int64 z = v_i32_sel_eq_i32_b(lane & (1 << b), 0, -1, 0);
                        const int64 xa = ca & z, xb = cb & z;
                        int64 ha = POPCNT_I32(xa), hb = POPCNT_I32(xb);
                        REDUCE64_PAIR(ha, hb);
                        ata = v_i32_sel_geq_i32_b(ha, kra, ata, ata | (1 << b));
                        atb = v_i32_sel_geq_i32_b(hb, krb, atb, atb | (1 << b));
                        ca  = v_i32_sel_geq_i32_b(ha, kra, xa, ca ^ xa);
                        cb  = v_i32_sel_geq_i32_b(hb, krb, xb, cb ^ xb);
                        kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                        krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                    }

                    KV[WIN_A + 0] = wa0; KV[WIN_A + 1] = wa1;
                    KV[WIN_B + 0] = wb0; KV[WIN_B + 1] = wb1;
                    KV[CAND_A + 0] = ka0; KV[CAND_A + 1] = ka1; KV[CAND_A + 2] = ka2; KV[CAND_A + 3] = ka3;
                    KV[CAND_B + 0] = kb0; KV[CAND_B + 1] = kb1; KV[CAND_B + 2] = kb2; KV[CAND_B + 3] = kb3;
#pragma nounroll
                    for (int ri = 0; ri < 2; ++ri) {
                        const int r_row = (ri == 0) ? t : tb_idx;
                        const int wb = (ri == 0) ? WIN_A : WIN_B;
                        const int cb_off = (ri == 0) ? CAND_A : CAND_B;
                        const int64 atv = (ri == 0) ? ata : atb;
#pragma nounroll
                        for (int g = 0; g < ngp; ++g) {
                            TRANSPOSE_STORE_1(KV[wb + g] | (KV[cb_off + g] & UPTO(atv, g)), g, r_row);
                        }
                        for (int g = ngp; g < NG; ++g) {
                            v_i32_st_tnsr((int5){0, g, ch, r_row, 0}, bm, z0);
                        }
                    }
                    ++t;
                    continue;
                }
            }

            // =========================================================================
            // SINGLE-ROW PATHS (PATH 2: ng_act <= 4; PATH 3: 5 <= ng_act <= 32)
            // Share zero-branch 11-bit intra-group tie-break + zero-tail!
            // =========================================================================
            const uchar256 lid8 = read_lane_id_1b_b();
            const uchar256 l16 = (lid8 >> 2) & 15;
            const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
            const int64 SIGN = (int)0x80000000u;
            const int64 last = nb - 1;
            int64 kr = K, at = 0, ties = 0, tau_s = 0;

            if (ng_act <= 4) {
                const int n_vec = ng_act << 5;
#pragma nounroll
                for (int v = 0; v < n_vec; v += 2) {
                    int5 ca = {64 * v, ch, t, 0, 0};
                    KV[U_A + v + 0] = v_i32_ld_tnsr_b(ca, ukey, SW_L0CS); ca[0] += 64;
                    KV[U_A + v + 1] = v_i32_ld_tnsr_b(ca, ukey, SW_L0CS);
                }
                int64 k0 = UPTO(last, 0), k1 = UPTO(last, 1);
                int64 k2 = (ng_act > 2) ? UPTO(last, 2) : 0;
                int64 k3 = (ng_act > 3) ? UPTO(last, 3) : 0;
                int64 w0 = 0, w1 = 0, w2 = 0, w3 = 0;

#pragma nounroll
                for (int n = 3; n >= 0; --n) {
                    const uchar256 atb = (lid8 & 0x3C) + (unsigned char)n;
                    const uchar256 on = atb | 0x80;
                    const uchar256 B0 = v_u8_sel_eq_u8_b(lid8 & 3, 0, on, atb);
                    const uchar256 B1 = v_u8_sel_eq_u8_b(lid8 & 3, 1, on, atb);
                    const uchar256 B2 = v_u8_sel_eq_u8_b(lid8 & 3, 2, on, atb);
                    const uchar256 B3 = v_u8_sel_eq_u8_b(lid8 & 3, 3, on, atb);
#pragma nounroll
                    for (int g = 0; g < ng_act; ++g) {
                        BYTES_VLM(U_A + 32 * g, 0, w0) BYTES_VLM(U_A + 32 * g, 1, w1)
                        BYTES_VLM(U_A + 32 * g, 2, w2) BYTES_VLM(U_A + 32 * g, 3, w3)
                        BYTES_VLM(U_A + 32 * g, 4, w4) BYTES_VLM(U_A + 32 * g, 5, w5)
                        BYTES_VLM(U_A + 32 * g, 6, w6) BYTES_VLM(U_A + 32 * g, 7, w7)
                        TRANSPOSE8_STORE(PL_A, 4, g);
                    }
                    if (ng_act <= 2) {
#pragma nounroll
                        for (int b = 7; b >= 0; --b) {
                            const int ab = 4 * b;
                            const int64 x0 = k0 & KV[PL_A + ab + 0];
                            const int64 x1 = k1 & KV[PL_A + ab + 1];
                            int64 h = POPCNT_I32(x0) + POPCNT_I32(x1);
                            REDUCE64(h);
                            const int64 inv = v_i32_sel_geq_i32_b(h, kr, 0, -1);
                            w0 = w0 | (x0 & inv); w1 = w1 | (x1 & inv);
                            k0 = v_i32_sel_geq_i32_b(h, kr, x0, k0 ^ x0);
                            k1 = v_i32_sel_geq_i32_b(h, kr, x1, k1 ^ x1);
                            kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                        }
                    } else {
#pragma nounroll
                        for (int b = 7; b >= 0; --b) {
                            const int ab = 4 * b;
                            const int64 x0 = k0 & KV[PL_A + ab + 0];
                            const int64 x1 = k1 & KV[PL_A + ab + 1];
                            const int64 x2 = k2 & KV[PL_A + ab + 2];
                            const int64 x3 = k3 & KV[PL_A + ab + 3];
                            int64 h = (POPCNT_I32(x0) + POPCNT_I32(x1)) + (POPCNT_I32(x2) + POPCNT_I32(x3));
                            REDUCE64(h);
                            const int64 inv = v_i32_sel_geq_i32_b(h, kr, 0, -1);
                            w0 = w0 | (x0 & inv); w1 = w1 | (x1 & inv);
                            w2 = w2 | (x2 & inv); w3 = w3 | (x3 & inv);
                            k0 = v_i32_sel_geq_i32_b(h, kr, x0, k0 ^ x0);
                            k1 = v_i32_sel_geq_i32_b(h, kr, x1, k1 ^ x1);
                            k2 = v_i32_sel_geq_i32_b(h, kr, x2, k2 ^ x2);
                            k3 = v_i32_sel_geq_i32_b(h, kr, x3, k3 ^ x3);
                            kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                        }
                    }
                }
                int64 c0 = k0, c1 = k1;
                if (ng_act > 2) {
                    int64 h = POPCNT_I32(k0) + POPCNT_I32(k1);
                    REDUCE64(h);
                    const int64 go = v_i32_sel_geq_i32_b(h, kr, -1, 0);
                    at = v_i32_sel_geq_i32_b(h, kr, 0, 4096);
                    c0 = v_i32_sel_eq_i32_b(go, -1, k0, k2);
                    c1 = v_i32_sel_eq_i32_b(go, -1, k1, k3);
                    kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                }
                {
                    int64 h = POPCNT_I32(c0);
                    REDUCE64(h);
                    at = v_i32_sel_geq_i32_b(h, kr, at, at | 2048);
                    ties = v_i32_sel_geq_i32_b(h, kr, c0, c1);
                    kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                }
                KV[WIN_A + 0] = w0; KV[WIN_A + 1] = w1; KV[WIN_A + 2] = w2; KV[WIN_A + 3] = w3;
                KV[CAND_A + 0] = k0; KV[CAND_A + 1] = k1; KV[CAND_A + 2] = k2; KV[CAND_A + 3] = k3;
            } else {
                const int ng = (ng_act + 3) & ~3;
                int64 tb = 0;
                for (int g = 0; g < ng_act; ++g) v_i32_st_l_v((unsigned)&KV[CAND_G + g], UPTO(last, g));
                for (int g = ng_act; g < ng; ++g) v_i32_st_l_v((unsigned)&KV[CAND_G + g], (int64)0);

#pragma nounroll
                for (int n = 3; n >= 0; --n) {
                    const uchar256 atb = (lid8 & 0x3C) + (unsigned char)n;
                    const uchar256 on = atb | 0x80;
                    const uchar256 B0 = v_u8_sel_eq_u8_b(lid8 & 3, 0, on, atb);
                    const uchar256 B1 = v_u8_sel_eq_u8_b(lid8 & 3, 1, on, atb);
                    const uchar256 B2 = v_u8_sel_eq_u8_b(lid8 & 3, 2, on, atb);
                    const uchar256 B3 = v_u8_sel_eq_u8_b(lid8 & 3, 3, on, atb);
#pragma nounroll
                    for (int g = 0; g < ng_act; ++g) {
                        const int g0 = 2048 * g;
                        BYTES_TNSR(t, g0, 0, w0, SW_L0CS) BYTES_TNSR(t, g0, 1, w1, SW_L0CS)
                        BYTES_TNSR(t, g0, 2, w2, SW_L0CS) BYTES_TNSR(t, g0, 3, w3, SW_L0CS)
                        BYTES_TNSR(t, g0, 4, w4, SW_L0CS) BYTES_TNSR(t, g0, 5, w5, SW_L0CS)
                        BYTES_TNSR(t, g0, 6, w6, SW_L0CS) BYTES_TNSR(t, g0, 7, w7, SW_L0CS)
                        TRANSPOSE8_STORE(0, 32, g);
                    }
                    int64 inv = 0;
                    int at_prev = CAND_G;
#pragma nounroll
                    for (int b = 7; b >= 0; --b) {
                        const int at_b = 32 * b;
                        int64 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        for (int g = 0; g < ng; g += 4) {
                            const int64 k0 = KV[CAND_G + g + 0] & (KV[at_prev + g + 0] ^ inv);
                            const int64 k1 = KV[CAND_G + g + 1] & (KV[at_prev + g + 1] ^ inv);
                            const int64 k2 = KV[CAND_G + g + 2] & (KV[at_prev + g + 2] ^ inv);
                            const int64 k3 = KV[CAND_G + g + 3] & (KV[at_prev + g + 3] ^ inv);
                            const int64 x0 = k0 & KV[at_b + g + 0];
                            const int64 x1 = k1 & KV[at_b + g + 1];
                            const int64 x2 = k2 & KV[at_b + g + 2];
                            const int64 x3 = k3 & KV[at_b + g + 3];
                            KV[CAND_G + g + 0] = k0; KV[CAND_G + g + 1] = k1;
                            KV[CAND_G + g + 2] = k2; KV[CAND_G + g + 3] = k3;
                            c0 += POPCNT_I32(x0); c1 += POPCNT_I32(x1);
                            c2 += POPCNT_I32(x2); c3 += POPCNT_I32(x3);
                        }
                        int64 h = (c0 + c1) + (c2 + c3);
                        REDUCE64(h);
                        const int64 bit = tb | (int)(1u << (8 * n + b));
                        inv = v_i32_sel_geq_i32_b(h, kr, 0, -1);
                        tb = v_i32_sel_geq_i32_b(h, kr, bit, tb);
                        kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                        at_prev = at_b;
                    }
                    for (int g = 0; g < ng; g += 2) {
                        const int64 k0 = KV[CAND_G + g + 0] & (KV[at_prev + g + 0] ^ inv);
                        const int64 k1 = KV[CAND_G + g + 1] & (KV[at_prev + g + 1] ^ inv);
                        KV[CAND_G + g + 0] = k0; KV[g + 0] = k0;
                        KV[CAND_G + g + 1] = k1; KV[g + 1] = k1;
                    }
                }
                tau_s = tb ^ SIGN;
                int groups = 8;
                while (groups < ng_act) groups *= 2;
                for (int g = ng_act; g < groups; ++g) v_i32_st_l_v((unsigned)&KV[g], (int64)0);
#pragma nounroll
                for (int width = groups >> 1; width > 0; width >>= 1) {
                    int64 c0 = 0;
#pragma nounroll
                    for (int g = 0; g < width; ++g) c0 += POPCNT_I32(KV[g]);
                    int64 h = c0;
                    REDUCE64(h);
                    at = v_i32_sel_geq_i32_b(h, kr, at, at + 2048 * width);
#pragma nounroll
                    for (int g = 0; g < width; ++g) {
                        KV[g] = v_i32_sel_geq_i32_b(h, kr, KV[g], KV[g + width]);
                    }
                    kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                }
                ties = KV[0];
            }

            // Shared zero-branch 2-stage 11-bit intra-group tie-break
#pragma nounroll
            for (int b = 4; b >= 0; --b) {
                const int64 low = ties & TB_MASK5[b];
                int64 h = POPCNT_I32(low);
                REDUCE64(h);
                at = v_i32_sel_geq_i32_b(h, kr, at, at | (1 << (b + 6)));
                ties = v_i32_sel_geq_i32_b(h, kr, low, ties ^ low);
                kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
            }
#pragma nounroll
            for (int b = 5; b >= 0; --b) {
                const int64 z = v_i32_sel_eq_i32_b(lane & (1 << b), 0, -1, 0);
                const int64 low = ties & z;
                int64 h = POPCNT_I32(low);
                REDUCE64(h);
                at = v_i32_sel_geq_i32_b(h, kr, at, at | (1 << b));
                ties = v_i32_sel_geq_i32_b(h, kr, low, ties ^ low);
                kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
            }
            const int64 upto = at;

            if (ng_act <= 4) {
#pragma nounroll
                for (int g = 0; g < ng_act; ++g) {
                    KV[g] = KV[WIN_A + g] | (KV[CAND_A + g] & UPTO(upto, g));
                }
            } else {
#pragma nounroll
                for (int g = 0; g < ng_act; ++g) {
                    const int g0 = 2048 * g;
                    int64 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
#pragma unroll 2
                    for (int j = 0; j < 32; j += 4) {
                        int5 c = {g0 + 64 * j, ch, t, 0, 0};
                        const int64 u0 = v_i32_ld_tnsr_b(c, ukey, SW_L0CS) ^ SIGN; c[0] += 64;
                        const int64 u1 = v_i32_ld_tnsr_b(c, ukey, SW_L0CS) ^ SIGN; c[0] += 64;
                        const int64 u2 = v_i32_ld_tnsr_b(c, ukey, SW_L0CS) ^ SIGN; c[0] += 64;
                        const int64 u3 = v_i32_ld_tnsr_b(c, ukey, SW_L0CS) ^ SIGN;
                        p0 = p0 | v_i32_sel_grt_i32_b(u0, tau_s, (int)(1u << j), 0);
                        p1 = p1 | v_i32_sel_grt_i32_b(u1, tau_s, (int)(2u << j), 0);
                        p2 = p2 | v_i32_sel_grt_i32_b(u2, tau_s, (int)(4u << j), 0);
                        p3 = p3 | v_i32_sel_grt_i32_b(u3, tau_s, (int)(8u << j), 0);
                    }
                    KV[g] = (((p0 | p1) | (p2 | p3)) | (KV[CAND_G + g] & UPTO(upto, g))) & UPTO(last, g);
                }
            }
#pragma nounroll
            for (int g = 0; g < ng_act; ++g) {
                TRANSPOSE_STORE_1(KV[g], g, t);
            }
            const int64 z0 = 0;
            for (int g = ng_act; g < NG; ++g) {
                v_i32_st_tnsr((int5){0, g, ch, t, 0}, bm, z0);
            }
        }
    }
}
