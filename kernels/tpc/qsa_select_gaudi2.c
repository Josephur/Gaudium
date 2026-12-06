// gaudium_qsa_select: exact top-K block selection of each query row -> the softmax's mask words.
//  in0 iss f32 {NB, T}: block scores of gaudium_qsa_score   in1 cursor int32 {1}   in2 cursor_big int32 {1} (mode 1; mode 0: unread)
//  out0 qsel int32 {64, NW, T}: word (lane l, w, t) bit k = 1 iff position 2048 w + 64 k + l is in row t's tail or in a selected block
//  Row t: p = cursor + coff + t. mode 0: nb = (p + 1) / 4 blocks, K = nblk; dense rows (nb <= K) are skipped (the softmax does not read
//  them). mode 1 (FRESH): nb = cursor_big / 4, K = nblk - ((p + 1) / 4 - nb); dense rows get all-ones words, K <= 0 selects no block.
//  Order: |s| descending, then block index ascending (the lower block wins a tie). The sort key (|s| bits, nb - 1 - b) is unique, so the
//  K-th largest key is a sharp threshold. It is found by radix bisection in three levels, branch-free (the TPC has no vector -> scalar
//  path, so the search state lives in vectors with every lane equal):
//    L1: k1 = (|s| >> 15) - 32768 as int16 in VLM (one iss pass), 16 steps of count(k1 >= mid) -> bucket k1 = kap1, cab1 = count above it
//    L2: VLM rewritten with k2 = |s| & 0x7FFF for the bucket's members (others -1), 15 steps with K - cab1 -> tau = exact f32 bits
//    L3: VLM rewritten with the TIE BITMAP (one bit per block: |s| == tau; 2048 blocks per VLM vector, lane l bit j = block
//        2048 g + 64 j + l), ceil(log2 nb) steps of count(tie and nb - 1 - b >= mid) -> kap3: a popcount of each vector under the
//        lane mask of the blocks <= nb - 1 - mid. The index is compared at full width, so nb is bounded by the bitmap only:
//        NVV * 2048 = 622592 blocks (2490368 positions); the glue refuses a larger NB.
//  selected(b) = |s| > tau  or  (|s| == tau and nb - 1 - b >= kap3);  b >= nb (the tail, or beyond the row) is set.
//  L1 / L2: VLM holds the keys of the first NVV * 128 blocks (38912 = context 155648). Blocks beyond are counted straight from iss, two
//  operations per 64 blocks and no key: k1 >= mid is |s| bits >= (mid + 32768) << 15, and a k2 count is the count of
//  |s| bits >= (bucket << 15) + mid less the count above the bucket (taken once per row). The score is a sum of relu terms, so its
//  sign bit is set on a zero only (never counted: every threshold is >= 1) and the raw bits compare as the |s| bits do.
//  The VLM count loop runs 4 VLM vectors per iteration into 4 int16 accumulators (VPU-bound: 2 ops per 128 keys per bisection step).
//  Counts are summed in int16 lanes (<= NVV per lane) / int32 lanes and reduced in f32 (exact below 2^24).
//  scalars: coff, mode, nblk.   Index space {T}: one row per point (rows spread over the TPCs).
//  -DBITMAP build (gathered sparse core): + out1 qbm int32 {64, NBW, T}, the row's SELECTED BLOCKS
//  (tail and blocks >= nb excluded) as a block bitmap a scalar loop can scan in ascending block order: for the 2048-block group s,
//  lane i (0..31) of vector {., s, t} holds blocks 2048 s + 64 i + k (bit k, k < 32) and lane 32 + i blocks 2048 s + 64 i + 32 + k.
//  Written for the computed rows only (mode 0 rows with nb > K), vectors s < ceil(nwr * 512 / 2048); qsel is unchanged.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define MOVDG_ALLI(a, s0, s1, s2, s3) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define NVV 304
// The 4 count chains are deliberately NOT isomorphic (two count up, two count down, two compare with geq, two with less): written
// alike, the compiler re-rolled them into one loop with one latency-bound accumulator chain (~8 cycles per VLM vector instead of 2).
__local__ short128 KV[NVV];

#define UBITS(s_) ({ float64 _s = (s_); int64 _u = *(int64*)&_s; _u & 0x7FFFFFFF; })
// level keys of 64 blocks bb with |s| bits u (int64 lanes)
#define K1(u_, bb_) v_i32_sel_less_i32_b((bb_), nb, (((u_) >> 15) - 32768), -32768)
#define K2(u_, bb_) v_i32_sel_less_i32_b((bb_), nb, v_i32_sel_eq_i32_b((((u_) >> 15) - 32768), kap1, ((u_) & 0x7FFF), -1), -1)
// (re)write the VLM keys of level KEYF for blocks [0, nvv * 128)
#define FILL(KEYF) for (int v = 0; v < nvv; v += 2) { \
        int5 _c = {128 * v, t, 0, 0, 0}; int64 _u0 = UBITS(v_f32_ld_tnsr_b(_c, iss)); _c[0] += 64; int64 _u1 = UBITS(v_f32_ld_tnsr_b(_c, iss)); \
        _c[0] += 64; int64 _u2 = UBITS(v_f32_ld_tnsr_b(_c, iss)); _c[0] += 64; int64 _u3 = UBITS(v_f32_ld_tnsr_b(_c, iss)); \
        int64 _b0 = lane + 128 * v; int128 _kk, _kl; _kk.v1 = KEYF(_u0, _b0); _kk.v2 = KEYF(_u1, _b0 + 64); _kl.v1 = KEYF(_u2, _b0 + 128); _kl.v2 = KEYF(_u3, _b0 + 192); \
        KV[v] = v_convert_i32_to_i16_all_b(_kk, 0); KV[v + 1] = v_convert_i32_to_i16_all_b(_kl, 0); }
// blocks [nbv, nb) (beyond the VLM keys) whose raw score bits are >= X (int64, every lane equal, X >= 1): per-lane counts as f32.
// Four independent accumulators (an add chain is latency-bound); the last vector, when nb is not a multiple of 64, under its lane mask.
#define TCOUNT(X_) ({ const int64 _x = (X_); int64 _t0 = 0, _t1 = 0, _t2 = 0, _t3 = 0; int _b = nbv; \
        for (; _b + 256 <= nbf; _b += 256) { int5 _c = {_b, t, 0, 0, 0}; float64 _s0 = v_f32_ld_tnsr_b(_c, iss); _c[0] = _b + 64; float64 _s1 = v_f32_ld_tnsr_b(_c, iss); \
            _c[0] = _b + 128; float64 _s2 = v_f32_ld_tnsr_b(_c, iss); _c[0] = _b + 192; float64 _s3 = v_f32_ld_tnsr_b(_c, iss); \
            _t0 = _t0 + v_i32_sel_geq_i32_b(*(int64*)&_s0, _x, 1, 0); _t1 = _t1 + v_i32_sel_geq_i32_b(*(int64*)&_s1, _x, 1, 0); \
            _t2 = _t2 + v_i32_sel_geq_i32_b(*(int64*)&_s2, _x, 1, 0); _t3 = _t3 + v_i32_sel_geq_i32_b(*(int64*)&_s3, _x, 1, 0); } \
        for (; _b < nbf; _b += 64) { int5 _c = {_b, t, 0, 0, 0}; float64 _s0 = v_f32_ld_tnsr_b(_c, iss); _t0 = _t0 + v_i32_sel_geq_i32_b(*(int64*)&_s0, _x, 1, 0); } \
        if (nbf < nb) { int5 _c = {nbf, t, 0, 0, 0}; float64 _s0 = v_f32_ld_tnsr_b(_c, iss); \
            _t1 = _t1 + v_i32_sel_less_i32_b(lane + nbf, nb, v_i32_sel_geq_i32_b(*(int64*)&_s0, _x, 1, 0), 0); } \
        v_convert_i32_to_f32_b((_t0 + _t1) + (_t2 + _t3), 0); })
// count of keys >= thr (thr: int64, every lane equal): the VLM keys, plus the blocks [nbv, nb) at the raw score threshold TX_;
// result f32, every lane equal
#define COUNT(thr_, TX_) ({ int64 _thr = (thr_); int128 _tt; _tt.v1 = _thr; _tt.v2 = _thr; short128 _th = v_convert_i32_to_i16_all_b(_tt, 0); \
        short128 _a0 = 0, _a1 = 0, _a2 = 0, _a3 = 0; \
        for (int v = 0; v < nvv; v += 4) { \
            short128 _k0 = KV[v], _k1 = KV[v + 1], _k2 = KV[v + 2], _k3 = KV[v + 3]; \
            _a0 = v_i16_add_b(_a0, v_i16_sel_geq_i16_b(_k0, _th, one16, zero16), 0, _a0, 1, 0); \
            _a1 = v_i16_sub_b(_a1, v_i16_sel_geq_i16_b(_k1, _th, one16, zero16), 0, _a1, 1, 0); \
            _a2 = v_i16_add_b(_a2, v_i16_sel_less_i16_b(_k2, _th, zero16, one16), 0, _a2, 1, 0); \
            _a3 = v_i16_sub_b(_a3, v_i16_sel_less_i16_b(_k3, _th, zero16, one16), 0, _a3, 1, 0); } \
        float128 _f = v_convert_i16_to_f32_all_b(v_i16_sub_b(v_i16_add_b(_a0, _a2, 0, _a0, 1, 0), v_i16_add_b(_a1, _a3, 0, _a1, 1, 0), 0, _a0, 1, 0), 0); float64 _cf = _f.v1 + _f.v2; \
        if (nb > nbv) _cf = _cf + TCOUNT(TX_); \
        REDUCE64(_cf, P8, P4, P2, P1); })
// raw score thresholds of the level keys: k1 >= m, and k2 >= m inside the bucket whose first score bits are base2
#define TX1(m_) (((m_) + 32768) << 15)
#define TX2(m_) (base2 + (m_))
// NIT bisection steps on [lo, hi] for the largest key value kap with count(key >= kap) >= kreq; cab = count(key > kap).
// toff: what COUNT counts beyond the level's keys at every threshold (the blocks [nbv, nb) above the bucket, level 2).
#define BISECT(TXF, LO_, HI_, NIT_, kreq_, toff_, kap_, cab_) { int64 _lo = (LO_), _hi = (HI_); const float64 _to = (toff_); float64 _cab = _to; const float64 _kr = (kreq_) + _to; \
        for (int it = 0; it < (NIT_); ++it) { int64 _mid = _lo + ((_hi - _lo + 1) >> 1); float64 _cnt = COUNT(_mid, TXF(_mid)); \
            _lo = v_i32_sel_geq_f32_b(_cnt, _kr, _mid, _lo); _hi = v_i32_sel_geq_f32_b(_cnt, _kr, _hi, _mid - 1); _cab = v_f32_sel_geq_f32_b(_cnt, _kr, _cab, _cnt); } \
        kap_ = _lo; cab_ = _cab - _to; }
// ties (|s| == tau) at blocks <= B (int64, every lane equal), over the tie bitmap in VLM; result f32, every lane equal.
// Lane l of group g holds blocks 2048 g + 64 j + l (bit j): those <= B are its lowest clamp((B + 64 - l - 2048 g) >> 6, 0, 32) bits.
#define TIECNT(B_) ({ const int64 _bl = (B_) + lane64; int64 _ac = 0; \
        for (int g = 0; g < ng; ++g) { short128 _ps = KV[g]; const int64 _pg = *(int64*)&_ps; \
            const int64 _n = v_i32_min_b(v_i32_max_b(_bl - 2048 * g, 0), 2048) >> 6; \
            const int64 _m = v_i32_sel_eq_i32_b(_n, 32, -1, v_i32_shl_b(one32, _n) - 1); \
            int64 _q = _pg & _m; uchar256 _pc = v_i32_popcnt_b(_q, SW_COUNT_ONES); _ac = _ac + ((*(int64*)&_pc) & 0xFF); } \
        REDUCE64(v_convert_i32_to_f32_b(_ac, 0), P8, P4, P2, P1); })

// Output pass, vector i_ of selection word w: the selection bit of each of its 64 blocks (sv_: above tau, or in the tie at an index
// the tie bisection kept; a block past nb counts as selected in the mask) and its part of the word (a_).
#define OSEL(i_, sv_, a_) \
    const int b0##i_ = 512 * w + 64 * i_; int5 c##i_ = {b0##i_, t, 0, 0, 0}; const int64 u##i_ = UBITS(v_f32_ld_tnsr_b(c##i_, iss)); const int64 bb##i_ = lane + b0##i_; \
    const int64 sv_ = v_i32_sel_eq_i32_b(u##i_, tau, v_i32_sel_geq_i32_b((nb - 1) - bb##i_, kap3, 1, 0), v_i32_sel_grt_i32_b(u##i_, tau, 1, 0)); \
    const int64 a_ = v_i32_shl_b(v_i32_sel_less_i32_b(bb##i_, nb, sv_, 1), lsh + 4 * i_);
// Its block bitmap word (32 blocks a word: OR over the lanes of each half, dual groups 0+1 and 2+3), kept in lanes (8w + i_) & 31 (m_).
#define OBMP(i_, sv_, m_) \
    int64 x##i_ = v_i32_shl_b(v_i32_sel_less_i32_b(bb##i_, nb, sv_, 0), l31); \
    x##i_ = x##i_ | MOVDG_ALLI(x##i_, 1, 0, 3, 2); \
    x##i_ = x##i_ | v_i32_shuffle_b(x##i_, P8, 0, x##i_); x##i_ = x##i_ | v_i32_shuffle_b(x##i_, P4, 0, x##i_); \
    x##i_ = x##i_ | v_i32_shuffle_b(x##i_, P2, 0, x##i_); x##i_ = x##i_ | v_i32_shuffle_b(x##i_, P1, 0, x##i_); \
    const int64 m_ = v_i32_sel_eq_i32_b(l31, (8 * w + i_) & 31, x##i_, 0);

#ifdef BITMAP
void main(tensor iss, tensor cursor, tensor cursor_big, tensor qsel, tensor qbm, int coff, int mode, int nblk)
#else
void main(tensor iss, tensor cursor, tensor cursor_big, tensor qsel, int coff, int mode, int nblk)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    // word assembly: block lane m = 16k + q contributes bit 4i + k (k = m / 16) of word q; lane l of the stored word takes word l / 4,
    // i.e. element 4d + e / 4 of its dual group (d = l / 16, e = l % 16) once every dual group holds the OR over k
    const uchar256 e8 = (lid8 >> 2) & 15, d8 = (lid8 >> 6) & 3, q8 = (d8 << 2) + (e8 >> 2);
    const uchar256 WPAT = ((q8 & 7) | ((q8 >> 3) << 5)) | 0x80;
    const int64 lsh = lane >> 4;
    const short128 one16 = 1, zero16 = 0;
    const int64 one32 = 1, lane64 = 64 - lane, l31 = lane & 31;
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int cb = s_i32_ld_g(gen_addr(zc, cursor_big));
    const int NW = get_dim_size(qsel, 1);
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int p = cur + t;
        const int nb = mode == 0 ? (p + 1) >> 2 : cb >> 2;
        const int K = mode == 0 ? nblk : nblk - (((p + 1) >> 2) - nb);
        const int hlim = mode == 0 ? p + 1 : cb;              // positions the softmax may read for this row
        if (mode == 0 && nb <= K) continue;                    // dense: the softmax skips the mask
        int64 tau, kap3;
        if (nb <= K) { tau = -1; kap3 = 0; }                   // mode 1 dense: every block
        else if (K <= 0) { tau = 0x7FFFFFFF; kap3 = 0x7FFFFFFF; }   // mode 1, no budget left for the history: no block
        else {
            // VLM vectors in use, a multiple of 4 (the count loop's unroll; lanes past nb hold the sentinel)
            const int nvv = ((((nb + 127) >> 7) + 3) & ~3) < NVV ? ((((nb + 127) >> 7) + 3) & ~3) : NVV, nbv = nvv << 7;
            const int nbf = nb & ~63;                            // blocks in whole 64-block vectors
            int64 kap1, kap2; float64 cab;
            const float64 kf = (float)K, fz = 0.f;
            FILL(K1)
            BISECT(TX1, -32768, 32767, 16, kf, fz, kap1, cab)
            const float64 kf2 = kf - cab;
            const int64 base2 = (kap1 + 32768) << 15;
            // blocks [nbv, nb) above the bucket (bucket 32767 has nothing above it: its limit would wrap)
            float64 cabt = 0.f;
            if (nb > nbv) { float64 _c = TCOUNT(base2 + 32768); cabt = v_f32_sel_eq_i32_b(kap1, 32767, fz, REDUCE64(_c, P8, P4, P2, P1)); }
            FILL(K2)
            BISECT(TX2, 0, 32767, 15, kf2, cabt, kap2, cab)
            const float64 kf3 = kf2 - cab;
            tau = base2 | kap2;
            // the tie bitmap (the L1 / L2 keys are done with): whole vectors in 4 independent or chains, then the row's last, partial one
            const int ng = ((nb + 2047) >> 11) < NVV ? ((nb + 2047) >> 11) : NVV;
            for (int g = 0; g < ng; ++g) {
                const int g0 = 2048 * g, jw = (nbf - g0) >> 6, jf = jw < 32 ? jw : 32;   // whole vectors of this group
                int64 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                int j = 0;
                for (; j + 4 <= jf; j += 4) {
                    int5 c = {g0 + 64 * j, t, 0, 0, 0}; int64 u0 = UBITS(v_f32_ld_tnsr_b(c, iss)); c[0] += 64; int64 u1 = UBITS(v_f32_ld_tnsr_b(c, iss));
                    c[0] += 64; int64 u2 = UBITS(v_f32_ld_tnsr_b(c, iss)); c[0] += 64; int64 u3 = UBITS(v_f32_ld_tnsr_b(c, iss));
                    p0 = p0 | v_i32_sel_eq_i32_b(u0, tau, (int)(1u << j), 0); p1 = p1 | v_i32_sel_eq_i32_b(u1, tau, (int)(2u << j), 0);
                    p2 = p2 | v_i32_sel_eq_i32_b(u2, tau, (int)(4u << j), 0); p3 = p3 | v_i32_sel_eq_i32_b(u3, tau, (int)(8u << j), 0);
                }
                for (; j < jf; ++j) { int5 c = {g0 + 64 * j, t, 0, 0, 0}; int64 u0 = UBITS(v_f32_ld_tnsr_b(c, iss)); p0 = p0 | v_i32_sel_eq_i32_b(u0, tau, (int)(1u << j), 0); }
                if (jf < 32 && nbf < nb) {   // j == jf: the vector that holds block nb - 1
                    int5 c = {nbf, t, 0, 0, 0}; int64 u0 = UBITS(v_f32_ld_tnsr_b(c, iss));
                    p1 = p1 | v_i32_sel_less_i32_b(lane + nbf, nb, v_i32_sel_eq_i32_b(u0, tau, (int)(1u << jf), 0), 0);
                }
                int64 pg = (p0 | p1) | (p2 | p3); KV[g] = *(short128*)&pg;
            }
            int nit3 = 0; while ((1 << nit3) < nb) ++nit3;
            { int64 _lo = 0, _hi = nb - 1;
              for (int it = 0; it < nit3; ++it) { int64 _mid = _lo + ((_hi - _lo + 1) >> 1); float64 _cnt = TIECNT((nb - 1) - _mid);
                  _lo = v_i32_sel_geq_f32_b(_cnt, kf3, _mid, _lo); _hi = v_i32_sel_geq_f32_b(_cnt, kf3, _hi, _mid - 1); }
              kap3 = _lo; }
        }
        const int nwr = ((hlim + 2047) >> 11) < NW ? ((hlim + 2047) >> 11) : NW;
#ifdef BITMAP
        int64 bmv = 0;
#endif
        for (int w = 0; w < nwr; ++w) {
            // the word's 8 vectors, 4 at a time as independent chains (one block each, so they overlap in the pipeline; 8 at once
            // spill more vectors than the local memory has beside the keys)
            int64 acc;
            { OSEL(0, s0, a0) OSEL(1, s1, a1) OSEL(2, s2, a2) OSEL(3, s3, a3)
              acc = (a0 | a1) | (a2 | a3);
#ifdef BITMAP
              if (mode == 0) { OBMP(0, s0, m0) OBMP(1, s1, m1) OBMP(2, s2, m2) OBMP(3, s3, m3) bmv = bmv | ((m0 | m1) | (m2 | m3)); }
#endif
            }
            { OSEL(4, s4, a4) OSEL(5, s5, a5) OSEL(6, s6, a6) OSEL(7, s7, a7)
              acc = acc | ((a4 | a5) | (a6 | a7));
#ifdef BITMAP
              if (mode == 0) { OBMP(4, s4, m4) OBMP(5, s5, m5) OBMP(6, s6, m6) OBMP(7, s7, m7) bmv = bmv | ((m4 | m5) | (m6 | m7)); }
#endif
            }
#ifdef BITMAP
            // 8 bitmap words of 32 blocks a selection word; a qbm vector holds those of 4 selection words
            if (mode == 0 && ((w & 3) == 3 || w == nwr - 1)) { int5 bc = {0, w >> 2, t, 0, 0}; v_i32_st_tnsr(bc, qbm, bmv); bmv = 0; }
#endif
            acc = acc | MOVDG_ALLI(acc, 1, 2, 3, 0);
            acc = acc | MOVDG_ALLI(acc, 2, 3, 0, 1);
            int64 wv = v_i32_shuffle_b(acc, WPAT, 0, acc);
            int5 oc = {0, w, t, 0, 0}; v_i32_st_tnsr(oc, qsel, wv);
        }
    }
}
