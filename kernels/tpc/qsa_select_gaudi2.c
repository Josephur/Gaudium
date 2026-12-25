// gaudium_qsa_select: exact top-K block selection of each query row -> the softmax's mask words.
//  in0 iss f32 {NB, T}: block scores of gaudium_qsa_score   in1 cursor int32 {1}   in2 cursor_big int32 {1} (mode 1; mode 0: unread)
//  out0 qsel int32 {64, NW, T}: word (lane l, w, t) bit k = 1 iff position 2048 w + 64 k + l is in row t's tail or in a selected block
//  Row t: p = cursor + coff + t. mode 0: nb = (p + 1) / 4 blocks, K = nblk; dense rows (nb <= K) are skipped (the softmax does not read
//  them). mode 1 (FRESH): nb = cursor_big / 4, K = nblk - ((p + 1) / 4 - nb); dense rows get all-ones words, K <= 0 selects no block.
//  Order: |s| descending, then block index ascending (the lower block wins a tie). The sort key (|s| bits, nb - 1 - b) is unique, so the
//  K-th largest key is a sharp threshold. The search is branch-free (the TPC has no vector -> scalar path, so its state lives in vectors
//  with every lane equal). A bitmap here has one bit per block, 2048 blocks per VLM vector: lane l bit j = block 2048 g + 64 j + l.
//  Rows of up to BPB = 65536 blocks (context 262144): the score bits as bit planes in such bitmaps, eight planes a pass over iss, and the
//  bitmap of the candidates. From bit 30 down, one popcount of (candidates and plane) decides a bit of tau. What is left at the end
//  are the ties, and the same counting over the bits of the block index finds the last tie to take.
//  Longer rows: radix bisection in three levels.
//    L1: k1 = (|s| >> 15) - 32768 as int16 in VLM (one iss pass), 16 steps of count(k1 >= mid) -> bucket k1 = kap1, cab1 = count above it
//    L2: VLM rewritten with k2 = |s| & 0x7FFF for the bucket's members (others -1), 15 steps with K - cab1 -> tau = exact f32 bits
//    L3: VLM rewritten with the TIE BITMAP (|s| == tau), ceil(log2 nb) steps of count(tie and nb - 1 - b >= mid): a popcount of each
//        vector under the lane mask of the blocks <= nb - 1 - mid. The index is compared at full width, so nb is bounded by the
//        bitmap only: NVV * 2048 = 622592 blocks (2490368 positions); the glue refuses a larger NB.
//  L1 / L2: VLM holds the keys of the first NVV * 128 blocks (38912 = context 155648). Blocks beyond are counted straight from iss, two
//  operations per 64 blocks and no key: k1 >= mid is |s| bits >= (mid + 32768) << 15, and a k2 count is the count of
//  |s| bits >= (bucket << 15) + mid less the count above the bucket (taken once per row). A score has no sign,
//  not even where it is a NaN (gaudium_qsa_score takes it off), so the raw bits compare as the |s| bits do and a row takes exactly K blocks.
//  The VLM count loop runs 4 VLM vectors per iteration into 4 int16 accumulators (VPU-bound: 2 ops per 128 keys per bisection step).
//  Counts are summed in int16 lanes (<= NVV per lane) / int32 lanes and reduced in f32 (exact below 2^24).
//  Output: selected(b) = |s| > tau, or a tie at a block <= upto; b >= nb (the tail, or beyond the row) is set in qsel. One more pass over
//  iss makes the selected blocks' bitmap; qbm is its bit transpose, qsel spreads each of its bits over a block's four lanes.
//  scalars: coff, mode, nblk.   Index space {T}: one row per point (rows spread over the TPCs).
//  -DBITMAP build (gathered sparse core): + out1 qbm int32 {64, NBW, T}, the row's SELECTED BLOCKS
//  (tail and blocks >= nb excluded) as a block bitmap a scalar loop can scan in ascending block order: for the 2048-block group s,
//  lane i (0..31) of vector {., s, t} holds blocks 2048 s + 64 i + k (bit k, k < 32) and lane 32 + i blocks 2048 s + 64 i + 32 + k.
//  Written for the computed rows only (mode 0 rows with nb > K), vectors s < ceil(nwr * 512 / 2048); qsel is unchanged.
//  -DRANKS build (with -DBITMAP): + out2 ranks int32 {64, NBW, T}, beside every word of qbm what the words before it (in block order) hold:
//  the selected blocks in the low half, in the high half the GROUPS, the pairs of blocks (b, b + 16) of a word with one or both selected.
//  -DSHORT build: for rows of at most BPB blocks, without the search of longer ones. A kernel of more than 32 KiB takes twice as long to
//  fetch, at every launch.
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

// the raw bits: against a threshold >= 0 they compare as |s| does, as no score but a zero has a sign
#define SBITS(s_) ({ float64 _s = (s_); *(int64*)&_s; })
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
#define TIECNT(at_, B_) ({ const int64 _bl = (B_) + lane64; int64 _ac = 0; \
        for (int g = 0; g < ng; ++g) { short128 _ps = KV[(at_) + g]; const int64 _pg = *(int64*)&_ps; \
            const int64 _n = v_i32_min_b(v_i32_max_b(_bl - 2048 * g, 0), 2048) >> 6; \
            const int64 _m = v_i32_sel_eq_i32_b(_n, 32, -1, v_i32_shl_b(one32, _n) - 1); \
            int64 _q = _pg & _m; uchar256 _pc = v_i32_popcnt_b(_q, SW_COUNT_ONES); _ac = _ac + ((*(int64*)&_pc) & 0xFF); } \
        REDUCE64(v_convert_i32_to_f32_b(_ac, 0), P8, P4, P2, P1); })

// The mask of group g_'s blocks <= B_ (int64, every lane equal): lane l's lowest clamp((B + 64 - l - 2048 g) >> 6, 0, 32) bits.
#define UPTO(B_, g_) ({ const int64 _n = v_i32_min_b(v_i32_max_b(((B_) + lane64) - 2048 * (g_), 0), 2048) >> 6; \
        v_i32_sel_eq_i32_b(_n, 32, -1, v_i32_shl_b(one32, _n) - 1); })

// Rows of at most BPB blocks: their score bits as bit planes. Plane b of group g has lane l bit j = bit b of the score of block
// 2048 g + 64 j + l, eight planes (a byte of the scores) at a time, PLANES vectors; CAND is the bitmap of the blocks whose higher
// bits all equal the threshold's. Each bit then costs one popcount of (candidates and plane): enough ones, and the bit of the
// threshold is one; too few, and it is zero, the ones are above it and K shrinks by their count. After bit 0 CAND is the tie bitmap.
#define BPB 65536
#define PLANES 0
#define CAND 256
// the vectors of KV as int64 (by value: two pointer types over one array are no alias to the compiler)
#define VL(i_) ({ const short128 _v = KV[i_]; *(const int64*)&_v; })
#define PUT(i_, x_) { const int64 _v = (x_); KV[i_] = *(const short128*)&_v; }
// byte `n` of the scores of block vectors r, r + 8, r + 16, r + 24 of group g0, as the bytes 0..3 of each lane
#define BYTES(r_, w_) uchar256 w_ = 0; { int5 _c = {g0 + 64 * (r_), t, 0, 0, 0}; const float64 _s0 = v_f32_ld_tnsr_b(_c, iss); _c[0] += 512; const float64 _s1 = v_f32_ld_tnsr_b(_c, iss); \
        _c[0] += 512; const float64 _s2 = v_f32_ld_tnsr_b(_c, iss); _c[0] += 512; const float64 _s3 = v_f32_ld_tnsr_b(_c, iss); \
        w_ = v_u8_shuffle_b(*(uchar256*)&_s0, B0, 0, w_); w_ = v_u8_shuffle_b(*(uchar256*)&_s1, B1, 0, w_); \
        w_ = v_u8_shuffle_b(*(uchar256*)&_s2, B2, 0, w_); w_ = v_u8_shuffle_b(*(uchar256*)&_s3, B3, 0, w_); } int64 v##w_ = *(int64*)&w_;
// one step of the 8 x 8 bit transpose of each byte: the high bits of a_ change places with the low bits of b_
#define SWAPB(a_, b_, s_, m_) { const int64 _x = (v_i32_shr_b(a_, s_) ^ b_) & (m_); b_ = b_ ^ _x; a_ = a_ ^ v_i32_shl_b(_x, s_); }
// four groups' ones into the byte counters c0 .. c3; the sum of all their bytes, every lane equal
#define TALLY(x0_, x1_, x2_, x3_) { c0 = c0 + v_u8_popcnt_b(*(const uchar256*)&x0_, SW_COUNT_ONES); c1 = c1 + v_u8_popcnt_b(*(const uchar256*)&x1_, SW_COUNT_ONES); \
        c2 = c2 + v_u8_popcnt_b(*(const uchar256*)&x2_, SW_COUNT_ONES); c3 = c3 + v_u8_popcnt_b(*(const uchar256*)&x3_, SW_COUNT_ONES); }
#define TOTAL() ({ const uchar256 _c0 = c0 + c1, _c1 = c2 + c3; const int64 _r0 = *(const int64*)&_c0, _r1 = *(const int64*)&_c1; \
        int64 _h = ((_r0 & 0x00FF00FF) + (_r1 & 0x00FF00FF)) + ((v_i32_shr_b(_r0, 8) & 0x00FF00FF) + (v_i32_shr_b(_r1, 8) & 0x00FF00FF)); \
        _h = (_h & 0xFFFF) + v_i32_shr_b(_h, 16); \
        _h = _h + MOVDG_ALLI(_h, 1, 2, 3, 0); _h = _h + MOVDG_ALLI(_h, 2, 3, 0, 1); \
        _h = _h + v_i32_shuffle_b(_h, P8, 0, _h); _h = _h + v_i32_shuffle_b(_h, P4, 0, _h); \
        _h = _h + v_i32_shuffle_b(_h, P2, 0, _h); _h + v_i32_shuffle_b(_h, P1, 0, _h); })

// One step of the bitmap's 32 x 32 bit transpose (lanes 0..31 and 32..63 each): the bits of lane l at the other half of step s_
// come from lane l ^ s_. y_ = x_ with those lanes swapped, m_ = the low half's bits.
#define TSTEP(x_, y_, s_, m_) { const int64 _y = (y_); const int64 _up = v_i32_shl_b(_y & (m_), s_), _dn = v_i32_shr_b(_y, s_) & (m_); \
        const int64 _bt = lane & (s_); x_ = v_i32_sel_eq_i32_b(_bt, 0, (x_ & (m_)) | _up, (x_ & ~(m_)) | _dn); }

// lane l takes lane l - s_ of its eight, the first s_ lanes nothing
#define LATER(x_, s_) v_i32_shuffle_b((x_), back##s_, 0, 0)
#ifdef RANKS
void main(tensor iss, tensor cursor, tensor cursor_big, tensor qsel, tensor qbm, tensor ranks, int coff, int mode, int nblk)
#elif defined(BITMAP)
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
#ifdef RANKS
// lane l of eight takes lane l - s_ of the same eight. (A lane obeys the group bit of its neighbour l ^ 1: every pattern
// here names one source group for all lanes of a group, the lanes that take nothing included.)
// (all four bytes of a lane carry its pattern: the upper half of a lane follows the bytes above the first)
#define BACK(s_) ({ const int64 _w = (lane & 7) - (s_); int64 _p = v_i32_shl_b(lane & 8, 2) | v_i32_sel_geq_i32_b(_w, 0, _w | 0x80, 0); \
        _p = _p | v_i32_shl_b(_p, 8); _p = _p | v_i32_shl_b(_p, 16); *(const uchar256*)&_p; })
    const uchar256 back1 = BACK(1), back2 = BACK(2), back4 = BACK(4);
    const uchar256 mid = 0x87, top = 0xA7;   // lanes 7 and 15 of the 16
#endif
    const short128 one16 = 1, zero16 = 0;
    const int64 one32 = 1, lane64 = 64 - lane;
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
        int64 tau, upto;                                       // selected: |s| > tau, or a tie at a block <= upto
        int64 every = 0;                                       // all ones: every block
        int ties = 0;                                          // the VLM vector the tie bitmap starts at
        if (nb <= K) { tau = 0x7FFFFFFF; upto = -1; every = -1; }   // mode 1 dense: every block
        else if (K <= 0) { tau = 0x7FFFFFFF; upto = -1; }      // mode 1, no budget left for the history: no block
        else {
            if (nb <= BPB) {
                const int ng = ((nb + 8191) >> 13) << 2;         // groups of 2048 blocks, a multiple of 4
                int64 kr = K, tb = 0;                            // what is left of K; the threshold's bits so far
                const int64 last = nb - 1;
                for (int g = 0; g < ng; ++g) PUT(CAND + g, UPTO(last, g))
                for (int n = 3; n >= 0; --n) {
                    const uchar256 at = (lid8 & 0x3C) + (unsigned char)n;
                    const uchar256 on = at | 0x80;            // the group bit stands in the bytes that keep the income as well
                    const uchar256 B0 = v_u8_sel_eq_u8_b(lid8 & 3, 0, on, at), B1 = v_u8_sel_eq_u8_b(lid8 & 3, 1, on, at);
                    const uchar256 B2 = v_u8_sel_eq_u8_b(lid8 & 3, 2, on, at), B3 = v_u8_sel_eq_u8_b(lid8 & 3, 3, on, at);
                    for (int g = 0; g < ng; ++g) {
                        const int g0 = 2048 * g;
                        BYTES(0, w0) BYTES(1, w1) BYTES(2, w2) BYTES(3, w3) BYTES(4, w4) BYTES(5, w5) BYTES(6, w6) BYTES(7, w7)
                        SWAPB(vw0, vw4, 4, 0x0F0F0F0F) SWAPB(vw1, vw5, 4, 0x0F0F0F0F) SWAPB(vw2, vw6, 4, 0x0F0F0F0F) SWAPB(vw3, vw7, 4, 0x0F0F0F0F)
                        SWAPB(vw0, vw2, 2, 0x33333333) SWAPB(vw1, vw3, 2, 0x33333333) SWAPB(vw4, vw6, 2, 0x33333333) SWAPB(vw5, vw7, 2, 0x33333333)
                        SWAPB(vw0, vw1, 1, 0x55555555) SWAPB(vw2, vw3, 1, 0x55555555) SWAPB(vw4, vw5, 1, 0x55555555) SWAPB(vw6, vw7, 1, 0x55555555)
                        PUT(g, vw0) PUT(32 + g, vw1) PUT(64 + g, vw2) PUT(96 + g, vw3)
                        PUT(128 + g, vw4) PUT(160 + g, vw5) PUT(192 + g, vw6) PUT(224 + g, vw7)
                    }
                    int64 inv = 0;
                    int at_prev = -1;
                    for (int b = n == 3 ? 6 : 7; b >= 0; --b) {   // bit 31 is the sign: not part of |s|
                        const int at_b = 32 * b;
                        uchar256 c0 = 0, c1 = 0, c2 = 0, c3 = 0;   // at most 8 groups of 8 bits a byte each
                        if (at_prev < 0) {
                            for (int g = 0; g < ng; g += 4) {
                                const int64 x0 = VL(CAND + g) & VL(at_b + g), x1 = VL(CAND + g + 1) & VL(at_b + g + 1);
                                const int64 x2 = VL(CAND + g + 2) & VL(at_b + g + 2), x3 = VL(CAND + g + 3) & VL(at_b + g + 3);
                                TALLY(x0, x1, x2, x3)
                            }
                        } else {
                            for (int g = 0; g < ng; g += 4) {      // the candidates that agree with the bit just found
                                const int64 k0 = VL(CAND + g) & (VL(at_prev + g) ^ inv), k1 = VL(CAND + g + 1) & (VL(at_prev + g + 1) ^ inv);
                                const int64 k2 = VL(CAND + g + 2) & (VL(at_prev + g + 2) ^ inv), k3 = VL(CAND + g + 3) & (VL(at_prev + g + 3) ^ inv);
                                PUT(CAND + g, k0) PUT(CAND + g + 1, k1) PUT(CAND + g + 2, k2) PUT(CAND + g + 3, k3)
                                const int64 x0 = k0 & VL(at_b + g), x1 = k1 & VL(at_b + g + 1), x2 = k2 & VL(at_b + g + 2), x3 = k3 & VL(at_b + g + 3);
                                TALLY(x0, x1, x2, x3)
                            }
                        }
                        const int64 h = TOTAL();
                        const int64 less = kr - h, bit = tb | (int)(1u << (8 * n + b));
                        inv = v_i32_sel_geq_i32_b(h, kr, 0, -1);
                        tb = v_i32_sel_geq_i32_b(h, kr, bit, tb);
                        kr = v_i32_sel_geq_i32_b(h, kr, kr, less);
                        at_prev = at_b;
                    }
                    // plane 0 is read for the last time: its place takes a copy of the candidates, for the search in the ties
                    for (int g = 0; g < ng; ++g) { const int64 k = VL(CAND + g) & (VL(at_prev + g) ^ inv); PUT(CAND + g, k) PUT(g, k) }
                }
                tau = tb;
                // The kr lowest of the tied blocks: the bits of the kr-th one's index, from the top, by the same counting. The planes of
                // an index are constants: the group's bits (one value a group), then the bit in the lane, then the lane.
                int top = 10; while ((2 << top) < nb) ++top;
                int64 keep = -1, at = 0;                             // of the last bit: -1 the blocks with a zero there, 0 those with a one
                int64 zp = -1; int px = 31;                          // its zeros: a vector and a group bit (31: none), one of them all ones
                for (int b = top; b >= 0; --b) {
                    int64 z = -1; int gx = 31;
                    if (b > 10) gx = b - 11;
                    else if (b > 5) z = b == 10 ? 0x0000FFFF : b == 9 ? 0x00FF00FF : b == 8 ? 0x0F0F0F0F : b == 7 ? 0x33333333 : 0x55555555;
                    else z = v_i32_sel_eq_i32_b(lane & (1 << b), 0, -1, 0);
                    const int64 flip = ~keep;
                    uchar256 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    for (int g = 0; g < ng; g += 4) {
#define ZEROS(x_, g_) ((((g_) >> (x_)) & 1) - 1)
                        const int64 k0 = VL(g) & ((zp & ZEROS(px, g)) ^ flip), k1 = VL(g + 1) & ((zp & ZEROS(px, g + 1)) ^ flip);
                        const int64 k2 = VL(g + 2) & ((zp & ZEROS(px, g + 2)) ^ flip), k3 = VL(g + 3) & ((zp & ZEROS(px, g + 3)) ^ flip);
                        PUT(g, k0) PUT(g + 1, k1) PUT(g + 2, k2) PUT(g + 3, k3)
                        const int64 x0 = k0 & z & ZEROS(gx, g), x1 = k1 & z & ZEROS(gx, g + 1), x2 = k2 & z & ZEROS(gx, g + 2), x3 = k3 & z & ZEROS(gx, g + 3);
                        TALLY(x0, x1, x2, x3)
                    }
                    const int64 h = TOTAL();
                    const int64 less = kr - h, one = at | (1 << b);
                    keep = v_i32_sel_geq_i32_b(h, kr, -1, 0);
                    at = v_i32_sel_geq_i32_b(h, kr, at, one);
                    kr = v_i32_sel_geq_i32_b(h, kr, kr, less);
                    zp = z; px = gx;
                }
                upto = at; ties = CAND;
            } else {
#ifndef SHORT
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
              for (int it = 0; it < nit3; ++it) { int64 _mid = _lo + ((_hi - _lo + 1) >> 1); float64 _cnt = TIECNT(0, (nb - 1) - _mid);
                  _lo = v_i32_sel_geq_f32_b(_cnt, kf3, _mid, _lo); _hi = v_i32_sel_geq_f32_b(_cnt, kf3, _hi, _mid - 1); }
              upto = (nb - 1) - _lo; ties = 0; }
#else
              tau = 0x7FFFFFFF; upto = -1;   // (never: the glue takes this build for at most BPB blocks)
#endif
            }
        }
        const int nwr = ((hlim + 2047) >> 11) < NW ? ((hlim + 2047) >> 11) : NW;
        const int64 last = nb - 1;
#ifdef RANKS
        int64 before = 0;   // of the groups of words before g, every lane equal
#endif
        for (int g = 0; 4 * g < nwr; ++g) {
            // the group's selected blocks, lane l bit j = block 2048 g + 64 j + l
            const int g0 = 2048 * g, jl = (nb - g0 + 63) >> 6, je = jl < 32 ? jl : 32;
            int64 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            for (int j = 0; j < je; j += 4) {
                int5 c = {g0 + 64 * j, t, 0, 0, 0}; const int64 u0 = SBITS(v_f32_ld_tnsr_b(c, iss)); c[0] += 64; const int64 u1 = SBITS(v_f32_ld_tnsr_b(c, iss));
                c[0] += 64; const int64 u2 = SBITS(v_f32_ld_tnsr_b(c, iss)); c[0] += 64; const int64 u3 = SBITS(v_f32_ld_tnsr_b(c, iss));
                p0 = p0 | v_i32_sel_grt_i32_b(u0, tau, (int)(1u << j), 0); p1 = p1 | v_i32_sel_grt_i32_b(u1, tau, (int)(2u << j), 0);
                p2 = p2 | v_i32_sel_grt_i32_b(u2, tau, (int)(4u << j), 0); p3 = p3 | v_i32_sel_grt_i32_b(u3, tau, (int)(8u << j), 0);
            }
            const int64 in = UPTO(last, g);
            const int64 sel = (((p0 | p1) | (p2 | p3)) | (VL(ties + g) & UPTO(upto, g)) | every) & in;
#ifdef BITMAP
            if (mode == 0) {
                int64 x = sel;
                TSTEP(x, MOVDG_ALLI(x, 1, 0, 3, 2), 16, 0x0000FFFF)
                TSTEP(x, v_i32_shuffle_b(x, P8, 0, x), 8, 0x00FF00FF)
                TSTEP(x, v_i32_shuffle_b(x, P4, 0, x), 4, 0x0F0F0F0F)
                TSTEP(x, v_i32_shuffle_b(x, P2, 0, x), 2, 0x33333333)
                TSTEP(x, v_i32_shuffle_b(x, P1, 0, x), 1, 0x55555555)
                int5 bc = {0, g, t, 0, 0}; v_i32_st_tnsr(bc, qbm, x);
#ifdef RANKS
                // y = the word's own two counts. Words 2 i and 2 i + 1 are lanes i and 32 + i: sum the pairs, then a running sum over i.
                const int64 xp = (x | v_i32_shr_b(x, 16)) & 0xFFFF;
                const uchar256 cb = v_i32_popcnt_b(x, SW_COUNT_ONES), cg = v_i32_popcnt_b(xp, SW_COUNT_ONES);
                const int64 y = (*(const int64*)&cb & 0xFF) + v_i32_shl_b(*(const int64*)&cg & 0xFF, 16);
                const int64 pair = y + MOVDG_ALLI(y, 2, 3, 0, 1);
                int64 u = pair;
                u = u + LATER(u, 1); u = u + LATER(u, 2); u = u + LATER(u, 4);
                u = v_i32_sel_eq_i32_b(lane & 8, 0, u, u + v_i32_shuffle_b(u, mid, 0, u));
                const int64 whole = v_i32_shuffle_b(u, top, 0, u);            // the sums of the 16 lanes: 0..15 and 16..31
                const int64 other = MOVDG_ALLI(whole, 1, 0, 3, 2);
                u = v_i32_sel_eq_i32_b(lane & 16, 0, u, u + other) - pair;
                v_i32_st_tnsr(bc, ranks, before + v_i32_sel_less_i32_b(lane, 32, u, u + MOVDG_ALLI(y, 2, 3, 0, 1)));
                before = before + (whole + other);
#endif
            }
#endif
            // its 4 mask words: block 512 w + 16 k + q is bit k of the lanes 4 q .. 4 q + 3, and here bit k / 4 of byte w & 3 of lane
            // 16 (k % 4) + q: spread the byte to every fourth bit, shift by the dual group, join the dual groups
            const int64 all = sel | ~in;
            for (int w = 4 * g; w < 4 * g + 4 && w < nwr; ++w) {
                int64 x = v_i32_shr_b(all, 8 * (w & 3)) & 0xFF;
                x = (x | v_i32_shl_b(x, 12)) & 0x000F000F; x = (x | v_i32_shl_b(x, 6)) & 0x03030303; x = (x | v_i32_shl_b(x, 3)) & 0x11111111;
                x = v_i32_shl_b(x, lsh);
                x = x | MOVDG_ALLI(x, 1, 2, 3, 0); x = x | MOVDG_ALLI(x, 2, 3, 0, 1);
                int5 oc = {0, w, t, 0, 0}; v_i32_st_tnsr(oc, qsel, v_i32_shuffle_b(x, WPAT, 0, x));
            }
        }
    }
}
