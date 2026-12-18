// gdn_posta, row-packed: r[t, h] = rsqrt(mean(o[t, h, :]^2) + eps) as 64 lanes, bit-identical to the per-row original.
// The original reduces each row with REDUCE64 (two dual-group rotations, then a 16-lane xor-8/4/2/1 butterfly) and runs a
// full rsqrt per row. After every butterfly step a row's value is duplicated across lane pairs, so two rows can share one
// vector: lanes with the step's bit clear keep row A, lanes with it set keep row B. Sixteen rows end in one vector, lane j of
// every dual group holding row j's sum computed by exactly the original additions (same operands; fp add is commutative and
// any NaN is replaced by the canonical NaN inside rsqrt). One rsqrt then serves 16 rows and a lane broadcast restores each
// row's 64-lane result. Rows that do not fill a whole pack of 16 within one chunk use the original per-row code.
//  in0 o f32 {128, 2C, 48, NCH} (row t at {., t % C, h, t / C})  out0 r f32 {64, T, 48}   scalars: T, C, RG.  Index space {48 heads, ceil(T/RG)}.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
static inline uchar256 bcast_pat(int j) { return (uchar256)(unsigned char)(((j & 7) | ((j >> 3) << 5)) | 0x80); }

// the dual-group half of REDUCE64
static inline float64 dg2(float64 a)
{
    float64 r = MOVDG_ALL(a, 1, 2, 3, 0, a); a = a + r;
    r = MOVDG_ALL(a, 2, 3, 0, 1, a); a = a + r;
    return a;
}
// one butterfly step of two rows at once: lanes whose `bit` is clear get A + A^pat, the others B + B^pat
static inline float64 tstep(float64 A, float64 B, uint64 bit, uchar256 pat)
{
    float64 p = v_f32_sel_eq_u32_b(bit, 0, A, B);
    float64 q = v_f32_sel_eq_u32_b(bit, 0, B, A);
    q = v_f32_shuffle_b(q, pat, 0, q);
    return p + q;
}
static inline float64 row_sq(tensor o, int m, int h, int c)
{
    int5 oc = {0, m, h, c, 0};
    float64 oa = v_f32_ld_tnsr_b(oc, o); oc[0] = 64; float64 ob = v_f32_ld_tnsr_b(oc, o);
    float128 ab; ab.v1 = oa; ab.v2 = ob;
    const float128 sq = v_f32_mul_x2_b(ab, oa, ob);   // oa * oa and ob * ob in one x2 multiply
    return dg2(sq.v1 + sq.v2);
}
// 16 consecutive rows m..m+15 of chunk c, head h -> one vector, lane l of each dual group = row bitreverse4(l)
static inline float64 tree16(tensor o, int m, int h, int c, uint64 b3, uint64 b2, uint64 b1, uint64 b0,
                             uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    float64 a8_0 = tstep(row_sq(o, m + 0, h, c), row_sq(o, m + 1, h, c), b3, P8);
    float64 a8_1 = tstep(row_sq(o, m + 2, h, c), row_sq(o, m + 3, h, c), b3, P8);
    float64 a4_0 = tstep(a8_0, a8_1, b2, P4);
    float64 a8_2 = tstep(row_sq(o, m + 4, h, c), row_sq(o, m + 5, h, c), b3, P8);
    float64 a8_3 = tstep(row_sq(o, m + 6, h, c), row_sq(o, m + 7, h, c), b3, P8);
    float64 a4_1 = tstep(a8_2, a8_3, b2, P4);
    float64 a2_0 = tstep(a4_0, a4_1, b1, P2);
    float64 a8_4 = tstep(row_sq(o, m + 8, h, c), row_sq(o, m + 9, h, c), b3, P8);
    float64 a8_5 = tstep(row_sq(o, m + 10, h, c), row_sq(o, m + 11, h, c), b3, P8);
    float64 a4_2 = tstep(a8_4, a8_5, b2, P4);
    float64 a8_6 = tstep(row_sq(o, m + 12, h, c), row_sq(o, m + 13, h, c), b3, P8);
    float64 a8_7 = tstep(row_sq(o, m + 14, h, c), row_sq(o, m + 15, h, c), b3, P8);
    float64 a4_3 = tstep(a8_6, a8_7, b2, P4);
    float64 a2_1 = tstep(a4_2, a4_3, b1, P2);
    return tstep(a2_0, a2_1, b0, P1);
}
// rsqrt of 16 packed rows and their 64-lane stores (rows t..t+15 of head h)
static inline void finish16(tensor r, float64 a1, int h, int t, float inv_n, float eps)
{
    float64 rs = v_rsqrt_f32(a1 * inv_n + eps);
#pragma unroll 16
    for (int j = 0; j < 16; ++j) {
        const int src = ((j & 1) << 3) | ((j & 2) << 1) | ((j & 4) >> 1) | ((j & 8) >> 3);
        int5 rc = {0, t + j, h, 0, 0};
        v_f32_st_tnsr(rc, r, v_f32_shuffle_b(rs, bcast_pat(src), 0, rs));
    }
}

void main(tensor o, tensor r, int T, int CH, int RG)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const uint64 lid = read_lane_id_4b_b();
    const uint64 b3 = lid & 8, b2 = lid & 4, b1 = lid & 2, b0 = lid & 1;
    const float eps = 1e-6f, inv_n = 1.0f / 128.0f;
    const int h_end = idx[0] + isz[0], rg_end = idx[1] + isz[1];
    // Fast path: every (head, row group) of this box is whole and made of 16-row packs that never straddle a chunk. The packs of
    // the whole box form one software pipeline: pack p's reduction overlaps pack p - 1's rsqrt and stores.
    if (CH > 0 && (CH & 15) == 0 && (RG & 15) == 0 && RG > 0 && isz[0] > 0 && isz[1] > 0 && rg_end * RG <= T) {
        const int ppg = RG >> 4, np = isz[0] * isz[1] * ppg;
        int h = idx[0], rg = idx[1], k = 0, t = idx[1] * RG;
        int c = t / CH;
        float64 A = tree16(o, t - c * CH, h, c, b3, b2, b1, b0, P8, P4, P2, P1);
        int hA = h, tA = t;
        for (int p = 1; p < np; ++p) {
            k = k + 1; t = t + 16;
            const bool next_rg = k == ppg;
            k = next_rg ? 0 : k;
            rg = next_rg ? rg + 1 : rg;
            const bool next_h = rg == rg_end;
            rg = next_h ? idx[1] : rg;
            h = next_h ? h + 1 : h;
            t = next_rg ? rg * RG : t;
            c = t / CH;
            float64 B = tree16(o, t - c * CH, h, c, b3, b2, b1, b0, P8, P4, P2, P1);
            finish16(r, A, hA, tA, inv_n, eps);
            A = B; hA = h; tA = t;
        }
        finish16(r, A, hA, tA, inv_n, eps);
        return;
    }
    for (int h = idx[0]; h < h_end; ++h) {
      for (int rg = idx[1]; rg < rg_end; ++rg) {
        const int t0 = rg * RG, t1 = (t0 + RG < T) ? t0 + RG : T;
        int t = t0;
        if (CH > 0 && (CH & 15) == 0 && (t0 & 15) == 0) {
          for (; t + 16 <= t1; t += 16) {
            const int c = t / CH;
            finish16(r, tree16(o, t - c * CH, h, c, b3, b2, b1, b0, P8, P4, P2, P1), h, t, inv_n, eps);
          }
        }
#pragma unroll 4
        for (; t < t1; ++t) {
            int5 oc = {0, t % CH, h, t / CH, 0};
            float64 oa = v_f32_ld_tnsr_b(oc, o); oc[0] = 64; float64 ob = v_f32_ld_tnsr_b(oc, o);
            float64 ss = REDUCE64(oa * oa + ob * ob, P8, P4, P2, P1);
            int5 rc = {0, t, h, 0, 0};
            v_f32_st_tnsr(rc, r, v_rsqrt_f32(ss * inv_n + eps));
        }
      }
    }
}
