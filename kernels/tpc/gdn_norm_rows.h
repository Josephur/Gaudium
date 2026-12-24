// Reciprocal norms of 16 rows in one vector, the packing of gdn_posta_gaudi2.c (see there), for every kernel that takes them.
// A row t of head h is {128, 2C, HV, NCH} at {., t % C, h, t / C}, or with -DNORM_BY_ROW {128, HV, T} at {., h, t}.
#ifdef NORM_BY_ROW
#define NORM_COORD(m, h, c) {0, (h), (m), 0, 0}
#else
#define NORM_COORD(m, h, c) {0, (m), (h), (c), 0}
#endif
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
    int5 oc = NORM_COORD(m, h, c);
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
