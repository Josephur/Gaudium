// gaudium_df_topk1 / gaudium_df_topk2: exact top-16 (value, index) per row of bf16 logits {V, T}, V = 128 * VB.
//  Stage 1 (index space CH*T, point p -> chunk p % CH, row p / CH): packs each bf16 element with its chunk-local
//  index into a unique monotonic signed int32 sort key (bf16_key << 16) | (0xFFFF - local_idx) in VLM (so larger
//  value wins, ties break by lower index, and every element in a chunk has a strictly unique key), then extracts the
//  chunk's exact top-16 via 16 single-reduction rounds -> pv f32 {64, CH, T}, pi i32 {64, CH, T} (lanes 0..15).
//  Stage 2 (index space T): packs the CH chunk top-16 lists 4-per-vector into VRF and extracts the global top-16
//  (max value, lowest index on ties) -> ids i32 {16, T}, vals f32 {16, T}.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_F(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define MOVDG_I(a, s0, s1, s2, s3, inc) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MAX_F(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_F(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_F(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE_MAX_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_max_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_max_b(_a, _r); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE_MIN_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_min_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_min_b(_a, _r); \
    _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_min_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define K 16
#define NEG (-3.0e38f)
#define NEG_CODE ((int)0x80000000)

#ifdef STAGE2
// Supports up to CH <= 64 chunks (16 packed 64-lane vectors = 8 KB VLM if CH > 32, register-resident when CH <= 32).
#define MAX_NG 16
__local__ float64 PV_PACK[MAX_NG];
__local__ int64 PI_PACK[MAX_NG];

void main(tensor pv, tensor pi, tensor ids, tensor vals, int CH)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 dg = lane >> 4;
    const int ng = (CH + 3) >> 2;

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        if (CH <= 32) {
            float64 V[8];
            int64 I[8];
            for (int g = 0; g < 8; ++g) {
                float64 vg = NEG;
                int64 ig = -1;
                const int c0 = 4 * g;
                if (c0 < CH) {
                    int5 cc = {0, c0, t, 0, 0};
                    float64 fv = v_f32_ld_tnsr_b(cc, pv);
                    int64 fi = v_i32_ld_tnsr_b(cc, pi);
                    vg = v_f32_sel_eq_i32_b(dg, 0, fv, vg);
                    ig = v_i32_sel_eq_i32_b(dg, 0, fi, ig);
                }
                if (c0 + 1 < CH) {
                    int5 cc = {0, c0 + 1, t, 0, 0};
                    float64 fv = MOVDG_F(v_f32_ld_tnsr_b(cc, pv), 0, 0, 0, 0, vg);
                    int64 fi = MOVDG_I(v_i32_ld_tnsr_b(cc, pi), 0, 0, 0, 0, ig);
                    vg = v_f32_sel_eq_i32_b(dg, 1, fv, vg);
                    ig = v_i32_sel_eq_i32_b(dg, 1, fi, ig);
                }
                if (c0 + 2 < CH) {
                    int5 cc = {0, c0 + 2, t, 0, 0};
                    float64 fv = MOVDG_F(v_f32_ld_tnsr_b(cc, pv), 0, 0, 0, 0, vg);
                    int64 fi = MOVDG_I(v_i32_ld_tnsr_b(cc, pi), 0, 0, 0, 0, ig);
                    vg = v_f32_sel_eq_i32_b(dg, 2, fv, vg);
                    ig = v_i32_sel_eq_i32_b(dg, 2, fi, ig);
                }
                if (c0 + 3 < CH) {
                    int5 cc = {0, c0 + 3, t, 0, 0};
                    float64 fv = MOVDG_F(v_f32_ld_tnsr_b(cc, pv), 0, 0, 0, 0, vg);
                    int64 fi = MOVDG_I(v_i32_ld_tnsr_b(cc, pi), 0, 0, 0, 0, ig);
                    vg = v_f32_sel_eq_i32_b(dg, 3, fv, vg);
                    ig = v_i32_sel_eq_i32_b(dg, 3, fi, ig);
                }
                V[g] = vg;
                I[g] = ig;
            }
            for (int k = 0; k < K; ++k) {
                float64 m01 = v_f32_max_b(V[0], V[1]), m23 = v_f32_max_b(V[2], V[3]);
                float64 m45 = v_f32_max_b(V[4], V[5]), m67 = v_f32_max_b(V[6], V[7]);
                float64 m = REDUCE_MAX_F(v_f32_max_b(v_f32_max_b(m01, m23), v_f32_max_b(m45, m67)), P8, P4, P2, P1);
                int64 c0 = v_i32_sel_eq_f32_b(V[0], m, I[0], 0x7fffffff);
                int64 c1 = v_i32_sel_eq_f32_b(V[1], m, I[1], 0x7fffffff);
                int64 c2 = v_i32_sel_eq_f32_b(V[2], m, I[2], 0x7fffffff);
                int64 c3 = v_i32_sel_eq_f32_b(V[3], m, I[3], 0x7fffffff);
                int64 c4 = v_i32_sel_eq_f32_b(V[4], m, I[4], 0x7fffffff);
                int64 c5 = v_i32_sel_eq_f32_b(V[5], m, I[5], 0x7fffffff);
                int64 c6 = v_i32_sel_eq_f32_b(V[6], m, I[6], 0x7fffffff);
                int64 c7 = v_i32_sel_eq_f32_b(V[7], m, I[7], 0x7fffffff);
                int64 c01 = v_i32_min_b(c0, c1), c23 = v_i32_min_b(c2, c3);
                int64 c45 = v_i32_min_b(c4, c5), c67 = v_i32_min_b(c6, c7);
                int64 w = REDUCE_MIN_I(v_i32_min_b(v_i32_min_b(c01, c23), v_i32_min_b(c45, c67)), P8, P4, P2, P1);
                int5 oc = {k, t, 0, 0, 0};
                v_i32_st_tnsr(oc, ids, w);
                v_f32_st_tnsr(oc, vals, m);
                for (int g = 0; g < 8; ++g) V[g] = v_f32_sel_eq_i32_b(I[g], w, NEG, V[g]);
            }
        } else {
            for (int g = 0; g < ng; ++g) {
                float64 vg = NEG;
                int64 ig = -1;
                for (int d = 0; d < 4; ++d) {
                    const int c = 4 * g + d;
                    if (c < CH) {
                        int5 cc = {0, c, t, 0, 0};
                        float64 fv = MOVDG_F(v_f32_ld_tnsr_b(cc, pv), 0, 0, 0, 0, vg);
                        int64 fi = MOVDG_I(v_i32_ld_tnsr_b(cc, pi), 0, 0, 0, 0, ig);
                        vg = v_f32_sel_eq_i32_b(dg, d, fv, vg);
                        ig = v_i32_sel_eq_i32_b(dg, d, fi, ig);
                    }
                }
                PV_PACK[g] = vg;
                PI_PACK[g] = ig;
            }
            for (int k = 0; k < K; ++k) {
                float64 mv = NEG;
                for (int g = 0; g < ng; ++g) mv = v_f32_max_b(mv, PV_PACK[g]);
                float64 m = REDUCE_MAX_F(mv, P8, P4, P2, P1);
                int64 cm = 0x7fffffff;
                for (int g = 0; g < ng; ++g) cm = v_i32_min_b(cm, v_i32_sel_eq_f32_b(PV_PACK[g], m, PI_PACK[g], 0x7fffffff));
                int64 w = REDUCE_MIN_I(cm, P8, P4, P2, P1);
                int5 oc = {k, t, 0, 0, 0};
                v_i32_st_tnsr(oc, ids, w);
                v_f32_st_tnsr(oc, vals, m);
                for (int g = 0; g < ng; ++g) PV_PACK[g] = v_f32_sel_eq_i32_b(PI_PACK[g], w, NEG, PV_PACK[g]);
            }
        }
    }
}
#else
// No special functions in df_topk1 => 80 KB VLM. 256 vectors of int64 = 64 KB (supports nv <= 128 => V <= 524,288 at CH = 32).
__local__ int64 CODE[256];

void main(tensor logits, tensor pv, tensor pi, int CH, int VB)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int nv = (VB + CH - 1) / CH;
    const short128 s_neg0 = (short128)(short)0x8000;
    const short128 s_zero = (short128)0;
    const short128 s_mask = (short128)0x7FFF;

    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        const int c = p % CH, t = p / CH;
        const int v0 = c * nv;
        int v1 = (c + 1) * nv;
        if (v1 > VB) v1 = VB;
        const int ncnt = v1 > v0 ? v1 - v0 : 0;
        const int nvec = 2 * ncnt;

        // Pass 1: load bf16 chunk into VLM as unique monotonic int32 sort keys and track per-lane maximum.
        int64 m0 = NEG_CODE, m1 = NEG_CODE;
#pragma unroll 4
        for (int r = 0; r < ncnt; ++r) {
            int5 xc = {128 * (v0 + r), t, 0, 0, 0};
            bfloat128 xb = v_bf16_ld_tnsr_b(xc, logits);
            short128 u = *(short128*)&xb;
            u = v_i16_sel_eq_i16_b(u, s_neg0, s_zero, u);
            short128 ks = v_i16_sel_less_i16_b(u, s_zero, u ^ s_mask, u);
            int128 kf = v_convert_i16_to_i32_all_b(ks, 0);
            int64 loc0 = 128 * r + 2 * lane;
            int64 c0 = (kf.v1 << 16) | (0xFFFF - loc0);
            int64 c1 = (kf.v2 << 16) | (0xFFFF - (loc0 + 1));
            CODE[2 * r] = c0;
            CODE[2 * r + 1] = c1;
            m0 = v_i32_max_b(m0, c0);
            m1 = v_i32_max_b(m1, c1);
        }
        int64 m = v_i32_max_b(m0, m1);

        // Pass 2: extract the chunk's exact top-16 packed sort keys into lanes 0..15 of out_w, then decode all 16 in parallel.
        int64 out_w = NEG_CODE;
        for (int k = 0; k < K; ++k) {
            int64 w = REDUCE_MAX_I(m, P8, P4, P2, P1);
            out_w = v_i32_sel_eq_i32_b(lane, k, w, out_w);
            if (k + 1 < K) {
                int64 b0 = NEG_CODE, b1 = NEG_CODE, b2 = NEG_CODE, b3 = NEG_CODE;
                int j = 0;
#pragma unroll 4
                for (; j + 4 <= nvec; j += 4) {
                    int64 c0 = CODE[j], c1 = CODE[j + 1], c2 = CODE[j + 2], c3 = CODE[j + 3];
                    b0 = v_i32_max_b(b0, v_i32_sel_less_i32_b(c0, w, c0, NEG_CODE));
                    b1 = v_i32_max_b(b1, v_i32_sel_less_i32_b(c1, w, c1, NEG_CODE));
                    b2 = v_i32_max_b(b2, v_i32_sel_less_i32_b(c2, w, c2, NEG_CODE));
                    b3 = v_i32_max_b(b3, v_i32_sel_less_i32_b(c3, w, c3, NEG_CODE));
                }
                for (; j < nvec; ++j) {
                    int64 c0 = CODE[j];
                    b0 = v_i32_max_b(b0, v_i32_sel_less_i32_b(c0, w, c0, NEG_CODE));
                }
                int64 best = v_i32_max_b(v_i32_max_b(b0, b1), v_i32_max_b(b2, b3));
                m = v_i32_sel_eq_i32_b(m, w, best, m);
            }
        }
        int64 loc = 0xFFFF - (out_w & 0xFFFF);
        int64 out_i = v_i32_sel_eq_i32_b(out_w, NEG_CODE, -1, 128 * v0 + loc);
        int64 k16 = (out_w >> 16) & 0xFFFF;
        int64 u16 = v_i32_sel_eq_i32_b(k16 & 0x8000, 0, k16, k16 ^ 0x7FFF);
        int64 fbits = u16 << 16;
        float64 out_v = v_f32_sel_eq_i32_b(out_w, NEG_CODE, NEG, *(float64*)&fbits);
        int5 oc = {0, c, t, 0, 0};
        v_f32_st_tnsr(oc, pv, out_v);
        v_i32_st_tnsr(oc, pi, out_i);
    }
}
#endif
