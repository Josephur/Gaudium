// gaudium_mg_online_softmax_4k: Software-pipelined (XP[128] double-buffered VLM), 4-way EXP6
// FlashAttention-2 online-softmax for ONE KV head over a 4,096-key BF16 SRAM page.
// Loads 128 BF16 scores per vector load (2x LSU throughput), overlaps Sweep 1 of row+1
// (BF16 loads + max) inside Sweep 2 of row (4-way EXP6 + PACK_VP + BF16 stores), and
// repacks (even, odd) -> interleaved vp order matching mg_attn_prep's V-cache layout.
// in0 scores bf16 {4096, R}, in1 cursor i32 {1}, in2 chunk_start i32 {64},
// out0 probs bf16 {4096, R}, out1 ml f32 {128, R}.
// index space 1-D {R}. scalars: T, scale_bits, page_off (0, 4096, 8192, 12288).
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
// EXP6: 10 VPU ops, relative error 2.6e-6 (1/750 of a BF16 ULP), no nearbyint or f32->i32 convert.
#define EXP6(d_) ({ float64 _d = v_f32_max_b((d_), -87.0f); \
    float64 _u = v_f32_mac_b(_d, 1.44269504088896341f, (float64)12582912.0f, 0, 1, 0); \
    float64 _z = _u - 12582912.0f; \
    float64 _r = v_f32_mac_b(_z, -0.6931471824645996f, _d, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.041458321229633825f, (float64)0.16790863408841236f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.5000435895965287f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.9999634315325933f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.9999992619064664f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(*(int64*)&_u, 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })
#define PACK_VP(e_, o_, P_, odd_) ({ \
    float128 _out; \
    const float64 _el = MOVDG_ALL((e_), 0, 0, 1, 1, (e_)); \
    const float64 _ol = MOVDG_ALL((o_), 0, 0, 1, 1, (o_)); \
    _out.v1 = v_f32_sel_eq_i32_b((odd_), 0, v_f32_shuffle_b(_el, (P_), 0, _el), v_f32_shuffle_b(_ol, (P_), 0, _ol)); \
    const float64 _eh = MOVDG_ALL((e_), 2, 2, 3, 3, (e_)); \
    const float64 _oh = MOVDG_ALL((o_), 2, 2, 3, 3, (o_)); \
    _out.v2 = v_f32_sel_eq_i32_b((odd_), 0, v_f32_shuffle_b(_eh, (P_), 0, _eh), v_f32_shuffle_b(_oh, (P_), 0, _oh)); \
    v_convert_f32_to_bf16_all_b(_out); \
})

__local__ float64 XP[128]; // Double-buffered 2 x 4096 keys = 32 KiB VLM

void main(
    tensor scores, tensor cursor, tensor chunk_start,
    tensor probs, tensor ml,
    int T, int scale_bits, int page_off)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 dg = (lid8 >> 6) & 3;
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const uchar256 src_pack = ((dg & 1) << 3) | (l16 >> 1);
    const uchar256 P_PACK = ((src_pack & 7) | ((src_pack >> 3) << 5)) | 0x80;
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 lane2 = lane << 1;
    const int64 lane_odd = lane & 1;
    const int L = 4096;
    const int nvec = 64;
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), cursor));
    const int cs = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), chunk_start)) + page_off;
    const float scale = *(float*)&scale_bits;
    float128 z128;
    z128.v1 = (float64)0.0f;
    z128.v2 = (float64)0.0f;
    const bfloat128 zb = v_convert_f32_to_bf16_all_b(z128);
    const int row0 = idx[0];
    const int row1 = idx[0] + isz[0];

    // Fast path: every row in this TPC's range sees all 4,096 keys (history page).
    // Software-pipeline Sweep 1 of row+1 inside 4-way EXP6 Sweep 2 of row.
    if (p0 + 1 - cs >= L && isz[0] > 0) {
        float64 n0 = -1e30f, n1 = -1e30f, n2 = -1e30f, n3 = -1e30f;
        for (int k = 0; k < nvec; k += 4) {
            const float128 p01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){k << 6, row0, 0, 0, 0}), scores));
            const float128 p23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){(k + 2) << 6, row0, 0, 0, 0}), scores));
            const float64 y0 = p01.v1 * scale, y1 = p01.v2 * scale;
            const float64 y2 = p23.v1 * scale, y3 = p23.v2 * scale;
            XP[k] = y0; XP[k + 1] = y1; XP[k + 2] = y2; XP[k + 3] = y3;
            n0 = v_f32_max_b(n0, y0); n1 = v_f32_max_b(n1, y1);
            n2 = v_f32_max_b(n2, y2); n3 = v_f32_max_b(n3, y3);
        }
        float64 m = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(n0, n1), v_f32_max_b(n2, n3)), P8, P4, P2, P1);
        int xb = 0;

        for (int row = row0; row < row1; ++row) {
            float64 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (row + 1 < row1) {
                const int nb = xb ^ 64;
                const int rnext = row + 1;
                n0 = -1e30f; n1 = -1e30f; n2 = -1e30f; n3 = -1e30f;
                for (int k = 0; k < nvec; k += 4) {
                    // Sweep 1 of row + 1
                    const float128 p01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){k << 6, rnext, 0, 0, 0}), scores));
                    const float128 p23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){(k + 2) << 6, rnext, 0, 0, 0}), scores));
                    const float64 y0 = p01.v1 * scale, y1 = p01.v2 * scale;
                    const float64 y2 = p23.v1 * scale, y3 = p23.v2 * scale;
                    XP[nb + k] = y0; XP[nb + k + 1] = y1; XP[nb + k + 2] = y2; XP[nb + k + 3] = y3;
                    n0 = v_f32_max_b(n0, y0); n1 = v_f32_max_b(n1, y1);
                    n2 = v_f32_max_b(n2, y2); n3 = v_f32_max_b(n3, y3);
                    // Sweep 2 of row (4-way EXP6)
                    const float64 e0 = EXP6(XP[xb + k] - m);
                    const float64 e1 = EXP6(XP[xb + k + 1] - m);
                    const float64 e2 = EXP6(XP[xb + k + 2] - m);
                    const float64 e3 = EXP6(XP[xb + k + 3] - m);
                    s0 = s0 + e0; s1 = s1 + e1; s2 = s2 + e2; s3 = s3 + e3;
                    v_bf16_st_tnsr(((int5){k << 6, row, 0, 0, 0}), probs, PACK_VP(e0, e1, P_PACK, lane_odd));
                    v_bf16_st_tnsr(((int5){(k + 2) << 6, row, 0, 0, 0}), probs, PACK_VP(e2, e3, P_PACK, lane_odd));
                }
                float64 sum = REDUCE64((s0 + s1) + (s2 + s3), P8, P4, P2, P1);
                float64 mn = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(n0, n1), v_f32_max_b(n2, n3)), P8, P4, P2, P1);
                v_f32_st_tnsr(((int5){0, row, 0, 0, 0}), ml, m);
                v_f32_st_tnsr(((int5){64, row, 0, 0, 0}), ml, sum);
                m = mn;
                xb = nb;
            } else {
                for (int k = 0; k < nvec; k += 4) {
                    const float64 e0 = EXP6(XP[xb + k] - m);
                    const float64 e1 = EXP6(XP[xb + k + 1] - m);
                    const float64 e2 = EXP6(XP[xb + k + 2] - m);
                    const float64 e3 = EXP6(XP[xb + k + 3] - m);
                    s0 = s0 + e0; s1 = s1 + e1; s2 = s2 + e2; s3 = s3 + e3;
                    v_bf16_st_tnsr(((int5){k << 6, row, 0, 0, 0}), probs, PACK_VP(e0, e1, P_PACK, lane_odd));
                    v_bf16_st_tnsr(((int5){(k + 2) << 6, row, 0, 0, 0}), probs, PACK_VP(e2, e3, P_PACK, lane_odd));
                }
                float64 sum = REDUCE64((s0 + s1) + (s2 + s3), P8, P4, P2, P1);
                v_f32_st_tnsr(((int5){0, row, 0, 0, 0}), ml, m);
                v_f32_st_tnsr(((int5){64, row, 0, 0, 0}), ml, sum);
            }
        }
        return;
    }

    for (int row = row0; row < row1; ++row) {
        const int t = row - (row / T) * T;
        const int hi = p0 + t + 1;

        if (cs >= hi) {
            for (int k = 0; k < nvec; k += 2) {
                v_bf16_st_tnsr(((int5){k << 6, row, 0, 0, 0}), probs, zb);
            }
            v_f32_st_tnsr(((int5){0, row, 0, 0, 0}), ml, (float64)(-1e30f));
            v_f32_st_tnsr(((int5){64, row, 0, 0, 0}), ml, (float64)0.0f);
            continue;
        }

        const int local_hi = hi - cs;
        if (local_hi >= L) {
            float64 m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
            for (int k = 0; k < nvec; k += 4) {
                const float128 p01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){k << 6, row, 0, 0, 0}), scores));
                const float128 p23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){(k + 2) << 6, row, 0, 0, 0}), scores));
                const float64 x0 = p01.v1 * scale, x1 = p01.v2 * scale;
                const float64 x2 = p23.v1 * scale, x3 = p23.v2 * scale;
                XP[k] = x0; XP[k + 1] = x1; XP[k + 2] = x2; XP[k + 3] = x3;
                m0 = v_f32_max_b(m0, x0); m1 = v_f32_max_b(m1, x1);
                m2 = v_f32_max_b(m2, x2); m3 = v_f32_max_b(m3, x3);
            }
            float64 m = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)), P8, P4, P2, P1);

            float64 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < nvec; k += 4) {
                const float64 e0 = EXP6(XP[k] - m);
                const float64 e1 = EXP6(XP[k + 1] - m);
                const float64 e2 = EXP6(XP[k + 2] - m);
                const float64 e3 = EXP6(XP[k + 3] - m);
                s0 = s0 + e0; s1 = s1 + e1; s2 = s2 + e2; s3 = s3 + e3;
                v_bf16_st_tnsr(((int5){k << 6, row, 0, 0, 0}), probs, PACK_VP(e0, e1, P_PACK, lane_odd));
                v_bf16_st_tnsr(((int5){(k + 2) << 6, row, 0, 0, 0}), probs, PACK_VP(e2, e3, P_PACK, lane_odd));
            }
            float64 sum = REDUCE64((s0 + s1) + (s2 + s3), P8, P4, P2, P1);
            v_f32_st_tnsr(((int5){0, row, 0, 0, 0}), ml, m);
            v_f32_st_tnsr(((int5){64, row, 0, 0, 0}), ml, sum);
        } else {
            const int active_nvec = (local_hi + 63) >> 6;
            const int active_even = (active_nvec + 1) & ~1;
            float64 m0 = -1e30f, m1 = -1e30f;
            for (int k = 0; k < active_even; k += 2) {
                const int j0 = k << 6;
                const int64 jv_e = lane2 + j0;
                const int64 jv_o = jv_e + 1;
                const float128 p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){j0, row, 0, 0, 0}), scores));
                const float64 xe = v_f32_sel_less_i32_b(jv_e, local_hi, p.v1 * scale, -1e30f);
                const float64 xo = v_f32_sel_less_i32_b(jv_o, local_hi, p.v2 * scale, -1e30f);
                XP[k] = xe; XP[k + 1] = xo;
                m0 = v_f32_max_b(m0, xe); m1 = v_f32_max_b(m1, xo);
            }
            float64 m = REDUCE_MAX64(v_f32_max_b(m0, m1), P8, P4, P2, P1);

            float64 s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < active_even; k += 2) {
                const int j0 = k << 6;
                const int64 jv_e = lane2 + j0;
                const int64 jv_o = jv_e + 1;
                const float64 pe = v_f32_sel_less_i32_b(jv_e, local_hi, EXP6(XP[k] - m), 0.0f);
                const float64 po = v_f32_sel_less_i32_b(jv_o, local_hi, EXP6(XP[k + 1] - m), 0.0f);
                s0 = s0 + pe; s1 = s1 + po;
                v_bf16_st_tnsr(((int5){j0, row, 0, 0, 0}), probs, PACK_VP(pe, po, P_PACK, lane_odd));
            }
            for (int k = active_even; k < nvec; k += 2) {
                v_bf16_st_tnsr(((int5){k << 6, row, 0, 0, 0}), probs, zb);
            }
            float64 sum = REDUCE64(s0 + s1, P8, P4, P2, P1);
            v_f32_st_tnsr(((int5){0, row, 0, 0, 0}), ml, m);
            v_f32_st_tnsr(((int5){64, row, 0, 0, 0}), ml, sum);
        }
    }
}
