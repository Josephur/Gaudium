// gaudium_mg_softmax: Muse Glimmer causal + optional sliding-window softmax over KV_LEN <= 32768.
// Zero SFU LUTs (Cody-Waite polynomial exp). Outputs interleaved bf16 probabilities matching
// mg_attn_prep's vpos(pos) V-cache layout.
// Early-stops max/sum/exp loops when active_nvec < nvec (linear or pre-wrap SWA ring).
// in0 scores f32 {KV_LEN, R, H} (R = G * T), in1 cursor i32 {1}, out0 probs bf16 {KV_LEN, R, H}.
// index space 1-D {H * R}. scalars: T, window (2048 for SWA, 0 for full), scale_bits (1/sqrt(128)),
// block (0: causal hi = pos + 1; 1: bidirectional draft block, hi = p0 + T),
// ring (0: linear keys 0..L-1; >0: SWA ring of length ring where slot = pos % ring).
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
#define EXPD(d_) ({ float64 _d = v_f32_max_b((d_), -87.0f); \
    float64 _z = v_f32_nearbyint_b(_d * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 _r = v_f32_mac_b(_z, -0.693359375f, _d, 0, 1, 0); _r = v_f32_mac_b(_z, 2.12194440e-4f, _r, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.04166822507977486f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)0.1666642129421234f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.49999991059303284f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })
#define RECIP(a_) ({ float64 _a = (a_); float64 _q = v_reciprocal_f32(_a); _q + _q * (1.0f - _a * _q); })

__local__ float64 XV[64]; // up to 4096 keys (16 KiB VLM)

void main(tensor scores, tensor cursor, tensor probs, int T, int window, int scale_bits, int block, int ring)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int L = get_dim_size(scores, 0);
    const int R = get_dim_size(scores, 1);
    const int nvec = L >> 6;
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), cursor));
    const float scale = *(float*)&scale_bits;
    const int end_pos = p0 + T;
    const int base_epoch = (ring > 0) ? ((end_pos / ring) * ring) : 0;
    const int rem = (ring > 0) ? (end_pos - base_epoch) : 0;
    const int prev_base = base_epoch - ring;
    const int pre_wrap = (ring == 0) || (end_pos < ring);
    float128 z128;
    z128.v1 = (float64)0.0f;
    z128.v2 = (float64)0.0f;
    const bfloat128 zb = v_convert_f32_to_bf16_all_b(z128);

    for (int pp = idx[0]; pp < idx[0] + isz[0]; ++pp) {
        const int g = pp / R;
        const int row = pp - g * R;
        const int t = row - (row / T) * T;
        const int pos = p0 + t;
        const int lo = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
        const int hi = block ? (p0 + T) : (pos + 1);

        if (nvec <= 64) {
            const int active = (pre_wrap && hi < L) ? ((hi + 63) >> 6) : nvec;
            const int active_even = (active + 1) & ~1;
            const int end_k = (active_even < nvec) ? active_even : nvec;
            float64 m = -1e30f;
            for (int k = 0; k < active; ++k) {
                const int j0 = k << 6;
                const int64 jv = lane + j0;
                const int64 jpos = (ring > 0)
                    ? v_i32_sel_less_i32_b(jv, rem, jv + base_epoch, jv + prev_base)
                    : jv;
                const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                const float64 v1 = v_f32_sel_less_i32_b(jpos, hi, x, -1e30f);
                const float64 v2 = v_f32_sel_geq_i32_b(jpos, lo, v1, -1e30f);
                XV[k] = v2;
                m = v_f32_max_b(m, v2);
            }
            m = REDUCE_MAX64(m, P8, P4, P2, P1);

            float64 sum = 0.f;
            for (int k = 0; k < active; ++k) {
                const int j0 = k << 6;
                const int64 jv = lane + j0;
                const int64 jpos = (ring > 0)
                    ? v_i32_sel_less_i32_b(jv, rem, jv + base_epoch, jv + prev_base)
                    : jv;
                const float64 e0 = EXPD(XV[k] - m);
                const float64 e1 = v_f32_sel_less_i32_b(jpos, hi, e0, 0.f);
                const float64 e2 = v_f32_sel_geq_i32_b(jpos, lo, e1, 0.f);
                XV[k] = e2;
                sum = sum + e2;
            }
            if (active < end_k) {
                XV[active] = (float64)0.0f;
            }
            sum = REDUCE64(sum, P8, P4, P2, P1);
            const float64 inv = RECIP(sum);

            for (int k = 0; k < end_k; k += 2) {
                float128 pr;
                pr.v1 = XV[k] * inv;
                pr.v2 = XV[k + 1] * inv;
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs, v_convert_f32_to_bf16_all_b(pr));
            }
            for (int k = end_k; k < nvec; k += 2) {
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs, zb);
            }
        } else {
            float64 m = -1e30f;
            for (int k = 0; k < nvec; ++k) {
                const int j0 = k << 6;
                const int64 jv = lane + j0;
                const int64 jpos = (ring > 0)
                    ? v_i32_sel_less_i32_b(jv, rem, jv + base_epoch, jv + prev_base)
                    : jv;
                const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                const float64 v1 = v_f32_sel_less_i32_b(jpos, hi, x, -1e30f);
                const float64 v2 = v_f32_sel_geq_i32_b(jpos, lo, v1, -1e30f);
                m = v_f32_max_b(m, v2);
            }
            m = REDUCE_MAX64(m, P8, P4, P2, P1);

            float64 sum = 0.f;
            for (int k = 0; k < nvec; ++k) {
                const int j0 = k << 6;
                const int64 jv = lane + j0;
                const int64 jpos = (ring > 0)
                    ? v_i32_sel_less_i32_b(jv, rem, jv + base_epoch, jv + prev_base)
                    : jv;
                const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                const float64 v1 = v_f32_sel_less_i32_b(jpos, hi, x, -1e30f);
                const float64 v2 = v_f32_sel_geq_i32_b(jpos, lo, v1, -1e30f);
                const float64 e0 = EXPD(v2 - m);
                const float64 e1 = v_f32_sel_less_i32_b(jpos, hi, e0, 0.f);
                const float64 e2 = v_f32_sel_geq_i32_b(jpos, lo, e1, 0.f);
                sum = sum + e2;
            }
            sum = REDUCE64(sum, P8, P4, P2, P1);
            const float64 inv = RECIP(sum);

            for (int k = 0; k < nvec; k += 2) {
                float128 pr;
                {
                    const int j0 = k << 6;
                    const int64 jv = lane + j0;
                    const int64 jpos = (ring > 0)
                        ? v_i32_sel_less_i32_b(jv, rem, jv + base_epoch, jv + prev_base)
                        : jv;
                    const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                    const float64 v1 = v_f32_sel_less_i32_b(jpos, hi, x, -1e30f);
                    const float64 v2 = v_f32_sel_geq_i32_b(jpos, lo, v1, -1e30f);
                    const float64 e0 = EXPD(v2 - m);
                    const float64 e1 = v_f32_sel_less_i32_b(jpos, hi, e0, 0.f);
                    pr.v1 = v_f32_sel_geq_i32_b(jpos, lo, e1, 0.f) * inv;
                }
                {
                    const int j0 = (k + 1) << 6;
                    const int64 jv = lane + j0;
                    const int64 jpos = (ring > 0)
                        ? v_i32_sel_less_i32_b(jv, rem, jv + base_epoch, jv + prev_base)
                        : jv;
                    const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                    const float64 v1 = v_f32_sel_less_i32_b(jpos, hi, x, -1e30f);
                    const float64 v2 = v_f32_sel_geq_i32_b(jpos, lo, v1, -1e30f);
                    const float64 e0 = EXPD(v2 - m);
                    const float64 e1 = v_f32_sel_less_i32_b(jpos, hi, e0, 0.f);
                    pr.v2 = v_f32_sel_geq_i32_b(jpos, lo, e1, 0.f) * inv;
                }
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs, v_convert_f32_to_bf16_all_b(pr));
            }
        }
    }
}
