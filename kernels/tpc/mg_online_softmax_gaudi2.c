// gaudium_mg_online_softmax: Muse Glimmer chunked causal online-softmax over a 16384-key chunk.
// Single-EXPD FlashAttention-2 formulation: outputs UNNORMALIZED exp(s - m) in [0, 1] into
// probs0 (0..8192) and probs1 (8192..16384), plus (m, l) in ml {128, R, 2}; mg_online_accum
// divides by l once on 128 elements (2x fewer EXPDs, 1 fewer full-score HBM read pass).
// in0 scores f32 {16384, R, 2} (R = 16 * T), in1 cursor i32 {1}, in2 chunk_start i32 {64},
// out0 probs0 bf16 {8192, R, 2}, out1 probs1 bf16 {8192, R, 2}, out2 ml f32 {128, R, 2}.
// index space 1-D {2 * R}. scalars: T, scale_bits (1/sqrt(128)).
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

void main(
    tensor scores, tensor cursor, tensor chunk_start,
    tensor probs0, tensor probs1, tensor ml,
    int T, int scale_bits)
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
    const int half_nvec = nvec >> 1;
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), cursor));
    const int cs = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), chunk_start));
    const float scale = *(float*)&scale_bits;
    float128 z128;
    z128.v1 = (float64)0.0f;
    z128.v2 = (float64)0.0f;
    const bfloat128 zb = v_convert_f32_to_bf16_all_b(z128);

    for (int pp = idx[0]; pp < idx[0] + isz[0]; ++pp) {
        const int g = pp / R;
        const int row = pp - g * R;
        const int t = row - (row / T) * T;
        const int hi = p0 + t + 1;

        if (cs >= hi) {
            for (int k = 0; k < half_nvec; k += 2) {
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs0, zb);
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs1, zb);
            }
            v_f32_st_tnsr(((int5){0, row, g, 0, 0}), ml, (float64)(-1e30f));
            v_f32_st_tnsr(((int5){64, row, g, 0, 0}), ml, (float64)0.0f);
            continue;
        }

        const int local_hi = hi - cs;
        if (local_hi >= L) {
            // Pass 1: max
            float64 m = -1e30f;
            for (int k = 0; k < nvec; ++k) {
                const float64 x = v_f32_ld_tnsr_b(((int5){k << 6, row, g, 0, 0}), scores) * scale;
                m = v_f32_max_b(m, x);
            }
            m = REDUCE_MAX64(m, P8, P4, P2, P1);

            // Pass 2: single EXPD pass — accumulate sum AND store unnormalized probs0/probs1
            float64 sum = 0.0f;
            for (int k = 0; k < half_nvec; k += 2) {
                float128 pr;
                const float64 x1 = v_f32_ld_tnsr_b(((int5){k << 6, row, g, 0, 0}), scores) * scale;
                const float64 x2 = v_f32_ld_tnsr_b(((int5){(k + 1) << 6, row, g, 0, 0}), scores) * scale;
                pr.v1 = EXPD(x1 - m);
                pr.v2 = EXPD(x2 - m);
                sum = sum + pr.v1 + pr.v2;
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs0, v_convert_f32_to_bf16_all_b(pr));
            }
            for (int k = 0; k < half_nvec; k += 2) {
                float128 pr;
                const int kk = k + half_nvec;
                const float64 x1 = v_f32_ld_tnsr_b(((int5){kk << 6, row, g, 0, 0}), scores) * scale;
                const float64 x2 = v_f32_ld_tnsr_b(((int5){(kk + 1) << 6, row, g, 0, 0}), scores) * scale;
                pr.v1 = EXPD(x1 - m);
                pr.v2 = EXPD(x2 - m);
                sum = sum + pr.v1 + pr.v2;
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs1, v_convert_f32_to_bf16_all_b(pr));
            }
            sum = REDUCE64(sum, P8, P4, P2, P1);
            v_f32_st_tnsr(((int5){0, row, g, 0, 0}), ml, m);
            v_f32_st_tnsr(((int5){64, row, g, 0, 0}), ml, sum);
        } else {
            const int active_nvec = (local_hi + 63) >> 6;
            const int active_even = (active_nvec + 1) & ~1;
            const int p0_end = (active_even < half_nvec) ? active_even : half_nvec;

            // Pass 1: max over active vectors only
            float64 m = -1e30f;
            for (int k = 0; k < active_nvec; ++k) {
                const int j0 = k << 6;
                const int64 jv = lane + j0;
                const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                const float64 v = v_f32_sel_less_i32_b(jv, local_hi, x, -1e30f);
                m = v_f32_max_b(m, v);
            }
            m = REDUCE_MAX64(m, P8, P4, P2, P1);

            // Pass 2: single EXPD pass over active vectors + zero-fill masked tail
            float64 sum = 0.0f;
            for (int k = 0; k < p0_end; k += 2) {
                float128 pr;
                {
                    const int j0 = k << 6;
                    const int64 jv = lane + j0;
                    const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                    const float64 v = v_f32_sel_less_i32_b(jv, local_hi, x, -1e30f);
                    pr.v1 = v_f32_sel_less_i32_b(jv, local_hi, EXPD(v - m), 0.0f);
                }
                {
                    const int j0 = (k + 1) << 6;
                    const int64 jv = lane + j0;
                    const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                    const float64 v = v_f32_sel_less_i32_b(jv, local_hi, x, -1e30f);
                    pr.v2 = v_f32_sel_less_i32_b(jv, local_hi, EXPD(v - m), 0.0f);
                }
                sum = sum + pr.v1 + pr.v2;
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs0, v_convert_f32_to_bf16_all_b(pr));
            }
            for (int k = p0_end; k < half_nvec; k += 2) {
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs0, zb);
            }
            const int p1_end = (active_even > half_nvec) ? (active_even - half_nvec) : 0;
            for (int k = 0; k < p1_end; k += 2) {
                float128 pr;
                const int kk = k + half_nvec;
                {
                    const int j0 = kk << 6;
                    const int64 jv = lane + j0;
                    const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                    const float64 v = v_f32_sel_less_i32_b(jv, local_hi, x, -1e30f);
                    pr.v1 = v_f32_sel_less_i32_b(jv, local_hi, EXPD(v - m), 0.0f);
                }
                {
                    const int j0 = (kk + 1) << 6;
                    const int64 jv = lane + j0;
                    const float64 x = v_f32_ld_tnsr_b(((int5){j0, row, g, 0, 0}), scores) * scale;
                    const float64 v = v_f32_sel_less_i32_b(jv, local_hi, x, -1e30f);
                    pr.v2 = v_f32_sel_less_i32_b(jv, local_hi, EXPD(v - m), 0.0f);
                }
                sum = sum + pr.v1 + pr.v2;
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs1, v_convert_f32_to_bf16_all_b(pr));
            }
            for (int k = p1_end; k < half_nvec; k += 2) {
                v_bf16_st_tnsr(((int5){k << 6, row, g, 0, 0}), probs1, zb);
            }
            sum = REDUCE64(sum, P8, P4, P2, P1);
            v_f32_st_tnsr(((int5){0, row, g, 0, 0}), ml, m);
            v_f32_st_tnsr(((int5){64, row, g, 0, 0}), ml, sum);
        }
    }
}
