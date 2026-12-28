// gaudium_mg_attn_prep_batch: Per-lane batched Muse Glimmer Q/K weightless RMSNorm,
// Q * qk_scale_factor (3.87), conditional half-split RoPE (sliding layers only; NoPE when use_rope == 0),
// and per-lane K/V scatter into [128, KV_LEN, 2, B] caches. Idle lanes (cursors[b] < 0) skip KV scatter.
// V rows are scattered into interleaved 128-row order matching mg_softmax_batch:
//   vpos(slot) = (slot & ~127) | ((slot & 63) << 1) | ((slot >> 6) & 1)
// in0 q bf16 {4096, B}, in1 kv bf16 {512, B}, in2 cursors i32 {B},
// in3 rope_c bf16 {128, MAX_POS}, in4 rope_s bf16 {128, MAX_POS},
// out0 q_out bf16 {128, 16, 2, B},
// out1 k_cache bf16 {128, KV_LEN, 2, B},
// out2 v_cache bf16 {128, KV_LEN, 2, B}.
// index space 1-D {B}. scalars: eps_bits, qk_scale_bits, use_rope, ring (0=linear global, >0=SWA ring).
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
static inline float128 rounded_product(float128 x, float64 even, float64 odd)
{
    const float128 prod = v_f32_mul_x2_b(x, even, odd);
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(prod));
}

void main(
    tensor q, tensor kv, tensor cursors, tensor rope_c, tensor rope_s,
    tensor q_out, tensor k_cache, tensor v_cache,
    int eps_bits, int qk_scale_bits, int use_rope, int ring)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const float64 rsign = v_f32_sel_less_i32_b(lane, 32, -1.0f, 1.0f);
    const float eps = *(float*)&eps_bits;
    const float qk_scale = *(float*)&qk_scale_bits;
    const float inv128 = 1.0f / 128.0f;

    for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr(((int5){b, 0, 0, 0, 0}), cursors));
        if (pos < 0) {
            continue;
        }
        const int slot = (ring > 0) ? (pos % ring) : pos;
        const int vp = (slot & ~127) | ((slot & 63) << 1) | ((slot >> 6) & 1);
        float128 cf, sf;
        if (use_rope) {
            cf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, pos, 0, 0, 0}), rope_c));
            sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, pos, 0, 0, 0}), rope_s));
        }

        // The XOR fold duplicates the sum within each 16-lane dual group.
        // Pack one lane per head in each group, then broadcast its scale locally.
        const int64 slot8 = lane & 7;
        for (int base = 0; base < 32; base += 8) {
            float128 qv[8];
            float64 norm[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int5 at = {(base + j) * 128, b, 0, 0, 0};
                const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, q));
                qv[j] = f;
                norm[j] = REDUCE64(f.v1 * f.v1 + f.v2 * f.v2, P8, P4, P2, P1);
            }
            // For the second quartet broadcast from the same lane that a
            // four-head group would use, including exceptional inputs.
#pragma unroll
            for (int j = 4; j < 8; ++j)
                norm[j] = v_f32_shuffle_b(norm[j], (uchar256)(0x80 | (j - 4)), 0, norm[j]);
            float64 sums = norm[0];
#pragma unroll
            for (int j = 1; j < 8; ++j)
                sums = v_f32_sel_eq_i32_b(slot8, j, norm[j], sums);
            const float64 scales = v_rsqrt_f32(sums * inv128 + eps);
            bfloat128 output[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float128 qf = qv[j];
                const float64 s = v_f32_shuffle_b(scales, (uchar256)(0x80 | j), 0, scales);
                const float128 qn = rounded_product(qf, s, s);
                float128 qs = rounded_product(qn, qk_scale, qk_scale);
                if (use_rope) {
                    const float64 r1 = MOVDG_ALL(qs.v1, 2, 3, 0, 1, qs.v1) * rsign;
                    const float64 r2 = MOVDG_ALL(qs.v2, 2, 3, 0, 1, qs.v2) * rsign;
                    const float128 a = rounded_product(qs, cf.v1, cf.v2);
                    float128 rot; rot.v1 = r1; rot.v2 = r2;
                    const float128 bb = rounded_product(rot, sf.v1, sf.v2);
                    qs = v_f32_add_x2_b(a, bb.v1, bb.v2);
                }
                output[j] = v_convert_f32_to_bf16_all_b(qs);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int h = base + j;
                const int g = h >> 4;
                const int hl = h & 15;
                v_bf16_st_tnsr(((int5){0, hl, g, b, 0}), q_out, output[j]);
            }
        }
        // Keep one reciprocal square-root lookup site for both key heads.
#pragma nounroll
        for (int g = 0; g < 2; ++g) {
            const float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){g * 128, b, 0, 0, 0}), kv));
            const float64 s = v_rsqrt_f32(REDUCE64(kf.v1 * kf.v1 + kf.v2 * kf.v2, P8, P4, P2, P1) * inv128 + eps);
            float128 kn = rounded_product(kf, s, s);
            if (use_rope) {
                const float64 r1 = MOVDG_ALL(kn.v1, 2, 3, 0, 1, kn.v1) * rsign;
                const float64 r2 = MOVDG_ALL(kn.v2, 2, 3, 0, 1, kn.v2) * rsign;
                const float128 a = rounded_product(kn, cf.v1, cf.v2);
                float128 rot; rot.v1 = r1; rot.v2 = r2;
                const float128 bb = rounded_product(rot, sf.v1, sf.v2);
                kn = v_f32_add_x2_b(a, bb.v1, bb.v2);
            }
            v_bf16_st_tnsr(((int5){0, slot, g, b, 0}), k_cache, v_convert_f32_to_bf16_all_b(kn));

            const bfloat128 vb = v_bf16_ld_tnsr_b(((int5){256 + g * 128, b, 0, 0, 0}), kv);
            v_bf16_st_tnsr(((int5){0, vp, g, b, 0}), v_cache, vb);
        }
    }
}
