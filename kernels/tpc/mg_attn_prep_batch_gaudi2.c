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
#define RBF(a, b) ({ float128 _p; _p.v1 = (a); _p.v2 = (b); v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(_p)); })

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

        for (int h = 0; h < 32; ++h) {
            const float128 qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){h * 128, b, 0, 0, 0}), q));
            const float64 s = v_rsqrt_f32(REDUCE64(qf.v1 * qf.v1 + qf.v2 * qf.v2, P8, P4, P2, P1) * inv128 + eps);
            const float128 qn = RBF(qf.v1 * s, qf.v2 * s);
            float128 qs = RBF(qn.v1 * qk_scale, qn.v2 * qk_scale);
            if (use_rope) {
                const float64 r1 = MOVDG_ALL(qs.v1, 2, 3, 0, 1, qs.v1) * rsign;
                const float64 r2 = MOVDG_ALL(qs.v2, 2, 3, 0, 1, qs.v2) * rsign;
                const float128 a = RBF(qs.v1 * cf.v1, qs.v2 * cf.v2);
                const float128 bb = RBF(r1 * sf.v1, r2 * sf.v2);
                qs.v1 = a.v1 + bb.v1;
                qs.v2 = a.v2 + bb.v2;
            }
            const int g = h >> 4;
            const int hl = h & 15;
            v_bf16_st_tnsr(((int5){0, hl, g, b, 0}), q_out, v_convert_f32_to_bf16_all_b(qs));
        }

        for (int g = 0; g < 2; ++g) {
            const float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){g * 128, b, 0, 0, 0}), kv));
            const float64 s = v_rsqrt_f32(REDUCE64(kf.v1 * kf.v1 + kf.v2 * kf.v2, P8, P4, P2, P1) * inv128 + eps);
            float128 kn = RBF(kf.v1 * s, kf.v2 * s);
            if (use_rope) {
                const float64 r1 = MOVDG_ALL(kn.v1, 2, 3, 0, 1, kn.v1) * rsign;
                const float64 r2 = MOVDG_ALL(kn.v2, 2, 3, 0, 1, kn.v2) * rsign;
                const float128 a = RBF(kn.v1 * cf.v1, kn.v2 * cf.v2);
                const float128 bb = RBF(r1 * sf.v1, r2 * sf.v2);
                kn.v1 = a.v1 + bb.v1;
                kn.v2 = a.v2 + bb.v2;
            }
            v_bf16_st_tnsr(((int5){0, slot, g, b, 0}), k_cache, v_convert_f32_to_bf16_all_b(kn));

            const bfloat128 vb = v_bf16_ld_tnsr_b(((int5){256 + g * 128, b, 0, 0, 0}), kv);
            v_bf16_st_tnsr(((int5){0, vp, g, b, 0}), v_cache, vb);
        }
    }
}
