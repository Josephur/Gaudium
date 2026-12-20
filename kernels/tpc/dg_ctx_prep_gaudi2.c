// gaudium_dg_ctx_prep: DFlash2 context-K preparation for one drafter layer.
// Per-head RMSNorm (with weights) + half-split RoPE on K, then K/V scatter into
// the layer's drafter KV cache. V uses the interleaved vpos layout of mg_softmax.
// in0 k bf16 {1024, T}, in1 v bf16 {1024, T}, in2 cursor i32 {1},
// in3 rope_c bf16 {128, MAX_CTX}, in4 rope_s bf16 {128, MAX_CTX}, in5 kw bf16 {128},
// out0 k_cache bf16 {128, MAX_CTX, 8}, out1 v_cache bf16 {128, MAX_CTX, 8}.
// index space {T}. scalars: T, eps_bits, ring (0=linear, >0=SWA ring size).
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define RBF(a, b) ({ float128 _p; _p.v1 = (a); _p.v2 = (b); v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(_p)); })

void main(
    tensor k, tensor v, tensor cursor, tensor rope_c, tensor rope_s, tensor kw,
    tensor k_cache, tensor v_cache, int T, int eps_bits, int ring)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const float64 rsign = v_f32_sel_less_i32_b(lane, 32, -1.0f, 1.0f);
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), cursor));
    const float eps = *(float*)&eps_bits;
    const float inv128 = 1.0f / 128.0f;
    const float128 kwv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, 0, 0, 0, 0}), kw));

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int pos = p0 + t;
        const int slot = (ring > 0) ? (pos % ring) : pos;
        const int vp = (slot & ~127) | ((slot & 63) << 1) | ((slot >> 6) & 1);
        const float128 cf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, pos, 0, 0, 0}), rope_c));
        const float128 sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, pos, 0, 0, 0}), rope_s));

        for (int g = 0; g < 8; ++g) {
            const float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){g * 128, t, 0, 0, 0}), k));
            const float64 s = v_rsqrt_f32(REDUCE64(kf.v1 * kf.v1 + kf.v2 * kf.v2, P8, P4, P2, P1) * inv128 + eps);
            float128 kn;
            kn.v1 = kf.v1 * s * kwv.v1;
            kn.v2 = kf.v2 * s * kwv.v2;
            kn = RBF(kn.v1, kn.v2);
            const float64 r1 = MOVDG_ALL(kn.v1, 2, 3, 0, 1, kn.v1) * rsign;
            const float64 r2 = MOVDG_ALL(kn.v2, 2, 3, 0, 1, kn.v2) * rsign;
            const float128 a = RBF(kn.v1 * cf.v1, kn.v2 * cf.v2);
            const float128 b = RBF(r1 * sf.v1, r2 * sf.v2);
            kn.v1 = a.v1 + b.v1;
            kn.v2 = a.v2 + b.v2;
            v_bf16_st_tnsr(((int5){0, slot, g, 0, 0}), k_cache, v_convert_f32_to_bf16_all_b(kn));

            const bfloat128 vb = v_bf16_ld_tnsr_b(((int5){g * 128, t, 0, 0, 0}), v);
            v_bf16_st_tnsr(((int5){0, vp, g, 0, 0}), v_cache, vb);
        }
    }
}
