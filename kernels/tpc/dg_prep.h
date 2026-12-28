#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define RBF(a, b) ({ float128 _p; _p.v1 = (a); _p.v2 = (b); v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(_p)); })

// The XOR fold produces the same sum in all 16 lanes of a dual group.
// Interleave four independent heads before rsqrt and broadcast each scale locally.
#define PREPARE_FOUR(input, weight) { \
    float128 values[4]; \
    float64 sums = 0.f; \
    _Pragma("unroll") for (int j = 0; j < 4; ++j) { \
        const int5 at = {128 * (base + j), t, 0, 0, 0}; \
        const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, input)); \
        values[j] = x; \
        const float64 ss = REDUCE64(x.v1 * x.v1 + x.v2 * x.v2, P8, P4, P2, P1); \
        sums = v_f32_sel_eq_i32_b(lane & 3, j, ss, sums); \
    } \
    const float64 scales = v_rsqrt_f32(sums * inv128 + eps); \
    _Pragma("unroll") for (int j = 0; j < 4; ++j) { \
        const float64 r = v_f32_shuffle_b(scales, (uchar256)(0x80 | j), 0, scales); \
        const float128 x = RBF(values[j].v1 * r * weight.v1, values[j].v2 * r * weight.v2); \
        const float64 r1 = MOVDG_ALL(x.v1, 2, 3, 0, 1, x.v1) * rsign; \
        const float64 r2 = MOVDG_ALL(x.v2, 2, 3, 0, 1, x.v2) * rsign; \
        const float128 a = RBF(x.v1 * cf.v1, x.v2 * cf.v2); \
        const float128 b = RBF(r1 * sf.v1, r2 * sf.v2); \
        out[j] = v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(a, b.v1, b.v2)); \
    } \
}

#ifdef DG_QUERY
void main(
    tensor q, tensor k, tensor v, tensor cursor, tensor rope_c, tensor rope_s,
    tensor qw, tensor kw, tensor q_out, tensor k_cache, tensor v_cache,
    int T, int eps_bits, int ring)
#else
void main(
    tensor k, tensor v, tensor cursor, tensor rope_c, tensor rope_s, tensor kw,
    tensor k_cache, tensor v_cache, int T, int eps_bits, int ring)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    // For rotate_half on head_dim=128: lower 32 lanes (ch 0..63) get -upper, upper 32 lanes (ch 64..127) get +lower.
    const float64 rsign = v_f32_sel_less_i32_b(lane, 32, -1.0f, 1.0f);
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), cursor));
    const float eps = *(float*)&eps_bits;
    const float inv128 = 1.0f / 128.0f;
#ifdef DG_QUERY
    const float128 qwv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, 0, 0, 0, 0}), qw));
#endif
    const float128 kwv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, 0, 0, 0, 0}), kw));

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int pos = p0 + t;
        const int slot = (ring > 0) ? (pos % ring) : pos;
        const int vp = (slot & ~127) | ((slot & 63) << 1) | ((slot >> 6) & 1);
        const float128 cf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, pos, 0, 0, 0}), rope_c));
        const float128 sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, pos, 0, 0, 0}), rope_s));

#ifdef DG_QUERY
        for (int base = 0; base < 32; base += 4) {
            bfloat128 out[4];
            PREPARE_FOUR(q, qwv)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                v_bf16_st_tnsr(((int5){0, j * T + t, base >> 2, 0, 0}), q_out, out[j]);
        }
#endif
        for (int base = 0; base < 8; base += 4) {
            bfloat128 out[4];
            PREPARE_FOUR(k, kwv)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = base + j;
                v_bf16_st_tnsr(((int5){0, slot, g, 0, 0}), k_cache, out[j]);
                const bfloat128 vb = v_bf16_ld_tnsr_b(((int5){g * 128, t, 0, 0, 0}), v);
                v_bf16_st_tnsr(((int5){0, vp, g, 0, 0}), v_cache, vb);
            }
        }
    }
}
