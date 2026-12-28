// gaudium_mg_embed: Muse Glimmer token embedding lookup + weightless RMSNorm.
// Matches MuseGlimmerTextNormedEmbedding in modeling_muse_glimmer.py:
//   x = embed_tokens[ids[t]]  (bf16)
//   y = bf16( f32(x) * rsqrt(mean(f32(x)^2) + eps) )
// in0 table bf16 {C, V}, in1 ids i32 {T}, out0 out bf16 {C, T}.
// C is a multiple of 128 (6656 = 52 * 128). index space {T}. scalar: eps_bits (f32 bits).
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }

void main(tensor table, tensor ids, tensor out, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int C = get_dim_size(table, 0);
    const unsigned V = (unsigned)get_dim_size(table, 1);
    const float eps = *(float*)&eps_bits;
    const float invc = 1.0f / (float)C;

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int tok = s_i32_ld_g((__global__ int*)gen_addr(((int5){t, 0, 0, 0, 0}), ids));
        const bool valid = (unsigned)tok < V;
        const int row = valid ? tok : 0;
        float128 acc;
        acc.v1 = 0.f;
        acc.v2 = 0.f;
        #pragma unroll 4
        for (int i = 0; i < C / 128; ++i) {
            const int k = i * 128;
            const bfloat128 xb = v_bf16_ld_tnsr_b(((int5){k, row, 0, 0, 0}), table, 0, (bfloat128)0, valid);
            const float128 xf = v_convert_bf16_to_f32_all_b(xb);
            const float128 sq = v_f32_mul_x2_b(xf, xf.v1, xf.v2);
            acc = v_f32_add_x2_b(acc, sq.v1, sq.v2);
        }
        const float64 s = v_rsqrt_f32(REDUCE64(acc.v1 + acc.v2, P8, P4, P2, P1) * invc + eps);
        #pragma unroll 4
        for (int i = 0; i < C / 128; ++i) {
            const int k = i * 128;
            const bfloat128 xb = v_bf16_ld_tnsr_b(((int5){k, row, 0, 0, 0}), table, 0, (bfloat128)0, valid);
            const float128 xf = v_convert_bf16_to_f32_all_b(xb);
            const float128 o = v_f32_mul_x2_b(xf, s, s);
            v_bf16_st_tnsr(((int5){k, t, 0, 0, 0}), out, v_convert_f32_to_bf16_all_b(o));
        }
    }
}
