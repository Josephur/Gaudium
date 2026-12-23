// gaudium_ga_ple: the per-layer inputs of the Gemma 4 E sizes, for every layer of a pass at once:
//   p     = bf16( proj ps )                               the pass input's projection, a block of D channels per layer
//   n     = bf16( p (mean p^2 + eps)^-1/2 w )             the norm of each block
//   e     = bf16( table[id] ts )                          the token's own row, a block per layer
//   out   = bf16( bf16( n + e ) mix )
// Every step rounds as the reference's bf16 tensors do. One layer's rows lie together, the operand its launch reads.
//  in0 proj bf16 {D L, T}   in1 w bf16 {D}   in2 lo bf16 {D L, V0}   in3 hi bf16 {D L, V1}   in4 ids i32 {1, T}
//  out0 out bf16 {D, T, L}
//  lo and hi are the table's rows below V0 and from V0 on: a view holds less than 2^31 elements, the whole table more.
//  D a multiple of 128. An id outside the table adds zeros and loads no row of it.
//  scalars: eps (f32 bits), then ps, ts and mix (bf16 bits in the low half).   index space {T, L}
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }

void main(tensor proj, tensor w, tensor lo, tensor hi, tensor ids, tensor out, int eps_bits, int ps_bits, int ts_bits, int mix_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int D = get_dim_size(w, 0);
    const unsigned V0 = get_dim_size(lo, 1), V1 = get_dim_size(hi, 1);
    const float eps = *(float*)&eps_bits, invd = 1.0f / (float)D;
    const short ps_s = (short)ps_bits, ts_s = (short)ts_bits, mix_s = (short)mix_bits;
    const bfloat128 ps = *(bf16*)&ps_s, ts = *(bf16*)&ts_s, mix = *(bf16*)&mix_s, zero = 0;
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int id = s_i32_ld_g(gen_addr(((int5){0, t, 0, 0, 0}), ids));
        const int up = id - (int)V0;
        // TODO(rusty-bends-overhaul): only a token of the table enables a load, and of one half.
        const bool in_lo = (unsigned)id < V0, in_hi = (unsigned)up < V1;
        for (int l = idx[1]; l < idx[1] + isz[1]; ++l) {
            float64 a1 = 0.f, a2 = 0.f;
            for (int k = 0; k < D; k += 128) {
                const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_mul_b(v_bf16_ld_tnsr_b(((int5){l * D + k, t, 0, 0, 0}), proj), ps));
                a1 = a1 + f.v1 * f.v1; a2 = a2 + f.v2 * f.v2;
            }
            const float64 s = v_rsqrt_f32(REDUCE64(a1 + a2, P8, P4, P2, P1) * invd + eps);
            for (int k = 0; k < D; k += 128) {
                const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_mul_b(v_bf16_ld_tnsr_b(((int5){l * D + k, t, 0, 0, 0}), proj), ps));
                const float128 g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){k, 0, 0, 0, 0}), w));
                float128 n; n.v1 = f.v1 * s * g.v1; n.v2 = f.v2 * s * g.v2;
                bfloat128 e = v_bf16_ld_tnsr_b(((int5){l * D + k, id, 0, 0, 0}), lo, 0, zero, in_lo);
                e = v_bf16_mul_b(v_bf16_ld_tnsr_b(((int5){l * D + k, up, 0, 0, 0}), hi, 0, e, in_hi), ts);
                v_bf16_st_tnsr(((int5){k, t, l, 0, 0}), out, v_bf16_mul_b(v_convert_f32_to_bf16_all_b(n) + e, mix));
            }
        }
    }
}
