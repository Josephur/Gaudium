// attn_cols_finish: the attention output of a prompt tile from the running sums of attn_cols_fold: each row's summed value
// product divided by its summed weight, one row per query row again.
// The sums hold one row per channel and one lane per query row. A 64 x 64 block of them (64 channels of one parity, 64 query
// rows) is transposed in the vector registers: six exchange stages, each moving the lanes whose index has one bit set between
// the two rows of a pair that differ in the same bit.
//  in0 acc f32 {R, C, B}: D channels (a multiple of 128), then NB = C - D rows of row sums as attn_cols_exp stores them:
//                         a row's weight is the total of the NB rows, and within each 128 query rows the even rows come
//                         first, then the odd ones
//  out0 out f32 {D, R, B}: lanes 0 .. 63 of a 128-channel block hold its even channels, lanes 64 .. 127 its odd channels
//                              (the order of a pair of f32 vectors that converts to one bf16 vector)
// index space {R / 64, B}: 64 query rows of one batch entry.
#define WR(w0, w1, w2, w3) MkWrA(w0, w1, w2, w3)
#define RECIP(a_) ({ float64 _a = (a_); float64 _q = v_reciprocal_f32(_a); _q + _q * (1.0f - _a * _q); })
__local__ float64 X[64];
// X[i][l] <-> X[l][i]. Stage s exchanges, in every pair (X[i], X[i + s]) with bit s of i clear, the lanes with bit s set
// of the first with the lanes with bit s clear of the second: lane l ^ s of the other vector. Eight pairs at a time, all
// their loads ahead of their stores, so that the pairs of a group overlap.
#define PAIRS(s_, FIRST, SECOND) \
    for (int _g = 0; _g < 32; _g += 8) { \
        float64 _a[8], _c[8]; \
        _Pragma("clang loop unroll(full)") for (int _u = 0; _u < 8; ++_u) { \
            const int _p = _g + _u, _i = ((_p & ~((s_) - 1)) << 1) | (_p & ((s_) - 1)); _a[_u] = X[_i]; _c[_u] = X[_i + (s_)]; } \
        _Pragma("clang loop unroll(full)") for (int _u = 0; _u < 8; ++_u) { \
            const float64 a = _a[_u], c = _c[_u]; _a[_u] = FIRST; _c[_u] = SECOND; } \
        _Pragma("clang loop unroll(full)") for (int _u = 0; _u < 8; ++_u) { \
            const int _p = _g + _u, _i = ((_p & ~((s_) - 1)) << 1) | (_p & ((s_) - 1)); X[_i] = _a[_u]; X[_i + (s_)] = _c[_u]; } }
static inline void transpose64(const uchar256 lid)
{
    const uchar256 l16 = (lid >> 2) & 15;
#define STAGE(s_) { \
        const uchar256 _src = l16 ^ (unsigned char)(s_); \
        const uchar256 _pat = ((_src & 7) | ((_src >> 3) << 5)) | 0x80; \
        const bool64 _set = to_bool64(v_u8_cmp_eq_b(l16 & (unsigned char)(s_), (unsigned char)(s_))); \
        PAIRS(s_, v_f32_shuffle_vb(c, _pat, 0, a, _set, 0), v_f32_shuffle_vb(a, _pat, 0, c, _set, 1)) }
    STAGE(1) STAGE(2) STAGE(4) STAGE(8)
#undef STAGE
    PAIRS(16, v_f32_mov_dual_group_all_b(c, 0xFFFFFFFF, 0, 0, 0, 2, WR(0, 3, 0, 3), a),
              v_f32_mov_dual_group_all_b(a, 0xFFFFFFFF, 1, 0, 3, 0, WR(3, 0, 3, 0), c))
    PAIRS(32, v_f32_mov_dual_group_all_b(c, 0xFFFFFFFF, 0, 0, 0, 1, WR(0, 0, 3, 3), a),
              v_f32_mov_dual_group_all_b(a, 0xFFFFFFFF, 2, 3, 0, 0, WR(3, 3, 0, 0), c))
}

void main(tensor acc, tensor out)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int D = get_dim_size(out, 0);
    const int NB = get_dim_size(acc, 1) - D;
    const uchar256 lid = read_lane_id_1b_b();
    // Lane l of a 16-lane dual group, in group G of the vector, takes lane 8 (G & 1) + l / 2 of its own group.
    const uchar256 l16 = (lid >> 2) & 15;
    const uchar256 weave = ((l16 >> 1) & 7) | (((lid >> 6) & 1) << 5) | 0x80;
    const bool64 odd = to_bool64(v_u8_cmp_eq_b(l16 & (unsigned char)1, (unsigned char)1));
    for (int b = idx[1]; b < idx[1] + isz[1]; ++b)
    for (int rb = idx[0]; rb < idx[0] + isz[0]; ++rb) {
        const int r0 = rb * 64;
        // The weights of rows r0 .. r0 + 63: half of the 128-row group's even rows and half of its odd rows, interleaved.
        const int g0 = r0 & ~127;
        float64 e0 = 0.f, e1 = 0.f, o0 = 0.f, o1 = 0.f;
        int n = 0;
        for (; n + 2 <= NB; n += 2) {
            e0 = e0 + v_f32_ld_tnsr_b(((int5){g0, D + n, b, 0, 0}), acc);
            o0 = o0 + v_f32_ld_tnsr_b(((int5){g0 + 64, D + n, b, 0, 0}), acc);
            e1 = e1 + v_f32_ld_tnsr_b(((int5){g0, D + n + 1, b, 0, 0}), acc);
            o1 = o1 + v_f32_ld_tnsr_b(((int5){g0 + 64, D + n + 1, b, 0, 0}), acc);
        }
        if (n < NB) {
            e0 = e0 + v_f32_ld_tnsr_b(((int5){g0, D + n, b, 0, 0}), acc);
            o0 = o0 + v_f32_ld_tnsr_b(((int5){g0 + 64, D + n, b, 0, 0}), acc);
        }
        e0 = e0 + e1;
        o0 = o0 + o1;
        // Rows r0 + 16 G .. r0 + 16 G + 15 take lanes 8 (G & 1) .. + 7 of dual group 2 hf + G / 2 of both halves.
        if (r0 & 64) {
            e0 = v_f32_mov_dual_group_all_b(e0, 0xFFFFFFFF, 2, 2, 3, 3, WR(3, 3, 3, 3), e0);
            o0 = v_f32_mov_dual_group_all_b(o0, 0xFFFFFFFF, 2, 2, 3, 3, WR(3, 3, 3, 3), o0);
        } else {
            e0 = v_f32_mov_dual_group_all_b(e0, 0xFFFFFFFF, 0, 0, 1, 1, WR(3, 3, 3, 3), e0);
            o0 = v_f32_mov_dual_group_all_b(o0, 0xFFFFFFFF, 0, 0, 1, 1, WR(3, 3, 3, 3), o0);
        }
        const float64 inv = RECIP(v_f32_shuffle_vb(o0, weave, 0, v_f32_shuffle_b(e0, weave, 0, e0), odd, 0));
        for (int d = 0; d < D; d += 128)
        for (int e = 0; e < 2; ++e) {
            int5 c = {r0, d + e, b, 0, 0};
            #pragma clang loop unroll_count(8)
            for (int i = 0; i < 64; ++i) { X[i] = v_f32_ld_tnsr_b(c, acc) * inv; c[1] += 2; }
            transpose64(lid);
            int5 o = {d + 64 * e, r0, b, 0, 0};
            #pragma clang loop unroll_count(8)
            for (int r = 0; r < 64; ++r) { v_f32_st_tnsr(o, out, X[r]); ++o[1]; }
        }
    }
}
