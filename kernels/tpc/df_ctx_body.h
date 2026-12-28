#include "draft_rms4.h"
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define ROPE128(x, C, S) ({ float64 _x = (x); float64 _sw = MOVDG_ALL(_x, 2, 3, 0, 1, _x); _x * (C) + _sw * (S); })
static inline int perm(int p) { const int j = p & 127; return (p & ~127) + ((j < 64) ? 2 * j : 2 * (j - 64) + 1); }

void main(tensor kc, tensor vc, tensor kn_w, tensor rope_c, tensor rope_s, tensor cursor, tensor depth, tensor fix,
          tensor kcache, tensor vcache, int T)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const float eps = 1e-6f;
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor));
    const int fsrc = s_i32_ld_g(gen_addr(zc, fix)); zc[0] = 1; const int fdst = s_i32_ld_g(gen_addr(zc, fix));
    for (int h = idx[0]; h < idx[0] + isz[0]; ++h) {
        if (fsrc >= 0) {
            int5 sc = {0, fsrc, h, 0, 0}, dc = {0, fdst, h, 0, 0};
            v_bf16_st_tnsr(dc, kcache, v_bf16_ld_tnsr_b(sc, kcache));
            sc[1] = perm(fsrc); dc[1] = perm(fdst);
            v_bf16_st_tnsr(dc, vcache, v_bf16_ld_tnsr_b(sc, vcache));
        }
        int5 wc = {0, 0, 0, 0, 0};
        float64 wa = v_f32_ld_tnsr_b(wc, kn_w); wc[0] = 64; float64 wb = v_f32_ld_tnsr_b(wc, kn_w);
        for (int start = 0; start < T; start += 4) {
            float128 rows[4];
            float64 scales;
#define LOAD_ROW(t_) v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){128 * h, t_, 0, 0, 0}), kc))
            DRAFT_RMS4(rows, scales, start, T, LOAD_ROW);
#undef LOAD_ROW
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = start + j;
                if (t >= T) continue;
                const float64 r = DRAFT_SCALE(scales, j);
                int5 dc = {t, 0, 0, 0, 0};
                const int pos = cur + s_i32_ld_g(gen_addr(dc, depth));
                const int slot = DF_SLOT(cur + t);
                int5 xc = {128 * h, t, 0, 0, 0};
                float128 a = rows[j];
                a.v1 = a.v1 * r * wa; a.v2 = a.v2 * r * wb;
                int5 rc = {0, pos, 0, 0, 0};
                float64 C1 = v_f32_ld_tnsr_b(rc, rope_c), S1 = v_f32_ld_tnsr_b(rc, rope_s);
                rc[0] = 64;
                float64 C2 = v_f32_ld_tnsr_b(rc, rope_c), S2 = v_f32_ld_tnsr_b(rc, rope_s);
                a.v1 = ROPE128(a.v1, C1, S1); a.v2 = ROPE128(a.v2, C2, S2);
                int5 kk = {0, slot, h, 0, 0};
                v_bf16_st_tnsr(kk, kcache, v_convert_f32_to_bf16_all_b(a));
                int5 vo = {0, perm(slot), h, 0, 0};
                v_bf16_st_tnsr(vo, vcache, v_bf16_ld_tnsr_b(xc, vc));
            }
        }
    }
}
