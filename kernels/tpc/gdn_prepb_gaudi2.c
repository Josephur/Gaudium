#include "gdn_shape.h"   // GDN_HK, GDN_REP, GDN_HV, GDN_QKV: compile-time head counts (issue #7); the defaults are Qwen3.8-27B's
// gaudium_gdn_prepb: phase B of the prefill conv prep: l2norm of the conv+SiLU output of the 32 q/k blocks, the
// q scale, the GQA repeat (x3) into the chunked layout, and the zero pad rows of q / k. rsqrt table only (see gdn_prepa_gaudi2.c).
// Same arithmetic as gdn_prep2_gaudi2.c phase B: bit-identical.
//  in0 y f32 {128, T, 32}  out0 q f32 {128, C, 48, NCH}  out1 k f32 {128, C, 48, NCH}   scalars: T, C, RG.  Index space {32 blocks, ceil(T/RG)};
//  with -DPREPB_FLAT {32 * ceil(T/RG)}: point u = block u / ceil(T/RG), row group u % ceil(T/RG) (one dimension, so any box balances).
//  with -DPREPB_JOINT: the operands of gdn_chunks_gaudi2.c, k and q on the grid of gdn_grid.h. out0 kq f32 {128, 2 C, 48, NCH}, the k rows of
//  a chunk, then its q rows; out1 kqh {128, 2 C, 16, NCH}, the same per key head; out2 kh {128, C, 16, NCH}, its k rows alone.
//  with -DPREPB_KH: out0 q f32 {128, C, 16, NCH} (once per key head), out1 k16 f32 {128, C, 16, NCH}, out2 k f32 {128, C, 48, NCH}.
// Schedule: the rows of one block in a box form one segment, worked PB_G rows at a time with all loads first and all stores last, so
// the PB_G reduction / rsqrt chains overlap. A segment that does not end on a group boundary ends with one group that overlaps the
// previous one (it recomputes and rewrites the same bytes for its first rows), so only segments shorter than PB_G run row by row.
#ifdef PREPB_JOINT
#include "gdn_grid.h"
#define UNIT(y, r) grid_product(y, r)
#else
#define UNIT(y, r) ((y) * (r))
#endif
#ifndef PB_G
#define PB_G 6
#endif
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
// Same reduction with the income of each lane move taken from a value that is dead at that point (every lane is written, so the
// income never reaches the result): no register copy per move.
#define REDUCE64B(a, P8, P4, P2, P1, inc0) ({ float64 _a = (a); float64 _r, _s; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, (inc0)); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _r); _a = _a + _r; \
    _s = v_f32_shuffle_b(_a, P8, 0, _r); _a = _a + _s; _s = v_f32_shuffle_b(_a, P4, 0, _s); _a = _a + _s; \
    _s = v_f32_shuffle_b(_a, P2, 0, _s); _a = _a + _s; _s = v_f32_shuffle_b(_a, P1, 0, _s); _a = _a + _s; _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }

#define REDUCE_ROW(A, B, SS) const float64 sqb_ = (B) * (B); const float64 SS = REDUCE64B((A) * (A) + sqb_, P8, P4, P2, P1, sqb_);

// One normalized row (halves VA, VB) of key head `head` at chunk row tr of chunk tc. The plain build stores it into every
// value head of the key head (GDN_REP copies). The per-key-head build (-DPREPB_KH) stores q once into q {128, C, GDN_HK, NCH},
// k once into k16 {128, C, GDN_HK, NCH} and GDN_REP times into k {128, C, GDN_HV, NCH}: the same values (bit-identical).
#ifdef PREPB_JOINT
#define STORE_ROW(TENS, QS, VA, VB)                                                                                                 \
            int5 oc = {0, tr + ((QS) ? CH : 0), head, tc, 0};                                                                       \
            v_f32_st_tnsr(oc, kqh, VA); oc[0] = 64; v_f32_st_tnsr(oc, kqh, VB);                                                     \
            _Pragma("unroll") for (int rep = 0; rep < GDN_REP; ++rep) {                                                             \
                oc[2] = GDN_REP * head + rep;                                                                                       \
                oc[0] = 0; v_f32_st_tnsr(oc, kq, VA); oc[0] = 64; v_f32_st_tnsr(oc, kq, VB);                                        \
            }                                                                                                                       \
            if (!(QS)) { oc[2] = head; oc[0] = 0; v_f32_st_tnsr(oc, kh, VA); oc[0] = 64; v_f32_st_tnsr(oc, kh, VB); }
#elif defined(PREPB_KH)
#define STORE_ROW(TENS, QS, VA, VB)                                                                                                 \
            int5 oc = {0, tr, head, tc, 0};                                                                                         \
            if (QS) { v_f32_st_tnsr(oc, TENS, VA); oc[0] = 64; v_f32_st_tnsr(oc, TENS, VB); }                                       \
            else {                                                                                                                  \
                v_f32_st_tnsr(oc, k16, VA); oc[0] = 64; v_f32_st_tnsr(oc, k16, VB);                                                 \
                _Pragma("unroll") for (int rep = 0; rep < GDN_REP; ++rep) {                                                         \
                    oc[2] = GDN_REP * head + rep;                                                                                   \
                    oc[0] = 0; v_f32_st_tnsr(oc, TENS, VA); oc[0] = 64; v_f32_st_tnsr(oc, TENS, VB);                                \
                }                                                                                                                   \
            }
#else
#define STORE_ROW(TENS, QS, VA, VB)                                                                                                 \
            int5 oc = {0, tr, GDN_REP * head, tc, 0};                                                                               \
            _Pragma("unroll") for (int rep = 0; rep < GDN_REP; ++rep) {                                                             \
                oc[2] = GDN_REP * head + rep;                                                                                       \
                oc[0] = 0; v_f32_st_tnsr(oc, TENS, VA); oc[0] = 64; v_f32_st_tnsr(oc, TENS, VB);                                    \
            }
#endif

// PB_G rows t..t+PB_G-1 of block j into TENS (q or k), with the q scale when QS; rows go to chunk row tr of chunk tc onward
#define GROUP(TENS, QS)                                                                                                             \
    {                                                                                                                               \
        float64 ya[PB_G], yb[PB_G];                                                                                                 \
        _Pragma("unroll") for (int r = 0; r < PB_G; ++r) {                                                                          \
            int5 yc = {0, t + r, j, 0, 0};                                                                                          \
            ya[r] = v_f32_ld_tnsr_b(yc, y); yc[0] = 64; yb[r] = v_f32_ld_tnsr_b(yc, y);                                             \
        }                                                                                                                           \
        _Pragma("unroll") for (int r = 0; r < PB_G; ++r) {                                                                          \
            REDUCE_ROW(ya[r], yb[r], ss)                                                                                            \
            float64 rs = v_rsqrt_f32(ss + eps);                                                                                     \
            if (QS) rs = rs * qscale;                                                                                               \
            ya[r] = UNIT(ya[r], rs); yb[r] = UNIT(yb[r], rs);                                                                   \
        }                                                                                                                           \
        _Pragma("unroll") for (int r = 0; r < PB_G; ++r) {                                                                          \
            STORE_ROW(TENS, QS, ya[r], yb[r])                                                                                       \
            ++tr; if (tr == CH) { tr = 0; ++tc; }                                                                                   \
        }                                                                                                                           \
    }

// rows [t0, t1) of block j: whole groups, then (segments of at least PB_G rows) one more group ending at t1 that recomputes and
// rewrites the same values for its first rows, else (short segments) one row at a time
#define SEGMENT(TENS, QS)                                                                                                           \
    {                                                                                                                               \
        int tr = t0 % CH, tc = t0 / CH;                                                                                             \
        int t = t0;                                                                                                                 \
        _Pragma("unroll 1") for (; t + PB_G <= t1; t += PB_G) GROUP(TENS, QS)                                                       \
        if (t < t1 && t1 - t0 >= PB_G) {                                                                                            \
            t = t1 - PB_G; tr = t % CH; tc = t / CH;                                                                                \
            GROUP(TENS, QS)                                                                                                         \
            t = t1;                                                                                                                 \
        }                                                                                                                           \
        _Pragma("unroll 1") for (; t < t1; ++t) {                                                                                   \
            int5 yc = {0, t, j, 0, 0};                                                                                              \
            float64 ya = v_f32_ld_tnsr_b(yc, y); yc[0] = 64; float64 yb = v_f32_ld_tnsr_b(yc, y);                                   \
            float64 ss = REDUCE64(ya * ya + yb * yb, P8, P4, P2, P1);                                                               \
            float64 rs = v_rsqrt_f32(ss + eps);                                                                                     \
            if (QS) rs = rs * qscale;                                                                                               \
            ya = UNIT(ya, rs); yb = UNIT(yb, rs);                                                                               \
            STORE_ROW(TENS, QS, ya, yb)                                                                                             \
            ++tr; if (tr == CH) { tr = 0; ++tc; }                                                                                   \
        }                                                                                                                           \
    }

#ifdef PREPB_JOINT
void main(tensor y, tensor kq, tensor kqh, tensor kh, int T, int CH, int RG)
#elif defined(PREPB_KH)
void main(tensor y, tensor q, tensor k16, tensor k, int T, int CH, int RG)
#else
void main(tensor y, tensor q, tensor k, int T, int CH, int RG)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const float eps = 1e-6f, qscale = 0.08838834764831845f;   // 1/sqrt(128)
#ifdef PREPB_JOINT
    const tensor q = kh, k = kh;           // (STORE_ROW names its own tensors)
#endif
    const int Tp = get_dim_size(q, 1) * get_dim_size(q, 3);
    const int NRG = (T + RG - 1) / RG;
#ifdef PREPB_FLAT
    const int uend = idx[0] + isz[0];
    for (int u = idx[0]; u < uend;) {
      const int j = u / NRG, g0 = u - j * NRG;
      const int g1 = (NRG - g0 < uend - u) ? NRG : g0 + (uend - u);
      u += g1 - g0;
#else
    for (int j = idx[0]; j < idx[0] + isz[0]; ++j) {
      const int g0 = idx[1], g1 = idx[1] + isz[1];
#endif
      const int kind = j < GDN_HK ? 0 : 1, head = kind == 0 ? j : j - GDN_HK;
      const int t0 = g0 * RG, t1 = (g1 * RG < T) ? g1 * RG : T;
      if (kind == 0) SEGMENT(q, 1) else SEGMENT(k, 0)
      if (!(g0 <= NRG - 1 && NRG - 1 < g1)) continue;
#ifdef PREPB_JOINT
      (void)Tp;                             // (whole chunks: the rows behind the prompt's come as zeros in y)
#elif defined(PREPB_KH)
      for (int t = T; t < Tp; ++t) {        // zero the pad rows of the last chunk
          const float64 z = 0.f; const int tr = t % CH, tc = t / CH;
          int5 oc = {0, tr, head, tc, 0};
          if (kind == 0) { v_f32_st_tnsr(oc, q, z); oc[0] = 64; v_f32_st_tnsr(oc, q, z); }
          else {
              v_f32_st_tnsr(oc, k16, z); oc[0] = 64; v_f32_st_tnsr(oc, k16, z);
              for (int rep = 0; rep < GDN_REP; ++rep) { oc[2] = GDN_REP * head + rep;
                  oc[0] = 0; v_f32_st_tnsr(oc, k, z); oc[0] = 64; v_f32_st_tnsr(oc, k, z); }
          }
      }
#else
      for (int t = T; t < Tp; ++t) {        // zero the pad rows of the last chunk
          const float64 z = 0.f; const int tr = t % CH, tc = t / CH;
          for (int rep = 0; rep < GDN_REP; ++rep) { int5 oc = {0, tr, GDN_REP * head + rep, tc, 0};
              if (kind == 0) { v_f32_st_tnsr(oc, q, z); oc[0] = 64; v_f32_st_tnsr(oc, q, z); } else { v_f32_st_tnsr(oc, k, z); oc[0] = 64; v_f32_st_tnsr(oc, k, z); } }
      }
#endif
    }
}
