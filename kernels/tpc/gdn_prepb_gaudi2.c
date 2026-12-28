#include "gdn_shape.h"   // GDN_HK, GDN_REP, GDN_HV, GDN_QKV: compile-time head counts (issue #7); the defaults are Qwen3.8-27B's
// gaudium_gdn_prepb: phase B of the prefill conv prep: l2norm of the conv+SiLU output of the 32 q/k blocks, the
// q scale, the GQA repeat (x3) into the chunked layout, and the zero pad rows of q / k. rsqrt table only (see gdn_prepa_gaudi2.c).
// Same arithmetic as gdn_prep2_gaudi2.c phase B: bit-identical.
//  in0 y f32 {128, T, 32}  out0 q f32 {128, C, 48, NCH}  out1 k f32 {128, C, 48, NCH}   scalars: T, C, RG.  Index space {32 blocks, ceil(T/RG)};
//  with -DPREPB_FLAT {32 * ceil(T/RG)}: point u = block u / ceil(T/RG), row group u % ceil(T/RG) (one dimension, so any box balances).
//  with -DPREPB_JOINT: the operands of gdn_chunks_gaudi2.c, k and q on the grid of gdn_grid.h. out0 kq f32 {128, 2 C, 48, NCH}, the k rows of
//  a chunk, then its q rows; out1 kqh {128, 2 C, 16, NCH}, the same per key head; out2 kh {128, C, 16, NCH}, its k rows alone.
//  with -DPREPB_KH: out0 q f32 {128, C, 16, NCH} (once per key head), out1 k16 f32 {128, C, 16, NCH}, out2 k f32 {128, C, 48, NCH}.
// Each full group of 16 consecutive rows shares one reciprocal square root.
// The last short group uses the original single-row reduction.
#ifdef PREPB_JOINT
#include "gdn_grid.h"
#define UNIT(y, r) grid_product(y, r)
#else
#define UNIT(y, r) ((y) * (r))
#endif
#include "gdn_norm_rows.h"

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

// The reduction tree stores row r in its bit-reversed lane. Load the inputs
// again when writing the output to keep both halves out of the reduction's live set.
#define SEGMENT(TENS, QS)                                                                                                           \
    {                                                                                                                               \
        int tr = t0 % CH, tc = t0 / CH;                                                                                             \
        int t = t0;                                                                                                                 \
        const uint64 lane = read_lane_id_4b_b();                                                                                    \
        _Pragma("unroll 1") for (; t + 16 <= t1; t += 16) {                                                                         \
            const float64 ss = tree16(y, t, j, 0, lane & 8, lane & 4, lane & 2, lane & 1, P8, P4, P2, P1);                          \
            float64 inv = v_rsqrt_f32(ss + eps);                                                                                    \
            if (QS) inv = inv * qscale;                                                                                             \
            _Pragma("unroll 16") for (int r = 0; r < 16; ++r) {                                                                     \
                const int src = ((r & 1) << 3) | ((r & 2) << 1) | ((r & 4) >> 1) | ((r & 8) >> 3);                                  \
                const float64 rs = v_f32_shuffle_b(inv, bcast_pat(src), 0, inv);                                                    \
                int5 yc = {0, t + r, j, 0, 0};                                                                                      \
                const float64 ya = UNIT(v_f32_ld_tnsr_b(yc, y), rs);                                                                \
                yc[0] = 64;                                                                                                         \
                const float64 yb = UNIT(v_f32_ld_tnsr_b(yc, y), rs);                                                                \
                STORE_ROW(TENS, QS, ya, yb)                                                                                         \
                ++tr; if (tr == CH) { tr = 0; ++tc; }                                                                               \
            }                                                                                                                       \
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
