#include "gdn_shape.h"   // GDN_HK, GDN_REP, GDN_HV, GDN_QKV: compile-time head counts (issue #7); the defaults are Qwen3.8-27B's
// gaudium_gdn_prepa: phase A of the row-parallel prefill conv prep (causal conv + SiLU of the 80 q/k/v channel blocks; sigmoid
// table only). The 48 v blocks are stored in the chunked layout, the 32 q/k blocks go to y f32 {128, T, 32} for gdn_prepb.
//  in0 qkvz bf16 {16384, T}  in1 conv_w f32 {10240, 4}  in2 cs_in f32 {10240, 3, NS} (slot slot_in)  in3 conv_b f32 {10240}  in4 slot i32 {1}
//  out0 y f32 {128, T, 32}  out1 v f32 {128, C, 48, NCH}  out2 cs_out f32 {10240, 3}  out3 cs_ckpt f32 {10240, 3, 1} (unused here)
//  scalars: T, flags (bit0 bias, bit4 skip cs_out, C = flags >> 16), RG.  Index space {80 blocks, ceil(T/RG) row groups}.
// Build with -mllvm -tpc-ignore-bb-reg-pressure (the grouped loops below are about 10% slower without it).
// Same arithmetic per element as the single-row form (each MAC with the same accumulator, the sigmoid and the product, all in the
// same order). Schedule: the rows of a block in one box form one segment, worked in groups of PA_G rows: while the SiLU chains of
// group g run, the causal conv of group g + 1 is computed into the other half of a VLM double buffer, so the conv MACs fill the
// sigmoid latency. The product re-reads x from VLM after the conv stores, which keeps x out of the registers during the sigmoid.
// The grouped loop serves calls without a conv bias (flags bit0 clear, as the engine launches it): its first MAC starts from a
// literal +0, the value the bias register holds then. Calls with a bias take the single-row loop (same results, slower).
#ifndef PA_G
#define PA_G 2
#endif
#define ZACC ((float64)0.f)
static inline float64 silu(float64 x) { return x * v_sigmoid_f32(x); }
#define SIG2(x, again) ((again) * v_sigmoid_f32(x))   // x re-read from VLM for the product (after the conv stores, so not merged)
__local__ float64 stg[4 * PA_G];

// Conv of rows tt..tt+PA_G-1 into stg[sb..sb+2*PA_G); h* = inputs of rows tt-3, tt-2, tt-1 on entry, of the group's last three rows on exit.
#define CONV_GROUP(tt, sb, PA_G, ACC_A, ACC_B)                                                                                      \
    {                                                                                                                               \
        float64 Xa[PA_G + 3], Xb[PA_G + 3];                                                                                         \
        Xa[0] = h3a; Xb[0] = h3b; Xa[1] = h2a; Xb[1] = h2b; Xa[2] = h1a; Xb[2] = h1b;                                               \
        _Pragma("unroll") for (int r = 0; r < PA_G; ++r) {                                                                          \
            int5 xc = {c0, (tt) + r, 0, 0, 0};                                                                                      \
            const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, qkvz));                                            \
            Xa[r + 3] = xf.v1; Xb[r + 3] = xf.v2;                                                                                   \
        }                                                                                                                           \
        _Pragma("unroll") for (int r = 0; r < PA_G; ++r) {                                                                          \
            float64 ya = v_f32_mac_b(w3a, Xa[r + 3], ACC_A), yb = v_f32_mac_b(w3b, Xb[r + 3], ACC_B);                               \
            ya = v_f32_mac_b(w2a, Xa[r + 2], ya); yb = v_f32_mac_b(w2b, Xb[r + 2], yb);                                             \
            ya = v_f32_mac_b(w1a, Xa[r + 1], ya); yb = v_f32_mac_b(w1b, Xb[r + 1], yb);                                             \
            ya = v_f32_mac_b(w0a, Xa[r], ya); yb = v_f32_mac_b(w0b, Xb[r], yb);                                                     \
            stg[(sb) + 2 * r] = ya; stg[(sb) + 2 * r + 1] = yb;                                                                     \
        }                                                                                                                           \
        h3a = Xa[PA_G]; h3b = Xb[PA_G]; h2a = Xa[PA_G + 1]; h2b = Xb[PA_G + 1]; h1a = Xa[PA_G + 2]; h1b = Xb[PA_G + 2];             \
    }

// One segment: rows [t0, t1) of block c0 / head, stored by STORE(row, ya, yb) after SiLU; grouped only when NGQ holds.
#define SEGMENT(STORE, PA_G, ACC_A, ACC_B, NGQ)                                                                                     \
    {                                                                                                                               \
        const int ng = (NGQ) ? (t1 - t0) / PA_G : 0;                                                                                \
        if (ng > 0) {                                                                                                               \
            CONV_GROUP(t0, 0, PA_G, ACC_A, ACC_B)                                                                                   \
            int sb = 0;                                                                                                             \
            _Pragma("unroll 1") for (int g = 0; g < ng - 1; ++g) {                                                                  \
                float64 xa[PA_G], xb[PA_G];                                                                                         \
                _Pragma("unroll") for (int r = 0; r < PA_G; ++r) { xa[r] = stg[sb + 2 * r]; xb[r] = stg[sb + 2 * r + 1]; }         \
                const int nb = 2 * PA_G - sb;                                                                                       \
                const int tg = t0 + g * PA_G;                                                                                       \
                CONV_GROUP(tg + PA_G, nb, PA_G, ACC_A, ACC_B)                                                                       \
                _Pragma("unroll") for (int r = 0; r < PA_G; ++r) { xa[r] = SIG2(xa[r], stg[sb + 2 * r]); xb[r] = SIG2(xb[r], stg[sb + 2 * r + 1]); } \
                _Pragma("unroll") for (int r = 0; r < PA_G; ++r) { STORE(tg + r, xa[r], xb[r]); }                                  \
                sb = nb;                                                                                                            \
            }                                                                                                                       \
            {                                                                                                                       \
                float64 xa[PA_G], xb[PA_G];                                                                                         \
                _Pragma("unroll") for (int r = 0; r < PA_G; ++r) { xa[r] = stg[sb + 2 * r]; xb[r] = stg[sb + 2 * r + 1]; }         \
                const int tg = t0 + (ng - 1) * PA_G;                                                                                \
                _Pragma("unroll") for (int r = 0; r < PA_G; ++r) { xa[r] = silu(xa[r]); xb[r] = silu(xb[r]); }                     \
                _Pragma("unroll") for (int r = 0; r < PA_G; ++r) { STORE(tg + r, xa[r], xb[r]); }                                  \
            }                                                                                                                       \
        }                                                                                                                           \
        _Pragma("unroll 1") for (int t = t0 + ng * PA_G; t < t1; ++t) {                                                             \
            int5 xc = {c0, t, 0, 0, 0};                                                                                             \
            const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, qkvz));                                            \
            float64 ya = v_f32_mac_b(w3a, xf.v1, ba_), yb = v_f32_mac_b(w3b, xf.v2, bb_);                                           \
            ya = v_f32_mac_b(w2a, h1a, ya); yb = v_f32_mac_b(w2b, h1b, yb);                                                         \
            ya = v_f32_mac_b(w1a, h2a, ya); yb = v_f32_mac_b(w1b, h2b, yb);                                                         \
            ya = v_f32_mac_b(w0a, h3a, ya); yb = v_f32_mac_b(w0b, h3b, yb);                                                         \
            STORE(t, silu(ya), silu(yb));                                                                                           \
            h3a = h2a; h3b = h2b; h2a = h1a; h2b = h1b; h1a = xf.v1; h1b = xf.v2;                                                   \
        }                                                                                                                           \
    }

// y rows are addressed like the v rows (row % CHY, row / CHY with CHY > every row): both loops then carry the same scalar work.
#define STORE_Y(t, A, B) { const int tt_ = (t); int5 oc = {0, tt_ % CHY, head, tt_ / CHY, 0}; v_f32_st_tnsr(oc, y, (A)); oc[0] = 64; v_f32_st_tnsr(oc, y, (B)); }
#define STORE_V(t, A, B) { const int tt_ = (t); int5 oc = {0, tt_ % CH, head, tt_ / CH, 0}; v_f32_st_tnsr(oc, v, (A)); oc[0] = 64; v_f32_st_tnsr(oc, v, (B)); }

void main(tensor qkvz, tensor conv_w, tensor cs_in, tensor conv_b, tensor slot, tensor y, tensor v, tensor cs_out, tensor cs_ckpt, int width, int flags, int RG)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 zc = {0, 0, 0, 0, 0};
    const int slot_in = s_i32_ld_g(gen_addr(zc, slot));
    // At most one group writes the final state. Padding may span many groups.
    int5 last = {1, 0, 0, 0, 0};
    const int valid = s_i32_ld_g(gen_addr(last, slot));
    const int T = valid < width ? valid : width;
    const int no_out = flags & 16, CH = flags >> 16;
    const int CHY = width + 1;
    const int Tp = get_dim_size(v, 1) * get_dim_size(v, 3);
    const int has_bias = flags & 1;
    const int NRG = (T + RG - 1) / RG;
    for (int j = idx[0]; j < idx[0] + isz[0]; ++j) {
      const int g0 = idx[1], g1 = idx[1] + isz[1];
#ifdef J0OFF
      const int jj = j + J0OFF;                    // timing builds only: shift the block range
#else
      const int jj = j;
#endif
      const int ge = g1 < NRG ? g1 : NRG;          // row groups of this box that hold valid rows
      if (g0 >= ge) continue;
      const int tail = g1 >= NRG;                  // the box holds the last valid row group: pads + conv state
      const int c0 = 128 * jj;
      const int kind = (jj < GDN_HK) ? 0 : (jj < 2 * GDN_HK) ? 1 : 2;   // q, k, v block
      const int head = (kind == 2) ? jj - 2 * GDN_HK : jj;              // v head, or the y block (q 0..15, k 16..31)
      int5 wc = {c0, 0, 0, 0, 0};
      float64 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b, ba_ = 0.f, bb_ = 0.f;
      wc[1] = 0; wc[0] = c0; w0a = v_f32_ld_tnsr_b(wc, conv_w); wc[0] = c0 + 64; w0b = v_f32_ld_tnsr_b(wc, conv_w);
      wc[1] = 1; wc[0] = c0; w1a = v_f32_ld_tnsr_b(wc, conv_w); wc[0] = c0 + 64; w1b = v_f32_ld_tnsr_b(wc, conv_w);
      wc[1] = 2; wc[0] = c0; w2a = v_f32_ld_tnsr_b(wc, conv_w); wc[0] = c0 + 64; w2b = v_f32_ld_tnsr_b(wc, conv_w);
      wc[1] = 3; wc[0] = c0; w3a = v_f32_ld_tnsr_b(wc, conv_w); wc[0] = c0 + 64; w3b = v_f32_ld_tnsr_b(wc, conv_w);
      if (has_bias) { int5 bc = {c0, 0, 0, 0, 0}; ba_ = v_f32_ld_tnsr_b(bc, conv_b); bc[0] = c0 + 64; bb_ = v_f32_ld_tnsr_b(bc, conv_b); }
      const int t0 = g0 * RG, t1 = (ge * RG < T) ? ge * RG : T;
      float64 h3a, h3b, h2a, h2b, h1a, h1b;        // inputs of rows t-3, t-2, t-1
      if (t0 == 0) {   // history from the conv state
          int5 sc = {c0, 0, slot_in, 0, 0};
          sc[1] = 0; sc[0] = c0; h3a = v_f32_ld_tnsr_b(sc, cs_in); sc[0] = c0 + 64; h3b = v_f32_ld_tnsr_b(sc, cs_in);
          sc[1] = 1; sc[0] = c0; h2a = v_f32_ld_tnsr_b(sc, cs_in); sc[0] = c0 + 64; h2b = v_f32_ld_tnsr_b(sc, cs_in);
          sc[1] = 2; sc[0] = c0; h1a = v_f32_ld_tnsr_b(sc, cs_in); sc[0] = c0 + 64; h1b = v_f32_ld_tnsr_b(sc, cs_in);
      } else {         // history = the previous three input rows
          int5 xc = {c0, t0 - 3, 0, 0, 0};
          float128 x3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, qkvz)); xc[1] = t0 - 2;
          float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, qkvz)); xc[1] = t0 - 1;
          float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, qkvz));
          h3a = x3.v1; h3b = x3.v2; h2a = x2.v1; h2b = x2.v2; h1a = x1.v1; h1b = x1.v2;
      }
      if (kind == 2) SEGMENT(STORE_V, PA_G, ZACC, ZACC, !has_bias) else SEGMENT(STORE_Y, PA_G, ZACC, ZACC, !has_bias)
      if (!tail) continue;
      if (kind != 2) for (int t = T; t < Tp; ++t) {
          const float64 z = 0.f;
          int5 oc = {0, t, head, 0, 0};
          v_f32_st_tnsr(oc, y, z);
          oc[0] = 64;
          v_f32_st_tnsr(oc, y, z);
      }
      if (kind == 2) for (int t = T; t < Tp; ++t) {        // zero the pad rows of the last chunk (v; q/k pads are gdn_prepb's)
          const float64 z = 0.f; int5 oc = {0, t % CH, head, t / CH, 0}; v_f32_st_tnsr(oc, v, z); oc[0] = 64; v_f32_st_tnsr(oc, v, z); }
      if (no_out) continue;
      int5 sc = {c0, 0, 0, 0, 0};
      sc[1] = 0; sc[0] = c0; v_f32_st_tnsr(sc, cs_out, h3a); sc[0] = c0 + 64; v_f32_st_tnsr(sc, cs_out, h3b);
      sc[1] = 1; sc[0] = c0; v_f32_st_tnsr(sc, cs_out, h2a); sc[0] = c0 + 64; v_f32_st_tnsr(sc, cs_out, h2b);
      sc[1] = 2; sc[0] = c0; v_f32_st_tnsr(sc, cs_out, h1a); sc[0] = c0 + 64; v_f32_st_tnsr(sc, cs_out, h1b);
    }
}
