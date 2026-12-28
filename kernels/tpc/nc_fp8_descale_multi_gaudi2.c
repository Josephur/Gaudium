// nc_fp8_descale_multi_gaudi2.c: clean-room zero-SFU Large-VLM multi-output FP8 GEMM
// output descalers (`pair` for 2 sibling projections, `triple` for 3 sibling projections)
// sharing one per-row FP32 activation scale (`row_scale [64, rows]`).
//
// 100% bit-identical to `nc_fp8_descale_bf16_gaudi2.o`:
//   out_i[n, t] = bf16(f32(raw_i[n, t]) * f32(ws_i[n]) * row_scale[0, t])  (SW_RHNE)
//
// Zero SFU lookups (`LOOKUP == 0`) -> full 80 KiB Gaudi 2 Large VLM per TPC core
// (`MAX_DESCALE_WS_BLOCKS = 256` -> 64 KiB VLM, caching up to 32,768 combined channels/core,
// covering both Nano GDP 16,896+1,536=18,432 and Flash GDP 28,160+2,560=30,720 in one VLM
// load per core across multi-row grids).
//
// Builds (2D index space `{sum(N_i) / 128, rows}`, 0 scalars):
//   -DOP_PAIR (nc_fp8_descale_bf16_pair_gaudi2.o, 7 tensors):
//       raw0 bf16 {N0, rows}, ws0 bf16 {N0},
//       raw1 bf16 {N1, rows}, ws1 bf16 {N1},
//       row_scale f32 {64, rows}
//       -> out0 bf16 {N0, rows}, out1 bf16 {N1, rows}
//   -DOP_TRIPLE (nc_fp8_descale_bf16_triple_gaudi2.o, 10 tensors):
//       raw0 bf16 {N0, rows}, ws0 bf16 {N0},
//       raw1 bf16 {N1, rows}, ws1 bf16 {N1},
//       raw2 bf16 {N2, rows}, ws2 bf16 {N2},
//       row_scale f32 {64, rows}
//       -> out0 bf16 {N0, rows}, out1 bf16 {N1, rows}, out2 bf16 {N2, rows}
// Constraints: every N_i > 0 && N_i % 128 == 0, rows > 0.
#include "ik_common.h"

#define MAX_DESCALE_WS_BLOCKS 256 // 64 KiB VLM << 80 KiB Gaudi 2 Large VLM (0 SFU lookups)
__local__ bfloat128 WS_BUF[MAX_DESCALE_WS_BLOCKS];

#define PRELOAD_WS(ws_tnsr, b_start, count, ws_off)                         \
    do {                                                                    \
        if ((count) > 0) {                                                  \
            int5 _wc = {128 * (b_start), 0, 0, 0, 0};                       \
            for (int _k = 0; _k < (count); ++_k) {                          \
                WS_BUF[(ws_off) + _k] = v_bf16_ld_tnsr_b(_wc, (ws_tnsr));   \
                _wc[0] += 128;                                              \
            }                                                               \
        }                                                                   \
    } while (0)

#define DESCALE_SEG_CACHED(raw_tnsr, out_tnsr, b_start, count, ws_off, row_t, sa_v) \
    do {                                                                            \
        if ((count) > 0) {                                                          \
            int5 _rc = {128 * (b_start), (row_t), 0, 0, 0};                         \
            int5 _oc = {128 * (b_start), (row_t), 0, 0, 0};                         \
            int _k = 0;                                                             \
            for (; _k + 2 <= (count); _k += 2) {                                    \
                const bfloat128 _r0 = v_bf16_ld_tnsr_b(_rc, (raw_tnsr), SW_L0CS);   \
                _rc[0] += 128;                                                      \
                const bfloat128 _r1 = v_bf16_ld_tnsr_b(_rc, (raw_tnsr), SW_L0CS);   \
                _rc[0] += 128;                                                      \
                const float128 _ur0 = v_convert_bf16_to_f32_all_b(_r0);             \
                const float128 _ur1 = v_convert_bf16_to_f32_all_b(_r1);             \
                const float128 _sw0 = v_convert_bf16_to_f32_all_b(WS_BUF[(ws_off) + _k]); \
                const float128 _sw1 = v_convert_bf16_to_f32_all_b(WS_BUF[(ws_off) + _k + 1]); \
                const float128 _o0 = MUL2(MUL2(_ur0, _sw0.v1, _sw0.v2), (sa_v), (sa_v)); \
                const float128 _o1 = MUL2(MUL2(_ur1, _sw1.v1, _sw1.v2), (sa_v), (sa_v)); \
                v_bf16_st_tnsr(_oc, (out_tnsr), v_convert_f32_to_bf16_all_b(_o0, SW_RHNE)); \
                _oc[0] += 128;                                                      \
                v_bf16_st_tnsr(_oc, (out_tnsr), v_convert_f32_to_bf16_all_b(_o1, SW_RHNE)); \
                _oc[0] += 128;                                                      \
            }                                                                       \
            if (_k < (count)) {                                                     \
                const float128 _ur0 = v_convert_bf16_to_f32_all_b(                  \
                    v_bf16_ld_tnsr_b(_rc, (raw_tnsr), SW_L0CS));                    \
                const float128 _sw0 = v_convert_bf16_to_f32_all_b(WS_BUF[(ws_off) + _k]); \
                const float128 _o0 = MUL2(MUL2(_ur0, _sw0.v1, _sw0.v2), (sa_v), (sa_v)); \
                v_bf16_st_tnsr(_oc, (out_tnsr), v_convert_f32_to_bf16_all_b(_o0, SW_RHNE)); \
            }                                                                       \
        }                                                                           \
    } while (0)

#define DESCALE_SEG_DIRECT(raw_tnsr, ws_tnsr, out_tnsr, b_start, count, row_t, sa_v) \
    do {                                                                             \
        if ((count) > 0) {                                                           \
            int5 _rc = {128 * (b_start), (row_t), 0, 0, 0};                          \
            int5 _wc = {128 * (b_start), 0, 0, 0, 0};                                \
            int5 _oc = {128 * (b_start), (row_t), 0, 0, 0};                          \
            int _k = 0;                                                              \
            for (; _k + 2 <= (count); _k += 2) {                                     \
                const bfloat128 _r0 = v_bf16_ld_tnsr_b(_rc, (raw_tnsr), SW_L0CS);    \
                _rc[0] += 128;                                                       \
                const bfloat128 _r1 = v_bf16_ld_tnsr_b(_rc, (raw_tnsr), SW_L0CS);    \
                _rc[0] += 128;                                                       \
                const bfloat128 _w0 = v_bf16_ld_tnsr_b(_wc, (ws_tnsr));              \
                _wc[0] += 128;                                                       \
                const bfloat128 _w1 = v_bf16_ld_tnsr_b(_wc, (ws_tnsr));              \
                _wc[0] += 128;                                                       \
                const float128 _ur0 = v_convert_bf16_to_f32_all_b(_r0);              \
                const float128 _ur1 = v_convert_bf16_to_f32_all_b(_r1);              \
                const float128 _sw0 = v_convert_bf16_to_f32_all_b(_w0);              \
                const float128 _sw1 = v_convert_bf16_to_f32_all_b(_w1);              \
                const float128 _o0 = MUL2(MUL2(_ur0, _sw0.v1, _sw0.v2), (sa_v), (sa_v)); \
                const float128 _o1 = MUL2(MUL2(_ur1, _sw1.v1, _sw1.v2), (sa_v), (sa_v)); \
                v_bf16_st_tnsr(_oc, (out_tnsr), v_convert_f32_to_bf16_all_b(_o0, SW_RHNE)); \
                _oc[0] += 128;                                                       \
                v_bf16_st_tnsr(_oc, (out_tnsr), v_convert_f32_to_bf16_all_b(_o1, SW_RHNE)); \
                _oc[0] += 128;                                                       \
            }                                                                        \
            if (_k < (count)) {                                                      \
                const float128 _ur0 = v_convert_bf16_to_f32_all_b(                   \
                    v_bf16_ld_tnsr_b(_rc, (raw_tnsr), SW_L0CS));                     \
                const float128 _sw0 = v_convert_bf16_to_f32_all_b(                   \
                    v_bf16_ld_tnsr_b(_wc, (ws_tnsr)));                               \
                const float128 _o0 = MUL2(MUL2(_ur0, _sw0.v1, _sw0.v2), (sa_v), (sa_v)); \
                v_bf16_st_tnsr(_oc, (out_tnsr), v_convert_f32_to_bf16_all_b(_o0, SW_RHNE)); \
            }                                                                        \
        }                                                                            \
    } while (0)

#if defined(OP_PAIR)

void main(
    tensor raw0, tensor ws0,
    tensor raw1, tensor ws1,
    tensor row_scale_in,
    tensor out0, tensor out1)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int b0 = off[0];
    const int nb = sz[0];
    const int b_end = b0 + nb;
    const int t0 = off[1];
    const int nt = sz[1];

    const int N0 = get_dim_size(raw0, 0);
    const int N1 = get_dim_size(raw1, 0);
    if (N0 <= 0 || (N0 & 127) != 0 || N1 <= 0 || (N1 & 127) != 0) return;
    const int B0 = N0 / 128;
    const int B1 = N1 / 128;

    const int s0 = b0;
    const int e0 = (b_end < B0) ? b_end : B0;
    const int n0 = (e0 > s0) ? (e0 - s0) : 0;

    const int s1 = (b0 > B0) ? (b0 - B0) : 0;
    const int e1_raw = (b_end < B0 + B1) ? b_end : (B0 + B1);
    const int e1 = e1_raw - B0;
    const int n1 = (e1 > s1) ? (e1 - s1) : 0;

    const int n_tot = n0 + n1;
    const int cache_ws = (nt > 1 && n_tot <= MAX_DESCALE_WS_BLOCKS);

    if (cache_ws) {
        PRELOAD_WS(ws0, s0, n0, 0);
        PRELOAD_WS(ws1, s1, n1, n0);
        for (int t = t0; t < t0 + nt; ++t) {
            const float sa_s = s_f32_ld_g(gen_addr(((int5){0, t, 0, 0, 0}), row_scale_in));
            const float64 sa = (float64)sa_s;
            DESCALE_SEG_CACHED(raw0, out0, s0, n0, 0, t, sa);
            DESCALE_SEG_CACHED(raw1, out1, s1, n1, n0, t, sa);
        }
    } else {
        for (int t = t0; t < t0 + nt; ++t) {
            const float sa_s = s_f32_ld_g(gen_addr(((int5){0, t, 0, 0, 0}), row_scale_in));
            const float64 sa = (float64)sa_s;
            DESCALE_SEG_DIRECT(raw0, ws0, out0, s0, n0, t, sa);
            DESCALE_SEG_DIRECT(raw1, ws1, out1, s1, n1, t, sa);
        }
    }
}

#elif defined(OP_TRIPLE)

void main(
    tensor raw0, tensor ws0,
    tensor raw1, tensor ws1,
    tensor raw2, tensor ws2,
    tensor row_scale_in,
    tensor out0, tensor out1, tensor out2)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int b0 = off[0];
    const int nb = sz[0];
    const int b_end = b0 + nb;
    const int t0 = off[1];
    const int nt = sz[1];

    const int N0 = get_dim_size(raw0, 0);
    const int N1 = get_dim_size(raw1, 0);
    const int N2 = get_dim_size(raw2, 0);
    if (N0 <= 0 || (N0 & 127) != 0 || N1 <= 0 || (N1 & 127) != 0 || N2 <= 0 || (N2 & 127) != 0) {
        return;
    }
    const int B0 = N0 / 128;
    const int B1 = N1 / 128;
    const int B2 = N2 / 128;
    const int B01 = B0 + B1;
    const int B012 = B01 + B2;

    const int s0 = b0;
    const int e0 = (b_end < B0) ? b_end : B0;
    const int n0 = (e0 > s0) ? (e0 - s0) : 0;

    const int s1 = (b0 > B0) ? (b0 - B0) : 0;
    const int e1_raw = (b_end < B01) ? b_end : B01;
    const int e1 = e1_raw - B0;
    const int n1 = (e1 > s1) ? (e1 - s1) : 0;

    const int s2 = (b0 > B01) ? (b0 - B01) : 0;
    const int e2_raw = (b_end < B012) ? b_end : B012;
    const int e2 = e2_raw - B01;
    const int n2 = (e2 > s2) ? (e2 - s2) : 0;

    const int n_tot = n0 + n1 + n2;
    const int cache_ws = (nt > 1 && n_tot <= MAX_DESCALE_WS_BLOCKS);

    if (cache_ws) {
        PRELOAD_WS(ws0, s0, n0, 0);
        PRELOAD_WS(ws1, s1, n1, n0);
        PRELOAD_WS(ws2, s2, n2, n0 + n1);
        for (int t = t0; t < t0 + nt; ++t) {
            const float sa_s = s_f32_ld_g(gen_addr(((int5){0, t, 0, 0, 0}), row_scale_in));
            const float64 sa = (float64)sa_s;
            DESCALE_SEG_CACHED(raw0, out0, s0, n0, 0, t, sa);
            DESCALE_SEG_CACHED(raw1, out1, s1, n1, n0, t, sa);
            DESCALE_SEG_CACHED(raw2, out2, s2, n2, n0 + n1, t, sa);
        }
    } else {
        for (int t = t0; t < t0 + nt; ++t) {
            const float sa_s = s_f32_ld_g(gen_addr(((int5){0, t, 0, 0, 0}), row_scale_in));
            const float64 sa = (float64)sa_s;
            DESCALE_SEG_DIRECT(raw0, ws0, out0, s0, n0, t, sa);
            DESCALE_SEG_DIRECT(raw1, ws1, out1, s1, n1, t, sa);
            DESCALE_SEG_DIRECT(raw2, ws2, out2, s2, n2, t, sa);
        }
    }
}

#else
#error "Define OP_PAIR or OP_TRIPLE"
#endif
