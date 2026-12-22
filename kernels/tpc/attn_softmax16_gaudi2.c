// gaudium_attn_softmax16: the HALF-WIDTH chunk softmax of the prefill attention core (GAUDIUM_PREFILL_S16).
// The chunk softmax is bound by the VPU (one operation per cycle); an f32 score fills a 32-bit lane, so a vector holds 64 scores.
// Here the QK GEMM writes its scores in bf16 and the whole softmax runs on 128-lane vectors: half the vectors, half the HBM bytes.
//  in0 scores bf16 {C, R, B}   in units of 1/512 OCTAVE: the QK GEMM runs on gaudium_attn_qs16's copy of the queries, q x 512 log2 e
//                              (a bf16 multiply by that constant inside this kernel would round it: a 0.18 % colder softmax).
//                              B = kv groups x chunks, chunk-major (b = ch * G + g) as in gaudium_attn_softmax_chunk; C a multiple of
//                              512, C <= 4096
//  in1 cursor int32 {1}        row t of the tile sees key positions < cursor + coff + t + 1 (mode 0 of the chunk softmax)
//  out0 P bf16 {C, R, B}       exp(x - m), in NATURAL key order (lane = GEMM column): the PV GEMM reads the natural-order copy of the
//                              V chunks (gaudium_attn_vnat), not the V cache with its interleaved rows
//  out1 stats f32 {64, 2, R, B} [lane][0] = m in natural units (row-chunk max x ln 2 / 512), [lane][1] = s (sum of the row's P as
//                              stored): the format of gaudium_attn_softmax_chunk, so gaudium_attn_combine takes both kinds of chunk
// The FP8-P path may look up the BF16 polynomial results. POLY8 evaluates
// the same two rounded MACs directly and keeps the session LUT unchanged.
//   d = x - m (bf16; exact near the maximum, where the two exponents agree)
//   t = rint(d) as int16, SATURATING: d below -64 octaves gives t = -32768, i.e. P = 2^-64 (the clamp costs no operation).
//       z = t >> 9 (floor, the octave), f = t & 511
//   q = 2^(f / 512) in [1, 2) by a quadratic in f (bf16 arithmetic: f above 255 is rounded to even; max error 0.51 %, rms 0.23 %
//       against 0.17 % for the correctly rounded value), P = q with the exponent z (FORM_FP_NUMBER)
// The sum is a MAC with an f32 accumulator (ACC_F32) of P x 1: exactly the sum of the stored bf16 values.
// A batch every row sees whole (a history chunk) runs software-pipelined, TWO ROWS AT A TIME: the loads, the VLM staging and the
// max of rows r + 2, r + 3 ride in the exp sweep of rows r, r + 1 (eight exp chains per iteration; sixteen ran slower), and the four reductions between
// two sweeps (two sums, two maxima: latency chains of 12 operations each) share one basic block instead of two. Any other batch (the
// tile's diagonal chunk, a tile that straddles a chunk boundary) and an odd last row take the row-at-a-time path: two sweeps over
// the 512-blocks that hold a valid key, masked lanes excluded from the maximum and stored as 0, the blocks beyond zero-stored; a row
// that sees nothing of the chunk writes m = -1e30, s = 0, P = 0.
// -DMASKPIPE build: pairs of rows of a partly visible batch that both see a key run the same pipeline. Each row's vectors carry
// its own mask, which leaves a wholly visible block unchanged. A pair sweeps the blocks up to the later of its two last keys, so
// a row may sweep one block it does not see: all masked, P stored as 0, the sums add +0. Bytes and statistics are those of the
// row-at-a-time path, which still takes a row that sees no key, a pair after it and the odd last row.
// -DPF8 build (GAUDIUM_PREFILL_S16=2): P is stored as FP8 (E4M3), 128 x exp(x - m): one byte per key. One 256-byte vector per 256
// keys, two bf16 vectors packed by CONVERT: byte 2i <- key i, byte 2i + 1 <- key 128 + i of the block (gaudium_attn_vnat order 1
// gives the V chunks the same row order). The factor 128 (the largest power of two the card's E4M3 holds: its maximum is 240) is
// one int16 add on the exponent. The PV GEMM reads V / 2 as FP8 (V's calibrated maxima reach 122.5), so its partials are 64 x the
// true ones and the sum is written as 64 x: the combine's division cancels the factor. A stored P has 4 significant bits (half an
// ulp is 3 to 6 %); P below 2^-16 of the row maximum rounds to a subnormal or 0. s is the sum of the bf16 values before the FP8
// rounding. All paths use the same per-chunk reduction layout.
// -DPF8 -DPOLY8 builds (S16_V2): the same bytes on a shorter schedule. All staging is at constant offsets of one VLM array (XS),
// which lets the scheduler tell its loads and stores apart (two separate arrays or a variable offset do not). The whole-chunk
// loop sweeps two 512-column blocks per iteration, keeps one copy per staging half (XA, XB), and loads each group of four
// staged vectors one group ahead. The partly visible pipeline keeps one copy of its code (the SDK maps a kernel into a 64 KiB
// code window): both of its pairs share XS[0, 64), each staged group read by the exp sweep before the next pair's load
// overwrites it; its blocks up to the later of the two pairs' sweep ends share one masked loop, whose max ignores blocks past
// the loading pair's end, and the last pair of a run loads a stand-in pair of rows of the box whose results are not used.
// The polynomial uses MADD; the shuffle of a reduction writes every lane, so it takes the previous temporary as its income
// instead of a copy of its source. Rows that see no key of the chunk are zeroed two at a time and the pipeline resumes after
// them; a pipelined pair's scalars come one pair ahead from (r % T) by increments, its accumulators are cleared beside the
// sums of the pair before, and its zero tail is stored as straight-line predicated stores beside the reductions.
// -DCSTAT with S16_V2: the statistics of a 64-row block (R0 a multiple of 64) go into three vectors instead of 128. Lane j is row R0 + j:
//   stats[j][0][R0][b] = m,  stats[j][1][R0][b] = s as lane 0 of the replicated format holds it,
//   stats[j][0][R0 + 1][b] = s as its lanes 16 .. 31 and 48 .. 63 hold it. The lane reduction adds the four 16-lane groups in the order
//   (0 + 1) + (2 + 3) for even and (1 + 2) + (3 + 0) for odd groups, so the two can differ in the last bit; attn_combine -DCSTAT applies each
//   to its own lanes. The other rows of dim 2 are not written. A box covers whole 64-row blocks (its first row is a multiple of 64; the last
//   block of the tensor may be shorter, but not a single row: it needs row R0 + 1).
//   m is lane 0 of the replicated format too. Those lanes are equal but for the sign of a zero, except in a row with NaN scores, where some of
//   them are NaN: the one case this format cannot carry to the fold. P does not depend on the format and keeps its bytes there as well.
// Both rows of a pair are reduced together: after the steps that need whole vectors, one vector carries row A's two sums in groups 0, 1 and
// row B's in 2, 3, and the maxima stay bf16, row A in the even and row B in the odd lanes. The operand pairs of every sum and maximum
// are those of the one-row reductions. A pair leaves one vector of each in VLM, which S16_FLUSH gathers once per block.
// index space 2-D: dim0 = R, dim1 = B.   scalars: T, nch, coff, pbase (key position of the node's first chunk)
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#if defined(POLY8)
#define S16_V2
#endif
#ifdef S16_V2
#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _r = v_f32_shuffle_b(_a, P8, 0, _r); _a = v_f32_max_b(_a, _r); _r = v_f32_shuffle_b(_a, P4, 0, _r); _a = v_f32_max_b(_a, _r); \
    _r = v_f32_shuffle_b(_a, P2, 0, _r); _a = v_f32_max_b(_a, _r); _r = v_f32_shuffle_b(_a, P1, 0, _r); _a = v_f32_max_b(_a, _r); _a; })
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _r = v_f32_shuffle_b(_a, P8, 0, _r); _a = _a + _r; _r = v_f32_shuffle_b(_a, P4, 0, _r); _a = _a + _r; \
    _r = v_f32_shuffle_b(_a, P2, 0, _r); _a = _a + _r; _r = v_f32_shuffle_b(_a, P1, 0, _r); _a = _a + _r; _a; })
#else
#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
#endif
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#include "attn_softmax16_coeffs.h"
#define S16_LN2U 0.0013538030870311432f   // ln 2 / 512: the stats' m in natural units
#ifdef VPERM_OUT
// Permute natural bfloat128 [0..63, 64..127] -> interleaved [0, 64, 1, 65, ..., 63, 127] (VPERM)
// so PV GEMM reads vcache directly without attn_vnat.
static inline bfloat128 vperm_bf16(bfloat128 a, uchar256 pswap, uchar256 pint)
{
    short128 _a = (short128)a;
    short128 _x = v_i16_mov_dual_group_all_b(_a, 0xFFFFFFFF, 0, 0, 1, 1, WRA, _a);
    short128 _y = v_i16_mov_dual_group_all_b(_a, 0xFFFFFFFF, 2, 2, 3, 3, WRA, _a);
    short128 _ys = v_i16_shuffle_b(_y, pswap, 0, _y);
    short128 _z = v_i16_mov_dual_group_all_b(_ys, 0xFFFFFFFF, 0, 1, 2, 3, MkWrA(0b10, 0b01, 0b10, 0b01), _x);
    return (bfloat128)v_i16_shuffle_b(_z, pint, 0, _z);
}
#define S16_ZB(t_) (t_)
#define S16_ST(j_, r_, ea_, eb_, ec_, ed_) do { int5 _oc = {(j_), (r_), b, 0, 0}; \
    v_bf16_st_tnsr(_oc, P, vperm_bf16((ea_), PSWAP, PINT)); _oc[0] = (j_) + 128; v_bf16_st_tnsr(_oc, P, vperm_bf16((eb_), PSWAP, PINT)); \
    _oc[0] = (j_) + 256; v_bf16_st_tnsr(_oc, P, vperm_bf16((ec_), PSWAP, PINT)); _oc[0] = (j_) + 384; v_bf16_st_tnsr(_oc, P, vperm_bf16((ed_), PSWAP, PINT)); } while (0)
#define S16_ZERO(j0_) for (int _j = (j0_); _j < C; _j += 128) { int5 _oc = {_j, row, b, 0, 0}; v_bf16_st_tnsr(_oc, P, zz); }
#define S16_ZEROR(j0_, r_) for (int _j = (j0_); _j < C; _j += 128) { int5 _oc = {_j, (r_), b, 0, 0}; bfloat128 _zz = 0.f; v_bf16_st_tnsr(_oc, P, _zz); }
#define S16_ZEROP(j0_, r_) S16_ZEROR(j0_, r_) S16_ZEROR(j0_, (r_) + 1)
#elif defined(PF8)
#define S16_ZB(t_) v_i16_add_b((t_), (short128)3584)
#define S16_ST(j_, r_, ea_, eb_, ec_, ed_) do { int5 _oc = {(j_), (r_), b, 0, 0}; bfloat256 _pa; _pa.v1 = (ea_); _pa.v2 = (eb_); v_f8_st_tnsr(_oc, P, v_convert_bf16_to_f8_all_b(_pa, SW_RHNE | SW_CLIP_FP)); \
    _oc[0] = (j_) + 256; _pa.v1 = (ec_); _pa.v2 = (ed_); v_f8_st_tnsr(_oc, P, v_convert_bf16_to_f8_all_b(_pa, SW_RHNE | SW_CLIP_FP)); } while (0)
#ifdef S16_V2
#define S16_ZERO(j0_) { int5 _o0 = {(j0_), row, b, 0, 0}, _o1 = {(j0_) + 256, row, b, 0, 0}; const char256 _z8 = 0; \
    for (int _j = (j0_); _j < C; _j += 512) { v_i8_st_tnsr(_o0, P, _z8); v_i8_st_tnsr(_o1, P, _z8); _o0[0] += 512; _o1[0] += 512; } }
#define S16_ZEROR(j0_, r_) for (int _j = (j0_); _j < C; _j += 256) { int5 _oc = {_j, (r_), b, 0, 0}; char256 _z8 = 0; v_i8_st_tnsr(_oc, P, _z8); }
#define S16_ZEROP(j0_, r_) { int5 _o0 = {(j0_), (r_), b, 0, 0}, _o1 = {(j0_) + 256, (r_), b, 0, 0}, _o2 = {(j0_), (r_) + 1, b, 0, 0}, \
    _o3 = {(j0_) + 256, (r_) + 1, b, 0, 0}; const char256 _z8 = 0; \
    for (int _j = (j0_); _j < C; _j += 512) { v_i8_st_tnsr(_o0, P, _z8); v_i8_st_tnsr(_o1, P, _z8); v_i8_st_tnsr(_o2, P, _z8); v_i8_st_tnsr(_o3, P, _z8); \
        _o0[0] += 512; _o1[0] += 512; _o2[0] += 512; _o3[0] += 512; } }
// The stores of S16_ZEROP as straight-line code, each 512-column group predicated on lying below C, so the scheduler can
// place them beside the reductions. With C <= 4096 (the VLM staging limit) seven groups cover [j0, C) for j0 >= 512, and
// eight cover it for j0 = 0.
#define S16_ZG(k_) { const int _c = _j0 + 512 * (k_); const bool _q = _c < C; _o0[0] = _c; _o1[0] = _c + 256; _o2[0] = _c; _o3[0] = _c + 256; \
    v_i8_st_tnsr(_o0, P, _z8, 0, _q, 0); v_i8_st_tnsr(_o1, P, _z8, 0, _q, 0); v_i8_st_tnsr(_o2, P, _z8, 0, _q, 0); v_i8_st_tnsr(_o3, P, _z8, 0, _q, 0); }
#define S16_ZEROP7(j0_, r_) { const int _j0 = (j0_); const char256 _z8 = 0; \
    int5 _o0 = {0, (r_), b, 0, 0}, _o1 = _o0, _o2 = {0, (r_) + 1, b, 0, 0}, _o3 = _o2; \
    S16_ZG(0) S16_ZG(1) S16_ZG(2) S16_ZG(3) S16_ZG(4) S16_ZG(5) S16_ZG(6) }
#define S16_ZEROP8(r_) { const int _j0 = 0; const char256 _z8 = 0; \
    int5 _o0 = {0, (r_), b, 0, 0}, _o1 = _o0, _o2 = {0, (r_) + 1, b, 0, 0}, _o3 = _o2; \
    S16_ZG(0) S16_ZG(1) S16_ZG(2) S16_ZG(3) S16_ZG(4) S16_ZG(5) S16_ZG(6) S16_ZG(7) }
#else
#define S16_ZERO(j0_) for (int _j = (j0_); _j < C; _j += 256) { int5 _oc = {_j, row, b, 0, 0}; char256 _z8 = 0; v_i8_st_tnsr(_oc, P, _z8); }
#define S16_ZEROR(j0_, r_) for (int _j = (j0_); _j < C; _j += 256) { int5 _oc = {_j, (r_), b, 0, 0}; char256 _z8 = 0; v_i8_st_tnsr(_oc, P, _z8); }
#define S16_ZEROP(j0_, r_) for (int _j = (j0_); _j < C; _j += 512) { int5 _oc = {_j, (r_), b, 0, 0}; char256 _z8 = 0; \
    v_i8_st_tnsr(_oc, P, _z8); _oc[0] = _j + 256; v_i8_st_tnsr(_oc, P, _z8); _oc[1] = (r_) + 1; v_i8_st_tnsr(_oc, P, _z8); _oc[0] = _j; v_i8_st_tnsr(_oc, P, _z8); }
#endif
#else
#define S16_ZB(t_) (t_)
#define S16_ST(j_, r_, ea_, eb_, ec_, ed_) do { int5 _oc = {(j_), (r_), b, 0, 0}; v_bf16_st_tnsr(_oc, P, (ea_)); _oc[0] = (j_) + 128; v_bf16_st_tnsr(_oc, P, (eb_)); \
    _oc[0] = (j_) + 256; v_bf16_st_tnsr(_oc, P, (ec_)); _oc[0] = (j_) + 384; v_bf16_st_tnsr(_oc, P, (ed_)); } while (0)
#define S16_ZERO(j0_) for (int _j = (j0_); _j < C; _j += 128) { int5 _oc = {_j, row, b, 0, 0}; v_bf16_st_tnsr(_oc, P, zz); }
#define S16_ZEROR(j0_, r_) for (int _j = (j0_); _j < C; _j += 128) { int5 _oc = {_j, (r_), b, 0, 0}; bfloat128 _zz = 0.f; v_bf16_st_tnsr(_oc, P, _zz); }
#define S16_ZEROP(j0_, r_) S16_ZEROR(j0_, r_) S16_ZEROR(j0_, (r_) + 1)
#ifdef S16_V2
#define S16_ZEROP7(j0_, r_) { const bfloat128 _zz = 0.f; \
    for (int _j = (j0_); _j < C; _j += 256) { \
        int5 _o0 = {_j, (r_), b, 0, 0}, _o1 = {_j + 128, (r_), b, 0, 0}, _o2 = {_j, (r_) + 1, b, 0, 0}, _o3 = {_j + 128, (r_) + 1, b, 0, 0}; \
        v_bf16_st_tnsr(_o0, P, _zz); v_bf16_st_tnsr(_o1, P, _zz); v_bf16_st_tnsr(_o2, P, _zz); v_bf16_st_tnsr(_o3, P, _zz); } }
#define S16_ZEROP8(r_) S16_ZEROP7(0, r_)
#endif
#endif
#ifdef S16_CLAMP   // A/B build: an explicit clamp instead of the saturating convert
#define S16_D(x_, m_) v_bf16_max_b(v_bf16_sub_b((x_), (m_)), (bfloat128)-32256.0f)
#else
#define S16_D(x_, m_) v_bf16_sub_b((x_), (m_))
#endif
#if defined(PF8) && !defined(POLY8)
// Each table word holds two BF16 mantissas. LOOKUP uses the low eight bits of t;
// the ninth bit selects fractions 256..511 from the high half of the word.
#define S16_MANTISSA(t_, q_) \
    ushort128 _index = (ushort128)(t_); \
    ushort256 _pair = v_u16_lookup_2c(_index, 0, SW_LUT_PTR | SW_BV16, {}); \
    bfloat128 q_ = (bfloat128)v_u16_sel_eq_u16_b(_index & (ushort128)256, 0, _pair.v1, _pair.v2);
__local__ bfloat128 XP[64];   // two 4096-score rows use the 16 KiB VLM available with LOOKUP
#else
#ifdef S16_V2
#define S16_MANTISSA(t_, q_) \
    bfloat128 _f = v_convert_i16_to_bf16_b(v_i16_and_b((t_), (short128)511), SW_RHNE); \
    bfloat128 q_ = v_bf16_madd_b(_f, (bfloat128)S16_Q2, (bfloat128)S16_Q1); \
    q_ = v_bf16_madd_b(q_, _f, (bfloat128)1.0f);
__local__ bfloat128 XP[32];            // the row-at-a-time path stages one row
__local__ bfloat128 XS[128];          // two pairs: the pair in its exp sweep and the pair being loaded
#define XA (XS)
#define XB (XS + 64)
#ifdef CSTAT
__local__ float64 CV[32];              // per pair of rows of the block: the sums, [row A even, A odd, B even, B odd] by 16-lane group
__local__ bfloat128 CM[33];            // per pair: the maxima, row A in the even and row B in the odd lanes (slot 32: of a stand-in pair)
__local__ uchar256 PT[10];             // the shuffle patterns. Every reduction block loads them once, early, as volatile: the compiler would keep them in
#define PTV(i_) (((volatile __local__ uchar256*)PT)[i_])   // registers across the sweeps and spill them, with each reload right before its use
#pragma clang diagnostic ignored "-Wuninitialized"   // the full-width shuffles below take an undefined income on purpose
#endif
#else
#define S16_MANTISSA(t_, q_) \
    bfloat128 _f = v_convert_i16_to_bf16_b(v_i16_and_b((t_), (short128)511), SW_RHNE); \
    bfloat128 q_ = v_bf16_mac_b(_f, (bfloat128)S16_Q2, (bfloat128)S16_Q1); \
    q_ = v_bf16_mac_b(q_, _f, (bfloat128)1.0f);
__local__ bfloat128 XP[128];   // four rows: one pair in its exp sweep, one pair being loaded
#endif
#endif
#define EXP16(x_, m_) ({ short128 _t = v_convert_bf16_to_i16_b(S16_D((x_), (m_)), SW_RHNE); \
    S16_MANTISSA(_t, _q) \
    short128 _z = v_i16_ash_b(S16_ZB(_t), (char256)-9); \
    v_bf16_form_fp_num_ie_b((char256)_z, _q, _q, SW_ADD_BIAS); })

void main(tensor scores, tensor cursor, tensor P, tensor stats,
#if defined(PF8) && !defined(POLY8)
          tensor mantissas,
#endif
          int T, int nch, int coff, int pbase)
{
#if defined(PF8) && !defined(POLY8)
    set_lut_256(mantissas);
#endif
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
#ifdef CSTAT
    if (isz[0] <= 0 || isz[1] <= 0) return;
#endif
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
#ifndef CSTAT
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
#endif
#ifdef VPERM_OUT
    const uchar256 l32 = (lid8 >> 1) & 31;
    const uchar256 src_sw = l32 ^ (unsigned char)16;
    const uchar256 PSWAP = ((src_sw & 15) | ((src_sw >> 4) << 5)) | 0x80;
    const uchar256 dg_odd = (lid8 >> 6) & 1;
    const uchar256 src_int = (((l32 & 1) ^ dg_odd) << 4) | (l32 >> 1);
    const uchar256 PINT = ((src_int & 15) | ((src_int >> 4) << 5)) | 0x80;
#endif
    const short128 lane = (short128)read_lane_id_2b_b();
#ifdef CSTAT
    // Shuffle patterns of 0x80 | (lane & 7) | (lane >> 3) << 5 (f32; bf16: & 15, >> 4): the lane xor k is the pattern of the lane itself xor that of k.
    // bf16: pattern 0 writes the odd lanes from their even neighbours, pattern 1 the even lanes from their odd ones; the others keep the income.
    { const uchar256 _h = lid8 & 32, _p = ((lid8 >> 2) & 7) | _h | 128, _q = ((lid8 >> 1) & 15) | _h | ((lid8 << 6) & 128);
      PT[0] = _q ^ 1; PT[1] = _q ^ 129; PT[2] = _p ^ 32; PT[3] = _p ^ 4; PT[4] = _p ^ 36; PT[5] = _p ^ 2; PT[6] = _p ^ 1; PT[7] = _p ^ 3;
      PT[8] = ((lid8 >> 1) & 14) | _h | 128; PT[9] = PT[8] | 1; }   // bf16: every lane from the even / odd lane of its 32-bit lane
    const uchar256 pl = (lid8 >> 3) & 7;   // pair of f32 lanes within the 16-lane group
#define S16_PATS const uchar256 PE = PTV(0), PO = PTV(1), P8 = PTV(2), P4 = PTV(3), P12 = PTV(4), P2 = PTV(5), P1 = PTV(6), P3 = PTV(7);
    // PA, PB after the reductions and the first staged group before them: the order that costs no spill
#define S16_PATAB const uchar256 PA = PTV(8), PB = PTV(9);
#define S16_P03(X_) p0 = X_[0]; p1 = X_[1]; p2 = X_[2]; p3 = X_[3];
#endif
    const int C = get_dim_size(scores, 0);
#ifdef CSTAT
    const bool live_ = C > 0;
#endif
    const int G = get_dim_size(scores, 2) / nch;
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
#ifdef PF8
    const bfloat128 one = 0.5f;   // s = 64 x the sum: P is 128 x, the PV GEMM's V is V / 2
#else
    const bfloat128 one = 1.0f;
#endif
    const short128 negb = (short128)(bfloat128)-3.0e38f, zero16 = 0;
    const int row0 = idx[0], row1 = idx[0] + isz[0];
    // row maximum: bf16 lanes -> f32 lanes (exact) -> one value in every lane (mf: the stats; TO16(mf): the subtraction)
#define ROWMAX2(na_, nb_) ({ float128 _w = v_convert_bf16_to_f32_all_b(v_bf16_max_b((na_), (nb_))); REDUCE_MAX64(v_f32_max_b(_w.v1, _w.v2), P8, P4, P2, P1); })
#define TO16(mf_) ({ float128 _p; _p.v1 = (mf_); _p.v2 = (mf_); v_convert_f32_to_bf16_all_b(_p); })
#define SUM2(a_, b_) ({ float64 _s = ((a_).v1 + (a_).v2) + ((b_).v1 + (b_).v2); REDUCE64(_s, P8, P4, P2, P1); })
#define S16_STATS(r_, mf_, s_) do { int5 _sc = {0, 0, (r_), b, 0}; v_f32_st_tnsr(_sc, stats, (mf_) * S16_LN2U); _sc[1] = 1; v_f32_st_tnsr(_sc, stats, (s_)); } while (0)
#ifdef S16_V2
#define S16_MSTAT(r_, mf_) do { int5 _sc = {0, 0, (r_), b, 0}; v_f32_st_tnsr(_sc, stats, (mf_) * S16_LN2U); } while (0)
#define S16_SSTAT(r_, s_) do { int5 _sc = {0, 1, (r_), b, 0}; v_f32_st_tnsr(_sc, stats, (s_)); } while (0)
#define S16_NOSTAT(r_) { int5 _sc = {0, 0, (r_), b, 0}; float64 _mneg = -1e30f, _sz = 0.f; v_f32_st_tnsr(_sc, stats, _mneg); _sc[1] = 1; v_f32_st_tnsr(_sc, stats, _sz); }
#define S16_E4X(X_, xo_, mb_, a_, b_, r_, j_) { const int q_ = (xo_) + ((j_) >> 7); \
        bfloat128 e0 = EXP16(X_[q_], (mb_)), e1 = EXP16(X_[q_ + 1], (mb_)), e2 = EXP16(X_[q_ + 2], (mb_)), e3 = EXP16(X_[q_ + 3], (mb_)); \
        a_ = v_bf16_mac_acc32_b(e0, one, a_); b_ = v_bf16_mac_acc32_b(e1, one, b_); a_ = v_bf16_mac_acc32_b(e2, one, a_); b_ = v_bf16_mac_acc32_b(e3, one, b_); \
        S16_ST((j_), (r_), e0, e1, e2, e3); }
#define S16_E4V(x0_, x1_, x2_, x3_, mb_, a_, b_, r_, j_) { \
        bfloat128 e0 = EXP16((x0_), (mb_)), e1 = EXP16((x1_), (mb_)), e2 = EXP16((x2_), (mb_)), e3 = EXP16((x3_), (mb_)); \
        a_ = v_bf16_mac_acc32_b(e0, one, a_); b_ = v_bf16_mac_acc32_b(e1, one, b_); a_ = v_bf16_mac_acc32_b(e2, one, a_); b_ = v_bf16_mac_acc32_b(e3, one, b_); \
        S16_ST((j_), (r_), e0, e1, e2, e3); }
#define S16_L4X(X_, xo_, na_, nb_, cn_, j_) { const int q_ = (xo_) + ((j_) >> 7); \
        cn_[0] = (j_);       bfloat128 y0 = v_bf16_ld_tnsr_b(cn_, scores); \
        cn_[0] = (j_) + 128; bfloat128 y1 = v_bf16_ld_tnsr_b(cn_, scores); \
        cn_[0] = (j_) + 256; bfloat128 y2 = v_bf16_ld_tnsr_b(cn_, scores); \
        cn_[0] = (j_) + 384; bfloat128 y3 = v_bf16_ld_tnsr_b(cn_, scores); \
        X_[q_] = y0; X_[q_ + 1] = y1; X_[q_ + 2] = y2; X_[q_ + 3] = y3; \
        na_ = v_bf16_max_b(na_, y0); nb_ = v_bf16_max_b(nb_, y1); na_ = v_bf16_max_b(na_, y2); nb_ = v_bf16_max_b(nb_, y3); }
#define S16_BLK(XE, XL, j_) \
                        S16_E4X(XE, 0, mbA, aA, bA, row, (j_)) S16_L4X(XL, 0, nA0, nA1, cA, (j_)) \
                        S16_E4X(XE, 32, mbB, aB, bB, row + 1, (j_)) S16_L4X(XL, 32, nB0, nB1, cB, (j_))
#define S16_PAIRN(XE, XL) { \
                const bfloat128 mbA = TO16(mfA), mbB = TO16(mfB); \
                S16_MSTAT(row, mfA); S16_MSTAT(row + 1, mfB); \
                int5 cA = {0, row + 2, b, 0, 0}, cB = {0, row + 3, b, 0, 0}; \
                bfloat128 nA0 = -3.0e38f, nA1 = -3.0e38f, nB0 = -3.0e38f, nB1 = -3.0e38f; \
                int j = 0; \
                bfloat128 p0 = XE[0], p1 = XE[1], p2 = XE[2], p3 = XE[3], n0, n1, n2, n3; \
                for (; j + 512 < C; j += 1024) { \
                    S16_E4V(p0, p1, p2, p3, mbA, aA, bA, row, j) \
                    { const int qn_ = 32 + (j >> 7); n0 = XE[qn_]; n1 = XE[qn_ + 1]; n2 = XE[qn_ + 2]; n3 = XE[qn_ + 3]; } \
                    S16_L4X(XL, 0, nA0, nA1, cA, j) \
                    S16_E4V(n0, n1, n2, n3, mbB, aB, bB, row + 1, j) \
                    { const int qn_ = (j + 512) >> 7; p0 = XE[qn_]; p1 = XE[qn_ + 1]; p2 = XE[qn_ + 2]; p3 = XE[qn_ + 3]; } \
                    S16_L4X(XL, 32, nB0, nB1, cB, j) \
                    S16_E4V(p0, p1, p2, p3, mbA, aA, bA, row, j + 512) \
                    { const int qn_ = 32 + ((j + 512) >> 7); n0 = XE[qn_]; n1 = XE[qn_ + 1]; n2 = XE[qn_ + 2]; n3 = XE[qn_ + 3]; } \
                    S16_L4X(XL, 0, nA0, nA1, cA, j + 512) \
                    S16_E4V(n0, n1, n2, n3, mbB, aB, bB, row + 1, j + 512) \
                    { const int qn_ = (j + 1024) >> 7; p0 = XE[qn_]; p1 = XE[qn_ + 1]; p2 = XE[qn_ + 2]; p3 = XE[qn_ + 3]; } \
                    S16_L4X(XL, 32, nB0, nB1, cB, j + 512) \
                } \
                if (j < C) { \
                    S16_E4X(XE, 0, mbA, aA, bA, row, j) S16_E4X(XE, 32, mbB, aB, bB, row + 1, j) \
                    S16_L4X(XL, 0, nA0, nA1, cA, j) S16_L4X(XL, 32, nB0, nB1, cB, j) \
                } \
                const float64 sA = SUM2(aA, bA), sB = SUM2(aB, bB); aA.v1 = 0.f; aA.v2 = 0.f; bA = aA; aB = aA; bB = aA; \
                const float64 mnA = ROWMAX2(nA0, nA1), mnB = ROWMAX2(nB0, nB1); \
                S16_SSTAT(row, sA); S16_SSTAT(row + 1, sB); \
                mfA = mnA; mfB = mnB; \
                row += 2; }
#define S16_PAIRL(XE) { \
                const bfloat128 mbA = TO16(mfA), mbB = TO16(mfB); \
                S16_MSTAT(row, mfA); S16_MSTAT(row + 1, mfB); \
                for (int j = 0; j < C; j += 512) { S16_E4X(XE, 0, mbA, aA, bA, row, j) S16_E4X(XE, 32, mbB, aB, bB, row + 1, j) } \
                const float64 sA = SUM2(aA, bA), sB = SUM2(aB, bB); \
                S16_SSTAT(row, sA); S16_SSTAT(row + 1, sB); \
                row += 2; }
#ifdef CSTAT
#define DGM(a_, m_, s0_, s1_, s2_, s3_, w0_, w1_, w2_, w3_, inc_) v_f32_mov_dual_group_all_b((a_), (m_), s0_, s1_, s2_, s3_, MkWrA(w0_, w1_, w2_, w3_), (inc_))
#define F_(x_) ((float64)(x_))
#define H_(x_) ((bfloat128)(x_))
    // Two steps of a reduction at a time: op(op(x, r1), op(r2, r3)) is the tree of the steps r1, then r2, with r3 both. u_: an undefined income
    // (every lane is written).
#define S16_ADD4(x_, r1_, r2_, r3_) (((x_) + (r1_)) + ((r2_) + (r3_)))
#define S16_MAX4(x_, r1_, r2_, r3_) v_bf16_max_b(v_bf16_max_b((x_), H_(r1_)), v_bf16_max_b(H_(r2_), H_(r3_)))
    // the sums of rows A, B: REDUCE64 of both, sharing one vector from its second step on
#define S16_SUMC(aA_, bA_, aB_, bB_) ({ float64 _u, _v, _w; \
        float64 _x = ((aA_).v1 + (aA_).v2) + ((bA_).v1 + (bA_).v2), _y = ((aB_).v1 + (aB_).v2) + ((bB_).v1 + (bB_).v2); \
        _x = _x + MOVDG_ALL(_x, 1, 2, 3, 0, _u); _y = _y + MOVDG_ALL(_y, 1, 2, 3, 0, _v); \
        _x = DGM(_y, 0xFFFFFFFF, 0, 1, 0, 1, 0, 0, 3, 3, _x) + DGM(_x, 0xFFFFFFFF, 2, 3, 2, 3, 3, 3, 0, 0, _y); \
        _x = S16_ADD4(_x, v_f32_shuffle_b(_x, P8, 0, _u), v_f32_shuffle_b(_x, P4, 0, _v), v_f32_shuffle_b(_x, P12, 0, _w)); \
        S16_ADD4(_x, v_f32_shuffle_b(_x, P2, 0, _u), v_f32_shuffle_b(_x, P1, 0, _v), v_f32_shuffle_b(_x, P3, 0, _w)); })
    // the maxima of rows A, B in the even / odd bf16 lanes: ROWMAX2 of both, in bf16
#define S16_MAXC(nA0_, nA1_, nB0_, nB1_) ({ float64 _u, _v, _w; \
        const bfloat128 _p = v_bf16_max_b((nA0_), (nA1_)), _q = v_bf16_max_b((nB0_), (nB1_)); \
        const bfloat128 _e = v_bf16_shuffle_b(_q, PE, 0, _p), _o = v_bf16_shuffle_b(_p, PO, 0, _q); bfloat128 _m = v_bf16_max_b(_e, _o); \
        _m = S16_MAX4(_m, MOVDG_ALL(F_(_m), 1, 2, 3, 0, _u), MOVDG_ALL(F_(_m), 2, 3, 0, 1, _v), MOVDG_ALL(F_(_m), 3, 0, 1, 2, _w)); \
        _m = S16_MAX4(_m, v_f32_shuffle_b(F_(_m), P8, 0, _u), v_f32_shuffle_b(F_(_m), P4, 0, _v), v_f32_shuffle_b(F_(_m), P12, 0, _w)); \
        S16_MAX4(_m, v_f32_shuffle_b(F_(_m), P2, 0, _u), v_f32_shuffle_b(F_(_m), P1, 0, _v), v_f32_shuffle_b(F_(_m), P3, 0, _w)); })
    // The references of rows A / B as ROWMAX2 and TO16 give them: each 32-bit lane keeps its own result (the results differ between the lanes in the
    // sign of a zero, and in a row with NaN scores some lanes are NaN). S16_LANE0: the value of 32-bit lane 0 in every lane, for the statistics.
#define S16_ROWA(m_) ({ bfloat128 _u; v_bf16_shuffle_b((m_), PA, 0, _u); })
#define S16_ROWB(m_) ({ bfloat128 _u; v_bf16_shuffle_b((m_), PB, 0, _u); })
#define S16_LANE0(m_) ({ float64 _u; H_(v_f32_shuffle_b(F_(m_), (uchar256)(unsigned char)0x80, 0, _u)); })
#define S16_SLOT(r_) (((r_) - R0) >> 1)
#define S16_NONE ((bfloat128)(short128)(short)0xFF80)   // -inf: the maximum of a row that sees no key
    // A pair's sweep starts from state that the reduction block before it prepares: mbA / mbB, the first staged group p0 .. p3, cleared sums and
    // maxima, and the coordinates of the pair it loads (first row r_).
#define S16_RESET(r_) aA.v1 = 0.f; aA.v2 = 0.f; bA = aA; aB = aA; bB = aA; nA0 = -3.0e38f; nA1 = nA0; nB0 = nA0; nB1 = nA0; \
                cA[0] = 0; cA[1] = (r_); cB[0] = 0; cB[1] = (r_) + 1;
    // The same inside the loops, as moves predicated on live_ (always true, unknown to the compiler): each value is reset in the register it
    // occupies. Plain constants would become one shared constant and eleven copies at the head of the loop.
#define S16_Z64(x_) x_ = v_f32_mov_b(0.f, 0, x_, live_, 0);
#define S16_M16(x_) x_ = v_bf16_mov_b(-3.0e38f, 0, x_, live_, 0);
#define S16_RESETL(r_) S16_Z64(aA.v1) S16_Z64(aA.v2) S16_Z64(bA.v1) S16_Z64(bA.v2) S16_Z64(aB.v1) S16_Z64(aB.v2) S16_Z64(bB.v1) S16_Z64(bB.v2) \
                S16_M16(nA0) S16_M16(nA1) S16_M16(nB0) S16_M16(nB1) cA[0] = 0; cA[1] = (r_); cB[0] = 0; cB[1] = (r_) + 1;
#define S16_PAIRC(XE, XL) { \
                int j = 0; \
                bfloat128 n0, n1, n2, n3; \
                for (; j + 512 < C; j += 1024) { \
                    S16_E4V(p0, p1, p2, p3, mbA, aA, bA, row, j) \
                    { const int qn_ = 32 + (j >> 7); n0 = XE[qn_]; n1 = XE[qn_ + 1]; n2 = XE[qn_ + 2]; n3 = XE[qn_ + 3]; } \
                    S16_L4X(XL, 0, nA0, nA1, cA, j) \
                    S16_E4V(n0, n1, n2, n3, mbB, aB, bB, row + 1, j) \
                    { const int qn_ = (j + 512) >> 7; p0 = XE[qn_]; p1 = XE[qn_ + 1]; p2 = XE[qn_ + 2]; p3 = XE[qn_ + 3]; } \
                    S16_L4X(XL, 32, nB0, nB1, cB, j) \
                    S16_E4V(p0, p1, p2, p3, mbA, aA, bA, row, j + 512) \
                    { const int qn_ = 32 + ((j + 512) >> 7); n0 = XE[qn_]; n1 = XE[qn_ + 1]; n2 = XE[qn_ + 2]; n3 = XE[qn_ + 3]; } \
                    S16_L4X(XL, 0, nA0, nA1, cA, j + 512) \
                    S16_E4V(n0, n1, n2, n3, mbB, aB, bB, row + 1, j + 512) \
                    { const int qn_ = (j + 1024) >> 7; p0 = XE[qn_]; p1 = XE[qn_ + 1]; p2 = XE[qn_ + 2]; p3 = XE[qn_ + 3]; } \
                    S16_L4X(XL, 32, nB0, nB1, cB, j + 512) \
                } \
                if (j < C) { \
                    S16_E4X(XE, 0, mbA, aA, bA, row, j) S16_E4X(XE, 32, mbB, aB, bB, row + 1, j) \
                    S16_L4X(XL, 0, nA0, nA1, cA, j) S16_L4X(XL, 32, nB0, nB1, cB, j) \
                } \
                S16_PATS S16_P03(XL) \
                const bfloat128 cm = S16_MAXC(nA0, nA1, nB0, nB1); const float64 cs = S16_SUMC(aA, bA, aB, bB); \
                S16_PATAB \
                S16_RESETL(row + 4) mbA = S16_ROWA(cm); mbB = S16_ROWB(cm); \
                { const int _s = S16_SLOT(row); CV[_s] = cs; CM[_s + 1] = S16_LANE0(cm); } \
                row += 2; }
#define S16_PAIRCL(XE) { \
                for (int j = 0; j < C; j += 512) { S16_E4X(XE, 0, mbA, aA, bA, row, j) S16_E4X(XE, 32, mbB, aB, bB, row + 1, j) } \
                S16_PATS const float64 cs = S16_SUMC(aA, bA, aB, bB); CV[S16_SLOT(row)] = cs; \
                row += 2; }
    // one row: its half of the pair's slots. se_: s in the replicated format; me_: the maximum in every lane
#define S16_ROWSTAT(r_, me_, se_) { const int _s = S16_SLOT(r_); const bool _o = ((r_) - R0) & 1; const bfloat128 _m = S16_LANE0(me_); \
                v_f32_st_l_v_low((unsigned)&CV[_s], (se_), 0, _o, 1); v_f32_st_l_v_high((unsigned)&CV[_s], (se_), 0, _o, 0); \
                bfloat128 _c = CM[_s]; _c = v_bf16_mov_b(_m, 0, _c, _o, 1); \
                _c = H_(v_f32_mov_dual_group_all_b(F_(_m), 0xCCCCCCCC, 0, 1, 2, 3, WRA, F_(_c))); CM[_s] = _c; }
    // once per block: lanes 2 q, 2 q + 1 of every 16-lane group from pair 8 d + q, then group d of the three vectors from group sets of pair set d.
    // -inf marks a row that sees no key (the maxima of the others are at least -3.0e38): m = -1e30
#define S16_GATHER(x_, A_, d_) float64 x_ = F_(A_[8 * (d_)]); \
                x_ = v_f32_ld_l_v_vb((unsigned)&A_[8 * (d_) + 1], 0, x_, q1, 0); x_ = v_f32_ld_l_v_vb((unsigned)&A_[8 * (d_) + 2], 0, x_, q2, 0); \
                x_ = v_f32_ld_l_v_vb((unsigned)&A_[8 * (d_) + 3], 0, x_, q3, 0); x_ = v_f32_ld_l_v_vb((unsigned)&A_[8 * (d_) + 4], 0, x_, q4, 0); \
                x_ = v_f32_ld_l_v_vb((unsigned)&A_[8 * (d_) + 5], 0, x_, q5, 0); x_ = v_f32_ld_l_v_vb((unsigned)&A_[8 * (d_) + 6], 0, x_, q6, 0); \
                x_ = v_f32_ld_l_v_vb((unsigned)&A_[8 * (d_) + 7], 0, x_, q7, 0);
#define S16_FLUSH { \
                const bool64 q1 = to_bool64(v_u8_cmp_eq_b(pl, 1)), q2 = to_bool64(v_u8_cmp_eq_b(pl, 2)), q3 = to_bool64(v_u8_cmp_eq_b(pl, 3)), q4 = to_bool64(v_u8_cmp_eq_b(pl, 4)), \
                             q5 = to_bool64(v_u8_cmp_eq_b(pl, 5)), q6 = to_bool64(v_u8_cmp_eq_b(pl, 6)), q7 = to_bool64(v_u8_cmp_eq_b(pl, 7)); \
                S16_GATHER(y0, CM, 0) S16_GATHER(y1, CM, 1) S16_GATHER(y2, CM, 2) S16_GATHER(y3, CM, 3) \
                S16_GATHER(x0, CV, 0) S16_GATHER(x1, CV, 1) S16_GATHER(x2, CV, 2) S16_GATHER(x3, CV, 3) \
                /* odd lanes (row B) from groups 2, 3: group 0 then holds the even-group sums of 16 rows, group 1 the odd-group sums */ \
                x0 = DGM(x0, 0xF0F0F0F0, 2, 3, 2, 3, 3, 3, 0, 0, x0); x1 = DGM(x1, 0xF0F0F0F0, 2, 3, 2, 3, 3, 3, 0, 0, x1); \
                x2 = DGM(x2, 0xF0F0F0F0, 2, 3, 2, 3, 3, 3, 0, 0, x2); x3 = DGM(x3, 0xF0F0F0F0, 2, 3, 2, 3, 3, 3, 0, 0, x3); \
                float64 _e = DGM(x1, 0xFFFFFFFF, 0, 0, 0, 0, 0, 3, 0, 0, x0); _e = DGM(x2, 0xFFFFFFFF, 0, 0, 0, 0, 0, 0, 3, 0, _e); _e = DGM(x3, 0xFFFFFFFF, 0, 0, 0, 0, 0, 0, 0, 3, _e); \
                float64 _o = DGM(x0, 0xFFFFFFFF, 1, 1, 1, 1, 3, 0, 0, 0, x1); _o = DGM(x2, 0xFFFFFFFF, 1, 1, 1, 1, 0, 0, 3, 0, _o); _o = DGM(x3, 0xFFFFFFFF, 1, 1, 1, 1, 0, 0, 0, 3, _o); \
                float64 _m = DGM(y1, 0xFFFFFFFF, 0, 0, 0, 0, 0, 3, 0, 0, y0); _m = DGM(y2, 0xFFFFFFFF, 0, 0, 0, 0, 0, 0, 3, 0, _m); _m = DGM(y3, 0xFFFFFFFF, 0, 0, 0, 0, 0, 0, 0, 3, _m); \
                const float128 _f = v_convert_bf16_to_f32_all_b(H_(_m)); _m = DGM(_f.v2, 0xF0F0F0F0, 0, 1, 2, 3, 3, 3, 3, 3, _f.v1) * S16_LN2U; \
                _m = v_f32_sel_eq_i32_b((int64)_m, (int64)0xFF800000, (float64)-1e30f, _m); \
                int5 _c0 = {0, 0, R0, b, 0}, _c1 = {0, 1, R0, b, 0}, _c2 = {0, 0, R0 + 1, b, 0}; \
                v_f32_st_tnsr(_c0, stats, _m); v_f32_st_tnsr(_c1, stats, _e); v_f32_st_tnsr(_c2, stats, _o); }
#endif
#endif
    // one 512-column block: the exp sweep of the row staged at XP[xo_ ..] (reference mb_, sums a_ / b_, output row r_) ...
#define S16_E4(xo_, mb_, a_, b_, r_, j_) { const int q_ = (xo_) + ((j_) >> 7); \
        bfloat128 e0 = EXP16(XP[q_], (mb_)), e1 = EXP16(XP[q_ + 1], (mb_)), e2 = EXP16(XP[q_ + 2], (mb_)), e3 = EXP16(XP[q_ + 3], (mb_)); \
        a_ = v_bf16_mac_acc32_b(e0, one, a_); b_ = v_bf16_mac_acc32_b(e1, one, b_); a_ = v_bf16_mac_acc32_b(e2, one, a_); b_ = v_bf16_mac_acc32_b(e3, one, b_); \
        S16_ST((j_), (r_), e0, e1, e2, e3); }
    // ... and the loads, the staging at XP[xo_ ..] and the max (na_ / nb_) of the row at coordinates cn_
#define S16_L4(xo_, na_, nb_, cn_, j_) { const int q_ = (xo_) + ((j_) >> 7); \
        cn_[0] = (j_);       bfloat128 y0 = v_bf16_ld_tnsr_b(cn_, scores); \
        cn_[0] = (j_) + 128; bfloat128 y1 = v_bf16_ld_tnsr_b(cn_, scores); \
        cn_[0] = (j_) + 256; bfloat128 y2 = v_bf16_ld_tnsr_b(cn_, scores); \
        cn_[0] = (j_) + 384; bfloat128 y3 = v_bf16_ld_tnsr_b(cn_, scores); \
        XP[q_] = y0; XP[q_ + 1] = y1; XP[q_ + 2] = y2; XP[q_ + 3] = y3; \
        na_ = v_bf16_max_b(na_, y0); nb_ = v_bf16_max_b(nb_, y1); na_ = v_bf16_max_b(na_, y2); nb_ = v_bf16_max_b(nb_, y3); }
    for (int b = idx[1]; b < idx[1] + isz[1]; ++b) {
#ifdef CSTAT
        for (int R0 = idx[0]; R0 < idx[0] + isz[0]; R0 += 64) {   // one 64-row block of the statistics
        const int row0 = R0, row1 = R0 + 64 < idx[0] + isz[0] ? R0 + 64 : idx[0] + isz[0];
#endif
#ifndef CSTAT
        if (isz[0] <= 0) continue;
#endif
        const int base = pbase + (b / G) * C;
        int row = row0;
        if (cur + 1 - base >= C) {   // every row sees the whole chunk: pairs of rows, software-pipelined
#ifdef CSTAT
            bfloat128 mbA, mbB, p0, p1, p2, p3, nA0, nA1, nB0, nB1; float128 aA, bA, aB, bB; int5 cA = {0, 0, b, 0, 0}, cB = {0, 0, b, 0, 0};
            S16_RESET(row)
            if (row + 1 < row1) {   // sweep 1 of the first pair
                for (int j = 0; j < C; j += 512) { S16_L4X(XA, 0, nA0, nA1, cA, j) S16_L4X(XA, 32, nB0, nB1, cB, j) }
                S16_PATS S16_P03(XA) const bfloat128 cm = S16_MAXC(nA0, nA1, nB0, nB1); S16_PATAB
                S16_RESET(row + 2) mbA = S16_ROWA(cm); mbB = S16_ROWB(cm); CM[0] = S16_LANE0(cm);
            }
            // pairs with a successor two at a time (the staging buffers alternate), then the last one or two pairs
            const int np = (row1 - row) >> 1;
            int p = 0;
            int xl = 0;   // whether the last pair is staged in XB
            for (;;) {
                if (p + 1 >= np) break;
                S16_PAIRC(XA, XB) ++p;
                if (p + 1 >= np) { xl = 1; break; }
                S16_PAIRC(XB, XA) ++p;
            }
            if (p < np) { S16_PAIRCL((xl ? XB : XA)) }
#elif defined(S16_V2)
            float64 mfA = 0.f, mfB = 0.f; float128 aA, bA, aB, bB; aA.v1 = 0.f; aA.v2 = 0.f; bA = aA; aB = aA; bB = aA;
            if (row + 1 < row1) {   // sweep 1 of the first pair
                int5 cA = {0, row, b, 0, 0}, cB = {0, row + 1, b, 0, 0};
                bfloat128 nA0 = -3.0e38f, nA1 = -3.0e38f, nB0 = -3.0e38f, nB1 = -3.0e38f;
                for (int j = 0; j < C; j += 512) { S16_L4X(XA, 0, nA0, nA1, cA, j) S16_L4X(XA, 32, nB0, nB1, cB, j) }
                mfA = ROWMAX2(nA0, nA1); mfB = ROWMAX2(nB0, nB1);
            }
            // pairs with a successor two at a time (the staging buffers alternate), then the last one or two pairs
            const int np = (row1 - row) >> 1;
            int p = 0;
            int xl = 0;   // whether the last pair is staged in XB
            for (;;) {
                if (p + 1 >= np) break;
                S16_PAIRN(XA, XB) ++p;
                if (p + 1 >= np) { xl = 1; break; }
                S16_PAIRN(XB, XA) ++p;
            }
            if (p < np) { S16_PAIRL((xl ? XB : XA)) }
#else
            int xb = 0;   // XP offset (0 or 64) of the pair in its exp sweep: rows at xb and xb + 32
            float64 mfA = 0.f, mfB = 0.f;
            if (row + 1 < row1) {   // sweep 1 of the first pair
                int5 cA = {0, row, b, 0, 0}, cB = {0, row + 1, b, 0, 0};
                bfloat128 nA0 = -3.0e38f, nA1 = -3.0e38f, nB0 = -3.0e38f, nB1 = -3.0e38f;
                for (int j = 0; j < C; j += 512) { S16_L4(0, nA0, nA1, cA, j) S16_L4(32, nB0, nB1, cB, j) }
                mfA = ROWMAX2(nA0, nA1); mfB = ROWMAX2(nB0, nB1);
            }
            while (row + 1 < row1) {
                const bfloat128 mbA = TO16(mfA), mbB = TO16(mfB);
                float128 aA, bA, aB, bB; aA.v1 = 0.f; aA.v2 = 0.f; bA = aA; aB = aA; bB = aA;
                if (row + 3 < row1) {   // the next pair's sweep 1 inside this pair's sweep 2
#if defined(PF8) && !defined(POLY8)
                    const int nx = xb;      // consume each staged group before its slots supply the next pair
#else
                    const int nx = xb ^ 64;
#endif
                    int5 cA = {0, row + 2, b, 0, 0}, cB = {0, row + 3, b, 0, 0};
                    bfloat128 nA0 = -3.0e38f, nA1 = -3.0e38f, nB0 = -3.0e38f, nB1 = -3.0e38f;
                    for (int j = 0; j < C; j += 512) {
#if defined(PF8) && !defined(POLY8)
                        S16_E4(xb, mbA, aA, bA, row, j)
                        S16_L4(nx, nA0, nA1, cA, j)
                        S16_E4(xb + 32, mbB, aB, bB, row + 1, j)
                        S16_L4(nx + 32, nB0, nB1, cB, j)
#else
                        S16_L4(nx, nA0, nA1, cA, j) S16_L4(nx + 32, nB0, nB1, cB, j)
                        S16_E4(xb, mbA, aA, bA, row, j) S16_E4(xb + 32, mbB, aB, bB, row + 1, j)
#endif
                    }
                    // four reductions in one block: independent latency chains that the scheduler interleaves
                    const float64 sA = SUM2(aA, bA), sB = SUM2(aB, bB);
                    const float64 mnA = ROWMAX2(nA0, nA1), mnB = ROWMAX2(nB0, nB1);
                    S16_STATS(row, mfA, sA); S16_STATS(row + 1, mfB, sB);
                    mfA = mnA; mfB = mnB; xb = nx;
                } else {
                    for (int j = 0; j < C; j += 512) { S16_E4(xb, mbA, aA, bA, row, j) S16_E4(xb + 32, mbB, aB, bB, row + 1, j) }
                    const float64 sA = SUM2(aA, bA), sB = SUM2(aB, bB);
                    S16_STATS(row, mfA, sA); S16_STATS(row + 1, mfB, sB);
                }
                row += 2;
            }
#endif
        }
#ifndef S16_V2
#ifdef MASKPIPE
        // A row's visible keys and the end of its sweep, as the row-at-a-time path computes them. The mask compares lane < nv - j,
        // the same test as lane + j < nv.
#define NVAL(r_) (cur + ((r_) % T) + 1 - base)
#define NVIS(n_) ((n_) < C ? (n_) : C)
#define SWEEP(n_) ((n_) >= C ? C : (((n_) + 511) & ~511))
#define MSKR(y_, jj_, nv_) ((bfloat128)v_i16_sel_less_i16_b(lane, (short)((nv_) - (jj_)), (short128)(y_), negb))
#define MSKR0(e_, jj_, nv_) ((bfloat128)v_i16_sel_less_i16_b(lane, (short)((nv_) - (jj_)), (short128)(e_), zero16))
#define S16_L4M(xo_, na_, nb_, cn_, j_, nv_) { const int q_ = (xo_) + ((j_) >> 7); \
        cn_[0] = (j_);       bfloat128 y0 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_), (nv_)); \
        cn_[0] = (j_) + 128; bfloat128 y1 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 128, (nv_)); \
        cn_[0] = (j_) + 256; bfloat128 y2 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 256, (nv_)); \
        cn_[0] = (j_) + 384; bfloat128 y3 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 384, (nv_)); \
        XP[q_] = y0; XP[q_ + 1] = y1; XP[q_ + 2] = y2; XP[q_ + 3] = y3; \
        na_ = v_bf16_max_b(na_, y0); nb_ = v_bf16_max_b(nb_, y1); na_ = v_bf16_max_b(na_, y2); nb_ = v_bf16_max_b(nb_, y3); }
#define S16_E4M(xo_, mb_, a_, b_, r_, j_, nv_) { const int q_ = (xo_) + ((j_) >> 7); \
        bfloat128 e0 = MSKR0(EXP16(XP[q_], (mb_)), (j_), (nv_)), e1 = MSKR0(EXP16(XP[q_ + 1], (mb_)), (j_) + 128, (nv_)); \
        bfloat128 e2 = MSKR0(EXP16(XP[q_ + 2], (mb_)), (j_) + 256, (nv_)), e3 = MSKR0(EXP16(XP[q_ + 3], (mb_)), (j_) + 384, (nv_)); \
        a_ = v_bf16_mac_acc32_b(e0, one, a_); b_ = v_bf16_mac_acc32_b(e1, one, b_); a_ = v_bf16_mac_acc32_b(e2, one, a_); b_ = v_bf16_mac_acc32_b(e3, one, b_); \
        S16_ST((j_), (r_), e0, e1, e2, e3); }
        else if (row + 1 < row1 && NVAL(row) > 0 && NVAL(row + 1) > 0) {
            // Up to F both rows of a pair see every key of a block, so those blocks take the unmasked macros of the whole-chunk path.
            int xb = 0;
            int nvA = NVIS(NVAL(row)), nvB = NVIS(NVAL(row + 1));
            int J = SWEEP(NVAL(row)) > SWEEP(NVAL(row + 1)) ? SWEEP(NVAL(row)) : SWEEP(NVAL(row + 1));
            int F = (nvA < nvB ? nvA : nvB) & ~511;
            float64 mfA, mfB;
            {   // sweep 1 of the first pair
                int5 cA = {0, row, b, 0, 0}, cB = {0, row + 1, b, 0, 0};
                bfloat128 nA0 = -3.0e38f, nA1 = -3.0e38f, nB0 = -3.0e38f, nB1 = -3.0e38f;
                for (int j = 0; j < F; j += 512) { S16_L4(0, nA0, nA1, cA, j) S16_L4(32, nB0, nB1, cB, j) }
                for (int j = F; j < J; j += 512) { S16_L4M(0, nA0, nA1, cA, j, nvA) S16_L4M(32, nB0, nB1, cB, j, nvB) }
                mfA = ROWMAX2(nA0, nA1); mfB = ROWMAX2(nB0, nB1);
            }
            for (;;) {
                const bfloat128 mbA = TO16(mfA), mbB = TO16(mfB);
                float128 aA, bA, aB, bB; aA.v1 = 0.f; aA.v2 = 0.f; bA = aA; aB = aA; bB = aA;
                if (row + 3 < row1 && NVAL(row + 2) > 0 && NVAL(row + 3) > 0) {   // the next pair's sweep 1 inside this pair's sweep 2
#if defined(PF8) && !defined(POLY8)
                    const int nx = xb;
#else
                    const int nx = xb ^ 64;
#endif
                    const int nvC = NVIS(NVAL(row + 2)), nvD = NVIS(NVAL(row + 3));
                    const int Jn = SWEEP(NVAL(row + 2)) > SWEEP(NVAL(row + 3)) ? SWEEP(NVAL(row + 2)) : SWEEP(NVAL(row + 3));
                    const int Fn = (nvC < nvD ? nvC : nvD) & ~511;
                    const int Jm = J < Jn ? J : Jn, U = F < Fn ? F : Fn;
                    int5 cA = {0, row + 2, b, 0, 0}, cB = {0, row + 3, b, 0, 0};
                    bfloat128 nA0 = -3.0e38f, nA1 = -3.0e38f, nB0 = -3.0e38f, nB1 = -3.0e38f;
                    for (int j = 0; j < U; j += 512) {
#if defined(PF8) && !defined(POLY8)
                        S16_E4(xb, mbA, aA, bA, row, j)
                        S16_L4(nx, nA0, nA1, cA, j)
                        S16_E4(xb + 32, mbB, aB, bB, row + 1, j)
                        S16_L4(nx + 32, nB0, nB1, cB, j)
#else
                        S16_L4(nx, nA0, nA1, cA, j) S16_L4(nx + 32, nB0, nB1, cB, j)
                        S16_E4(xb, mbA, aA, bA, row, j) S16_E4(xb + 32, mbB, aB, bB, row + 1, j)
#endif
                    }
                    for (int j = U; j < Jm; j += 512) {
#if defined(PF8) && !defined(POLY8)
                        S16_E4M(xb, mbA, aA, bA, row, j, nvA)
                        S16_L4M(nx, nA0, nA1, cA, j, nvC)
                        S16_E4M(xb + 32, mbB, aB, bB, row + 1, j, nvB)
                        S16_L4M(nx + 32, nB0, nB1, cB, j, nvD)
#else
                        S16_L4M(nx, nA0, nA1, cA, j, nvC) S16_L4M(nx + 32, nB0, nB1, cB, j, nvD)
                        S16_E4M(xb, mbA, aA, bA, row, j, nvA) S16_E4M(xb + 32, mbB, aB, bB, row + 1, j, nvB)
#endif
                    }
                    for (int j = Jm; j < J; j += 512) { S16_E4M(xb, mbA, aA, bA, row, j, nvA) S16_E4M(xb + 32, mbB, aB, bB, row + 1, j, nvB) }
                    for (int j = Jm; j < Jn; j += 512) { S16_L4M(nx, nA0, nA1, cA, j, nvC) S16_L4M(nx + 32, nB0, nB1, cB, j, nvD) }
                    const float64 sA = SUM2(aA, bA), sB = SUM2(aB, bB);
                    const float64 mnA = ROWMAX2(nA0, nA1), mnB = ROWMAX2(nB0, nB1);
                    S16_ZEROP(J, row)
                    S16_STATS(row, mfA, sA); S16_STATS(row + 1, mfB, sB);
                    mfA = mnA; mfB = mnB; xb = nx; nvA = nvC; nvB = nvD; J = Jn; F = Fn;
                    row += 2;
                } else {
                    for (int j = 0; j < F; j += 512) { S16_E4(xb, mbA, aA, bA, row, j) S16_E4(xb + 32, mbB, aB, bB, row + 1, j) }
                    for (int j = F; j < J; j += 512) { S16_E4M(xb, mbA, aA, bA, row, j, nvA) S16_E4M(xb + 32, mbB, aB, bB, row + 1, j, nvB) }
                    const float64 sA = SUM2(aA, bA), sB = SUM2(aB, bB);
                    S16_ZEROP(J, row)
                    S16_STATS(row, mfA, sA); S16_STATS(row + 1, mfB, sB);
                    row += 2;
                    break;
                }
            }
        }
#endif
#elif defined(MASKPIPE)
        // A row's visible keys and the end of its sweep, as the row-at-a-time path computes them. The mask compares lane < nv - j,
        // the same test as lane + j < nv.
#define NVAL(r_) (cur + ((r_) % T) + 1 - base)
#define NVIS(n_) ((n_) < C ? (n_) : C)
#define SWEEP(n_) ((n_) >= C ? C : (((n_) + 511) & ~511))
#define MSKR(y_, jj_, nv_) ((bfloat128)v_i16_sel_less_i16_b(lane, (short)((nv_) - (jj_)), (short128)(y_), negb))
#define MSKR0(e_, jj_, nv_) ((bfloat128)v_i16_sel_less_i16_b(lane, (short)((nv_) - (jj_)), (short128)(e_), zero16))
#define S16_L4MX(X_, xo_, na_, nb_, cn_, j_, nv_) { const int q_ = (xo_) + ((j_) >> 7); \
        cn_[0] = (j_);       bfloat128 y0 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_), (nv_)); \
        cn_[0] = (j_) + 128; bfloat128 y1 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 128, (nv_)); \
        cn_[0] = (j_) + 256; bfloat128 y2 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 256, (nv_)); \
        cn_[0] = (j_) + 384; bfloat128 y3 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 384, (nv_)); \
        X_[q_] = y0; X_[q_ + 1] = y1; X_[q_ + 2] = y2; X_[q_ + 3] = y3; \
        na_ = v_bf16_max_b(na_, y0); nb_ = v_bf16_max_b(nb_, y1); na_ = v_bf16_max_b(na_, y2); nb_ = v_bf16_max_b(nb_, y3); }
#define S16_E4MX(X_, xo_, mb_, a_, b_, r_, j_, nv_) S16_E4MZ(X_, xo_, mb_, a_, b_, r_, j_, nv_, )
        // ... with other stores Z_ to P ahead of its own (the compiler keeps the order of the stores to one tensor)
#define S16_E4MZ(X_, xo_, mb_, a_, b_, r_, j_, nv_, Z_) { const int q_ = (xo_) + ((j_) >> 7); \
        bfloat128 e0 = MSKR0(EXP16(X_[q_], (mb_)), (j_), (nv_)), e1 = MSKR0(EXP16(X_[q_ + 1], (mb_)), (j_) + 128, (nv_)); \
        bfloat128 e2 = MSKR0(EXP16(X_[q_ + 2], (mb_)), (j_) + 256, (nv_)), e3 = MSKR0(EXP16(X_[q_ + 3], (mb_)), (j_) + 384, (nv_)); \
        a_ = v_bf16_mac_acc32_b(e0, one, a_); b_ = v_bf16_mac_acc32_b(e1, one, b_); a_ = v_bf16_mac_acc32_b(e2, one, a_); b_ = v_bf16_mac_acc32_b(e3, one, b_); \
        Z_ S16_ST((j_), (r_), e0, e1, e2, e3); }
        // S16_L4MX with the max predicated on p_: a block past the loading pair's sweep end is staged but leaves its max as it is.
#define S16_L4MQ(X_, xo_, na_, nb_, cn_, j_, nv_, p_) { const int q_ = (xo_) + ((j_) >> 7); \
        cn_[0] = (j_);       bfloat128 y0 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_), (nv_)); \
        cn_[0] = (j_) + 128; bfloat128 y1 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 128, (nv_)); \
        cn_[0] = (j_) + 256; bfloat128 y2 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 256, (nv_)); \
        cn_[0] = (j_) + 384; bfloat128 y3 = MSKR(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 384, (nv_)); \
        X_[q_] = y0; X_[q_ + 1] = y1; X_[q_ + 2] = y2; X_[q_ + 3] = y3; \
        na_ = v_bf16_max_b(na_, y0, 0, na_, (p_), 0); nb_ = v_bf16_max_b(nb_, y1, 0, nb_, (p_), 0); \
        na_ = v_bf16_max_b(na_, y2, 0, na_, (p_), 0); nb_ = v_bf16_max_b(nb_, y3, 0, nb_, (p_), 0); }
        // The pair of rows r_, r_ + 1 (tD: (r_ - 1) % T): visible keys and, if the pipeline takes the pair, its sweep end JnE and
        // first masked block FnE. A pair the pipeline does not take gets JnE = 0 and FnE = C. Branch-free, so the four reductions
        // beside it stay in one block.
        // FIRSTM: the first masked block of a pair whose rows see at least nv_ keys. CSTAT: below the pair's sweep end whenever nv_ < C, so that the
        // masked sweep runs at least once when there is a tail to zero. S16_FNE: FIRSTM if the pipeline takes the pair, else C; the CSTAT form
        // keeps the compiler from moving the last addition to the head of the pair loop.
#ifdef CSTAT
#define FIRSTM(nv_) ((nv_) >= C ? C : ((nv_) - 1) & ~511)
#define S16_FNE ((FIRSTM(nvE < nvF ? nvE : nvF) & mxE) | (C & ~mxE))
#else
#define FIRSTM(nv_) ((nv_) & ~511)
#define S16_FNE (C + ((FIRSTM(nvE < nvF ? nvE : nvF) - C) & mxE))
#endif
#define S16_AHEAD(r_) \
                int tE = tD + 1; tE = tE >= T ? tE - T : tE; \
                int tF = tE + 1; tF = tF >= T ? tF - T : tF; \
                const int vE = cb + tE, vF = cb + tF; \
                const int nvE = NVIS(vE), nvF = NVIS(vF); \
                const bool nxE = ((r_) + 1 < row1) & (vE > 0) & (vF > 0); \
                const int mxE = -(int)nxE; \
                const int JnE = (SWEEP(vE) > SWEEP(vF) ? SWEEP(vE) : SWEEP(vF)) & mxE; \
                const int FnE = S16_FNE; \
                tD = tF;
        // One pair of a partly visible batch, staged in XS[0, 64): the exp sweep of the pair and sweep 1 of the next pair (Jn > 0)
        // or of a stand-in pair (Jn = 0: rows of the box, results unused). Each staged group is read before the load of the next
        // pair overwrites it: up to Ux both pairs see whole blocks (two blocks per iteration, the staged groups loaded one group
        // ahead); [Ux, Jx) runs masked, past J the exp stores zeros and adds +0, past Jn the loads leave the maxima unchanged.
#define S16_MPAIR { \
                const bfloat128 mbA = TO16(mfA), mbB = TO16(mfB); \
                S16_MSTAT(row, mfA); S16_MSTAT(row + 1, mfB); \
                const int Ux = F < Fn ? F : Fn, Jx = J > Jn ? J : Jn; const int rC = row + 2 < row1 - 2 ? row + 2 : row1 - 2; \
                int5 cA = {0, rC, b, 0, 0}, cB = {0, rC + 1, b, 0, 0}; \
                bfloat128 nA0 = -3.0e38f, nA1 = -3.0e38f, nB0 = -3.0e38f, nB1 = -3.0e38f; \
                int j = 0; \
                bfloat128 p0 = XS[0], p1 = XS[1], p2 = XS[2], p3 = XS[3], n0, n1, n2, n3; \
                for (; j + 512 < Ux; j += 1024) { \
                    S16_E4V(p0, p1, p2, p3, mbA, aA, bA, row, j) \
                    { const int qn_ = 32 + (j >> 7); n0 = XS[qn_]; n1 = XS[qn_ + 1]; n2 = XS[qn_ + 2]; n3 = XS[qn_ + 3]; } \
                    S16_L4X(XS, 0, nA0, nA1, cA, j) \
                    S16_E4V(n0, n1, n2, n3, mbB, aB, bB, row + 1, j) \
                    { const int qn_ = (j + 512) >> 7; p0 = XS[qn_]; p1 = XS[qn_ + 1]; p2 = XS[qn_ + 2]; p3 = XS[qn_ + 3]; } \
                    S16_L4X(XS, 32, nB0, nB1, cB, j) \
                    S16_E4V(p0, p1, p2, p3, mbA, aA, bA, row, j + 512) \
                    { const int qn_ = 32 + ((j + 512) >> 7); n0 = XS[qn_]; n1 = XS[qn_ + 1]; n2 = XS[qn_ + 2]; n3 = XS[qn_ + 3]; } \
                    S16_L4X(XS, 0, nA0, nA1, cA, j + 512) \
                    S16_E4V(n0, n1, n2, n3, mbB, aB, bB, row + 1, j + 512) \
                    { const int qn_ = (j + 1024) >> 7; p0 = XS[qn_]; p1 = XS[qn_ + 1]; p2 = XS[qn_ + 2]; p3 = XS[qn_ + 3]; } \
                    S16_L4X(XS, 32, nB0, nB1, cB, j + 512) \
                } \
                if (j < Ux) { S16_BLK(XS, XS, j) } \
                for (int k = Ux; k < Jx; k += 512) { const bool ql = k < Jn; \
                    S16_E4MX(XS, 0, mbA, aA, bA, row, k, nvA) S16_L4MQ(XS, 0, nA0, nA1, cA, k, nvC, ql) \
                    S16_E4MX(XS, 32, mbB, aB, bB, row + 1, k, nvB) S16_L4MQ(XS, 32, nB0, nB1, cB, k, nvD, ql) } \
                const float64 sA = SUM2(aA, bA), sB = SUM2(aB, bB); aA.v1 = 0.f; aA.v2 = 0.f; bA = aA; aB = aA; bB = aA; \
                const float64 mnA = ROWMAX2(nA0, nA1), mnB = ROWMAX2(nB0, nB1); \
                S16_ZEROP7(J, row) \
                S16_SSTAT(row, sA); S16_SSTAT(row + 1, sB); \
                mdone = Jn == 0; \
                S16_AHEAD(row + 4) \
                mfA = mnA; mfB = mnB; nvA = nvC; nvB = nvD; J = Jn; F = Fn; \
                nvC = nvE; nvD = nvF; Jn = JnE; Fn = FnE; \
                row += 2; }
#ifdef CSTAT
        // S16_MPAIR with the joint reductions. The zero fill of [J, C) runs beside the second row's exp sweep in the first masked block (its stores
        // have free slots there, the reduction block has none); from the next block on jz = C and it stores nothing. Ux, Jx (first masked
        // block, sweep end) are carried, computed beside the reductions of the pair before.
#define S16_ZERO7 S16_ZG(0) S16_ZG(1) S16_ZG(2) S16_ZG(3) S16_ZG(4) S16_ZG(5) S16_ZG(6)
#define S16_MPAIRC { \
                int j = 0; \
                bfloat128 n0, n1, n2, n3; \
                for (; j + 512 < Ux; j += 1024) { \
                    S16_E4V(p0, p1, p2, p3, mbA, aA, bA, row, j) \
                    { const int qn_ = 32 + (j >> 7); n0 = XS[qn_]; n1 = XS[qn_ + 1]; n2 = XS[qn_ + 2]; n3 = XS[qn_ + 3]; } \
                    S16_L4X(XS, 0, nA0, nA1, cA, j) \
                    S16_E4V(n0, n1, n2, n3, mbB, aB, bB, row + 1, j) \
                    { const int qn_ = (j + 512) >> 7; p0 = XS[qn_]; p1 = XS[qn_ + 1]; p2 = XS[qn_ + 2]; p3 = XS[qn_ + 3]; } \
                    S16_L4X(XS, 32, nB0, nB1, cB, j) \
                    S16_E4V(p0, p1, p2, p3, mbA, aA, bA, row, j + 512) \
                    { const int qn_ = 32 + ((j + 512) >> 7); n0 = XS[qn_]; n1 = XS[qn_ + 1]; n2 = XS[qn_ + 2]; n3 = XS[qn_ + 3]; } \
                    S16_L4X(XS, 0, nA0, nA1, cA, j + 512) \
                    S16_E4V(n0, n1, n2, n3, mbB, aB, bB, row + 1, j + 512) \
                    { const int qn_ = (j + 1024) >> 7; p0 = XS[qn_]; p1 = XS[qn_ + 1]; p2 = XS[qn_ + 2]; p3 = XS[qn_ + 3]; } \
                    S16_L4X(XS, 32, nB0, nB1, cB, j + 512) \
                } \
                if (j < Ux) { S16_BLK(XS, XS, j) } \
                int jz = J; \
                for (int k = Ux; k < Jx; k += 512) { const bool ql = k < Jn; const int _j0 = jz; const char256 _z8 = 0; \
                    int5 _o0 = {0, row, b, 0, 0}, _o1 = _o0, _o2 = {0, row + 1, b, 0, 0}, _o3 = _o2; \
                    S16_E4MX(XS, 0, mbA, aA, bA, row, k, nvA) S16_L4MQ(XS, 0, nA0, nA1, cA, k, nvC, ql) \
                    S16_E4MZ(XS, 32, mbB, aB, bB, row + 1, k, nvB, S16_ZERO7) S16_L4MQ(XS, 32, nB0, nB1, cB, k, nvD, ql) \
                    jz = C; } \
                S16_PATS S16_P03(XS) \
                const bfloat128 cm = S16_MAXC(nA0, nA1, nB0, nB1); const float64 cs = S16_SUMC(aA, bA, aB, bB); \
                S16_PATAB \
                S16_RESETL(row + 4 < row1 - 2 ? row + 4 : row1 - 2) mbA = S16_ROWA(cm); mbB = S16_ROWB(cm); \
                { const int _s = S16_SLOT(row); CV[_s] = cs; CM[_s + 1] = S16_LANE0(cm); } /* a stand-in pair's maxima: overwritten, or slot 32 */ \
                mdone = Jn == 0; \
                S16_AHEAD(row + 4) \
                nvA = nvC; nvB = nvD; J = Jn; F = Fn; \
                nvC = nvE; nvD = nvF; Jn = JnE; Fn = FnE; \
                Ux = F < Fn ? F : Fn; Jx = J > Jn ? J : Jn; \
                row += 2; }
#endif
#endif
        // row-at-a-time path: masked batches, and the odd last row of a whole batch
#define MSK(y_, jj_) ((bfloat128)v_i16_sel_less_i16_b(lane + (short)(jj_), nv, (short128)(y_), negb))
#define MSK0(e_, jj_) ((bfloat128)v_i16_sel_less_i16_b(lane + (short)(jj_), nv, (short128)(e_), zero16))
#ifdef S16_V2
#define S16_NEXTROW ++row;
        while (row < row1) {
#ifdef MASKPIPE
#ifdef CSTAT
            if (T >= 1 && row + 1 < row1 && !(row & 1)) {   // pairs of rows share a statistics slot: an even row first
#else
            if (T >= 1 && row + 1 < row1) {
#endif
                const int cb = cur + 1 - base;
                const int vR = NVAL(row), vS = NVAL(row + 1);
                if ((vR <= 0) & (vS <= 0)) {   // pairs of rows that see no key of the chunk: P = 0, m = -1e30, s = 0
                    int tS = vS - cb, go;
                    do {   // whether the next pair also sees no key, computed beside this pair's stores: row + 3 < row1, cb + t2 <= 0, cb + t3 <= 0
                        int t2 = tS + 1; t2 = t2 >= T ? t2 - T : t2;
                        int t3 = t2 + 1; t3 = t3 >= T ? t3 - T : t3;
                        go = ((row1 - row - 4) | (-cb - t2) | (-cb - t3)) >= 0; tS = t3;
                        S16_ZEROP8(row)
#ifdef CSTAT
                        { const int _s = S16_SLOT(row); const float64 _z = 0.f; const bfloat128 _n = S16_NONE; CV[_s] = _z; CM[_s] = _n; }
#else
                        S16_NOSTAT(row) S16_NOSTAT(row + 1)
#endif
                        row += 2;
                    } while (go);
                    continue;
                }
                if ((vR > 0) & (vS > 0)) {   // pairs of rows that both see a key: the pipeline
                    // Up to F both rows of a pair see every key of a block, so those blocks take the unmasked macros of the whole-chunk path.
                    // The next pair's rows (r + 2) % T, (r + 3) % T follow from (r + 1) % T by increments (T >= 1; any other T takes the
                    // row-at-a-time path, whose bytes this path reproduces).
                    // The scalars of a pair are computed one pair ahead, while the vector reductions of the pair before run.
                    int tD = vS - cb;   // (row + 1) % T
                    int nvA = NVIS(NVAL(row)), nvB = NVIS(NVAL(row + 1));
                    int J = SWEEP(NVAL(row)) > SWEEP(NVAL(row + 1)) ? SWEEP(NVAL(row)) : SWEEP(NVAL(row + 1));
                    int F = FIRSTM(nvA < nvB ? nvA : nvB);
                    S16_AHEAD(row + 2)
                    int nvC = nvE, nvD = nvF, Jn = JnE, Fn = FnE;
#ifdef CSTAT
                    bfloat128 mbA, mbB, p0, p1, p2, p3, nA0, nA1, nB0, nB1; float128 aA, bA, aB, bB; int5 cA = {0, 0, b, 0, 0}, cB = {0, 0, b, 0, 0};
                    S16_RESET(row)
                    {   // sweep 1 of the first pair
                        for (int j = 0; j < F; j += 512) { S16_L4X(XA, 0, nA0, nA1, cA, j) S16_L4X(XA, 32, nB0, nB1, cB, j) }
                        for (int j = F; j < J; j += 512) { S16_L4MX(XA, 0, nA0, nA1, cA, j, nvA) S16_L4MX(XA, 32, nB0, nB1, cB, j, nvB) }
                        S16_PATS S16_P03(XA) const bfloat128 cm = S16_MAXC(nA0, nA1, nB0, nB1); S16_PATAB
                        S16_RESET(row + 2 < row1 - 2 ? row + 2 : row1 - 2) mbA = S16_ROWA(cm); mbB = S16_ROWB(cm); CM[S16_SLOT(row)] = S16_LANE0(cm);
                    }
#else
                    float64 mfA, mfB; float128 aA, bA, aB, bB; aA.v1 = 0.f; aA.v2 = 0.f; bA = aA; aB = aA; bB = aA;
                    {   // sweep 1 of the first pair
                        int5 cA = {0, row, b, 0, 0}, cB = {0, row + 1, b, 0, 0};
                        bfloat128 nA0 = -3.0e38f, nA1 = -3.0e38f, nB0 = -3.0e38f, nB1 = -3.0e38f;
                        for (int j = 0; j < F; j += 512) { S16_L4X(XA, 0, nA0, nA1, cA, j) S16_L4X(XA, 32, nB0, nB1, cB, j) }
                        for (int j = F; j < J; j += 512) { S16_L4MX(XA, 0, nA0, nA1, cA, j, nvA) S16_L4MX(XA, 32, nB0, nB1, cB, j, nvB) }
                        mfA = ROWMAX2(nA0, nA1); mfB = ROWMAX2(nB0, nB1);
                    }
#endif
                    int mdone = 0;
#ifdef CSTAT
                    int Ux = F < Fn ? F : Fn, Jx = J > Jn ? J : Jn;   // first masked block and sweep end of the pair's sweep
#endif
                    for (;;) {
#ifdef CSTAT
                        S16_MPAIRC
#else
                        S16_MPAIR
#endif
                        if (mdone) break;
                    }

                    continue;
                }
            }
#endif
#else
#define S16_NEXTROW
        for (; row < row1; ++row) {
#endif
#ifdef CSTAT
            S16_PATS
#endif
            const int nvalid = cur + (row % T) + 1 - base;
            const bfloat128 zz = 0.f;
            if (nvalid <= 0) {
                S16_ZERO(0)
#ifdef CSTAT
                const bfloat128 mneg = S16_NONE; const float64 sz = 0.f;
                S16_ROWSTAT(row, mneg, sz)
#else
                int5 sc = {0, 0, row, b, 0}; float64 mneg = -1e30f, sz = 0.f; v_f32_st_tnsr(sc, stats, mneg); sc[1] = 1; v_f32_st_tnsr(sc, stats, sz);
#endif
                S16_NEXTROW
                continue;
            }
            const short nv = (short)(nvalid < C ? nvalid : C);
            const int jlim = nvalid >= C ? C : ((nvalid + 511) & ~511);
            int5 c = {0, row, b, 0, 0};
            bfloat128 n0 = -3.0e38f, n1 = -3.0e38f;
            for (int j = 0; j < jlim; j += 512) {
                c[0] = j;       bfloat128 y0 = v_bf16_ld_tnsr_b(c, scores);
                c[0] = j + 128; bfloat128 y1 = v_bf16_ld_tnsr_b(c, scores);
                c[0] = j + 256; bfloat128 y2 = v_bf16_ld_tnsr_b(c, scores);
                c[0] = j + 384; bfloat128 y3 = v_bf16_ld_tnsr_b(c, scores);
                if (j + 512 > nvalid) { y0 = MSK(y0, j); y1 = MSK(y1, j + 128); y2 = MSK(y2, j + 256); y3 = MSK(y3, j + 384); }
                XP[j >> 7] = y0; XP[(j >> 7) + 1] = y1; XP[(j >> 7) + 2] = y2; XP[(j >> 7) + 3] = y3;
                n0 = v_bf16_max_b(n0, y0); n1 = v_bf16_max_b(n1, y1); n0 = v_bf16_max_b(n0, y2); n1 = v_bf16_max_b(n1, y3);
            }
            const float64 mf = ROWMAX2(n0, n1); const bfloat128 mb = TO16(mf);
            float128 a0, a1; a0.v1 = 0.f; a0.v2 = 0.f; a1 = a0;
            for (int j = 0; j < jlim; j += 512) { const int q_ = j >> 7;
                bfloat128 e0 = EXP16(XP[q_], mb), e1 = EXP16(XP[q_ + 1], mb), e2 = EXP16(XP[q_ + 2], mb), e3 = EXP16(XP[q_ + 3], mb);
                if (j + 512 > nvalid) { e0 = MSK0(e0, j); e1 = MSK0(e1, j + 128); e2 = MSK0(e2, j + 256); e3 = MSK0(e3, j + 384); }
                a0 = v_bf16_mac_acc32_b(e0, one, a0); a1 = v_bf16_mac_acc32_b(e1, one, a1); a0 = v_bf16_mac_acc32_b(e2, one, a0); a1 = v_bf16_mac_acc32_b(e3, one, a1);
                S16_ST(j, row, e0, e1, e2, e3); }
            S16_ZERO(jlim)
            const float64 s = SUM2(a0, a1);
#ifdef CSTAT
            S16_ROWSTAT(row, mb, s)
#else
            S16_STATS(row, mf, s);
#endif
            S16_NEXTROW
        }
#ifdef CSTAT
        S16_FLUSH
        }
#endif
    }
}