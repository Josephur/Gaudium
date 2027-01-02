// v2_act_ops_gaudi2.c: 2-row BF16-exact FP8-143 activation split, single-pass table-free VLM
// clamped ReLU^2 + 2-row FP8 split, and hoisted fixed-order 2-row expert combine with exact FP32
// w2 extreme-scale overflow residual (0 weights changed across all 36 Flash layers).
//
// Each BF16/FP32 row x is factored by upward power-of-two S_x = 2^ceil(log2(amax / 240.0)) and split
// into two Gaudi 2 FP8-143 (bias 7) rows:
//   a_hi = round_fp8_143(x / S_x)
//   a_lo = round_fp8_143((x / S_x - f32(a_hi)) * 16.0)
// giving 8 bits of activation mantissa (> BF16's 7 bits) while reading each FP8 weight matrix once.
//
// Driven directly by compact 4-word slot_meta {4, N_slots} (zero row_meta buffer!) and skips
// inactive rows (j >= used) with interleaved 24-core 2D balancing.
//
// Builds:
//   -DOP_SPLIT (v2_split_2row_gaudi2.o):
//     in0  z_bf16    bf16 {K, T_in}        (K multiple of 256, K <= 4096)
//     in1  row_map   i32  {M_out}          source token row index per active pooled row
//     in2  slot_meta i32  {4, N_slots}     word 3 low 7 bits = used active rows in slot (0..=64)
//     out0 a_fp8     f8   {K, 2 * M_out}   row 2*m = a_hi, row 2*m+1 = a_lo
//     out1 s_x       f32  {64, M_out}      broadcast power-of-two S_x
//     Scalar: pack_hg = h_shift | (g_stride << 8)
//     Index space: 2D {lane: g_stride, blk: ceil(M_out / g_stride)}
//
//   -DOP_RELU2 (v2_relu2_split_gaudi2.o):
//     in0  h_f32     f32  {64, total_h_vecs}    FP32 MME w1 outputs (chunk-local rows 2*rc, 2*rc+1)
//     in1  r1_scale  bf16 {256, total_r1_tiles} per-row power-of-two BF16 weight scales R1
//     in2  s_x       f32  {64, M_this}          per-row activation scale S_x for this chunk
//     in3  slot_meta i32  {4, N_slots}          compact 4-word slot metadata
//     out0 a2_fp8    f8   {256, total_a2_vecs}  2-row split FP8-143 inputs for w2 (zero-padded l_live..d_exp_live)
//     out1 s_a       f32  {64, M_this}          broadcast power-of-two S_a for this chunk
//     Scalars: clamp_bits (f32), s0_chunk (starting global slot), pack_hdg = h_shift | (g_stride << 8) | (d_exp_live << 16)
//     Index space: 2D {lane: g_stride, blk: ceil(M_this / g_stride)}
//
//   -DOP_COMB (v2_comb_2row_gaudi2.o):
//     in0  y_f32     f32  {64, total_y_vecs}    FP32 MME w2 outputs (slot s: hi at y_hi_vec, lo at y_lo_vec)
//     in1  r2_scale  bf16 {d_lat, E}            per-row power-of-two BF16 weight scales R2
//     in2  s_a       f32  {64, M_total}         per-slot activation scale S_a
//     in3  slot_map  i32  {4, top_k, T}         {y_hi_vec, y_lo_vec, slot_sa, expert_id} in FIXED ascending expert order
//     in4  rw        f32  {top_k, T}            router weights in matching ascending expert order
//     in5  a2_fp8    f8   {256, a2_vecs}        global 2-row FP8 activations (read iff has_ovf != 0)
//     in6  ovf_idx   i32  {2, d_lat/128, E}     {start, count} of exact FP32 w2 overflow entries
//     in7  ovf_meta  i32  {4, N_ovf}            {local_n, ti, q, 0}, or a grouped pair (below)
//     in8  ovf_w     f32  {64, N_ovf}           exact FP32 w2 weights for overflow 64-groups
//     Grouped pair (#1667): when local_n of the first entry is negative, entries `start` and `start + 1` replace
//     the entries of up to 128 outputs that read one activation only. local_n = ~lane with lane in 0..64, and
//     word 3 of `start` is the number of entries to read from `start`, the pair included (2 <= n <= count).
//     ovf_w holds one weight per output (0..64, then 64..128), 0 where the output has no entry in the pair.
//     Each such entry is the first of its output, so the order of sums of every output is unchanged.
//     out0 y_lat     bf16 {d_lat, T}
//     Scalar: pack_ovf = (has_ovf & 1) | ((d_exp_live >> 8) << 1)
//     Index space: 2D {c128: d_lat/128, t: T}
#include "mxfp4_common.h"

static inline float64 v2_max_reduce64(float64 v, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P8, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P1, 0, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 1, 0, 3, 2, WRA, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 2, 3, 0, 1, WRA, v));
    return v;
}

// Exact upward power-of-two scale s = 2^ceil(log2(max(amax / 240.0, 2^-60))) and exact reciprocal.
static inline float128 v2_pow2_fp8_scale(float64 amax)
{
    const float64 floor_s = (float64)8.673617379884035e-19f; // 2^-60
    const float64 ceil_s = (float64)8.507059173023462e37f;   // 2^126
    float64 q = v_f32_max_b(amax * (float64)(1.0f / 240.0f), floor_s);
    q = v_f32_min_b(q, ceil_s);
    const uint64 uq = *(const uint64*)&q;
    const uint64 us = (uq + (uint64)0x007FFFFFu) & (uint64)0x7F800000u;
    const uint64 uinv = (uint64)0x7F000000u - us;
    const float64 s_fin = *(const float64*)&us;
    const float64 inv_fin = *(const float64*)&uinv;
    float128 res;
    res.v1 = v_f32_sel_neq_f32_b(amax, amax, amax, s_fin);
    res.v2 = v_f32_sel_neq_f32_b(amax, amax, amax, inv_fin);
    return res;
}

// Split 256 FP32 values (already scaled by inv_s into [-240, 240]) into (out_hi_, out_lo_) FP8-143.
// Keep each four-lane group interleaved through the residual. Pack only on store.
// TODO(rusty-bends-overhaul): PCK_32_TO_8 restores contiguous 64-column quarters for both rows.
static inline void v2_store_split(tensor out, int5 high, int5 low, float256 x)
{
    const int pack = SW_PACK | SW_PCK_32_TO_8;
    const minifloat256 hi = v_convert_f32_to_f8_all_b(x, SW_RHNE | SW_CLIP_FP);
    const float256 back = v_convert_f8_to_f32_all_b(hi);
    float256 residual;
    residual.v1 = (x.v1 - back.v1) * (float64)16.0f;
    residual.v2 = (x.v2 - back.v2) * (float64)16.0f;
    residual.v3 = (x.v3 - back.v3) * (float64)16.0f;
    residual.v4 = (x.v4 - back.v4) * (float64)16.0f;
    const minifloat256 lo = v_convert_f32_to_f8_all_b(residual, SW_RHNE | SW_CLIP_FP);
    v_f8_st_tnsr(high, out, hi, pack);
    v_f8_st_tnsr(low, out, lo, pack);
}

#if defined(OP_SPLIT)

#define MAX_K_BF128 32 // up to K = 4096 (16 KiB VLM, fits small_vlm)
#define MAX_SPLIT_SLOTS 2048 // matches V2_MAX_SLOTS (8 KiB <= 16 KiB SLM; covers T=4096 wide tiles!)
// Share one 16 KiB VLM allocation between the compact T<=16 BF16 fast path (8 KiB)
// and the balanced T>=17 F32 prefill path (16 KiB) so the kernel stays strictly <= 16 KiB VLM.
__local__ float64 Z_F32[2 * MAX_K_BF128];
__local__ int SPLIT_SLOT_USED[MAX_SPLIT_SLOTS];

static inline float64 v2_split_max_reduce64(float64 v, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    const float64 z = (float64)0.0f;
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P8, 0, z));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P4, 0, z));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P2, 0, z));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P1, 0, z));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 1, 0, 3, 2, WRA, z));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 2, 3, 0, 1, WRA, z));
    return v;
}

static inline void v2_split_process_row_wide(
    tensor z_bf16, tensor row_map, tensor a_fp8, tensor s_x,
    const int m, const int nb, const int ng,
    uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    const int src_r = s_i32_ld_g(gen_addr(((int5){m, 0, 0, 0, 0}), row_map));
    float64 am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    int5 cz = {0, src_r, 0, 0, 0};
    int b = 0;
#pragma nounroll
    for (; b + 3 < nb; b += 4) {
        const bfloat128 v0 = v_bf16_ld_tnsr_b(cz, z_bf16); cz[0] += 128;
        const bfloat128 v1 = v_bf16_ld_tnsr_b(cz, z_bf16); cz[0] += 128;
        const bfloat128 v2 = v_bf16_ld_tnsr_b(cz, z_bf16); cz[0] += 128;
        const bfloat128 v3 = v_bf16_ld_tnsr_b(cz, z_bf16); cz[0] += 128;
        const float128 f0 = convert_bfloat128_to_float128(v0, SW_LINEAR);
        const float128 f1 = convert_bfloat128_to_float128(v1, SW_LINEAR);
        const float128 f2 = convert_bfloat128_to_float128(v2, SW_LINEAR);
        const float128 f3 = convert_bfloat128_to_float128(v3, SW_LINEAR);
        Z_F32[2 * b + 0] = f0.v1; Z_F32[2 * b + 1] = f0.v2;
        Z_F32[2 * b + 2] = f1.v1; Z_F32[2 * b + 3] = f1.v2;
        Z_F32[2 * b + 4] = f2.v1; Z_F32[2 * b + 5] = f2.v2;
        Z_F32[2 * b + 6] = f3.v1; Z_F32[2 * b + 7] = f3.v2;
        am0 = v_f32_max_b(am0, v_f32_abs_b(f0.v1));
        am1 = v_f32_max_b(am1, v_f32_abs_b(f0.v2));
        am2 = v_f32_max_b(am2, v_f32_abs_b(f1.v1));
        am3 = v_f32_max_b(am3, v_f32_abs_b(f1.v2));
        am0 = v_f32_max_b(am0, v_f32_abs_b(f2.v1));
        am1 = v_f32_max_b(am1, v_f32_abs_b(f2.v2));
        am2 = v_f32_max_b(am2, v_f32_abs_b(f3.v1));
        am3 = v_f32_max_b(am3, v_f32_abs_b(f3.v2));
    }
    for (; b < nb; ++b) {
        const bfloat128 v0 = v_bf16_ld_tnsr_b(cz, z_bf16); cz[0] += 128;
        const float128 f0 = convert_bfloat128_to_float128(v0, SW_LINEAR);
        Z_F32[2 * b + 0] = f0.v1; Z_F32[2 * b + 1] = f0.v2;
        am0 = v_f32_max_b(am0, v_f32_abs_b(f0.v1));
        am1 = v_f32_max_b(am1, v_f32_abs_b(f0.v2));
    }
    const float64 amax = v2_split_max_reduce64(
        v_f32_max_b(v_f32_max_b(am0, am1), v_f32_max_b(am2, am3)), P8, P4, P2, P1);
    const float128 sc = v2_pow2_fp8_scale(amax);
    v_f32_st_tnsr(((int5){0, m, 0, 0, 0}), s_x, sc.v1);
    const float64 inv_s = sc.v2;

    int5 c_hi = {0, 2 * m, 0, 0, 0};
    int5 c_lo = {0, 2 * m + 1, 0, 0, 0};
    const int pack = SW_PACK | SW_PCK_32_TO_8;
    int g = 0;
#pragma nounroll
    for (; g + 3 < ng; g += 4) {
        const int v0 = 4 * g;
        float128 a01, a23, b01, b23, d01, d23, e01, e23;
        a01.v1 = Z_F32[v0 + 0];  a01.v2 = Z_F32[v0 + 1];
        a23.v1 = Z_F32[v0 + 2];  a23.v2 = Z_F32[v0 + 3];
        b01.v1 = Z_F32[v0 + 4];  b01.v2 = Z_F32[v0 + 5];
        b23.v1 = Z_F32[v0 + 6];  b23.v2 = Z_F32[v0 + 7];
        const float128 xa01 = v_f32_mul_x2_b(a01, inv_s, inv_s);
        const float128 xa23 = v_f32_mul_x2_b(a23, inv_s, inv_s);
        d01.v1 = Z_F32[v0 + 8];  d01.v2 = Z_F32[v0 + 9];
        d23.v1 = Z_F32[v0 + 10]; d23.v2 = Z_F32[v0 + 11];
        const float128 xb01 = v_f32_mul_x2_b(b01, inv_s, inv_s);
        const float128 xb23 = v_f32_mul_x2_b(b23, inv_s, inv_s);
        e01.v1 = Z_F32[v0 + 12]; e01.v2 = Z_F32[v0 + 13];
        e23.v1 = Z_F32[v0 + 14]; e23.v2 = Z_F32[v0 + 15];
        const float128 xd01 = v_f32_mul_x2_b(d01, inv_s, inv_s);
        const float128 xd23 = v_f32_mul_x2_b(d23, inv_s, inv_s);
        const float128 xe01 = v_f32_mul_x2_b(e01, inv_s, inv_s);
        const float128 xe23 = v_f32_mul_x2_b(e23, inv_s, inv_s);

        float256 xf0, xf1, xf2, xf3;
        xf0.v1 = xa01.v1; xf0.v2 = xa01.v2; xf0.v3 = xa23.v1; xf0.v4 = xa23.v2;
        xf1.v1 = xb01.v1; xf1.v2 = xb01.v2; xf1.v3 = xb23.v1; xf1.v4 = xb23.v2;
        xf2.v1 = xd01.v1; xf2.v2 = xd01.v2; xf2.v3 = xd23.v1; xf2.v4 = xd23.v2;
        xf3.v1 = xe01.v1; xf3.v2 = xe01.v2; xf3.v3 = xe23.v1; xf3.v4 = xe23.v2;

        const minifloat256 hi0 = v_convert_f32_to_f8_all_b(xf0, SW_RHNE | SW_CLIP_FP);
        const minifloat256 hi1 = v_convert_f32_to_f8_all_b(xf1, SW_RHNE | SW_CLIP_FP);
        const minifloat256 hi2 = v_convert_f32_to_f8_all_b(xf2, SW_RHNE | SW_CLIP_FP);
        const minifloat256 hi3 = v_convert_f32_to_f8_all_b(xf3, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_hi, a_fp8, hi0, pack); c_hi[0] += 256;
        v_f8_st_tnsr(c_hi, a_fp8, hi1, pack); c_hi[0] += 256;
        v_f8_st_tnsr(c_hi, a_fp8, hi2, pack); c_hi[0] += 256;
        v_f8_st_tnsr(c_hi, a_fp8, hi3, pack); c_hi[0] += 256;

        const float256 bk0 = v_convert_f8_to_f32_all_b(hi0);
        const float256 bk1 = v_convert_f8_to_f32_all_b(hi1);
        const float256 bk2 = v_convert_f8_to_f32_all_b(hi2);
        const float256 bk3 = v_convert_f8_to_f32_all_b(hi3);

        const float128 ra01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xa01, bk0.v1, bk0.v2), 16.0f, 16.0f);
        const float128 ra23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xa23, bk0.v3, bk0.v4), 16.0f, 16.0f);
        const float128 rb01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xb01, bk1.v1, bk1.v2), 16.0f, 16.0f);
        const float128 rb23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xb23, bk1.v3, bk1.v4), 16.0f, 16.0f);
        const float128 rd01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xd01, bk2.v1, bk2.v2), 16.0f, 16.0f);
        const float128 rd23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xd23, bk2.v3, bk2.v4), 16.0f, 16.0f);
        const float128 re01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xe01, bk3.v1, bk3.v2), 16.0f, 16.0f);
        const float128 re23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xe23, bk3.v3, bk3.v4), 16.0f, 16.0f);

        float256 rf0, rf1, rf2, rf3;
        rf0.v1 = ra01.v1; rf0.v2 = ra01.v2; rf0.v3 = ra23.v1; rf0.v4 = ra23.v2;
        rf1.v1 = rb01.v1; rf1.v2 = rb01.v2; rf1.v3 = rb23.v1; rf1.v4 = rb23.v2;
        rf2.v1 = rd01.v1; rf2.v2 = rd01.v2; rf2.v3 = rd23.v1; rf2.v4 = rd23.v2;
        rf3.v1 = re01.v1; rf3.v2 = re01.v2; rf3.v3 = re23.v1; rf3.v4 = re23.v2;

        const minifloat256 lo0 = v_convert_f32_to_f8_all_b(rf0, SW_RHNE | SW_CLIP_FP);
        const minifloat256 lo1 = v_convert_f32_to_f8_all_b(rf1, SW_RHNE | SW_CLIP_FP);
        const minifloat256 lo2 = v_convert_f32_to_f8_all_b(rf2, SW_RHNE | SW_CLIP_FP);
        const minifloat256 lo3 = v_convert_f32_to_f8_all_b(rf3, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_lo, a_fp8, lo0, pack); c_lo[0] += 256;
        v_f8_st_tnsr(c_lo, a_fp8, lo1, pack); c_lo[0] += 256;
        v_f8_st_tnsr(c_lo, a_fp8, lo2, pack); c_lo[0] += 256;
        v_f8_st_tnsr(c_lo, a_fp8, lo3, pack); c_lo[0] += 256;
    }
    for (; g + 1 < ng; g += 2) {
        const int v0 = 4 * g;
        float128 a01, a23, b01, b23;
        a01.v1 = Z_F32[v0 + 0]; a01.v2 = Z_F32[v0 + 1];
        a23.v1 = Z_F32[v0 + 2]; a23.v2 = Z_F32[v0 + 3];
        b01.v1 = Z_F32[v0 + 4]; b01.v2 = Z_F32[v0 + 5];
        b23.v1 = Z_F32[v0 + 6]; b23.v2 = Z_F32[v0 + 7];
        const float128 xa01 = v_f32_mul_x2_b(a01, inv_s, inv_s);
        const float128 xa23 = v_f32_mul_x2_b(a23, inv_s, inv_s);
        const float128 xb01 = v_f32_mul_x2_b(b01, inv_s, inv_s);
        const float128 xb23 = v_f32_mul_x2_b(b23, inv_s, inv_s);
        float256 xf0, xf1;
        xf0.v1 = xa01.v1; xf0.v2 = xa01.v2; xf0.v3 = xa23.v1; xf0.v4 = xa23.v2;
        xf1.v1 = xb01.v1; xf1.v2 = xb01.v2; xf1.v3 = xb23.v1; xf1.v4 = xb23.v2;
        const minifloat256 hi0 = v_convert_f32_to_f8_all_b(xf0, SW_RHNE | SW_CLIP_FP);
        const minifloat256 hi1 = v_convert_f32_to_f8_all_b(xf1, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_hi, a_fp8, hi0, pack); c_hi[0] += 256;
        v_f8_st_tnsr(c_hi, a_fp8, hi1, pack); c_hi[0] += 256;
        const float256 bk0 = v_convert_f8_to_f32_all_b(hi0);
        const float256 bk1 = v_convert_f8_to_f32_all_b(hi1);
        const float128 ra01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xa01, bk0.v1, bk0.v2), 16.0f, 16.0f);
        const float128 ra23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xa23, bk0.v3, bk0.v4), 16.0f, 16.0f);
        const float128 rb01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xb01, bk1.v1, bk1.v2), 16.0f, 16.0f);
        const float128 rb23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xb23, bk1.v3, bk1.v4), 16.0f, 16.0f);
        float256 rf0, rf1;
        rf0.v1 = ra01.v1; rf0.v2 = ra01.v2; rf0.v3 = ra23.v1; rf0.v4 = ra23.v2;
        rf1.v1 = rb01.v1; rf1.v2 = rb01.v2; rf1.v3 = rb23.v1; rf1.v4 = rb23.v2;
        const minifloat256 lo0 = v_convert_f32_to_f8_all_b(rf0, SW_RHNE | SW_CLIP_FP);
        const minifloat256 lo1 = v_convert_f32_to_f8_all_b(rf1, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_lo, a_fp8, lo0, pack); c_lo[0] += 256;
        v_f8_st_tnsr(c_lo, a_fp8, lo1, pack); c_lo[0] += 256;
    }
    for (; g < ng; ++g) {
        const int v0 = 4 * g;
        float128 a01, a23;
        a01.v1 = Z_F32[v0 + 0]; a01.v2 = Z_F32[v0 + 1];
        a23.v1 = Z_F32[v0 + 2]; a23.v2 = Z_F32[v0 + 3];
        const float128 xa01 = v_f32_mul_x2_b(a01, inv_s, inv_s);
        const float128 xa23 = v_f32_mul_x2_b(a23, inv_s, inv_s);
        float256 xf0;
        xf0.v1 = xa01.v1; xf0.v2 = xa01.v2; xf0.v3 = xa23.v1; xf0.v4 = xa23.v2;
        const minifloat256 hi0 = v_convert_f32_to_f8_all_b(xf0, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_hi, a_fp8, hi0, pack); c_hi[0] += 256;
        const float256 bk0 = v_convert_f8_to_f32_all_b(hi0);
        const float128 ra01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xa01, bk0.v1, bk0.v2), 16.0f, 16.0f);
        const float128 ra23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xa23, bk0.v3, bk0.v4), 16.0f, 16.0f);
        float256 rf0;
        rf0.v1 = ra01.v1; rf0.v2 = ra01.v2; rf0.v3 = ra23.v1; rf0.v4 = ra23.v2;
        const minifloat256 lo0 = v_convert_f32_to_f8_all_b(rf0, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_lo, a_fp8, lo0, pack); c_lo[0] += 256;
    }
}

void main(tensor z_bf16, tensor row_map, tensor slot_meta, tensor a_fp8, tensor s_x, int pack_hg)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int K = get_dim_size(z_bf16, 0);
    const int M_out = get_dim_size(row_map, 0);
    const int n_slots = get_dim_size(slot_meta, 1);
    const int nb = K / 128;
    const int ng = K / 256;
    if (nb > MAX_K_BF128 || M_out <= 0 || sz[0] <= 0 || sz[1] <= 0) return;
    const unsigned u_hg = (unsigned)pack_hg;
    const int h_shift = (int)(u_hg & 0xFFu);
    const int g_stride = (int)((u_hg >> 8) & 0xFFFFu);
    if (h_shift < 0 || h_shift > 6 || g_stride <= 0) return;
    const int H = 1 << h_shift;
    const int h_mask = H - 1;
    const int n_slots_used = M_out >> h_shift;

    // Exact active-row load balancing across all g_stride cores for prefill tiles (H >= 32,
    // h_shift >= 5, starting at T = 17), eliminating gcd(24, H) core skew while keeping all
    // decode, MTP verify, and wider inline MTP widths (T = 1..=16, h_shift <= 4) on the
    // compact hardware-LOOP zero-scan, zero-division direct path (placed first for hot I-cache).
    const int can_balance = (h_shift >= 5 && off[1] == 0 && n_slots_used > 0
        && n_slots_used <= MAX_SPLIT_SLOTS && (n_slots_used << h_shift) == M_out
        && n_slots_used <= n_slots);

    if (!can_balance || sz[1] < ((M_out - 1) / g_stride + 1)) {
        __local__ bfloat128* const z_bf = (__local__ bfloat128*)Z_F32;
        for (int blk = off[1]; blk < off[1] + sz[1]; ++blk) {
            for (int lane = off[0]; lane < off[0] + sz[0]; ++lane) {
                const int m = lane + g_stride * blk;
                if (m >= M_out) continue;
                const int s = m >> h_shift;
                const int j = m & h_mask;
                const int used = (int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, s, 0, 0, 0}), slot_meta))) & 0x7Fu);
                if (j >= used) continue;

                const int src_r = s_i32_ld_g(gen_addr(((int5){m, 0, 0, 0, 0}), row_map));
                float64 amax = 0.0f;
#pragma unroll 6
                for (int b = 0; b < nb; ++b) {
                    const bfloat128 v = v_bf16_ld_tnsr_b(((int5){128 * b, src_r, 0, 0, 0}), z_bf16);
                    z_bf[b] = v;
                    const float128 xf = v_convert_bf16_to_f32_all_b(v);
                    amax = v_f32_max_b(amax, v_f32_abs_b(xf.v1));
                    amax = v_f32_max_b(amax, v_f32_abs_b(xf.v2));
                }
                amax = v2_max_reduce64(amax, P8, P4, P2, P1);
                const float128 sc = v2_pow2_fp8_scale(amax);
                v_f32_st_tnsr(((int5){0, m, 0, 0, 0}), s_x, sc.v1);
                const float64 inv_s = sc.v2;
#pragma unroll 3
                for (int g = 0; g < ng; ++g) {
                    const float128 f01 = convert_bfloat128_to_float128(z_bf[2 * g], SW_LINEAR);
                    const float128 f23 = convert_bfloat128_to_float128(z_bf[2 * g + 1], SW_LINEAR);
                    float256 x;
                    x.v1 = f01.v1 * inv_s;
                    x.v2 = f01.v2 * inv_s;
                    x.v3 = f23.v1 * inv_s;
                    x.v4 = f23.v2 * inv_s;
                    v2_store_split(a_fp8, (int5){256 * g, 2 * m}, (int5){256 * g, 2 * m + 1}, x);
                }
            }
        }
        return;
    }

    int total_active = 0;
    int sc = 0;
#pragma nounroll
    for (; sc + 3 < n_slots_used; sc += 4) {
        const int u0 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, sc, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
        const int u1 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, sc + 1, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
        const int u2 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, sc + 2, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
        const int u3 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, sc + 3, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
        SPLIT_SLOT_USED[sc] = u0; SPLIT_SLOT_USED[sc + 1] = u1;
        SPLIT_SLOT_USED[sc + 2] = u2; SPLIT_SLOT_USED[sc + 3] = u3;
        total_active += (u0 + u1) + (u2 + u3);
    }
    for (; sc < n_slots_used; ++sc) {
        const int u0 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, sc, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
        SPLIT_SLOT_USED[sc] = u0;
        total_active += u0;
    }
    if (total_active == 0) return;
    const int lane_lo = s_i32_max(off[0], 0);
    const int lane_hi = s_i32_min(off[0] + sz[0], g_stride);
    if (lane_lo >= lane_hi) return;
    // Overflow-free exact floor(A * c / G) = q * c + (r * c) / G where A = q * G + r:
    // for 1 <= G <= 65535 and 0 <= c <= G, r * c <= 65534 * 65535 < UINT32_MAX, and q * c <= A <= 131072.
    // TODO(proof #1217): q*c + (r*c)/G equals floor(A*c/G) without u32 overflow and partitions [0, A) exactly once.
    const unsigned u_act = (unsigned)total_active;
    const unsigned u_g = (unsigned)g_stride;
    const unsigned u_q = u_act / u_g;
    const unsigned u_r = u_act - u_q * u_g;
    const unsigned u_lo = (unsigned)lane_lo;
    const unsigned u_hi = (unsigned)lane_hi;
    const int my_begin = (int)(u_q * u_lo + (u_r * u_lo) / u_g);
    const int my_end = (int)(u_q * u_hi + (u_r * u_hi) / u_g);
    if (my_begin >= my_end) return;

    int prefix = 0;
#pragma nounroll
    for (int s_loc = 0; s_loc < n_slots_used && prefix < my_end; ++s_loc) {
        const int u = SPLIT_SLOT_USED[s_loc];
        const int from = s_i32_max(my_begin - prefix, 0);
        const int to = s_i32_min(my_end - prefix, u);
        prefix += u;
        if (from >= to) continue;
        const int r_base = s_loc << h_shift;
#pragma nounroll
        for (int j = from; j < to; ++j) {
            v2_split_process_row_wide(z_bf16, row_map, a_fp8, s_x, r_base + j, nb, ng, P8, P4, P2, P1);
        }
    }
}

#elif defined(OP_RELU2)

// Bit-exact Gaudi 2 V4 V2Relu2Split (table-free: 0 SFU LUTs -> full 80 KiB VLM + 16 KiB SLM):
//  1) Perfect active-row load balancing across all g_stride cores (eliminates gcd(24, H) core skew)
//     with 4x-unrolled slot_meta scan, immediate exit on empty chunks, and exact fallback for any
//     partial dim-1 index-space partition.
//  2) VLM-cached F32 r1_scale (32 KiB R1_BUF) loaded & converted ONCE per slot (up to 32x less
//     r1_scale HBM traffic and BF16->F32 work on T=1024 reading chunks).
//  3) Unified compact single-copy Pass 1 + Pass 2 (~22 KiB .text << 64 KiB cap, 0 spills):
//     - 2x-tile-unrolled (4 float128 chains) native Gaudi 2 X2 dual-FMA (128 FP32 ops/cycle),
//       scalar-operand mul_x2_svv for inv_clamp/clamp_s, incremental int5 coordinates, SW_L0CS
//       streaming hints on h_f32, SW_NEG Newton, and proven 0-diff non-fused 1.5*2^23 RHNE round.
//     - Zero-SW_LINEAR Pass 2: direct convert_f32_to_f8_all + st_tnsr(SW_PACK|SW_PCK_32_TO_8)
//       + convert_f8_to_f32_all + X2 residual split (eliminates ~60 cycles/tile of SW_LINEAR).
//
// Local memory budget: ACT_BUF 32 KiB + R1_BUF 32 KiB = 64 KiB VLM <= 80 KiB;
//                      SLOT_USED 4 KiB SLM <= 16 KiB.
#define MAX_ACT_VECS 128     // up to d_exp = 8,192 (32 KiB VLM)
#define MAX_CHUNK_SLOTS 1024 // V2_MAX_SLOTS (4 KiB SLM)
__local__ float64 ACT_BUF[MAX_ACT_VECS];
__local__ float64 R1_BUF[MAX_ACT_VECS];
__local__ int SLOT_USED[MAX_CHUNK_SLOTS];

// Undef-income max reduction across 64 lanes (avoids 4 redundant mov+NOP stalls before shuffles).
static inline float64 v2_relu2_max_reduce64(float64 v, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    const float64 z = (float64)0.0f;
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P8, 0, z));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P4, 0, z));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P2, 0, z));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P1, 0, z));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 1, 0, 3, 2, WRA, z));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 2, 3, 0, 1, WRA, z));
    return v;
}

// Bit-exact X2 clamped ReLU^2 on two float128 pairs (256 lanes).
// Exact IEEE-754 match to baseline V2_CLAMPED_RELU2_4X across all finite, +/-0, Inf, and NaN inputs.
#define V2_CLAMPED_RELU2_X2_1T(x01_, x23_, cs_, invc_, o01_, o23_) do { \
    float128 _p01, _p23, _d01, _d23; \
    _p01.v1 = v_f32_max_b((x01_).v1, 0.0f); \
    _p01.v2 = v_f32_max_b((x01_).v2, 0.0f); \
    _p23.v1 = v_f32_max_b((x23_).v1, 0.0f); \
    _p23.v2 = v_f32_max_b((x23_).v2, 0.0f); \
    _p01 = v_f32_mul_x2_svv_b((invc_), _p01.v1, _p01.v2); \
    _p23 = v_f32_mul_x2_svv_b((invc_), _p23.v1, _p23.v2); \
    _d01 = v_f32_mul_x2_b(_p01, -2.0f, -2.0f); \
    _d23 = v_f32_mul_x2_b(_p23, -2.0f, -2.0f); \
    _d01.v1 = v_f32_max_b(_d01.v1, -87.0f); \
    _d01.v2 = v_f32_max_b(_d01.v2, -87.0f); \
    _d23.v1 = v_f32_max_b(_d23.v1, -87.0f); \
    _d23.v2 = v_f32_max_b(_d23.v2, -87.0f); \
    const float128 _tm01 = v_f32_add_x2_b(v_f32_mul_x2_b(_d01, 1.44269504088896341f, 1.44269504088896341f), 12582912.0f, 12582912.0f); \
    const float128 _tm23 = v_f32_add_x2_b(v_f32_mul_x2_b(_d23, 1.44269504088896341f, 1.44269504088896341f), 12582912.0f, 12582912.0f); \
    const float128 _z01 = v_f32_add_x2_b(_tm01, -12582912.0f, -12582912.0f); \
    const float128 _z23 = v_f32_add_x2_b(_tm23, -12582912.0f, -12582912.0f); \
    float128 _r01 = v_f32_mac_x2_b(_z01, -0.693359375f, -0.693359375f, _d01, 0, 1, 0); \
    float128 _r23 = v_f32_mac_x2_b(_z23, -0.693359375f, -0.693359375f, _d23, 0, 1, 0); \
    _r01 = v_f32_mac_x2_b(_z01, 2.12194440e-4f, 2.12194440e-4f, _r01, 0, 1, 0); \
    _r23 = v_f32_mac_x2_b(_z23, 2.12194440e-4f, 2.12194440e-4f, _r23, 0, 1, 0); \
    const int64 _n0 = v_i32_shl_b(*(const int64*)&_tm01.v1, 23, 0, 0, 1, 0); \
    const int64 _n1 = v_i32_shl_b(*(const int64*)&_tm01.v2, 23, 0, 0, 1, 0); \
    const int64 _n2 = v_i32_shl_b(*(const int64*)&_tm23.v1, 23, 0, 0, 1, 0); \
    const int64 _n3 = v_i32_shl_b(*(const int64*)&_tm23.v2, 23, 0, 0, 1, 0); \
    float128 _q01 = v_f32_madd_x2_vvsv_b(_r01, 0.008374780416488647f, 0.04166822507977486f, 0.008374780416488647f); \
    float128 _q23 = v_f32_madd_x2_vvsv_b(_r23, 0.008374780416488647f, 0.04166822507977486f, 0.008374780416488647f); \
    _q01 = v_f32_madd_x2_vvsv_b(_q01, _r01.v1, 0.1666642129421234f, _r01.v2); \
    _q23 = v_f32_madd_x2_vvsv_b(_q23, _r23.v1, 0.1666642129421234f, _r23.v2); \
    _q01 = v_f32_madd_x2_vvsv_b(_q01, _r01.v1, 0.49999991059303284f, _r01.v2); \
    _q23 = v_f32_madd_x2_vvsv_b(_q23, _r23.v1, 0.49999991059303284f, _r23.v2); \
    _q01 = v_f32_madd_x2_vvsv_b(_q01, _r01.v1, 1.0f, _r01.v2); \
    _q23 = v_f32_madd_x2_vvsv_b(_q23, _r23.v1, 1.0f, _r23.v2); \
    _q01 = v_f32_madd_x2_vvsv_b(_q01, _r01.v1, 1.0f, _r01.v2); \
    _q23 = v_f32_madd_x2_vvsv_b(_q23, _r23.v1, 1.0f, _r23.v2); \
    const int64 _b0 = v_i32_add_b(*(const int64*)&_q01.v1, _n0, 0, 0, 1, 0); \
    const int64 _b1 = v_i32_add_b(*(const int64*)&_q01.v2, _n1, 0, 0, 1, 0); \
    const int64 _b2 = v_i32_add_b(*(const int64*)&_q23.v1, _n2, 0, 0, 1, 0); \
    const int64 _b3 = v_i32_add_b(*(const int64*)&_q23.v2, _n3, 0, 0, 1, 0); \
    float128 _t01, _t23; \
    _t01.v1 = *(const float64*)&_b0; _t01.v2 = *(const float64*)&_b1; \
    _t23.v1 = *(const float64*)&_b2; _t23.v2 = *(const float64*)&_b3; \
    const float128 _den01 = v_f32_add_x2_b(_t01, 1.0f, 1.0f); \
    const float128 _den23 = v_f32_add_x2_b(_t23, 1.0f, 1.0f); \
    float128 _y01 = v_f32_madd_x2_vvsv_b(_den01, -0.48570226f, 1.45710678f, -0.48570226f); \
    float128 _y23 = v_f32_madd_x2_vvsv_b(_den23, -0.48570226f, 1.45710678f, -0.48570226f); \
    float128 _w01 = v_f32_madd_x2_vvsv_b(_den01, _y01.v1, 2.0f, _y01.v2, SW_NEG); \
    float128 _w23 = v_f32_madd_x2_vvsv_b(_den23, _y23.v1, 2.0f, _y23.v2, SW_NEG); \
    _y01 = v_f32_mul_x2_b(_y01, _w01.v1, _w01.v2); \
    _y23 = v_f32_mul_x2_b(_y23, _w23.v1, _w23.v2); \
    _w01 = v_f32_madd_x2_vvsv_b(_den01, _y01.v1, 2.0f, _y01.v2, SW_NEG); \
    _w23 = v_f32_madd_x2_vvsv_b(_den23, _y23.v1, 2.0f, _y23.v2, SW_NEG); \
    _y01 = v_f32_mul_x2_b(_y01, _w01.v1, _w01.v2); \
    _y23 = v_f32_mul_x2_b(_y23, _w23.v1, _w23.v2); \
    const float128 _om01 = v_f32_madd_x2_vvsv_b(_t01, -1.0f, 1.0f, -1.0f); \
    const float128 _om23 = v_f32_madd_x2_vvsv_b(_t23, -1.0f, 1.0f, -1.0f); \
    const float128 _c01 = v_f32_mul_x2_b(v_f32_mul_x2_svv_b((cs_), _om01.v1, _om01.v2), _y01.v1, _y01.v2); \
    const float128 _c23 = v_f32_mul_x2_b(v_f32_mul_x2_svv_b((cs_), _om23.v1, _om23.v2), _y23.v1, _y23.v2); \
    const float128 _sq01 = v_f32_mul_x2_b(_c01, _c01.v1, _c01.v2); \
    const float128 _sq23 = v_f32_mul_x2_b(_c23, _c23.v1, _c23.v2); \
    (o01_).v1 = v_f32_sel_neq_f32_b((x01_).v1, (x01_).v1, (x01_).v1, _sq01.v1); \
    (o01_).v2 = v_f32_sel_neq_f32_b((x01_).v2, (x01_).v2, (x01_).v2, _sq01.v2); \
    (o23_).v1 = v_f32_sel_neq_f32_b((x23_).v1, (x23_).v1, (x23_).v1, _sq23.v1); \
    (o23_).v2 = v_f32_sel_neq_f32_b((x23_).v2, (x23_).v2, (x23_).v2, _sq23.v2); \
} while (0)

// 2x-tile staggered X2 clamped ReLU^2 (4 float128 chains = 512 elements):
// Runs 4-chain exp(-2p), then staggers tile A & tile B Newton/scale/store so peak VRF stays <= 39
// (0 inner-loop VLM spills!) while keeping 100% bit-exactness including arbitrary NaN payloads.
#define V2_CLAMPED_RELU2_X2_2T(a01_, a23_, b01_, b23_, cs_, invc_, oa01_, oa23_, ob01_, ob23_) do { \
    float128 _pa01, _pa23, _pb01, _pb23, _da01, _da23, _db01, _db23; \
    _pa01.v1 = v_f32_max_b((a01_).v1, 0.0f); _pa01.v2 = v_f32_max_b((a01_).v2, 0.0f); \
    _pa23.v1 = v_f32_max_b((a23_).v1, 0.0f); _pa23.v2 = v_f32_max_b((a23_).v2, 0.0f); \
    _pb01.v1 = v_f32_max_b((b01_).v1, 0.0f); _pb01.v2 = v_f32_max_b((b01_).v2, 0.0f); \
    _pb23.v1 = v_f32_max_b((b23_).v1, 0.0f); _pb23.v2 = v_f32_max_b((b23_).v2, 0.0f); \
    _pa01 = v_f32_mul_x2_svv_b((invc_), _pa01.v1, _pa01.v2); _pa23 = v_f32_mul_x2_svv_b((invc_), _pa23.v1, _pa23.v2); \
    _pb01 = v_f32_mul_x2_svv_b((invc_), _pb01.v1, _pb01.v2); _pb23 = v_f32_mul_x2_svv_b((invc_), _pb23.v1, _pb23.v2); \
    _da01 = v_f32_mul_x2_b(_pa01, -2.0f, -2.0f); _da23 = v_f32_mul_x2_b(_pa23, -2.0f, -2.0f); \
    _db01 = v_f32_mul_x2_b(_pb01, -2.0f, -2.0f); _db23 = v_f32_mul_x2_b(_pb23, -2.0f, -2.0f); \
    _da01.v1 = v_f32_max_b(_da01.v1, -87.0f); _da01.v2 = v_f32_max_b(_da01.v2, -87.0f); \
    _da23.v1 = v_f32_max_b(_da23.v1, -87.0f); _da23.v2 = v_f32_max_b(_da23.v2, -87.0f); \
    _db01.v1 = v_f32_max_b(_db01.v1, -87.0f); _db01.v2 = v_f32_max_b(_db01.v2, -87.0f); \
    _db23.v1 = v_f32_max_b(_db23.v1, -87.0f); _db23.v2 = v_f32_max_b(_db23.v2, -87.0f); \
    const float128 _la01 = v_f32_mul_x2_b(_da01, 1.44269504088896341f, 1.44269504088896341f); \
    const float128 _la23 = v_f32_mul_x2_b(_da23, 1.44269504088896341f, 1.44269504088896341f); \
    const float128 _lb01 = v_f32_mul_x2_b(_db01, 1.44269504088896341f, 1.44269504088896341f); \
    const float128 _lb23 = v_f32_mul_x2_b(_db23, 1.44269504088896341f, 1.44269504088896341f); \
    const float128 _ta01 = v_f32_add_x2_b(_la01, 12582912.0f, 12582912.0f); \
    const float128 _ta23 = v_f32_add_x2_b(_la23, 12582912.0f, 12582912.0f); \
    const float128 _tb01 = v_f32_add_x2_b(_lb01, 12582912.0f, 12582912.0f); \
    const float128 _tb23 = v_f32_add_x2_b(_lb23, 12582912.0f, 12582912.0f); \
    const float128 _za01 = v_f32_add_x2_b(_ta01, -12582912.0f, -12582912.0f); \
    const float128 _za23 = v_f32_add_x2_b(_ta23, -12582912.0f, -12582912.0f); \
    const float128 _zb01 = v_f32_add_x2_b(_tb01, -12582912.0f, -12582912.0f); \
    const float128 _zb23 = v_f32_add_x2_b(_tb23, -12582912.0f, -12582912.0f); \
    float128 _ra01 = v_f32_mac_x2_b(_za01, -0.693359375f, -0.693359375f, _da01, 0, 1, 0); \
    float128 _ra23 = v_f32_mac_x2_b(_za23, -0.693359375f, -0.693359375f, _da23, 0, 1, 0); \
    float128 _rb01 = v_f32_mac_x2_b(_zb01, -0.693359375f, -0.693359375f, _db01, 0, 1, 0); \
    float128 _rb23 = v_f32_mac_x2_b(_zb23, -0.693359375f, -0.693359375f, _db23, 0, 1, 0); \
    _ra01 = v_f32_mac_x2_b(_za01, 2.12194440e-4f, 2.12194440e-4f, _ra01, 0, 1, 0); \
    _ra23 = v_f32_mac_x2_b(_za23, 2.12194440e-4f, 2.12194440e-4f, _ra23, 0, 1, 0); \
    _rb01 = v_f32_mac_x2_b(_zb01, 2.12194440e-4f, 2.12194440e-4f, _rb01, 0, 1, 0); \
    _rb23 = v_f32_mac_x2_b(_zb23, 2.12194440e-4f, 2.12194440e-4f, _rb23, 0, 1, 0); \
    const int64 _na0 = v_i32_shl_b(*(const int64*)&_ta01.v1, 23, 0, 0, 1, 0); \
    const int64 _na1 = v_i32_shl_b(*(const int64*)&_ta01.v2, 23, 0, 0, 1, 0); \
    const int64 _na2 = v_i32_shl_b(*(const int64*)&_ta23.v1, 23, 0, 0, 1, 0); \
    const int64 _na3 = v_i32_shl_b(*(const int64*)&_ta23.v2, 23, 0, 0, 1, 0); \
    const int64 _nb0 = v_i32_shl_b(*(const int64*)&_tb01.v1, 23, 0, 0, 1, 0); \
    const int64 _nb1 = v_i32_shl_b(*(const int64*)&_tb01.v2, 23, 0, 0, 1, 0); \
    const int64 _nb2 = v_i32_shl_b(*(const int64*)&_tb23.v1, 23, 0, 0, 1, 0); \
    const int64 _nb3 = v_i32_shl_b(*(const int64*)&_tb23.v2, 23, 0, 0, 1, 0); \
    float128 _qa01 = v_f32_madd_x2_vvsv_b(_ra01, 0.008374780416488647f, 0.04166822507977486f, 0.008374780416488647f); \
    float128 _qa23 = v_f32_madd_x2_vvsv_b(_ra23, 0.008374780416488647f, 0.04166822507977486f, 0.008374780416488647f); \
    float128 _qb01 = v_f32_madd_x2_vvsv_b(_rb01, 0.008374780416488647f, 0.04166822507977486f, 0.008374780416488647f); \
    float128 _qb23 = v_f32_madd_x2_vvsv_b(_rb23, 0.008374780416488647f, 0.04166822507977486f, 0.008374780416488647f); \
    _qa01 = v_f32_madd_x2_vvsv_b(_qa01, _ra01.v1, 0.1666642129421234f, _ra01.v2); \
    _qa23 = v_f32_madd_x2_vvsv_b(_qa23, _ra23.v1, 0.1666642129421234f, _ra23.v2); \
    _qb01 = v_f32_madd_x2_vvsv_b(_qb01, _rb01.v1, 0.1666642129421234f, _rb01.v2); \
    _qb23 = v_f32_madd_x2_vvsv_b(_qb23, _rb23.v1, 0.1666642129421234f, _rb23.v2); \
    _qa01 = v_f32_madd_x2_vvsv_b(_qa01, _ra01.v1, 0.49999991059303284f, _ra01.v2); \
    _qa23 = v_f32_madd_x2_vvsv_b(_qa23, _ra23.v1, 0.49999991059303284f, _ra23.v2); \
    _qb01 = v_f32_madd_x2_vvsv_b(_qb01, _rb01.v1, 0.49999991059303284f, _rb01.v2); \
    _qb23 = v_f32_madd_x2_vvsv_b(_qb23, _rb23.v1, 0.49999991059303284f, _rb23.v2); \
    _qa01 = v_f32_madd_x2_vvsv_b(_qa01, _ra01.v1, 1.0f, _ra01.v2); \
    _qa23 = v_f32_madd_x2_vvsv_b(_qa23, _ra23.v1, 1.0f, _ra23.v2); \
    _qb01 = v_f32_madd_x2_vvsv_b(_qb01, _rb01.v1, 1.0f, _rb01.v2); \
    _qb23 = v_f32_madd_x2_vvsv_b(_qb23, _rb23.v1, 1.0f, _rb23.v2); \
    _qa01 = v_f32_madd_x2_vvsv_b(_qa01, _ra01.v1, 1.0f, _ra01.v2); \
    _qa23 = v_f32_madd_x2_vvsv_b(_qa23, _ra23.v1, 1.0f, _ra23.v2); \
    _qb01 = v_f32_madd_x2_vvsv_b(_qb01, _rb01.v1, 1.0f, _rb01.v2); \
    _qb23 = v_f32_madd_x2_vvsv_b(_qb23, _rb23.v1, 1.0f, _rb23.v2); \
    const int64 _ba0 = v_i32_add_b(*(const int64*)&_qa01.v1, _na0, 0, 0, 1, 0); \
    const int64 _ba1 = v_i32_add_b(*(const int64*)&_qa01.v2, _na1, 0, 0, 1, 0); \
    const int64 _ba2 = v_i32_add_b(*(const int64*)&_qa23.v1, _na2, 0, 0, 1, 0); \
    const int64 _ba3 = v_i32_add_b(*(const int64*)&_qa23.v2, _na3, 0, 0, 1, 0); \
    const int64 _bb0 = v_i32_add_b(*(const int64*)&_qb01.v1, _nb0, 0, 0, 1, 0); \
    const int64 _bb1 = v_i32_add_b(*(const int64*)&_qb01.v2, _nb1, 0, 0, 1, 0); \
    const int64 _bb2 = v_i32_add_b(*(const int64*)&_qb23.v1, _nb2, 0, 0, 1, 0); \
    const int64 _bb3 = v_i32_add_b(*(const int64*)&_qb23.v2, _nb3, 0, 0, 1, 0); \
    float128 _ea01, _ea23, _eb01, _eb23; \
    _ea01.v1 = *(const float64*)&_ba0; _ea01.v2 = *(const float64*)&_ba1; \
    _ea23.v1 = *(const float64*)&_ba2; _ea23.v2 = *(const float64*)&_ba3; \
    _eb01.v1 = *(const float64*)&_bb0; _eb01.v2 = *(const float64*)&_bb1; \
    _eb23.v1 = *(const float64*)&_bb2; _eb23.v2 = *(const float64*)&_bb3; \
    const float128 _dna01 = v_f32_add_x2_b(_ea01, 1.0f, 1.0f); \
    const float128 _dna23 = v_f32_add_x2_b(_ea23, 1.0f, 1.0f); \
    const float128 _dnb01 = v_f32_add_x2_b(_eb01, 1.0f, 1.0f); \
    const float128 _dnb23 = v_f32_add_x2_b(_eb23, 1.0f, 1.0f); \
    float128 _ya01 = v_f32_madd_x2_vvsv_b(_dna01, -0.48570226f, 1.45710678f, -0.48570226f); \
    float128 _ya23 = v_f32_madd_x2_vvsv_b(_dna23, -0.48570226f, 1.45710678f, -0.48570226f); \
    float128 _yb01 = v_f32_madd_x2_vvsv_b(_dnb01, -0.48570226f, 1.45710678f, -0.48570226f); \
    float128 _yb23 = v_f32_madd_x2_vvsv_b(_dnb23, -0.48570226f, 1.45710678f, -0.48570226f); \
    /* Tile A Newton step 1 (only 4 regs for _wa, overlapping tile B _yb) */ \
    float128 _wa01 = v_f32_madd_x2_vvsv_b(_dna01, _ya01.v1, 2.0f, _ya01.v2, SW_NEG); \
    float128 _wa23 = v_f32_madd_x2_vvsv_b(_dna23, _ya23.v1, 2.0f, _ya23.v2, SW_NEG); \
    float128 _ca01 = v_f32_mul_x2_svv_b((cs_), v_f32_madd_x2_vvsv_b(_ea01, -1.0f, 1.0f, -1.0f).v1, \
                                               v_f32_madd_x2_vvsv_b(_ea01, -1.0f, 1.0f, -1.0f).v2); \
    float128 _ca23 = v_f32_mul_x2_svv_b((cs_), v_f32_madd_x2_vvsv_b(_ea23, -1.0f, 1.0f, -1.0f).v1, \
                                               v_f32_madd_x2_vvsv_b(_ea23, -1.0f, 1.0f, -1.0f).v2); \
    _ya01 = v_f32_mul_x2_b(_ya01, _wa01.v1, _wa01.v2); \
    _ya23 = v_f32_mul_x2_b(_ya23, _wa23.v1, _wa23.v2); \
    /* Tile B Newton step 1 reuses _wa registers while tile A waits */ \
    float128 _wb01 = v_f32_madd_x2_vvsv_b(_dnb01, _yb01.v1, 2.0f, _yb01.v2, SW_NEG); \
    float128 _wb23 = v_f32_madd_x2_vvsv_b(_dnb23, _yb23.v1, 2.0f, _yb23.v2, SW_NEG); \
    _wa01 = v_f32_madd_x2_vvsv_b(_dna01, _ya01.v1, 2.0f, _ya01.v2, SW_NEG); \
    _wa23 = v_f32_madd_x2_vvsv_b(_dna23, _ya23.v1, 2.0f, _ya23.v2, SW_NEG); \
    _yb01 = v_f32_mul_x2_b(_yb01, _wb01.v1, _wb01.v2); \
    _yb23 = v_f32_mul_x2_b(_yb23, _wb23.v1, _wb23.v2); \
    _ya01 = v_f32_mul_x2_b(_ya01, _wa01.v1, _wa01.v2); \
    _ya23 = v_f32_mul_x2_b(_ya23, _wa23.v1, _wa23.v2); \
    _wb01 = v_f32_madd_x2_vvsv_b(_dnb01, _yb01.v1, 2.0f, _yb01.v2, SW_NEG); \
    _wb23 = v_f32_madd_x2_vvsv_b(_dnb23, _yb23.v1, 2.0f, _yb23.v2, SW_NEG); \
    _ca01 = v_f32_mul_x2_b(_ca01, _ya01.v1, _ya01.v2); \
    _ca23 = v_f32_mul_x2_b(_ca23, _ya23.v1, _ya23.v2); \
    _yb01 = v_f32_mul_x2_b(_yb01, _wb01.v1, _wb01.v2); \
    _yb23 = v_f32_mul_x2_b(_yb23, _wb23.v1, _wb23.v2); \
    const float128 _omb01 = v_f32_madd_x2_vvsv_b(_eb01, -1.0f, 1.0f, -1.0f); \
    const float128 _omb23 = v_f32_madd_x2_vvsv_b(_eb23, -1.0f, 1.0f, -1.0f); \
    const float128 _sqa01 = v_f32_mul_x2_b(_ca01, _ca01.v1, _ca01.v2); \
    const float128 _sqa23 = v_f32_mul_x2_b(_ca23, _ca23.v1, _ca23.v2); \
    float128 _cb01 = v_f32_mul_x2_svv_b((cs_), _omb01.v1, _omb01.v2); \
    float128 _cb23 = v_f32_mul_x2_svv_b((cs_), _omb23.v1, _omb23.v2); \
    _cb01 = v_f32_mul_x2_b(_cb01, _yb01.v1, _yb01.v2); \
    _cb23 = v_f32_mul_x2_b(_cb23, _yb23.v1, _yb23.v2); \
    (oa01_).v1 = v_f32_sel_neq_f32_b((a01_).v1, (a01_).v1, (a01_).v1, _sqa01.v1); \
    (oa01_).v2 = v_f32_sel_neq_f32_b((a01_).v2, (a01_).v2, (a01_).v2, _sqa01.v2); \
    (oa23_).v1 = v_f32_sel_neq_f32_b((a23_).v1, (a23_).v1, (a23_).v1, _sqa23.v1); \
    (oa23_).v2 = v_f32_sel_neq_f32_b((a23_).v2, (a23_).v2, (a23_).v2, _sqa23.v2); \
    const float128 _sqb01 = v_f32_mul_x2_b(_cb01, _cb01.v1, _cb01.v2); \
    const float128 _sqb23 = v_f32_mul_x2_b(_cb23, _cb23.v1, _cb23.v2); \
    (ob01_).v1 = v_f32_sel_neq_f32_b((b01_).v1, (b01_).v1, (b01_).v1, _sqb01.v1); \
    (ob01_).v2 = v_f32_sel_neq_f32_b((b01_).v2, (b01_).v2, (b01_).v2, _sqb01.v2); \
    (ob23_).v1 = v_f32_sel_neq_f32_b((b23_).v1, (b23_).v1, (b23_).v1, _sqb23.v1); \
    (ob23_).v2 = v_f32_sel_neq_f32_b((b23_).v2, (b23_).v2, (b23_).v2, _sqb23.v2); \
} while (0)

// Load & convert r1_scale for slot into R1_BUF (32 KiB VLM) once per slot.
static inline void v2_relu2_load_r1_slot(tensor r1_scale, const int r1_tbase, const int live_tiles)
{
    int5 c0 = {0, r1_tbase, 0, 0, 0};
    int5 c1 = {128, r1_tbase, 0, 0, 0};
#pragma nounroll
    for (int ti = 0; ti < live_tiles; ++ti) {
        const bfloat128 r1_01 = v_bf16_ld_tnsr_b(c0, r1_scale);
        const bfloat128 r1_23 = v_bf16_ld_tnsr_b(c1, r1_scale);
        c0[1] += 1;
        c1[1] += 1;
        const float128 s01 = convert_bfloat128_to_float128(r1_01, SW_LINEAR);
        const float128 s23 = convert_bfloat128_to_float128(r1_23, SW_LINEAR);
        const int v0 = 4 * ti;
        R1_BUF[v0]     = s01.v1;
        R1_BUF[v0 + 1] = s01.v2;
        R1_BUF[v0 + 2] = s23.v1;
        R1_BUF[v0 + 3] = s23.v2;
    }
}

// Single compact inline row processor (called from ONE call site in the unified loop below!).
static inline void v2_relu2_process_row(
    tensor h_f32,
    tensor s_x,
    tensor a2_fp8,
    tensor s_a,
    const int r,
    const int h_vecs_per_row,
    const int l_live,
    const int live_tiles,
    const int pad_tiles,
    const float clamp_s,
    const float inv_clamp)
{
    const int h_hi_v = (2 * r) * h_vecs_per_row;
    const int h_lo_v = h_hi_v + h_vecs_per_row;
    const float64 sx = v_f32_ld_tnsr_b(((int5){0, r, 0, 0, 0}), s_x);

    const int full_tiles = l_live >> 8;
    float64 amax = 0.0f;
    int5 c_hi = {0, h_hi_v, 0, 0, 0};
    int5 c_lo = {0, h_lo_v, 0, 0, 0};
    int ti = 0;
#pragma nounroll
    for (; ti + 1 < full_tiles; ti += 2) {
        const int v0 = 4 * ti;
        float128 ha01, ha23, hb01, hb23, la01, la23, lb01, lb23;
        float128 sa01, sa23, sb01, sb23;

        // Interleave tile A loads/combines with tile B loads to shrink live range & hide HBM latency.
        ha01.v1 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        la01.v1 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        ha01.v2 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        la01.v2 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        ha23.v1 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        la23.v1 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        ha23.v2 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        la23.v2 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;

        sa01.v1 = R1_BUF[v0];     sa01.v2 = R1_BUF[v0 + 1];
        sa23.v1 = R1_BUF[v0 + 2]; sa23.v2 = R1_BUF[v0 + 3];
        la01 = v_f32_mul_x2_b(la01, 0.0625f, 0.0625f);
        la23 = v_f32_mul_x2_b(la23, 0.0625f, 0.0625f);
        sa01 = v_f32_mul_x2_b(sa01, sx, sx);
        sa23 = v_f32_mul_x2_b(sa23, sx, sx);

        hb01.v1 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        lb01.v1 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        hb01.v2 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        lb01.v2 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        hb23.v1 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        lb23.v1 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        hb23.v2 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        lb23.v2 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;

        ha01 = v_f32_add_x2_b(ha01, la01.v1, la01.v2);
        ha23 = v_f32_add_x2_b(ha23, la23.v1, la23.v2);
        sb01.v1 = R1_BUF[v0 + 4]; sb01.v2 = R1_BUF[v0 + 5];
        sb23.v1 = R1_BUF[v0 + 6]; sb23.v2 = R1_BUF[v0 + 7];
        lb01 = v_f32_mul_x2_b(lb01, 0.0625f, 0.0625f);
        lb23 = v_f32_mul_x2_b(lb23, 0.0625f, 0.0625f);
        sb01 = v_f32_mul_x2_b(sb01, sx, sx);
        sb23 = v_f32_mul_x2_b(sb23, sx, sx);
        ha01 = v_f32_mul_x2_b(ha01, sa01.v1, sa01.v2);
        ha23 = v_f32_mul_x2_b(ha23, sa23.v1, sa23.v2);
        hb01 = v_f32_add_x2_b(hb01, lb01.v1, lb01.v2);
        hb23 = v_f32_add_x2_b(hb23, lb23.v1, lb23.v2);
        hb01 = v_f32_mul_x2_b(hb01, sb01.v1, sb01.v2);
        hb23 = v_f32_mul_x2_b(hb23, sb23.v1, sb23.v2);

        float128 oa01, oa23, ob01, ob23;
        V2_CLAMPED_RELU2_X2_2T(ha01, ha23, hb01, hb23, clamp_s, inv_clamp, oa01, oa23, ob01, ob23);

        ACT_BUF[v0]     = oa01.v1; ACT_BUF[v0 + 1] = oa01.v2;
        ACT_BUF[v0 + 2] = oa23.v1; ACT_BUF[v0 + 3] = oa23.v2;
        ACT_BUF[v0 + 4] = ob01.v1; ACT_BUF[v0 + 5] = ob01.v2;
        ACT_BUF[v0 + 6] = ob23.v1; ACT_BUF[v0 + 7] = ob23.v2;
        const float64 ma0 = v_f32_max_b(oa01.v1, oa01.v2);
        const float64 ma1 = v_f32_max_b(oa23.v1, oa23.v2);
        const float64 mb0 = v_f32_max_b(ob01.v1, ob01.v2);
        const float64 mb1 = v_f32_max_b(ob23.v1, ob23.v2);
        amax = v_f32_max_b(amax, v_f32_max_b(v_f32_max_b(ma0, mb0), v_f32_max_b(ma1, mb1)));
    }
    for (; ti < live_tiles; ++ti) {
        const int v0 = 4 * ti;
        const int base_c = 256 * ti;
        float128 h01, h23, l01, l23, s01, s23;
        h01.v1 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        l01.v1 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        h01.v2 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        l01.v2 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        h23.v1 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        l23.v1 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        h23.v2 = v_f32_ld_tnsr_b(c_hi, h_f32, SW_L0CS); c_hi[1] += 1;
        l23.v2 = v_f32_ld_tnsr_b(c_lo, h_f32, SW_L0CS); c_lo[1] += 1;
        s01.v1 = R1_BUF[v0];     s01.v2 = R1_BUF[v0 + 1];
        s23.v1 = R1_BUF[v0 + 2]; s23.v2 = R1_BUF[v0 + 3];
        s01 = v_f32_mul_x2_b(s01, sx, sx);
        s23 = v_f32_mul_x2_b(s23, sx, sx);
        l01 = v_f32_mul_x2_b(l01, 0.0625f, 0.0625f);
        l23 = v_f32_mul_x2_b(l23, 0.0625f, 0.0625f);
        h01 = v_f32_mul_x2_b(v_f32_add_x2_b(h01, l01.v1, l01.v2), s01.v1, s01.v2);
        h23 = v_f32_mul_x2_b(v_f32_add_x2_b(h23, l23.v1, l23.v2), s23.v1, s23.v2);
        float128 o01, o23;
        V2_CLAMPED_RELU2_X2_1T(h01, h23, clamp_s, inv_clamp, o01, o23);
        if (base_c + 256 > l_live) {
            const uint64 lid_u = read_lane_id_4b_b();
            const int64 lid64 = *(const int64*)&lid_u;
            o01.v1 = v_f32_sel_less_i32_b(lid64 + base_c, l_live, o01.v1, (float64)0.0f);
            o01.v2 = v_f32_sel_less_i32_b(lid64 + (base_c + 64), l_live, o01.v2, (float64)0.0f);
            o23.v1 = v_f32_sel_less_i32_b(lid64 + (base_c + 128), l_live, o23.v1, (float64)0.0f);
            o23.v2 = v_f32_sel_less_i32_b(lid64 + (base_c + 192), l_live, o23.v2, (float64)0.0f);
        }
        ACT_BUF[v0]     = o01.v1; ACT_BUF[v0 + 1] = o01.v2;
        ACT_BUF[v0 + 2] = o23.v1; ACT_BUF[v0 + 3] = o23.v2;
        amax = v_f32_max_b(amax, v_f32_max_b(o01.v1, o01.v2));
        amax = v_f32_max_b(amax, v_f32_max_b(o23.v1, o23.v2));
    }

    IK_PATS
    amax = v2_relu2_max_reduce64(amax, P8, P4, P2, P1);
    const float128 sc = v2_pow2_fp8_scale(amax);
    v_f32_st_tnsr(((int5){0, r, 0, 0, 0}), s_a, sc.v1);
    const float64 inv_s = sc.v2;

    const int a_hi_v = (2 * r) * pad_tiles;
    const int a_lo_v = a_hi_v + pad_tiles;
    int5 c_ahi = {0, a_hi_v, 0, 0, 0};
    int5 c_alo = {0, a_lo_v, 0, 0, 0};
    int ti2 = 0;
#pragma nounroll
    for (; ti2 + 3 < live_tiles; ti2 += 4) {
        const int v0 = 4 * ti2;
        // 4-tile pipelined Pass 2 (1,024 elements): overlaps ld_l_v, X2 VPU, convert, and st_tnsr with ~0 NOPs!
        float128 a01, a23, b01, b23, d01, d23, e01, e23;
        a01.v1 = ACT_BUF[v0];      a01.v2 = ACT_BUF[v0 + 1];
        a23.v1 = ACT_BUF[v0 + 2];  a23.v2 = ACT_BUF[v0 + 3];
        b01.v1 = ACT_BUF[v0 + 4];  b01.v2 = ACT_BUF[v0 + 5];
        b23.v1 = ACT_BUF[v0 + 6];  b23.v2 = ACT_BUF[v0 + 7];
        const float128 xa01 = v_f32_mul_x2_b(a01, inv_s, inv_s);
        const float128 xa23 = v_f32_mul_x2_b(a23, inv_s, inv_s);
        d01.v1 = ACT_BUF[v0 + 8];  d01.v2 = ACT_BUF[v0 + 9];
        d23.v1 = ACT_BUF[v0 + 10]; d23.v2 = ACT_BUF[v0 + 11];
        const float128 xb01 = v_f32_mul_x2_b(b01, inv_s, inv_s);
        const float128 xb23 = v_f32_mul_x2_b(b23, inv_s, inv_s);
        e01.v1 = ACT_BUF[v0 + 12]; e01.v2 = ACT_BUF[v0 + 13];
        e23.v1 = ACT_BUF[v0 + 14]; e23.v2 = ACT_BUF[v0 + 15];
        const float128 xd01 = v_f32_mul_x2_b(d01, inv_s, inv_s);
        const float128 xd23 = v_f32_mul_x2_b(d23, inv_s, inv_s);
        const float128 xe01 = v_f32_mul_x2_b(e01, inv_s, inv_s);
        const float128 xe23 = v_f32_mul_x2_b(e23, inv_s, inv_s);

        float256 xf0, xf1, xf2, xf3;
        xf0.v1 = xa01.v1; xf0.v2 = xa01.v2; xf0.v3 = xa23.v1; xf0.v4 = xa23.v2;
        xf1.v1 = xb01.v1; xf1.v2 = xb01.v2; xf1.v3 = xb23.v1; xf1.v4 = xb23.v2;
        xf2.v1 = xd01.v1; xf2.v2 = xd01.v2; xf2.v3 = xd23.v1; xf2.v4 = xd23.v2;
        xf3.v1 = xe01.v1; xf3.v2 = xe01.v2; xf3.v3 = xe23.v1; xf3.v4 = xe23.v2;
        const minifloat256 hi0 = v_convert_f32_to_f8_all_b(xf0, SW_RHNE | SW_CLIP_FP);
        const minifloat256 hi1 = v_convert_f32_to_f8_all_b(xf1, SW_RHNE | SW_CLIP_FP);
        const minifloat256 hi2 = v_convert_f32_to_f8_all_b(xf2, SW_RHNE | SW_CLIP_FP);
        const minifloat256 hi3 = v_convert_f32_to_f8_all_b(xf3, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_ahi, a2_fp8, hi0, SW_PACK | SW_PCK_32_TO_8); c_ahi[1] += 1;
        v_f8_st_tnsr(c_ahi, a2_fp8, hi1, SW_PACK | SW_PCK_32_TO_8); c_ahi[1] += 1;
        v_f8_st_tnsr(c_ahi, a2_fp8, hi2, SW_PACK | SW_PCK_32_TO_8); c_ahi[1] += 1;
        v_f8_st_tnsr(c_ahi, a2_fp8, hi3, SW_PACK | SW_PCK_32_TO_8); c_ahi[1] += 1;

        const float256 hf0 = v_convert_f8_to_f32_all_b(hi0, 0);
        const float256 hf1 = v_convert_f8_to_f32_all_b(hi1, 0);
        const float128 ra01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xa01, hf0.v1, hf0.v2), 16.0f, 16.0f);
        const float128 ra23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xa23, hf0.v3, hf0.v4), 16.0f, 16.0f);
        const float256 hf2 = v_convert_f8_to_f32_all_b(hi2, 0);
        const float128 rb01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xb01, hf1.v1, hf1.v2), 16.0f, 16.0f);
        const float128 rb23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xb23, hf1.v3, hf1.v4), 16.0f, 16.0f);
        const float256 hf3 = v_convert_f8_to_f32_all_b(hi3, 0);
        const float128 rd01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xd01, hf2.v1, hf2.v2), 16.0f, 16.0f);
        const float128 rd23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xd23, hf2.v3, hf2.v4), 16.0f, 16.0f);
        const float128 re01 = v_f32_mul_x2_b(v_f32_sub_x2_b(xe01, hf3.v1, hf3.v2), 16.0f, 16.0f);
        const float128 re23 = v_f32_mul_x2_b(v_f32_sub_x2_b(xe23, hf3.v3, hf3.v4), 16.0f, 16.0f);

        float256 rf0, rf1, rf2, rf3;
        rf0.v1 = ra01.v1; rf0.v2 = ra01.v2; rf0.v3 = ra23.v1; rf0.v4 = ra23.v2;
        rf1.v1 = rb01.v1; rf1.v2 = rb01.v2; rf1.v3 = rb23.v1; rf1.v4 = rb23.v2;
        rf2.v1 = rd01.v1; rf2.v2 = rd01.v2; rf2.v3 = rd23.v1; rf2.v4 = rd23.v2;
        rf3.v1 = re01.v1; rf3.v2 = re01.v2; rf3.v3 = re23.v1; rf3.v4 = re23.v2;
        const minifloat256 lo0 = v_convert_f32_to_f8_all_b(rf0, SW_RHNE | SW_CLIP_FP);
        const minifloat256 lo1 = v_convert_f32_to_f8_all_b(rf1, SW_RHNE | SW_CLIP_FP);
        const minifloat256 lo2 = v_convert_f32_to_f8_all_b(rf2, SW_RHNE | SW_CLIP_FP);
        const minifloat256 lo3 = v_convert_f32_to_f8_all_b(rf3, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_alo, a2_fp8, lo0, SW_PACK | SW_PCK_32_TO_8); c_alo[1] += 1;
        v_f8_st_tnsr(c_alo, a2_fp8, lo1, SW_PACK | SW_PCK_32_TO_8); c_alo[1] += 1;
        v_f8_st_tnsr(c_alo, a2_fp8, lo2, SW_PACK | SW_PCK_32_TO_8); c_alo[1] += 1;
        v_f8_st_tnsr(c_alo, a2_fp8, lo3, SW_PACK | SW_PCK_32_TO_8); c_alo[1] += 1;
    }
    for (; ti2 < live_tiles; ++ti2) {
        const int v0 = 4 * ti2;
        float128 a01, a23;
        a01.v1 = ACT_BUF[v0];     a01.v2 = ACT_BUF[v0 + 1];
        a23.v1 = ACT_BUF[v0 + 2]; a23.v2 = ACT_BUF[v0 + 3];
        const float128 x01 = v_f32_mul_x2_b(a01, inv_s, inv_s);
        const float128 x23 = v_f32_mul_x2_b(a23, inv_s, inv_s);
        float256 xf;
        xf.v1 = x01.v1; xf.v2 = x01.v2; xf.v3 = x23.v1; xf.v4 = x23.v2;
        const minifloat256 hi = v_convert_f32_to_f8_all_b(xf, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_ahi, a2_fp8, hi, SW_PACK | SW_PCK_32_TO_8); c_ahi[1] += 1;
        const float256 hf = v_convert_f8_to_f32_all_b(hi, 0);
        const float128 r01 = v_f32_mul_x2_b(v_f32_sub_x2_b(x01, hf.v1, hf.v2), 16.0f, 16.0f);
        const float128 r23 = v_f32_mul_x2_b(v_f32_sub_x2_b(x23, hf.v3, hf.v4), 16.0f, 16.0f);
        float256 rf;
        rf.v1 = r01.v1; rf.v2 = r01.v2; rf.v3 = r23.v1; rf.v4 = r23.v2;
        const minifloat256 lo = v_convert_f32_to_f8_all_b(rf, SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr(c_alo, a2_fp8, lo, SW_PACK | SW_PCK_32_TO_8); c_alo[1] += 1;
    }
    if (live_tiles < pad_tiles) {
        const uchar256 z8 = (uchar256)0;
        const minifloat256 zf8 = *(const minifloat256*)&z8;
        for (int ti3 = live_tiles; ti3 < pad_tiles; ++ti3) {
            v_f8_st_tnsr(c_ahi, a2_fp8, zf8); c_ahi[1] += 1;
            v_f8_st_tnsr(c_alo, a2_fp8, zf8); c_alo[1] += 1;
        }
    }
}

void main(
    tensor h_f32,
    tensor r1_scale,
    tensor s_x,
    tensor slot_meta,
    tensor a2_fp8,
    tensor s_a,
    int clamp_bits,
    int s0_chunk,
    int pack_hdg)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int M_this = get_dim_size(s_x, 1);
    const int n_slots = get_dim_size(slot_meta, 1);
    const unsigned u_hdg = (unsigned)pack_hdg;
    const int h_shift = (int)(u_hdg & 0xFFu);
    const int g_stride = (int)((u_hdg >> 8) & 0xFFu);
    const int d_exp_live = (int)(u_hdg >> 16);
    if (h_shift < 0 || h_shift > 6 || g_stride <= 0 || d_exp_live <= 0) return;
    const int H = 1 << h_shift;
    const int h_mask = H - 1;
    const int h_vecs_per_row = d_exp_live >> 6;
    const int pad_tiles = d_exp_live >> 8;
    if (4 * pad_tiles > MAX_ACT_VECS) return;

    const float clamp_s = *(const float*)&clamp_bits;
    const float inv_clamp = 1.0f / clamp_s;

    const int n_blk = (M_this + g_stride - 1) / g_stride;
    const int n_slots_chunk = M_this >> h_shift;

    // my_end > 0 selects the active-row slot-balanced fast path (for H >= 2 where gcd(g_stride, H) > 1
    // skew and multi-row R1_BUF reuse exist); H == 1 or partial dim-1 uses the zero-scan direct loop.
    int my_begin = 0, my_end = -1;
    if (h_shift > 0 && off[1] == 0 && sz[1] >= n_blk && n_slots_chunk > 0 && n_slots_chunk <= MAX_CHUNK_SLOTS
        && (n_slots_chunk << h_shift) == M_this && s0_chunk >= 0 && s0_chunk + n_slots_chunk <= n_slots)
    {
        int total_active = 0;
        int sc = 0;
#pragma nounroll
        for (; sc + 3 < n_slots_chunk; sc += 4) {
            const int u0 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, s0_chunk + sc, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
            const int u1 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, s0_chunk + sc + 1, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
            const int u2 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, s0_chunk + sc + 2, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
            const int u3 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, s0_chunk + sc + 3, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
            SLOT_USED[sc]     = u0;
            SLOT_USED[sc + 1] = u1;
            SLOT_USED[sc + 2] = u2;
            SLOT_USED[sc + 3] = u3;
            total_active += (u0 + u1) + (u2 + u3);
        }
        for (; sc < n_slots_chunk; ++sc) {
            const int u0 = s_i32_min((int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, s0_chunk + sc, 0, 0, 0}), slot_meta))) & 0x7Fu), H);
            SLOT_USED[sc] = u0;
            total_active += u0;
        }
        if (total_active == 0) return;

        const int lane_lo = s_i32_max(off[0], 0);
        const int lane_hi = s_i32_min(off[0] + sz[0], g_stride);
        if (lane_lo >= lane_hi) return;
        // TODO(rusty-bends-overhaul): [floor(A*c/G), floor(A*(c+1)/G)) for c in 0..G partitions [0, A) exactly once.
        my_begin = (int)(((unsigned)total_active * (unsigned)lane_lo) / (unsigned)g_stride);
        my_end = (int)(((unsigned)total_active * (unsigned)lane_hi) / (unsigned)g_stride);
        if (my_begin >= my_end) return;
    }

    // Unified single-copy row processing loop (shares 1 Pass 1 + Pass 2 body -> compact .text << 64 KiB!).
    int cached_slot = -1;
    int cached_l_live = 0;
    int cached_live_tiles = 0;
    int cur_s_loc = 0, cur_r_base = 0, cur_s_glob = 0, cur_prefix = 0, cur_j = 0, cur_to = 0;
    int cur_blk = off[1], cur_lane = off[0];
    const int blk_end = off[1] + sz[1];
    const int lane_end = off[0] + sz[0];

#pragma nounroll
    for (;;) {
        int r = 0, s = 0;
        if (my_end > 0) {
            while (cur_j >= cur_to) {
                if (cur_s_loc >= n_slots_chunk || cur_prefix >= my_end) return;
                const int s_loc = cur_s_loc;
                cur_s_loc = s_loc + 1;
                const int u = SLOT_USED[s_loc];
                const int from = s_i32_max(my_begin - cur_prefix, 0);
                const int to = s_i32_min(my_end - cur_prefix, u);
                cur_prefix += u;
                if (from < to) {
                    cur_r_base = s_loc << h_shift;
                    cur_s_glob = s0_chunk + s_loc;
                    cur_j = from;
                    cur_to = to;
                    break;
                }
            }
            r = cur_r_base + cur_j;
            s = cur_s_glob;
            cur_j += 1;
        } else {
            for (;;) {
                if (cur_lane >= lane_end) {
                    cur_lane = off[0];
                    cur_blk += 1;
                }
                if (cur_blk >= blk_end) return;
                const int cand_r = cur_lane + g_stride * cur_blk;
                cur_lane += 1;
                if (cand_r >= M_this) continue;
                const int cand_s = s0_chunk + (cand_r >> h_shift);
                if (cand_s < 0 || cand_s >= n_slots) continue;
                const int cand_j = cand_r & h_mask;
                const int used = (int)(((unsigned)s_i32_ld_g(gen_addr(((int5){3, cand_s, 0, 0, 0}), slot_meta))) & 0x7Fu);
                if (cand_j < used) {
                    r = cand_r;
                    s = cand_s;
                    break;
                }
            }
        }

        if (s != cached_slot) {
            const int r1_tbase = s_i32_ld_g(gen_addr(((int5){1, s, 0, 0, 0}), slot_meta));
            const unsigned m2 = (unsigned)s_i32_ld_g(gen_addr(((int5){2, s, 0, 0, 0}), slot_meta));
            cached_l_live = (int)(m2 >> 16);
            cached_live_tiles = (cached_l_live + 255) >> 8;
            if (4 * cached_live_tiles > MAX_ACT_VECS) {
                cached_slot = -1;
                continue;
            }
            if (cached_live_tiles > 0) v2_relu2_load_r1_slot(r1_scale, r1_tbase, cached_live_tiles);
            cached_slot = s;
        }
        v2_relu2_process_row(
            h_f32, s_x, a2_fp8, s_a, r, h_vecs_per_row, cached_l_live, cached_live_tiles, pad_tiles,
            clamp_s, inv_clamp);
    }
}

#elif defined(OP_COMB)

static inline float64 v2_sum_reduce64(float64 v, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    v = v + v_f32_shuffle_b(v, P8, 0, v);
    v = v + v_f32_shuffle_b(v, P4, 0, v);
    v = v + v_f32_shuffle_b(v, P2, 0, v);
    v = v + v_f32_shuffle_b(v, P1, 0, v);
    v = v + v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 1, 0, 3, 2, WRA, v);
    v = v + v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 2, 3, 0, 1, WRA, v);
    return v;
}

// Hoist per-token slot metadata & s_a into tiny SLM/VLM arrays ONCE per token t.
// Carries 100% of exact w2 extreme-scale overflow blocks (>10 octaves below row max) at full FP32
// precision so ZERO original weights are changed across all 36 Flash layers (has_ovf == 0 skips all
// overflow loads on layers with zero overflow blocks -> 0.0 us cost!).
#define MAX_TOP_K 16
__local__ int S_YHI[MAX_TOP_K];
__local__ int S_YLO[MAX_TOP_K];
__local__ int S_SA_IDX[MAX_TOP_K];
__local__ int S_E[MAX_TOP_K];
__local__ float S_W[MAX_TOP_K];
__local__ float64 S_SA[MAX_TOP_K];
__local__ float64 Y0[MAX_TOP_K], Y1[MAX_TOP_K];
__local__ int COUNTS[MAX_TOP_K];

static inline float128 v2_load_y(tensor y_f32, tensor r2_scale, int k, int c128)
{
    const int v_off = 2 * c128;
    const float64 lo_w = (float64)0.0625f;
    const int y_hi_v = S_YHI[k];
    const int y_lo_v = S_YLO[k];
    const int e = S_E[k];
    const float64 sa = S_SA[k];
    const float128 r2 = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_b(((int5){128 * c128, e, 0, 0, 0}), r2_scale), SW_LINEAR);
    float64 y0 = (v_f32_ld_tnsr_b(((int5){0, y_hi_v + v_off, 0, 0, 0}), y_f32)
                + v_f32_ld_tnsr_b(((int5){0, y_lo_v + v_off, 0, 0, 0}), y_f32) * lo_w)
                * (r2.v1 * sa);
    float64 y1 = (v_f32_ld_tnsr_b(((int5){0, y_hi_v + v_off + 1, 0, 0, 0}), y_f32)
                + v_f32_ld_tnsr_b(((int5){0, y_lo_v + v_off + 1, 0, 0, 0}), y_f32) * lo_w)
                * (r2.v2 * sa);
    float128 y;
    y.v1 = y0;
    y.v2 = y1;
    return y;
}

void main(
    tensor y_f32,
    tensor r2_scale,
    tensor s_a,
    tensor slot_map,
    tensor rw,
    tensor a2_fp8,
    tensor ovf_idx,
    tensor ovf_meta,
    tensor ovf_w,
    tensor y_lat,
    int pack_ovf)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int d_lat = get_dim_size(y_lat, 0);
    const int top_k = get_dim_size(rw, 0);
    const int T = get_dim_size(y_lat, 1);
    if (top_k > MAX_TOP_K) return;
    const unsigned u_ovf = (unsigned)pack_ovf;
    const int has_ovf = (int)(u_ovf & 1u);
    const int a2_vecs_per_row = (int)(u_ovf >> 1);
    const int n_c128 = d_lat / 128;
    const int c_end = off[0] + sz[0] < n_c128 ? off[0] + sz[0] : n_c128;
    const int t_end = off[1] + sz[1] < T ? off[1] + sz[1] : T;
    const float64 lo_w = (float64)0.0625f;
    const uint64 lid_u = read_lane_id_4b_b();
    const int64 lid64 = *(const int64*)&lid_u;

    for (int t = off[1]; t < t_end; ++t) {
#pragma unroll 5
        for (int k = 0; k < top_k; ++k) {
            __global__ int* sm = (__global__ int*)gen_addr(((int5){0, k, t, 0, 0}), slot_map);
            S_YHI[k] = s_i32_ld_g_inc(&sm, 0, 0, 1, 0);
            S_YLO[k] = s_i32_ld_g_inc(&sm, 0, 0, 1, 0);
            const int sa_idx = s_i32_ld_g_inc(&sm, 0, 0, 1, 0);
            S_SA_IDX[k] = sa_idx;
            S_E[k] = s_i32_ld_g_inc(&sm, 0, 0, 1, 0);
            S_W[k] = s_f32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rw));
            S_SA[k] = v_f32_ld_tnsr_b(((int5){0, sa_idx, 0, 0, 0}), s_a);
        }
        for (int c128 = off[0]; c128 < c_end; ++c128) {
            float64 acc0 = 0.0f, acc1 = 0.0f;
            if (!has_ovf) {
#pragma unroll 5
                for (int k = 0; k < top_k; ++k) {
                    const float128 y = v2_load_y(y_f32, r2_scale, k, c128);
                    acc0 = MAC1(y.v1, (float64)S_W[k], acc0);
                    acc1 = MAC1(y.v2, (float64)S_W[k], acc1);
                }
            } else {
                // Pipeline count loads alongside the two rows. Most column
                // groups have no corrections, even in an overflow layer.
                // TODO(rusty-bends-overhaul): correct Y0/Y1 before ordered MACs for exactly k < top_k <= 16.
                int any = 0;
#pragma unroll 5
                for (int k = 0; k < top_k; ++k) {
                    const float128 y = v2_load_y(y_f32, r2_scale, k, c128);
                    const int e = S_E[k];
                    Y0[k] = y.v1;
                    Y1[k] = y.v2;
                    const int cnt = s_i32_ld_g(gen_addr(((int5){1, c128, e, 0, 0}), ovf_idx));
                    COUNTS[k] = cnt;
                    any |= cnt;
                }
                if (any) {
                    for (int k = 0; k < top_k; ++k) {
                        const int cnt_ovf = COUNTS[k];
                        const int e = S_E[k];
                        const float64 sa = S_SA[k];
                        float64 y0 = Y0[k], y1 = Y1[k];
                        if (cnt_ovf > 0) {
                            const int start_ovf = s_i32_ld_g(gen_addr(((int5){0, c128, e, 0, 0}), ovf_idx));
                            const int sa_idx = S_SA_IDX[k];
                            const int a_hi_v = (2 * sa_idx) * a2_vecs_per_row;
                            const int a_lo_v = a_hi_v + a2_vecs_per_row;
                            int p = start_ovf;
                            int end_ovf = start_ovf + cnt_ovf;
                            const int tag = s_i32_ld_g(gen_addr(((int5){0, p, 0, 0, 0}), ovf_meta));
                            if (tag < 0) {
                                // One activation times a weight per output. The other 63 products of each of these
                                // dots are zeros (a square times +0), so the tree sum is the product itself, with
                                // +0 for a zero of either sign: the same value as adding +0 once.
                                // The loader checks the pair and its mask. The bounds of start, ~tag and word 3
                                // are proved for the table decision in safety/v2_moe_sram.rt (w2_group_read).
                                const int gti = s_i32_ld_g(gen_addr(((int5){1, p, 0, 0, 0}), ovf_meta));
                                const int gq = s_i32_ld_g(gen_addr(((int5){2, p, 0, 0, 0}), ovf_meta));
                                end_ovf = p + s_i32_ld_g(gen_addr(((int5){3, p, 0, 0, 0}), ovf_meta));
                                const int col = 64 * gq + ~tag;
                                const float ga_hi = s_convert_f8_to_f32(s_f8_ld_g(gen_addr(((int5){col, a_hi_v + gti, 0, 0, 0}), a2_fp8)));
                                const float ga_lo = s_convert_f8_to_f32(s_f8_ld_g(gen_addr(((int5){col, a_lo_v + gti, 0, 0, 0}), a2_fp8)));
                                const float64 ga = ((float64)ga_hi + (float64)ga_lo * lo_w) * sa;
                                const float64 z = (float64)0.0f;
                                const float64 gw0 = v_f32_ld_tnsr_b(((int5){0, p, 0, 0, 0}), ovf_w);
                                const float64 gw1 = v_f32_ld_tnsr_b(((int5){0, p + 1, 0, 0, 0}), ovf_w);
                                const float64 gd0 = v_f32_add_b(v_f32_mul_b(ga, gw0), z);
                                const float64 gd1 = v_f32_add_b(v_f32_mul_b(ga, gw1), z);
                                y0 = v_f32_sel_neq_f32_b(gw0, z, v_f32_add_b(y0, gd0), y0);
                                y1 = v_f32_sel_neq_f32_b(gw1, z, v_f32_add_b(y1, gd1), y1);
                                p += 2;
                            }
                            for (; p < end_ovf; ++p) {
                                const int local_n = s_i32_ld_g(gen_addr(((int5){0, p, 0, 0, 0}), ovf_meta));
                                const int ti = s_i32_ld_g(gen_addr(((int5){1, p, 0, 0, 0}), ovf_meta));
                                const int q = s_i32_ld_g(gen_addr(((int5){2, p, 0, 0, 0}), ovf_meta));
                                const minifloat256 ah8 = v_f8_ld_tnsr_b(((int5){0, a_hi_v + ti, 0, 0, 0}), a2_fp8);
                                const minifloat256 al8 = v_f8_ld_tnsr_b(((int5){0, a_lo_v + ti, 0, 0, 0}), a2_fp8);
                                const bfloat256 ahb = v_convert_f8_to_bf16_all_b(ah8, SW_LINEAR);
                                const bfloat256 alb = v_convert_f8_to_bf16_all_b(al8, SW_LINEAR);
                                const float128 ahf = convert_bfloat128_to_float128((q & 2) ? ahb.v2 : ahb.v1, SW_LINEAR);
                                const float128 alf = convert_bfloat128_to_float128((q & 2) ? alb.v2 : alb.v1, SW_LINEAR);
                                const float64 af = (((q & 1) ? ahf.v2 : ahf.v1) + ((q & 1) ? alf.v2 : alf.v1) * lo_w) * sa;
                                const float64 wv = v_f32_ld_tnsr_b(((int5){0, p, 0, 0, 0}), ovf_w);
                                const float64 dot = v2_sum_reduce64(af * wv, P8, P4, P2, P1);
                                if (local_n < 64) {
                                    y0 = v_f32_sel_eq_i32_b(lid64, local_n, y0 + dot, y0);
                                } else {
                                    y1 = v_f32_sel_eq_i32_b(lid64, local_n - 64, y1 + dot, y1);
                                }
                            }
                        }
                        Y0[k] = y0;
                        Y1[k] = y1;
                    }
                }
#pragma unroll 5
                for (int k = 0; k < top_k; ++k) {
                    const float w_s = S_W[k];
                    const float64 y0 = Y0[k], y1 = Y1[k];
                    acc0 = MAC1(y0, (float64)w_s, acc0);
                    acc1 = MAC1(y1, (float64)w_s, acc1);
                }
            }
            float128 af; af.v1 = acc0; af.v2 = acc1;
            v_bf16_st_tnsr(((int5){128 * c128, t, 0, 0, 0}), y_lat, convert_float128_to_bfloat128(af, SW_LINEAR | SW_RHNE));
        }
    }
}

#endif
