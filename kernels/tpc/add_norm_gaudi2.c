// gaudium_fused_add_norm (v2): residual-add + full-row RMSNorm in ONE node.
//   sum[t][c] = bf16_rne(x[t][c] + res[t][c])                 (the running residual, == add_fwd_bf16)
//   y[t][c]   = bf16_rne(sum_r[t][c] * rsqrt(mean(sum_r^2) + eps) * (1 + w[c]))
// where sum_r is the bf16-ROUNDED sum re-upcast to f32 — exactly what HF and the vendor
// rms_norm_fwd_bf16(ParamsRmsNormV3{eps 1e-6, addOneToWeight=true}) normalise on {HID, T}.
//
// v1 lessons applied (review 7.2): reduction over the FULL HID row (not 256-channel
// groups); 1 + w in f32 (zero-centred weights); normalise the bf16-rounded sum (token
// identity with the engine); natural layouts throughout.
//
//   in0 x   bf16 {HID, T}    in1 res bf16 {HID, T}    in2 w bf16 {HID} (HF order)
//   out0 sum bf16 {HID, T}   out1 y bf16 {HID, T}     scalar: T
//   HID must be a multiple of 256 (5120 = 20 blocks). One index-space point per row.
//   The y pass consumes the rounded sums from VLM (__local__ bf16 pairs, 10 KB — fits
//   the SF-limited 16 KB static VLM). v2 lesson: reloading the just-stored `sum` from
//   HBM reads STALE ZEROS on card (TPC write-queue latency; tpcsim makes stores
//   immediately visible and hid this — card probe p16: sum bit-exact, y all-zero).
//   Weight alignment: convert_bf16_to_f32_all_b deinterleaves (v1 = even channels,
//   v2 = odd), the same idiom the sums use, so w lanes align by construction.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
// -DPLAIN_W build (plain Qwen3 norms, Qwen3RMSNorm: weight * bf16(x * rsqrt(mean(x^2) + eps))): the normalised row is rounded to bf16
// first, then multiplied by w (bf16) and rounded again, the reference's two roundings; the default build is the zero-centred (1 + w) form.
// rounded sums, VLM-resident (12 KB static; rows run sequentially per TPC instance).
// NB <= 24 => HID <= 6144. Fits the SF-limited 16 KB static VLM (rsqrt is a special function).
__local__ bfloat128 sv0[24], sv1[24];

#ifdef FP8_OUT
#ifdef WRITE_Y
void main(tensor x, tensor res, tensor w, tensor cs, tensor sum, tensor y, tensor y_xq, int T)
#else
void main(tensor x, tensor res, tensor w, tensor cs, tensor sum, tensor y_xq, int T)
#endif
#else
void main(tensor x, tensor res, tensor w, tensor sum, tensor y, int T)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    if (idx[0] >= T) return;                          // a box past the rows: the core only keeps up with the launches
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int NB = get_dim_size(x, 0) / 256;          // 256-channel blocks per row (5120 -> 20)
    const float eps = 1e-6f, inv_n = 1.f / ((float)NB * 256.f);
#ifdef FP8_OUT
    // Load scalar cast multiplier through the L2-cached tensor load path (avoids multi-TPC scalar ld_g contention).
    float64 cs0 = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, cs);
    cs0 = v_f32_shuffle_b(cs0, (uchar256)0x80, 0, cs0);
    cs0 = MOVDG_ALL(cs0, 0, 0, 0, 0, cs0);
    float128 cs_pair; cs_pair.v1 = cs0; cs_pair.v2 = cs0;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);
#endif

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        // Round the residual once in BF16. Keep all four FP32
        // accumulation chains in block order and cache the sum in VLM.
        float128 sq01, sq23;
        sq01.v1 = sq01.v2 = sq23.v1 = sq23.v2 = 0.f;
#pragma unroll 6
        for (int b = 0; b < NB; ++b) {
            const int5 c0 = {256 * b, t, 0, 0, 0};
            const int5 c1 = {256 * b + 128, t, 0, 0, 0};
            const bfloat128 a = v_bf16_add_b(v_bf16_ld_tnsr_b(c0, x), v_bf16_ld_tnsr_b(c0, res));
            const bfloat128 z = v_bf16_add_b(v_bf16_ld_tnsr_b(c1, x), v_bf16_ld_tnsr_b(c1, res));
            sv0[b] = a;
            sv1[b] = z;
            v_bf16_st_tnsr(c0, sum, a);
            v_bf16_st_tnsr(c1, sum, z);
            const float128 u = v_convert_bf16_to_f32_all_b(a);
            const float128 v = v_convert_bf16_to_f32_all_b(z);
            sq01 = v_f32_mac_x2_b(u, u.v1, u.v2, sq01, 0, 1, 0);
            sq23 = v_f32_mac_x2_b(v, v.v1, v.v2, sq23, 0, 1, 0);
        }
        const float64 ss = REDUCE64((sq01.v1 + sq01.v2) + (sq23.v1 + sq23.v2), P8, P4, P2, P1);
        const float64 inv = v_rsqrt_f32(ss * inv_n + eps);
#pragma unroll 6
        for (int b = 0; b < NB; ++b) {
            const int5 c0 = {256 * b, t, 0, 0, 0};
            const int5 c1 = {256 * b + 128, t, 0, 0, 0};
            const bfloat128 wa = v_bf16_ld_tnsr_b((int5){256 * b}, w);
            const bfloat128 wb = v_bf16_ld_tnsr_b((int5){256 * b + 128}, w);
            const float128 ia = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sv0[b]), inv, inv);
            const float128 ib = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(sv1[b]), inv, inv);
#ifdef PLAIN_W
            const bfloat128 ya = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(ia), wa);
            const bfloat128 yb = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(ib), wb);
#else
            const float128 ga = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wa), (float64)1.f, (float64)1.f);
            const float128 gb = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(wb), (float64)1.f, (float64)1.f);
            const bfloat128 ya = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ia, ga.v1, ga.v2));
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(ib, gb.v1, gb.v2));
#endif
#if !defined(FP8_OUT) || defined(WRITE_Y)
            v_bf16_st_tnsr(c0, y, ya);
            v_bf16_st_tnsr(c1, y, yb);
#endif
#ifdef FP8_OUT
            bfloat256 pair;
            pair.v1 = v_bf16_mul_b(ya, cs_v);
            pair.v2 = v_bf16_mul_b(yb, cs_v);
            v_f8_st_tnsr(c0, y_xq, convert_bfloat256_to_minifloat256(pair, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
#endif
        }
    }
}
