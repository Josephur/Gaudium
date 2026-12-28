// dsa_idx_score_gaudi2.c: NemoChonk DSA Lightning Indexer signed score reduction + causal mask +
// monotonic 32-bit unsigned sort-key (ukey) encoding.
//
// Computes for each query token t and chunk key j in [0, N_keys):
//   score(t, j) = k_scale[j] * sum_{h=0}^{H_idx-1} w_eff[t, h] * max(0, raw[j, h, t])
// Note: w_eff[t, h] is SIGNED (unlike QSA), so scores can be negative.
// Encodes into 32-bit unsigned sort key ukey (stored in i32 tensor):
//   j_global > p (causal masked) -> 0x00000000
//   valid NaN                    -> 0x00000001
//   valid finite / +-inf         -> canonicalize -0.0 -> +0.0, flip mantissa/exp if negative, flip sign bit
//                                   (strictly monotonic in uint32, always >= 0x007FFFFF > 1 > 0).
//
// Optimizations (100% bit-exact, zero SFU lookups, zero partialStore/rmwStore/scalarSt/sqz):
//   - Merges [idx[0]*blk_keys, min((idx[0]+isz[0])*blk_keys, N_keys)) into ONE contiguous [j_lo, j_hi)
//     range per core, eliminating the P4096/P8192 blk_keys=128 tail-loop fallback and SLM weight reloads.
//   - Splits [j_lo, j_hi) into contiguous full-valid prefix, crossing chunk, and causal-masked zero tail.
//   - -DRAW_BF16: uses SW_UNPACK | SW_L0CS + BF16 ReLU + v_convert_bf16_to_f32_all_b (exact linear
//     float128, zero DEILV shuffles!) + 128-wide v_f32_mul_x2_b / v_f32_mac_x2_b dual-issue VPU.
//   - default / -DIDX_BF16 (F32 raw): adds SW_L0CS streaming loads, H_idx == 8/4 unrolled x2 dual-issue
//     FMA pipelines, full_valid encoding, and causal early-skip.
//
// Builds:
//   default:    raw f32 {N_keys, H_idx, T}, k_scale f32 {N_keys}
//   -DRAW_BF16: raw bf16 {N_keys, H_idx, T}, k_scale f32 {N_keys}
//   -DIDX_BF16: raw f32 {N_keys, H_idx, T}, no k_scale operand (unquantized BF16 indexer)
//
// Scalars: k_base, coff, blk_keys (keys per dim0 point, multiple of 128).
// Index space 2D: {N_keys / blk_keys, T}.

// 4-vector interleaved monotonic ukey encoder (single sel_less + single xor per vector, zero stalls).
#define ENCODE_STORE4_VALID(a01_, a23_, joff_) do { \
    const float128 _c01 = v_f32_add_x2_b((a01_), 0.0f, 0.0f); \
    const float128 _c23 = v_f32_add_x2_b((a23_), 0.0f, 0.0f); \
    const int64 _b0 = *(const int64*)&_c01.v1, _b1 = *(const int64*)&_c01.v2; \
    const int64 _b2 = *(const int64*)&_c23.v1, _b3 = *(const int64*)&_c23.v2; \
    const int64 _m0 = v_i32_sel_less_i32_b(_b0, 0, -1, (int)0x80000000u); \
    const int64 _m1 = v_i32_sel_less_i32_b(_b1, 0, -1, (int)0x80000000u); \
    const int64 _m2 = v_i32_sel_less_i32_b(_b2, 0, -1, (int)0x80000000u); \
    const int64 _m3 = v_i32_sel_less_i32_b(_b3, 0, -1, (int)0x80000000u); \
    const int64 _x0 = _b0 ^ _m0, _x1 = _b1 ^ _m1, _x2 = _b2 ^ _m2, _x3 = _b3 ^ _m3; \
    const int64 _u0 = v_i32_sel_eq_f32_b(_c01.v1, _c01.v1, _x0, 1); \
    const int64 _u1 = v_i32_sel_eq_f32_b(_c01.v2, _c01.v2, _x1, 1); \
    const int64 _u2 = v_i32_sel_eq_f32_b(_c23.v1, _c23.v1, _x2, 1); \
    const int64 _u3 = v_i32_sel_eq_f32_b(_c23.v2, _c23.v2, _x3, 1); \
    int5 _oc = {(joff_), t, 0, 0, 0}; \
    v_i32_st_tnsr(_oc, ukey_out, _u0); _oc[0] = (joff_) + 64; \
    v_i32_st_tnsr(_oc, ukey_out, _u1); _oc[0] = (joff_) + 128; \
    v_i32_st_tnsr(_oc, ukey_out, _u2); _oc[0] = (joff_) + 192; \
    v_i32_st_tnsr(_oc, ukey_out, _u3); \
} while (0)

#define ENCODE_STORE4_MASKED(a01_, a23_, joff_) do { \
    const float128 _c01 = v_f32_add_x2_b((a01_), 0.0f, 0.0f); \
    const float128 _c23 = v_f32_add_x2_b((a23_), 0.0f, 0.0f); \
    const int64 _b0 = *(const int64*)&_c01.v1, _b1 = *(const int64*)&_c01.v2; \
    const int64 _b2 = *(const int64*)&_c23.v1, _b3 = *(const int64*)&_c23.v2; \
    const int64 _m0 = v_i32_sel_less_i32_b(_b0, 0, -1, (int)0x80000000u); \
    const int64 _m1 = v_i32_sel_less_i32_b(_b1, 0, -1, (int)0x80000000u); \
    const int64 _m2 = v_i32_sel_less_i32_b(_b2, 0, -1, (int)0x80000000u); \
    const int64 _m3 = v_i32_sel_less_i32_b(_b3, 0, -1, (int)0x80000000u); \
    const int64 _x0 = _b0 ^ _m0, _x1 = _b1 ^ _m1, _x2 = _b2 ^ _m2, _x3 = _b3 ^ _m3; \
    const int64 _u0 = v_i32_sel_eq_f32_b(_c01.v1, _c01.v1, _x0, 1); \
    const int64 _u1 = v_i32_sel_eq_f32_b(_c01.v2, _c01.v2, _x1, 1); \
    const int64 _u2 = v_i32_sel_eq_f32_b(_c23.v1, _c23.v1, _x2, 1); \
    const int64 _u3 = v_i32_sel_eq_f32_b(_c23.v2, _c23.v2, _x3, 1); \
    const int64 _jg = lane + (k_base + (joff_)); \
    const int64 _o0 = v_i32_sel_less_i32_b(_jg,       p_lim, _u0, 0); \
    const int64 _o1 = v_i32_sel_less_i32_b(_jg + 64,  p_lim, _u1, 0); \
    const int64 _o2 = v_i32_sel_less_i32_b(_jg + 128, p_lim, _u2, 0); \
    const int64 _o3 = v_i32_sel_less_i32_b(_jg + 192, p_lim, _u3, 0); \
    int5 _oc = {(joff_), t, 0, 0, 0}; \
    v_i32_st_tnsr(_oc, ukey_out, _o0); _oc[0] = (joff_) + 64; \
    v_i32_st_tnsr(_oc, ukey_out, _o1); _oc[0] = (joff_) + 128; \
    v_i32_st_tnsr(_oc, ukey_out, _o2); _oc[0] = (joff_) + 192; \
    v_i32_st_tnsr(_oc, ukey_out, _o3); \
} while (0)

#define ENCODE_STORE2_MASKED(a01_, joff_) do { \
    const float128 _c01 = v_f32_add_x2_b((a01_), 0.0f, 0.0f); \
    const int64 _b0 = *(const int64*)&_c01.v1, _b1 = *(const int64*)&_c01.v2; \
    const int64 _m0 = v_i32_sel_less_i32_b(_b0, 0, -1, (int)0x80000000u); \
    const int64 _m1 = v_i32_sel_less_i32_b(_b1, 0, -1, (int)0x80000000u); \
    const int64 _x0 = _b0 ^ _m0, _x1 = _b1 ^ _m1; \
    const int64 _u0 = v_i32_sel_eq_f32_b(_c01.v1, _c01.v1, _x0, 1); \
    const int64 _u1 = v_i32_sel_eq_f32_b(_c01.v2, _c01.v2, _x1, 1); \
    const int64 _jg = lane + (k_base + (joff_)); \
    int5 _oc = {(joff_), t, 0, 0, 0}; \
    v_i32_st_tnsr(_oc, ukey_out, v_i32_sel_less_i32_b(_jg,      p_lim, _u0, 0)); _oc[0] = (joff_) + 64; \
    v_i32_st_tnsr(_oc, ukey_out, v_i32_sel_less_i32_b(_jg + 64, p_lim, _u1, 0)); \
} while (0)

#ifdef IDX_BF16
#define SCALE4(a01_, a23_, joff_) do { } while (0)
#define SCALE2(a01_, joff_)       do { } while (0)
#else
#define SCALE4(a01_, a23_, joff_) do { \
    int5 _sc = {(joff_), 0, 0, 0, 0}; \
    const float64 _k0 = v_f32_ld_tnsr_b(_sc, k_scale); _sc[0] = (joff_) + 64; \
    const float64 _k1 = v_f32_ld_tnsr_b(_sc, k_scale); _sc[0] = (joff_) + 128; \
    const float64 _k2 = v_f32_ld_tnsr_b(_sc, k_scale); _sc[0] = (joff_) + 192; \
    const float64 _k3 = v_f32_ld_tnsr_b(_sc, k_scale); \
    (a01_) = v_f32_mul_x2_b((a01_), _k0, _k1); \
    (a23_) = v_f32_mul_x2_b((a23_), _k2, _k3); \
} while (0)
#define SCALE2(a01_, joff_) do { \
    int5 _sc = {(joff_), 0, 0, 0, 0}; \
    const float64 _k0 = v_f32_ld_tnsr_b(_sc, k_scale); _sc[0] = (joff_) + 64; \
    const float64 _k1 = v_f32_ld_tnsr_b(_sc, k_scale); \
    (a01_) = v_f32_mul_x2_b((a01_), _k0, _k1); \
} while (0)
#endif

#ifdef RAW_BF16
// SW_UNPACK | SW_L0CS + BF16 ReLU + v_convert_bf16_to_f32_all_b produces exact linear float128 (zero DEILV!).
#define LOAD_RELU_128(joff_, h_) \
    v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_ld_tnsr_b((int5){(joff_), (h_), t, 0, 0}, raw, SW_UNPACK | SW_L0CS), zbf))
#else
#define LOAD_RELU_128(joff_, h_) ({ \
    int5 _rc = {(joff_), (h_), t, 0, 0}; \
    float128 _f; \
    _f.v1 = v_f32_max_b(v_f32_ld_tnsr_b(_rc, raw, SW_L0CS), 0.0f); _rc[0] = (joff_) + 64; \
    _f.v2 = v_f32_max_b(v_f32_ld_tnsr_b(_rc, raw, SW_L0CS), 0.0f); \
    _f; \
})
#endif

#define MUL_H0_256(wv_, joff_) do { \
    const float128 _f0 = LOAD_RELU_128((joff_), 0); \
    const float128 _f1 = LOAD_RELU_128((joff_) + 128, 0); \
    a01 = v_f32_mul_x2_b(_f0, (wv_), (wv_)); \
    a23 = v_f32_mul_x2_b(_f1, (wv_), (wv_)); \
} while (0)

#define ACC_H_256(h_, wv_, joff_) do { \
    const float128 _f0 = LOAD_RELU_128((joff_), (h_)); \
    const float128 _f1 = LOAD_RELU_128((joff_) + 128, (h_)); \
    a01 = v_f32_mac_x2_b(_f0, (wv_), (wv_), a01); \
    a23 = v_f32_mac_x2_b(_f1, (wv_), (wv_), a23); \
} while (0)

#define MUL_H0_512(wv_, joff_) do { \
    const float128 _f0 = LOAD_RELU_128((joff_), 0); \
    const float128 _f1 = LOAD_RELU_128((joff_) + 128, 0); \
    const float128 _f2 = LOAD_RELU_128((joff_) + 256, 0); \
    const float128 _f3 = LOAD_RELU_128((joff_) + 384, 0); \
    a01 = v_f32_mul_x2_b(_f0, (wv_), (wv_)); \
    a23 = v_f32_mul_x2_b(_f1, (wv_), (wv_)); \
    a45 = v_f32_mul_x2_b(_f2, (wv_), (wv_)); \
    a67 = v_f32_mul_x2_b(_f3, (wv_), (wv_)); \
} while (0)

#define ACC_H_512(h_, wv_, joff_) do { \
    const float128 _f0 = LOAD_RELU_128((joff_), (h_)); \
    const float128 _f1 = LOAD_RELU_128((joff_) + 128, (h_)); \
    const float128 _f2 = LOAD_RELU_128((joff_) + 256, (h_)); \
    const float128 _f3 = LOAD_RELU_128((joff_) + 384, (h_)); \
    a01 = v_f32_mac_x2_b(_f0, (wv_), (wv_), a01); \
    a23 = v_f32_mac_x2_b(_f1, (wv_), (wv_), a23); \
    a45 = v_f32_mac_x2_b(_f2, (wv_), (wv_), a45); \
    a67 = v_f32_mac_x2_b(_f3, (wv_), (wv_), a67); \
} while (0)

#define COMPUTE_H8_512_ACC(joff_) do { \
    MUL_H0_512(w0, (joff_)); \
    ACC_H_512(1, w1, (joff_)); ACC_H_512(2, w2, (joff_)); ACC_H_512(3, w3, (joff_)); \
    ACC_H_512(4, w4, (joff_)); ACC_H_512(5, w5, (joff_)); ACC_H_512(6, w6, (joff_)); \
    ACC_H_512(7, w7, (joff_)); \
} while (0)

#define COMPUTE_H8_256(joff_) do { \
    MUL_H0_256(w0, (joff_)); \
    ACC_H_256(1, w1, (joff_)); ACC_H_256(2, w2, (joff_)); ACC_H_256(3, w3, (joff_)); \
    ACC_H_256(4, w4, (joff_)); ACC_H_256(5, w5, (joff_)); ACC_H_256(6, w6, (joff_)); \
    ACC_H_256(7, w7, (joff_)); \
    SCALE4(a01, a23, (joff_)); \
} while (0)

#define COMPUTE_H4_512(joff_) do { \
    MUL_H0_512(w0, (joff_)); \
    ACC_H_512(1, w1, (joff_)); ACC_H_512(2, w2, (joff_)); ACC_H_512(3, w3, (joff_)); \
    SCALE4(a01, a23, (joff_)); \
    SCALE4(a45, a67, (joff_) + 256); \
} while (0)

#define COMPUTE_H4_256(joff_) do { \
    MUL_H0_256(w0, (joff_)); \
    ACC_H_256(1, w1, (joff_)); ACC_H_256(2, w2, (joff_)); ACC_H_256(3, w3, (joff_)); \
    SCALE4(a01, a23, (joff_)); \
} while (0)

#ifdef IDX_BF16
void main(tensor raw, tensor w_eff, tensor cursor, tensor ukey_out, int k_base, int coff, int blk_keys)
#else
void main(tensor raw, tensor w_eff, tensor k_scale, tensor cursor, tensor ukey_out, int k_base, int coff, int blk_keys)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const int H_idx = get_dim_size(raw, 1);
    const int N_keys = get_dim_size(raw, 0);
    const int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
#ifdef RAW_BF16
    const bfloat128 zbf = (bfloat128)0;
#endif

    // Merge all assigned blocks along dim0 into one contiguous [j_lo, j_hi) span (always multiple of 128).
    const int j_lo = idx[0] * blk_keys;
    const int j_hi_raw = (idx[0] + isz[0]) * blk_keys;
    const int j_hi = (j_hi_raw < N_keys) ? j_hi_raw : N_keys;
    if (j_lo >= j_hi) return;

    const int64 z0 = 0;

    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        const int p_lim = cur + t + 1;
        // All keys with local j >= p_rel are strictly causal-masked (ukey = 0).
        const int p_rel = p_lim - k_base;
        if (p_rel <= j_lo) {
            int j = j_lo;
            for (; j + 256 <= j_hi; j += 256) {
                int5 oc = {j, t, 0, 0, 0};
                v_i32_st_tnsr(oc, ukey_out, z0); oc[0] = j + 64;
                v_i32_st_tnsr(oc, ukey_out, z0); oc[0] = j + 128;
                v_i32_st_tnsr(oc, ukey_out, z0); oc[0] = j + 192;
                v_i32_st_tnsr(oc, ukey_out, z0);
            }
            for (; j < j_hi; j += 64) {
                v_i32_st_tnsr((int5){j, t, 0, 0, 0}, ukey_out, z0);
            }
            continue;
        }

        // End of keys that have at least one valid position (rounded up to 128, clamped to j_hi).
        const int j_active_raw = (p_rel + 127) & ~127;
        const int j_active = (j_active_raw < j_hi) ? j_active_raw : j_hi;
        // End of guaranteed full-valid keys (every lane in [j_lo, j_full) has k_base + j < p_lim).
        const int j_full = (p_rel < j_hi) ? p_rel : j_hi;

        int j = j_lo;
        if (H_idx == 8) {
            const float w0 = s_f32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, w_eff));
            const float w1 = s_f32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, w_eff));
            const float w2 = s_f32_ld_g(gen_addr((int5){2, t, 0, 0, 0}, w_eff));
            const float w3 = s_f32_ld_g(gen_addr((int5){3, t, 0, 0, 0}, w_eff));
            const float w4 = s_f32_ld_g(gen_addr((int5){4, t, 0, 0, 0}, w_eff));
            const float w5 = s_f32_ld_g(gen_addr((int5){5, t, 0, 0, 0}, w_eff));
            const float w6 = s_f32_ld_g(gen_addr((int5){6, t, 0, 0, 0}, w_eff));
            const float w7 = s_f32_ld_g(gen_addr((int5){7, t, 0, 0, 0}, w_eff));

#pragma nounroll
            for (; j + 512 <= j_full; j += 512) {
                float128 a01, a23, a45, a67;
                COMPUTE_H8_512_ACC(j);
                SCALE4(a01, a23, j);
                ENCODE_STORE4_VALID(a01, a23, j);
                SCALE4(a45, a67, j + 256);
                ENCODE_STORE4_VALID(a45, a67, j + 256);
            }
            for (; j + 256 <= j_active; j += 256) {
                float128 a01, a23;
                COMPUTE_H8_256(j);
                if (j + 256 <= j_full) {
                    ENCODE_STORE4_VALID(a01, a23, j);
                } else {
                    ENCODE_STORE4_MASKED(a01, a23, j);
                }
            }
            if (j < j_active) {
                float128 a01 = v_f32_mul_x2_b(LOAD_RELU_128(j, 0), w0, w0);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 1), w1, w1, a01);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 2), w2, w2, a01);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 3), w3, w3, a01);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 4), w4, w4, a01);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 5), w5, w5, a01);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 6), w6, w6, a01);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 7), w7, w7, a01);
                SCALE2(a01, j);
                ENCODE_STORE2_MASKED(a01, j);
                j += 128;
            }
        } else if (H_idx == 4) {
            const float w0 = s_f32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, w_eff));
            const float w1 = s_f32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, w_eff));
            const float w2 = s_f32_ld_g(gen_addr((int5){2, t, 0, 0, 0}, w_eff));
            const float w3 = s_f32_ld_g(gen_addr((int5){3, t, 0, 0, 0}, w_eff));

#pragma nounroll
            for (; j + 512 <= j_full; j += 512) {
                float128 a01, a23, a45, a67;
                COMPUTE_H4_512(j);
                ENCODE_STORE4_VALID(a01, a23, j);
                ENCODE_STORE4_VALID(a45, a67, j + 256);
            }
            for (; j + 256 <= j_active; j += 256) {
                float128 a01, a23;
                COMPUTE_H4_256(j);
                if (j + 256 <= j_full) {
                    ENCODE_STORE4_VALID(a01, a23, j);
                } else {
                    ENCODE_STORE4_MASKED(a01, a23, j);
                }
            }
            if (j < j_active) {
                float128 a01 = v_f32_mul_x2_b(LOAD_RELU_128(j, 0), w0, w0);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 1), w1, w1, a01);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 2), w2, w2, a01);
                a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, 3), w3, w3, a01);
                SCALE2(a01, j);
                ENCODE_STORE2_MASKED(a01, j);
                j += 128;
            }
        } else {
            float wh[16];
            for (int h = 0; h < H_idx; ++h) {
                wh[h] = s_f32_ld_g(gen_addr((int5){h, t, 0, 0, 0}, w_eff));
            }
            for (; j + 256 <= j_active; j += 256) {
                float128 a01 = {0.0f, 0.0f}, a23 = {0.0f, 0.0f};
#pragma nounroll
                for (int h = 0; h < H_idx; ++h) {
                    const float wv = wh[h];
                    ACC_H_256(h, wv, j);
                }
                SCALE4(a01, a23, j);
                ENCODE_STORE4_MASKED(a01, a23, j);
            }
            for (; j < j_active; j += 128) {
                float128 a01 = {0.0f, 0.0f};
#pragma nounroll
                for (int h = 0; h < H_idx; ++h) {
                    const float wv = wh[h];
                    a01 = v_f32_mac_x2_b(LOAD_RELU_128(j, h), wv, wv, a01);
                }
                SCALE2(a01, j);
                ENCODE_STORE2_MASKED(a01, j);
            }
        }

        // Fast causal-masked zero tail [j_active, j_hi).
        for (; j + 256 <= j_hi; j += 256) {
            int5 oc = {j, t, 0, 0, 0};
            v_i32_st_tnsr(oc, ukey_out, z0); oc[0] = j + 64;
            v_i32_st_tnsr(oc, ukey_out, z0); oc[0] = j + 128;
            v_i32_st_tnsr(oc, ukey_out, z0); oc[0] = j + 192;
            v_i32_st_tnsr(oc, ukey_out, z0);
        }
        for (; j < j_hi; j += 64) {
            v_i32_st_tnsr((int5){j, t, 0, 0, 0}, ukey_out, z0);
        }
    }
}
