// mxfp4_mv_body.h: row-group body of mxfp4_mv_gaudi2.c instantiated for NR = 1..2 rows.
// Kept as a macro-parameterized header because tpc-clang 2.7.33 SIGSEGVs on C++ function templates
// over TPC vector register arrays.
static inline void MXFP4_CAT(run_rows_, NR)(
    tensor x,
    tensor codes_lo,
    tensor codes_hi,
    tensor scales,
    tensor out,
    uchar256 lut_fp8,
    int nblk,
    int slot,
    int e_lo,
    int tt,
    int t0,
    int t1,
    int k0,
    int k1,
    int fast_normal,
    float clamp_scale,
    float inv_clamp_scale)
{
    const bool use_hi = (slot >= e_lo);
    const int code_slot = use_hi ? (slot - e_lo) : slot;
    const int Tr[2] = {t0, t1};
    const int Kr[2] = {k0, k1};
    float128 alo[NR], ahi[NR];
    #pragma unroll
    for (int i = 0; i < NR; ++i) {
        alo[i].v1 = 0.0f; alo[i].v2 = 0.0f;
        ahi[i].v1 = 0.0f; ahi[i].v2 = 0.0f;
    }
    bfloat128 x128[NR];
    if (fast_normal) {
        for (int b = 0; b < nblk; ++b) {
            const int sub_dg = b & 3;
            if (sub_dg == 0) {
                const int c0 = 32 * b;
                #pragma unroll
                for (int i = 0; i < NR; ++i) {
                    x128[i] = v_bf16_ld_tnsr_b(XCOORD(c0, Kr[i], Tr[i]), x);
                }
            }
            uchar256 xdg[NR];
            #pragma unroll
            for (int i = 0; i < NR; ++i) {
                if (sub_dg == 0) xdg[i] = MXFP4_BCAST_DG_BF16(x128[i], 0);
                else if (sub_dg == 1) xdg[i] = MXFP4_BCAST_DG_BF16(x128[i], 1);
                else if (sub_dg == 2) xdg[i] = MXFP4_BCAST_DG_BF16(x128[i], 2);
                else xdg[i] = MXFP4_BCAST_DG_BF16(x128[i], 3);
            }
            const uchar256 sb = v_u8_ld_tnsr_b(((int5){0, b, tt, slot, 0}), scales);
            // Native widening puts even and odd channels in separate
            // vectors. Apply the same permutation to scales and weights.
            const ushort256 su = convert_uchar256_to_ushort256(sb, 0);
            const ushort128 sh1 = su.v1 << 7;
            const ushort128 sh2 = su.v2 << 7;
            const float128 sf1 = v_convert_bf16_to_f32_all_b(*(const bfloat128*)&sh1);
            const float128 sf2 = v_convert_bf16_to_f32_all_b(*(const bfloat128*)&sh2);
            float128 blo[NR], bhi[NR];
            #pragma unroll
            for (int i = 0; i < NR; ++i) {
                blo[i].v1 = 0.0f; blo[i].v2 = 0.0f;
                bhi[i].v1 = 0.0f; bhi[i].v2 = 0.0f;
            }
            #pragma unroll 4
            for (int c = 0; c < 32; ++c) {
                const int col = 32 * b + c;
                const int5 cc = {128 * (col & 1), col >> 1, tt, code_slot, 0};
                const uchar256 ub = use_hi
                    ? v_u8_ld_tnsr_b(cc, codes_hi, SW_UNPACK | SW_UNPCK_4_TO_8)
                    : v_u8_ld_tnsr_b(cc, codes_lo, SW_UNPACK | SW_UNPCK_4_TO_8);
                const uchar256 idx = ub | (unsigned char)0x80;
                const uchar256 fp8 = v_u8_shuffle_b(lut_fp8, idx, 0, idx);
                const bfloat256 wv = v_convert_f8_to_bf16_all_b(*(const minifloat256*)&fp8);
                const uchar256 pat = PAT16[c];
                #pragma unroll
                for (int i = 0; i < NR; ++i) {
                    const uchar256 xb_u = v_u8_shuffle_b(xdg[i], pat, 0, pat);
                    const bfloat128 xb = *(const bfloat128*)&xb_u;
                    blo[i] = v_bf16_mac_acc32_b(wv.v1, xb, blo[i]);
                    bhi[i] = v_bf16_mac_acc32_b(wv.v2, xb, bhi[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < NR; ++i) {
                alo[i].v1 = v_f32_mac_b(blo[i].v1, sf1.v1, alo[i].v1);
                alo[i].v2 = v_f32_mac_b(blo[i].v2, sf1.v2, alo[i].v2);
                ahi[i].v1 = v_f32_mac_b(bhi[i].v1, sf2.v1, ahi[i].v1);
                ahi[i].v2 = v_f32_mac_b(bhi[i].v2, sf2.v2, ahi[i].v2);
            }
        }
    } else {
        for (int b = 0; b < nblk; ++b) {
            const int sub_dg = b & 3;
            if (sub_dg == 0) {
                const int c0 = 32 * b;
                #pragma unroll
                for (int i = 0; i < NR; ++i) {
                    x128[i] = v_bf16_ld_tnsr_b(XCOORD(c0, Kr[i], Tr[i]), x);
                }
            }
            uchar256 xdg[NR];
            #pragma unroll
            for (int i = 0; i < NR; ++i) {
                if (sub_dg == 0) xdg[i] = MXFP4_BCAST_DG_BF16(x128[i], 0);
                else if (sub_dg == 1) xdg[i] = MXFP4_BCAST_DG_BF16(x128[i], 1);
                else if (sub_dg == 2) xdg[i] = MXFP4_BCAST_DG_BF16(x128[i], 2);
                else xdg[i] = MXFP4_BCAST_DG_BF16(x128[i], 3);
            }
            const uchar256 sb = v_u8_ld_tnsr_b(((int5){0, b, tt, slot, 0}), scales);
            const ushort256 su = convert_uchar256_to_ushort256(sb, 0);
            #pragma unroll 4
            for (int c = 0; c < 32; ++c) {
                const int col = 32 * b + c;
                const int5 cc = {128 * (col & 1), col >> 1, tt, code_slot, 0};
                const uchar256 ub = use_hi
                    ? v_u8_ld_tnsr_b(cc, codes_hi, SW_UNPACK | SW_UNPCK_4_TO_8)
                    : v_u8_ld_tnsr_b(cc, codes_lo, SW_UNPACK | SW_UNPCK_4_TO_8);
                const ushort256 cu = convert_uchar256_to_ushort256(ub, 0);
                const bfloat128 wlo = mxfp4_decode_128(cu.v1, su.v1);
                const bfloat128 whi = mxfp4_decode_128(cu.v2, su.v2);
                const uchar256 pat = PAT16[c];
                #pragma unroll
                for (int i = 0; i < NR; ++i) {
                    const uchar256 xb_u = v_u8_shuffle_b(xdg[i], pat, 0, pat);
                    const bfloat128 xb = *(const bfloat128*)&xb_u;
                    alo[i] = v_bf16_mac_acc32_b(wlo, xb, alo[i]);
                    ahi[i] = v_bf16_mac_acc32_b(whi, xb, ahi[i]);
                }
            }
        }
    }
    // Restore deinterleaved channels per 128 once for either decode path.
    #pragma unroll
    for (int i = 0; i < NR; ++i) {
        const float128 even = alo[i], odd = ahi[i];
        alo[i].v1 = interleave(even.v1, even.v2, 0);
        alo[i].v2 = interleave(odd.v1, odd.v2, 0);
        ahi[i].v1 = interleave(even.v1, even.v2, 1);
        ahi[i].v2 = interleave(odd.v1, odd.v2, 1);
    }
#ifdef W1
    // Compute clamped ReLU^2 sequentially without unrolling TANH across NR rows so .text stays compact.
    #pragma unroll 1
    for (int i = 0; i < NR; ++i) {
        int5 oc = {256 * tt, Kr[i], Tr[i], 0, 0};
        float128 rlo, rhi;
        rlo.v1 = mxfp4_clamped_relu2_f32(alo[i].v1, clamp_scale, inv_clamp_scale);
        rlo.v2 = mxfp4_clamped_relu2_f32(alo[i].v2, clamp_scale, inv_clamp_scale);
        rhi.v1 = mxfp4_clamped_relu2_f32(ahi[i].v1, clamp_scale, inv_clamp_scale);
        rhi.v2 = mxfp4_clamped_relu2_f32(ahi[i].v2, clamp_scale, inv_clamp_scale);
        v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(rlo, SW_RHNE));
        oc[0] += 128;
        v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(rhi, SW_RHNE));
    }
#else
    (void)clamp_scale;
    (void)inv_clamp_scale;
    #pragma unroll
    for (int i = 0; i < NR; ++i) {
        int5 oc = {256 * tt, Kr[i], Tr[i], 0, 0};
        // Store deinterleaved per 128 channels: [0..63] = even lanes, [64..127] = odd lanes,
        // matching gaudium_ik_w4_comb directly.
        v_f32_st_tnsr(oc, out, alo[i].v1); oc[0] += 64;
        v_f32_st_tnsr(oc, out, alo[i].v2); oc[0] += 64;
        v_f32_st_tnsr(oc, out, ahi[i].v1); oc[0] += 64;
        v_f32_st_tnsr(oc, out, ahi[i].v2);
    }
#endif
}
