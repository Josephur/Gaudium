// dsa_layernorm_gaudi2.c: standard BF16 LayerNorm (with weight + bias, runtime width C % 128 == 0, eps_bits).
// Used for NemoChonk DSA indexer.q_input_norm (Nano C=3072, Flash C=5632, eps=1e-6).
//
// Operands:
//   in0 x bf16 {C, T}
//   in1 w bf16 {C}
//   in2 b bf16 {C}
//   out0 y bf16 {C, T}
// Scalars: eps_bits (IEEE-754 f32 bits). Index space: {T}.
//
// Small-VLM row cache (12 KiB <= 16 KiB VLM with v_rsqrt_f32 SFU LUT): caches the current token's
// x blocks in LN_X[48] (up to C = 6,144 — covers both Nano 3,072 and Flash 5,632), cutting HBM reads
// of x from 3 passes down to 1 streaming pass while keeping bit-exact sequential reductions.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })

static inline uchar256 xor_pat(uchar256 l16, int s) {
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

#define MAX_LN_BLOCKS 48 // up to C = 6,144 (12 KiB <= 16 KiB Small VLM; Nano 24, Flash 44)
__local__ bfloat128 LN_X[MAX_LN_BLOCKS];

void main(tensor x, tensor w, tensor b, tensor y, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    if (isz[0] <= 0) return;
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int C = get_dim_size(x, 0);
    const int blocks = C / 128;
    const float eps = *(const float*)&eps_bits;
    const float inv_c = 1.0f / (float)C;

    if (blocks <= MAX_LN_BLOCKS) {
        for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
            // Pass 1: streaming HBM load into VLM + mean
            int5 xc = {0, t, 0, 0, 0};
            float128 sum;
            sum.v1 = 0.f; sum.v2 = 0.f;
#pragma unroll 4
            for (int i = 0; i < blocks; ++i) {
                const bfloat128 xb = v_bf16_ld_tnsr_b(xc, x, SW_L0CS);
                LN_X[i] = xb;
                const float128 xf = v_convert_bf16_to_f32_all_b(xb);
                sum = v_f32_add_x2_b(sum, xf.v1, xf.v2);
                xc[0] += 128;
            }
            const float64 mean = REDUCE64(sum.v1 + sum.v2, P8, P4, P2, P1) * inv_c;

            // Pass 2: centered variance from VLM (zero HBM reads)
            float128 sq;
            sq.v1 = 0.f; sq.v2 = 0.f;
#pragma unroll 4
            for (int i = 0; i < blocks; ++i) {
                const float128 xf = v_convert_bf16_to_f32_all_b(LN_X[i]);
                const float128 d = v_f32_sub_x2_b(xf, mean, mean);
                sq = v_f32_mac_x2_b(d, d.v1, d.v2, sq, 0, 1, 0);
            }
            const float64 var = REDUCE64(sq.v1 + sq.v2, P8, P4, P2, P1) * inv_c;
            const float64 rstd = v_rsqrt_f32(var + eps);

            // Pass 3: normalize from VLM + affine weight/bias (w and b stay warm in L0/L2)
            int5 oc = {0, t, 0, 0, 0};
            int5 wc = {0, 0, 0, 0, 0};
#pragma unroll 4
            for (int i = 0; i < blocks; ++i) {
                const float128 xf = v_convert_bf16_to_f32_all_b(LN_X[i]);
                const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
                const float128 bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, b));
                const float128 d = v_f32_sub_x2_b(xf, mean, mean);
                const float128 z = v_f32_mul_x2_b(d, rstd, rstd);
                const float128 out = v_f32_mac_x2_b(z, wf.v1, wf.v2, bf, 0, 1, 0);
                v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(out));
                oc[0] += 128;
                wc[0] += 128;
            }
        }
        return;
    }

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        float128 sum;
        sum.v1 = 0.f; sum.v2 = 0.f;
#pragma unroll 8
        for (int i = 0; i < blocks; ++i) {
            const int5 xc = {i * 128, t, 0, 0, 0};
            const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
            sum = v_f32_add_x2_b(sum, xf.v1, xf.v2);
        }
        const float64 mean = REDUCE64(sum.v1 + sum.v2, P8, P4, P2, P1) * inv_c;

        float128 sq;
        sq.v1 = 0.f; sq.v2 = 0.f;
#pragma unroll 8
        for (int i = 0; i < blocks; ++i) {
            const int5 xc = {i * 128, t, 0, 0, 0};
            const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
            const float128 d = v_f32_sub_x2_b(xf, mean, mean);
            sq = v_f32_mac_x2_b(d, d.v1, d.v2, sq, 0, 1, 0);
        }
        const float64 var = REDUCE64(sq.v1 + sq.v2, P8, P4, P2, P1) * inv_c;
        const float64 rstd = v_rsqrt_f32(var + eps);

#pragma unroll 8
        for (int i = 0; i < blocks; ++i) {
            const int c = i * 128;
            const int5 xc = {c, t, 0, 0, 0};
            const int5 wc = {c, 0, 0, 0, 0};
            const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
            const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
            const float128 bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, b));
            const float128 d = v_f32_sub_x2_b(xf, mean, mean);
            const float128 z = v_f32_mul_x2_b(d, rstd, rstd);
            const float128 out = v_f32_mac_x2_b(z, wf.v1, wf.v2, bf, 0, 1, 0);
            v_bf16_st_tnsr(xc, y, v_convert_f32_to_bf16_all_b(out));
        }
    }
}
