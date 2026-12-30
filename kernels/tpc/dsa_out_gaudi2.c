// dsa_out_gaudi2.c: normalizes NemoChonk Sparse MQA PV partials by softmax sum and stores
// linear BF16 output directly ready for wo projection.
//
// Operands:
//   in0 ao_part f32 {256, H_q, T}: P @ Vg (unnormalized)
//   in1 stats   f32 {64, 2, H_q, T}: [:, 1, h, t] = s
//   out0 ao     bf16 {256 * H_q, T}: linear BF16 concatenated over all H_q heads
//
// Index space: {H_q * T}. 4-way interleaved v_reciprocal_f32 (0 VLM spills), X2 mul, SW_L0CS.

static inline float128 mk_f128(float64 a, float64 b) {
    float128 r; r.v1 = a; r.v2 = b; return r;
}

static inline void write_head(tensor ao_part, tensor stats, tensor ao, int h, int t)
{
    const int5 sc = {0, 1, h, t, 0};
    const float64 inv = v_reciprocal_f32(v_f32_ld_tnsr_b(sc, stats, SW_L0CS));
    int5 ac = {0, h, t, 0, 0};
    const float64 a0 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 64;
    const float64 a1 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 128;
    const float64 a2 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 192;
    const float64 a3 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS);
    const float128 lo = v_f32_mul_x2_b(mk_f128(a0, a1), inv, inv);
    const float128 hi = v_f32_mul_x2_b(mk_f128(a2, a3), inv, inv);
    int5 oc = {256 * h, t, 0, 0, 0};
    v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(lo, SW_LINEAR | SW_RHNE));
    oc[0] += 128;
    v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(hi, SW_LINEAR | SW_RHNE));
}

void main(tensor ao_part, tensor stats, tensor ao)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int H_q = get_dim_size(ao_part, 1);

    const int begin = idx[0];
    const int end = begin + isz[0];
    if (isz[0] == 1 && begin < H_q) {
        write_head(ao_part, stats, ao, begin, 0);
        return;
    }
    // TODO(rusty-bends-overhaul): for a power-of-two head count, mask and shift recover pp % H_q and pp / H_q.
    if ((H_q & (H_q - 1)) == 0) {
        const int shift = s_u32_find_first((unsigned)H_q, SW_FIND_ONE | SW_LSB);
        const int mask = H_q - 1;
        int pp = begin;
#pragma nounroll
        for (; pp + 3 < end; pp += 4) {
            const int h0 = (pp + 0) & mask, t0 = (pp + 0) >> shift;
            const int h1 = (pp + 1) & mask, t1 = (pp + 1) >> shift;
            const int h2 = (pp + 2) & mask, t2 = (pp + 2) >> shift;
            const int h3 = (pp + 3) & mask, t3 = (pp + 3) >> shift;
            const float64 s0 = v_f32_ld_tnsr_b((int5){0, 1, h0, t0, 0}, stats, SW_L0CS);
            const float64 s1 = v_f32_ld_tnsr_b((int5){0, 1, h1, t1, 0}, stats, SW_L0CS);
            const float64 s2 = v_f32_ld_tnsr_b((int5){0, 1, h2, t2, 0}, stats, SW_L0CS);
            const float64 s3 = v_f32_ld_tnsr_b((int5){0, 1, h3, t3, 0}, stats, SW_L0CS);
            const float64 inv0 = v_reciprocal_f32(s0);
            const float64 inv1 = v_reciprocal_f32(s1);
            const float64 inv2 = v_reciprocal_f32(s2);
            const float64 inv3 = v_reciprocal_f32(s3);
            {
                int5 ac = {0, h0, t0, 0, 0};
                const float64 a0 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 64;
                const float64 a1 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 128;
                const float64 a2 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 192;
                const float64 a3 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS);
                const float128 lo = v_f32_mul_x2_b(mk_f128(a0, a1), inv0, inv0);
                const float128 hi = v_f32_mul_x2_b(mk_f128(a2, a3), inv0, inv0);
                int5 oc = {256 * h0, t0, 0, 0, 0};
                v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(lo, SW_LINEAR | SW_RHNE)); oc[0] += 128;
                v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(hi, SW_LINEAR | SW_RHNE));
            }
            {
                int5 ac = {0, h1, t1, 0, 0};
                const float64 a0 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 64;
                const float64 a1 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 128;
                const float64 a2 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 192;
                const float64 a3 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS);
                const float128 lo = v_f32_mul_x2_b(mk_f128(a0, a1), inv1, inv1);
                const float128 hi = v_f32_mul_x2_b(mk_f128(a2, a3), inv1, inv1);
                int5 oc = {256 * h1, t1, 0, 0, 0};
                v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(lo, SW_LINEAR | SW_RHNE)); oc[0] += 128;
                v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(hi, SW_LINEAR | SW_RHNE));
            }
            {
                int5 ac = {0, h2, t2, 0, 0};
                const float64 a0 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 64;
                const float64 a1 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 128;
                const float64 a2 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 192;
                const float64 a3 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS);
                const float128 lo = v_f32_mul_x2_b(mk_f128(a0, a1), inv2, inv2);
                const float128 hi = v_f32_mul_x2_b(mk_f128(a2, a3), inv2, inv2);
                int5 oc = {256 * h2, t2, 0, 0, 0};
                v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(lo, SW_LINEAR | SW_RHNE)); oc[0] += 128;
                v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(hi, SW_LINEAR | SW_RHNE));
            }
            {
                int5 ac = {0, h3, t3, 0, 0};
                const float64 a0 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 64;
                const float64 a1 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 128;
                const float64 a2 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS); ac[0] = 192;
                const float64 a3 = v_f32_ld_tnsr_b(ac, ao_part, SW_L0CS);
                const float128 lo = v_f32_mul_x2_b(mk_f128(a0, a1), inv3, inv3);
                const float128 hi = v_f32_mul_x2_b(mk_f128(a2, a3), inv3, inv3);
                int5 oc = {256 * h3, t3, 0, 0, 0};
                v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(lo, SW_LINEAR | SW_RHNE)); oc[0] += 128;
                v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(hi, SW_LINEAR | SW_RHNE));
            }
        }
        for (; pp < end; ++pp) {
            write_head(ao_part, stats, ao, pp & mask, pp >> shift);
        }
    } else {
        for (int pp = begin; pp < end; ++pp) {
            const int t = pp / H_q;
            write_head(ao_part, stats, ao, pp - t * H_q, t);
        }
    }
}
