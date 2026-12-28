// dsa_out_gaudi2.c: normalizes NemoChonk Sparse MQA PV partials by softmax sum and stores
// linear BF16 output directly ready for wo projection.
//
// Operands:
//   in0 ao_part f32 {256, H_q, T}: P @ Vg (unnormalized)
//   in1 stats   f32 {64, 2, H_q, T}: [:, 1, h, t] = s
//   out0 ao     bf16 {256 * H_q, T}: linear BF16 concatenated over all H_q heads
//
// Index space: {H_q * T}. Single SFU LUT (v_reciprocal_f32), zero VLM arrays.

static inline void write_head(tensor ao_part, tensor stats, tensor ao, int h, int t)
{
    const int5 sc = {0, 1, h, t, 0};
    const float64 inv = v_reciprocal_f32(v_f32_ld_tnsr_b(sc, stats));

    int5 ac = {0, h, t, 0, 0};
    float128 lo, hi;
    lo.v1 = v_f32_ld_tnsr_b(ac, ao_part) * inv; ac[0] = 64;
    lo.v2 = v_f32_ld_tnsr_b(ac, ao_part) * inv; ac[0] = 128;
    hi.v1 = v_f32_ld_tnsr_b(ac, ao_part) * inv; ac[0] = 192;
    hi.v2 = v_f32_ld_tnsr_b(ac, ao_part) * inv;

    int5 oc = {256 * h, t, 0, 0, 0};
    v_bf16_st_tnsr(oc, ao, convert_float128_to_bfloat128(lo, SW_LINEAR | SW_RHNE));
    oc[0] = 256 * h + 128;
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
        if (isz[0] >= 8) {
            #pragma unroll(8)
            for (int pp = begin; pp < end; ++pp) {
                write_head(ao_part, stats, ao, pp & (H_q - 1), pp >> shift);
            }
            return;
        }
        #pragma unroll(2)
        for (int pp = begin; pp < end; ++pp) {
            write_head(ao_part, stats, ao, pp & (H_q - 1), pp >> shift);
        }
    } else {
        for (int pp = begin; pp < end; ++pp) {
            const int t = pp / H_q;
            write_head(ao_part, stats, ao, pp - t * H_q, t);
        }
    }
}
