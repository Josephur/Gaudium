// gaudium_mg_copy: plain BF16 copy {C, T} -> {C, T} (hidden-state taps and
// other span-to-span moves). C is a multiple of 128. index space {T}.

void main(tensor x, tensor y)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int C = get_dim_size(x, 0);

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        // Issue eight independent loads before consuming the first result.
        const int blocks = C / 1024;
        for (int i = 0; i < blocks; ++i) {
            const int k = 1024 * i;
#define LD(i_) const bfloat128 v##i_ = v_bf16_ld_tnsr_b(((int5){k + 128 * i_, t, 0, 0, 0}), x);
#define ST(i_) v_bf16_st_tnsr(((int5){k + 128 * i_, t, 0, 0, 0}), y, v##i_);
            LD(0) LD(1) LD(2) LD(3) LD(4) LD(5) LD(6) LD(7)
            ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7)
#undef LD
#undef ST
        }
        for (int k = 1024 * blocks; k < C; k += 128) {
            const bfloat128 v = v_bf16_ld_tnsr_b(((int5){k, t, 0, 0, 0}), x);
            v_bf16_st_tnsr(((int5){k, t, 0, 0, 0}), y, v);
        }
    }
}
