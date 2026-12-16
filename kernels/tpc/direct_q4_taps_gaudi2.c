// Five layer taps, each reduced in the same pair order and with the
// same intermediate BF16 stores as the four-branch training graph.
// Inputs {8192,T}, outputs {2048,T}. Sixteen distinct channel ranges.
// TODO(rusty-bends-overhaul): every launch writes each 128-lane range once.
#define TAP(INPUT, OUTPUT) do { \
    int5 q = {x, r, 0, 0, 0}; \
    bfloat128 a = v_bf16_ld_tnsr_b(q, INPUT); q[0] += 2048; \
    bfloat128 b = v_bf16_ld_tnsr_b(q, INPUT); q[0] += 2048; \
    bfloat128 c = v_bf16_ld_tnsr_b(q, INPUT); q[0] += 2048; \
    bfloat128 d = v_bf16_ld_tnsr_b(q, INPUT); \
    bfloat128 ab = v_bf16_add_b(a, b); \
    bfloat128 cd = v_bf16_add_b(c, d); \
    bfloat128 z = v_bf16_add_b(ab, cd); \
    q[0] = x; \
    v_bf16_st_tnsr(q, OUTPUT, v_bf16_mul_b(z, (bfloat128)quarter)); \
} while (0)

void main(tensor r0, tensor r1, tensor r2, tensor r3, tensor r4,
          tensor h0, tensor h1, tensor h2, tensor h3, tensor h4, int rows)
{
    const int5 start = get_index_space_offset();
    const int5 size = get_index_space_size();
    const bf16 quarter = (bf16)0.25f;
    for (int p = start[0]; p < start[0] + size[0]; ++p) {
        int x = p * 128;
        for (int r = 0; r < rows; ++r) {
            TAP(r0, h0);
            TAP(r1, h1);
            TAP(r2, h2);
            TAP(r3, h3);
            TAP(r4, h4);
        }
    }
}
