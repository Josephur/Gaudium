// The five layer taps of a step of one row a lane, reduced as direct_q4_taps does it, for a drafter that
// reads them later. Inputs {8192,T}, places {T}, output {2048, 5*DEPTH*T}: row r goes to place at[r] of its
// first tap and DEPTH places on for each of the others; a negative place keeps nothing of the row.
// Sixteen distinct channel ranges.
// TODO(rusty-bends-overhaul): no two rows of a launch share a place, and a row with none writes nothing.
#define TAP(INPUT) do { \
    int5 q = {x, r, 0, 0, 0}; \
    bfloat128 a = v_bf16_ld_tnsr_b(q, INPUT); q[0] += 2048; \
    bfloat128 b = v_bf16_ld_tnsr_b(q, INPUT); q[0] += 2048; \
    bfloat128 c = v_bf16_ld_tnsr_b(q, INPUT); q[0] += 2048; \
    bfloat128 d = v_bf16_ld_tnsr_b(q, INPUT); \
    bfloat128 ab = v_bf16_add_b(a, b); \
    bfloat128 cd = v_bf16_add_b(c, d); \
    bfloat128 z = v_bf16_add_b(ab, cd); \
    v_bf16_st_tnsr(to, kept, v_bf16_mul_b(z, (bfloat128)quarter)); \
    to[1] += depth; \
} while (0)

void main(tensor r0, tensor r1, tensor r2, tensor r3, tensor r4, tensor at, tensor kept, int rows, int depth)
{
    const int5 start = get_index_space_offset();
    const int5 size = get_index_space_size();
    const bf16 quarter = (bf16)0.25f;
    for (int r = 0; r < rows; ++r) {
        int5 w = {r, 0, 0, 0, 0};
        const int place = s_i32_ld_g(gen_addr(w, at));
        if (place < 0)
            continue;
        for (int p = start[0]; p < start[0] + size[0]; ++p) {
            const int x = p * 128;
            int5 to = {x, place, 0, 0, 0};
            TAP(r0);
            TAP(r1);
            TAP(r2);
            TAP(r3);
            TAP(r4);
        }
    }
}
