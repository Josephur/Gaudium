// Zeros in the rows that a step of several slots has for those without a lane: output bf16 {2048, R},
// with -DFP8 hf8 {4096, R}, with -DF32 f32 {1024, R}. Sixteen distinct channel ranges.
#ifdef FP8
#define LANES 256
#define PUT(at_, pred_) v_f8_st_tnsr(at_, rows, zero, 0, pred_, 0)
#elif defined(F32)
#define LANES 64
#define PUT(at_, pred_) v_f32_st_tnsr(at_, rows, zero, 0, pred_, 0)
#else
#define LANES 128
#define PUT(at_, pred_) v_bf16_st_tnsr(at_, rows, zero, 0, pred_, 0)
#endif
// TODO(rusty-bends-overhaul): every value of the rows is written once.
void main(tensor rows)
{
    const int5 start = get_index_space_offset();
    const int5 size = get_index_space_size();
    const int count = get_dim_size(rows, 1);
#ifdef FP8
    const minifloat256 zero = (minifloat256)v_bf16_mov_b((bf16)0.0f);
#elif defined(F32)
    const float64 zero = v_f32_mov_b(0.0f);
#else
    const bfloat128 zero = v_bf16_mov_b((bf16)0.0f);
#endif
    // Short idle spans need only the first few rows. Predicate their
    // stores directly so a single row pays no loop or remainder cost.
    if (count <= 4) {
        for (int p = start[0]; p < start[0] + size[0]; ++p) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int5 at = {LANES * p, r, 0, 0, 0};
                PUT(at, r < count);
            }
        }
        return;
    }
    for (int p = start[0]; p < start[0] + size[0]; ++p) {
        int5 at = {LANES * p, 0, 0, 0, 0};
#pragma unroll 8
        for (int r = 0; r < count; ++r) {
            PUT(at, 1);
            at[1] += 1;
        }
    }
}
