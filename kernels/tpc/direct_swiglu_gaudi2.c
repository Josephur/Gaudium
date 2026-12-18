// Keep both BF16 scale roundings and the exact SiLU expression. Two
// successive 128-channel slices form a single complete E4M3 store.
// TODO(rusty-bends-overhaul): one point owns 256 consecutive channels
// in one row. The post-activation multiplier is uniform.
// Each 256-channel column loads its scales once. Rows are taken four at a
// time (columns two at a time in a one-row box) so the independent
// exp/reciprocal chains overlap instead of running back to back.
#ifndef SWI_UNROLL
#define SWI_UNROLL 4
#endif
#define SWI(b_, r_, gs0_, gs1_, us0_, us1_)                                                          \
    {                                                                                                \
        const int5 x = {256 * (b_), (r_), 0, 0, 0}, y = {256 * (b_) + 128, (r_), 0, 0, 0};           \
        bfloat128 g0 = v_bf16_mul_b(v_bf16_ld_tnsr_b(x, gate), (gs0_));                              \
        bfloat128 g1 = v_bf16_mul_b(v_bf16_ld_tnsr_b(y, gate), (gs1_));                              \
        bfloat128 u0 = v_bf16_mul_b(v_bf16_ld_tnsr_b(x, up), (us0_));                                \
        bfloat128 u1 = v_bf16_mul_b(v_bf16_ld_tnsr_b(y, up), (us1_));                                \
        bfloat128 z0 = g0 * reciprocal_bf16((bfloat128)1.0f + exp_bf16(-g0));                        \
        bfloat128 z1 = g1 * reciprocal_bf16((bfloat128)1.0f + exp_bf16(-g1));                        \
        bfloat256 q;                                                                                 \
        q.v1 = v_bf16_mul_b(v_bf16_mul_b(z0, u0), scale);                                            \
        q.v2 = v_bf16_mul_b(v_bf16_mul_b(z1, u1), scale);                                            \
        v_f8_st_tnsr(x, result, convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); \
    }
#define SCALES(b_, gs0_, gs1_, us0_, us1_)                                                           \
    const int5 sx##gs0_ = {256 * (b_), 0, 0, 0, 0}, sy##gs0_ = {256 * (b_) + 128, 0, 0, 0, 0};      \
    const bfloat128 gs0_ = v_bf16_ld_tnsr_b(sx##gs0_, gate_s), gs1_ = v_bf16_ld_tnsr_b(sy##gs0_, gate_s); \
    const bfloat128 us0_ = v_bf16_ld_tnsr_b(sx##gs0_, up_s), us1_ = v_bf16_ld_tnsr_b(sy##gs0_, up_s);
void main(tensor gate, tensor up, tensor gate_s, tensor up_s, tensor act_s, tensor result)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const bfloat128 scale = v_bf16_ld_tnsr_b(((int5){0,0,0,0,0}), act_s);
    const int b0 = off[0], b1 = off[0] + size[0], r0 = off[1], r1 = off[1] + size[1];
    if (size[1] == 1) {
        int b = b0;
        for (; b + 2 <= b1; b += 2) {
            SCALES(b, ga0, ga1, ua0, ua1)
            SCALES(b + 1, gb0, gb1, ub0, ub1)
            SWI(b, r0, ga0, ga1, ua0, ua1)
            SWI(b + 1, r0, gb0, gb1, ub0, ub1)
        }
        if (b < b1) {
            SCALES(b, ga0, ga1, ua0, ua1)
            SWI(b, r0, ga0, ga1, ua0, ua1)
        }
        return;
    }
    for (int b = b0; b < b1; ++b) {
        SCALES(b, gs0, gs1, us0, us1)
        int r = r0;
#if SWI_UNROLL >= 4
        for (; r + 4 <= r1; r += 4) {
            SWI(b, r, gs0, gs1, us0, us1) SWI(b, r + 1, gs0, gs1, us0, us1)
            SWI(b, r + 2, gs0, gs1, us0, us1) SWI(b, r + 3, gs0, gs1, us0, us1)
        }
#endif
        for (; r + 2 <= r1; r += 2) { SWI(b, r, gs0, gs1, us0, us1) SWI(b, r + 1, gs0, gs1, us0, us1) }
        if (r < r1) SWI(b, r, gs0, gs1, us0, us1)
    }
}
