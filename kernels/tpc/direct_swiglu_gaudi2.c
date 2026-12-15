// Keep both BF16 scale roundings and the exact SiLU expression. Two
// successive 128-channel slices form a single complete E4M3 store.
// TODO(rusty-bends-overhaul): one point owns 256 consecutive channels
// in one row. The post-activation multiplier is uniform.
void main(tensor gate, tensor up, tensor gate_s, tensor up_s, tensor act_s, tensor result)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const bfloat128 scale = v_bf16_ld_tnsr_b(((int5){0,0,0,0,0}), act_s);
    for (int r = off[1]; r < off[1]+size[1]; ++r) {
        for (int b = off[0]; b < off[0]+size[0]; ++b) {
            const int5 x = {256*b,r,0,0,0}, y = {256*b+128,r,0,0,0};
            const int5 sx = {256*b,0,0,0,0}, sy = {256*b+128,0,0,0,0};
            bfloat128 g0 = v_bf16_mul_b(v_bf16_ld_tnsr_b(x,gate),v_bf16_ld_tnsr_b(sx,gate_s));
            bfloat128 g1 = v_bf16_mul_b(v_bf16_ld_tnsr_b(y,gate),v_bf16_ld_tnsr_b(sy,gate_s));
            bfloat128 u0 = v_bf16_mul_b(v_bf16_ld_tnsr_b(x,up),v_bf16_ld_tnsr_b(sx,up_s));
            bfloat128 u1 = v_bf16_mul_b(v_bf16_ld_tnsr_b(y,up),v_bf16_ld_tnsr_b(sy,up_s));
            bfloat128 z0 = g0 * reciprocal_bf16((bfloat128)1.0f + exp_bf16(-g0));
            bfloat128 z1 = g1 * reciprocal_bf16((bfloat128)1.0f + exp_bf16(-g1));
            bfloat256 q;
            q.v1 = v_bf16_mul_b(v_bf16_mul_b(z0,u0),scale);
            q.v2 = v_bf16_mul_b(v_bf16_mul_b(z1,u1),scale);
            v_f8_st_tnsr(x,result,convert_bfloat256_to_minifloat256(q,SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
    }
}
