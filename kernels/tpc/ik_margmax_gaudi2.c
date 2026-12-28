// gaudium_ik_margmax: the greedy token of one row of the block drafter's head: the arg-max over the first NV ids of
//   z = bf16( base[:, col] + bias + bf )          (f32 sum, one rounding; the logit soft cap is monotonic and left out)
// the LOWEST id among equal maxima (the rule of gaudium_ik_argmax). Any non-finite value (NaN or +/-Inf) in 0..NV forces
// the output to 0 (NO_PICK); padded elements beyond NV are ignored.
//  in0 base bf16 {V, TR}: the block rows' logits over the unembedding (column col)   in1 bias bf16 {V, 1}: the fold of the head's
//  latent through the unembedding   in2 bf bf16 {V}: the fold of the latent map's bias      out0 idx int32 {1, 1}
//  index space {1}.   scalars: col, NV (0: every row)
#include "ik_argmax.h"

#define READ_BLOCK(j) ({ \
    const int5 c = {128 * (j), col, 0, 0, 0}, c0 = {128 * (j), 0, 0, 0, 0}; \
    const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, base)); \
    const float128 y = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, bias)); \
    const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, bf)); \
    RBF(x.v1 + y.v1 + f.v1, x.v2 + y.v2 + f.v2); \
})

void main(tensor base, tensor bias, tensor bf, tensor idx_out, int col, int NV)
{
    IK_PATS
    const int V = (NV > 0 && NV < get_dim_size(base, 0)) ? NV : get_dim_size(base, 0);
    const int5 oc = {0, 0, 0, 0, 0};
    v_i32_st_tnsr(oc, idx_out, IK_ARGMAX(V));
}
