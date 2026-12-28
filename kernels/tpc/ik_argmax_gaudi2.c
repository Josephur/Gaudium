// gaudium_ik_argmax: the index of the largest of the first NV values of each column, the LOWEST index among equal maxima: the greedy
// readout of the Inkling 2 family. The unembedding is stored padded to a multiple of 128 rows; the rows beyond the vocabulary the model
// can emit are not candidates. The rule holds for any sign of the logits.
//  in0 x bf16 {V, T}   out0 idx int32 {1, T}.   index space {T}: one member scans one column.   scalar: NV (0: every row of x)
// Per f32 lane: the largest value so far and the block where it first appeared (replaced only by a strictly larger one); then the
// maximum over the lanes and the smallest index among the lanes that hold it. Indices are kept as f32 (exact below 2^24). Any
// non-finite value (NaN or +/-Inf) in 0..NV forces the column's output to 0 (NO_PICK); padded elements beyond NV are ignored.
#include "ik_argmax.h"

#define READ_BLOCK(j) ({ \
    const int5 c = {128 * (j), t, 0, 0, 0}; \
    v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x)); \
})

void main(tensor x, tensor idx, int NV)
{
    const int5 ix = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const int V = (NV > 0 && NV < get_dim_size(x, 0)) ? NV : get_dim_size(x, 0);
    for (int t = ix[0]; t < ix[0] + isz[0]; ++t) {
        const int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr(oc, idx, IK_ARGMAX(V));
    }
}
