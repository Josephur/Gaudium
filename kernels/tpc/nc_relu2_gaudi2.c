// gaudium_nc_relu2 / gaudium_nc_relu2_p2: NemoChonk clamped squared-ReLU activation on dense /
// shared / MME expert tensors.
//   y = bf16_rne(relu(clamp_scale * tanh(f32(x) / clamp_scale))^2)   (NaN propagated)
//
// Default (`nc_relu2_gaudi2.o`):
//   in0  x bf16 {N, T}   (N multiple of 128)
//   out0 y bf16 {N, T}
//   With x {2*N, T} the kernel copies bit for bit and does not activate: rows t with (t & 4) == 0
//   take the first N columns of x, the others the last N (see below).
// -DPIECES2 (`nc_relu2_p2_gaudi2.o`): joins 2 contiguous output-column halves into dense y:
//   in0  x0 bf16 {N/2, T}
//   in1  x1 bf16 {N/2, T}
//   out0 y  bf16 {N, T}
// Index space: {N / 128, T}.
// Scalar: clamp_bits (f32 bits, e.g. 16.0f).
#include "mxfp4_common.h"

// Split the two-piece input at the seam once per row, so adjacent
// vectors can run independent tanh evaluations without a per-load branch.
static inline void activate(tensor x, tensor y, int t, int start, int end, int base,
                            float clamp_scale, float inv_clamp_scale)
{
#pragma unroll 2
    for (int b = start; b < end; ++b) {
        const int5 src = {128 * (b - base), t, 0, 0, 0};
        const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(src, x));
        float128 yf;
        yf.v1 = mxfp4_clamped_relu2_f32(xf.v1, clamp_scale, inv_clamp_scale);
        yf.v2 = mxfp4_clamped_relu2_f32(xf.v2, clamp_scale, inv_clamp_scale);
        v_bf16_st_tnsr((int5){128 * b, t, 0, 0, 0}, y, v_convert_f32_to_bf16_all_b(yf, SW_RHNE));
    }
}

#ifdef PIECES2
void main(tensor x0, tensor x1, tensor y, int clamp_bits)
#else
void main(tensor x, tensor y, int clamp_bits)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const float clamp_scale = *(const float*)&clamp_bits;
    const float inv_clamp_scale = 1.0f / clamp_scale;
    const int end = off[0] + sz[0];
#ifdef PIECES2
    const int half_b = get_dim_size(x0, 0) / 128;
#else
    // A two-slot MME product contains both experts' columns for every
    // row. In this mode copy the matching half bit for bit. The regular
    // activation, when needed, runs separately on the dense result.
    const int width = get_dim_size(y, 0);
    if (get_dim_size(x, 0) == 2 * width) {
        for (int t = off[1]; t < off[1] + sz[1]; ++t) {
            const int start = (t & 4) ? width : 0;
            for (int b = off[0]; b < end; ++b) {
                const int5 src = {start + 128 * b, t, 0, 0, 0};
                v_bf16_st_tnsr((int5){128 * b, t, 0, 0, 0}, y, v_bf16_ld_tnsr_b(src, x));
            }
        }
        return;
    }
#endif
    for (int t = off[1]; t < off[1] + sz[1]; ++t) {
#ifdef PIECES2
        activate(x0, y, t, off[0], s_i32_min(end, half_b), 0, clamp_scale, inv_clamp_scale);
        activate(x1, y, t, s_i32_max(off[0], half_b), end, half_b, clamp_scale, inv_clamp_scale);
#else
        activate(x, y, t, off[0], end, 0, clamp_scale, inv_clamp_scale);
#endif
    }
}
