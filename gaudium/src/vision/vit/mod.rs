//! Vision tower on the card: three recipes per patch count `N`, launched per image.
//!
//! - `g_vit_patch_N`: `x0 = pix {row, N} . W_patch + b + pos {H, N}`. The patch convolution has
//!   stride = kernel, so it is one MME GEMM over the processor's patch rows.
//! - `g_vit_block_N`: ONE generic block recipe, launched `depth` times and bound at launch to
//!   block `l`'s weights (`vb_*` -> `V<l>_*`). A whole tower in one graph would compile
//!   superlinearly; a generic block compiles once per image size. Inside: LayerNorm, five GEMMs
//!   (q, k, v and the `rotate_half` twins of q / k), the 2-D rotary product in F32, heads moved
//!   to the batch dimension, per-head `batch_gemm` scores in F32, softmax, `P . V`, projection,
//!   residual, LayerNorm, MLP with GELU, residual.
//! - `g_vit_merge_N`: LayerNorm, view `{4H, N / 4}` (patch rows arrive in 2x2 merge order, so
//!   four consecutive rows are one block), fc1, GELU, fc2 -> decoder embeddings `{HID, N / 4}`.
//!
//! Every activation is a persistent tensor, so the tower's device memory is known exactly from
//! the graph description before anything is compiled or allocated: weights and activation
//! buffers (sized for the largest admitted image) join the engine's up-front HBM plan, and
//! recipes for other image sizes compiled later bind the same buffers and the shared workspace.
//! Attention is bidirectional inside one image; images run one after another.

mod graphs;
mod plan;
mod runtime;
#[cfg(test)]
mod tests;

pub use graphs::{build_vit_block_graph, build_vit_merge_graph, build_vit_patch_graph};
pub use plan::{VisionMemoryPlan, VisionTower};

/// Weight kinds of one block, as `vb_<kind>` in the generic recipe and `V<l>_<kind>` on the card.
pub const BLOCK_WEIGHTS: &[&str] = &[
    "n1_w", "n1_b", "q_W", "q_b", "k_W", "k_b", "v_W", "v_b", "qr_W", "qr_b", "kr_W", "kr_b",
    "o_W", "o_b", "n2_w", "n2_b", "fc1_W", "fc1_b", "fc2_W", "fc2_b",
];

/// Tensors bound per launch to the block ping-pong buffers or the embedding buffer.
pub(super) const CHAIN_TENSORS: &[&str] = &["v_x0", "vb_x_in", "vb_x_out", "vm_x_in", "v_merged"];

/// Rows of the request RoPE table kept valid past `prompt + max_new` (`rope::ROW_MARGIN`).
pub const ROPE_ROW_MARGIN: usize = crate::engine::rope::ROW_MARGIN;

/// Host pinned staging buffer for per-image inputs.
pub(super) const VISION_STAGE_BYTES: usize = 8 * 1024 * 1024;
