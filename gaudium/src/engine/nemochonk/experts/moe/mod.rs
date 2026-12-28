//! Shortcut Latent MoE block (`E`) and single-stream MTP MoE layer (`mtp_layers.0`) on the
//! Direct-SCAL engine for any geometry described by [`NemoChonkSpec`] (Nano, Flash, MTP, or
//! synthetic shapes) and any row width `T >= 1` (1-row decode, drafted rows, multi-lane batches,
//! and wide prompt tiles).
//!
//! Exact block arithmetic (see `.agents/handin/nemochonk-arithmetic.md` §2, §6, §7):
//! 1. Shortcut routed reader reads `r_block_in` (`BlockInput`) with `shortcut_moe_reader` +
//!    `shortcut_moe_pre_norm` -> `h_shortcut [D, T]`.
//! 2. Router GEMM `h_shortcut * gate^T` in FP32 -> `logits [E, T]`, then `nc_route` (`nc_route_p`
//!    at `T == 1`) with either score-space (`flags = 0`, Nano) or logit-space (`flags = 1`, Flash)
//!    load-balancing bias, normalized unbiased sigmoid weights * `routed_scale`.
//! 3. Down-projection `z_lat = h_shortcut * down_proj^T [d_lat, T]` (runs in parallel with router).
//! 4. Routed MXFP4 experts (reusing `ik_w4_plan` and `ik_w4_comb`, with split `codes_lo`/`codes_hi`
//!    halves so pools up to 4 GiB such as Flash 422B's 2.625 GiB stay below Gaudi 2's 2 GiB U8 limit):
//!    `mxfp4_mv_w1` (fused clamped ReLU^2) -> `mxfp4_mv_w2` -> `ik_w4_comb`.
//! 5. Latent RMSNorm (`ga_rmsnorm`, applied AFTER combine and BEFORE up-projection!) ->
//!    Up-projection `u_routed = y_lat_norm * up_proj^T [D, T]`.
//! 6. Shared expert reads `r_post_mixer` (`PostMixer`) with `ffn_connection.reader` + `ffn_norm`
//!    -> `w1` -> clamped ReLU^2 -> `w2` -> `u_shared [D, T]` (in BF16 or Gaudi 2 FP8-143).
//! 7. Fused wide-residual write (`nc_wres_write2` or `nc_wres_write2_s`) updates `r_post_mixer`
//!    with `u_routed + u_shared` and learned per-stream write/retention factors -> `r_out [D, S, T]`.

mod block;
mod config;
mod mtp;
mod shortcut;
mod stages;

pub use block::{NemoChonkExpertsBlock, MOE_FP8_REQUIRED_KERNELS, MOE_REQUIRED_KERNELS};
pub use config::{MoeBlockConfig, MoeScratchLayout};
pub use mtp::{emit_mtp_moe, MtpMoeConfig, MtpMoeScratchLayout};
pub use shortcut::emit_shortcut_moe;
pub(crate) use stages::{
    emit_bf16_nk_rows, emit_routed_moe_core, emit_shared_bf16_core, emit_shared_fp8_bf16, emit_shared_fp8_core,
    mv_stride_m, RoutedCoreParams, RoutedCoreScratch, RoutedCoreWeights,
};

/// Maximum token rows processed in one MoE scratch slice (matches canonical wide prompt tile
/// `T = 1,024`), while keeping every row's arithmetic bit-identical.
pub const MAX_MOE_CHUNK_ROWS: u32 = 1024;
