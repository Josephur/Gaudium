//! Direct-SCAL engine for Meta Muse Glimmer 1.5 30B (BF16, 1 lane, up to 1,048,576 context, greedy or sampled).
//! One lane can verify 16-row blocks drafted by the DFlash2 assistant or a DFusion seed.
//! Uses stock `ea2502fe...` MME firmware via `g2cf-exec` with zero Synapse calls or fallback.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod abi;
pub mod batch;
mod catalog;
mod engine;
mod fp8w;
mod fusion;
mod layout;
mod product;
mod runtime;
mod sample;
mod spec;
mod verify;
pub mod worker;

#[allow(unused_imports)]
pub use engine::{descriptor, load, load_spec, serving_bytes, serving_bytes_for};
pub use verify::verify_stage3_and_4;

pub(super) type Error = Box<dyn std::error::Error>;
pub(super) type Result<T> = std::result::Result<T, Error>;

pub(super) const HIDDEN: u32 = 6656;
pub(super) const INTER: u32 = 19968;
pub(super) const Q_DIM: u32 = 4096;
pub(super) const KV_DIM: u32 = 256;
pub(super) const N_KV_HEADS: u32 = 2;
pub(super) const HEAD_DIM: u32 = 128;
pub(super) const N_LAYERS: usize = 52;
pub(super) const VOCAB: usize = 202_048;
/// Padded to a multiple of 512 (395 * 512) for `Gemm::bf16_long_nk` and 256-lane softcap.
pub(super) const VOCAB_PAD: u32 = 202_240;
pub(super) const SLIDING_WINDOW: u32 = 2048;
/// Physical ring size for all sliding-window KV caches (39 target SWA layers +
/// 5 DFlash2 drafter layers). Must be a multiple of 128 and >= SLIDING_WINDOW +
/// max block width (256) + max speculative rewind (16) so ring wrap never
/// aliases any key inside the active 2048-token window.
// TODO(rusty-bends-overhaul): prove SWA_RING >= SLIDING_WINDOW + MAX_BLOCK + MAX_REWIND
// and SWA_RING % 128 == 0 prevent ring wrap aliasing across partial spec acceptance.
pub(super) const SWA_RING: u32 = 2560;
/// Full model maximum context length (`max_position_embeddings` = 1,048,576).
pub(super) const MAX_CTX: u32 = 1_048_576;
/// Global-attention K/softmax chunk length (16,384 keys per chunk -> 64 chunks across 1M).
pub(super) const KV_CHUNK: u32 = 16_384;
/// Global-attention V/PV half-chunk length (8,192 keys, matching the MME BF16 K limit).
pub(super) const PV_CHUNK: u32 = 8192;
/// Total global-attention 16K chunks across `MAX_CTX` (64 * 16384 = 1,048,576).
pub(super) const MAX_CHUNKS: u32 = MAX_CTX / KV_CHUNK;
/// Total global-attention 8K V half-chunks across `MAX_CTX` (128 * 8192 = 1,048,576).
pub(super) const MAX_V_CHUNKS: u32 = MAX_CTX / PV_CHUNK;
pub(super) const RMS_EPS: f32 = 1e-5;
pub(super) const POST_NORM_EPS: f32 = 1e-8;
pub(super) const QK_SCALE: f32 = 3.87;
pub(super) const OUT_MULT: f32 = 0.19611613513818404;
pub(super) const SOFTCAP: f32 = 20.0;
pub(super) const ROPE_THETA: f64 = 500_000.0;
/// `128.0_f32.sqrt().recip()` = 0.08838834764831845
pub(super) const ATTN_SCALE: f32 = 0.088_388_35;

pub(super) const fn is_full_layer(layer: usize) -> bool {
    (layer + 1) % 4 == 0
}

/// Block rows processed by one speculative verify / prefill pass.
pub(super) const ROWS: u32 = 16;
/// High-M chunked prefill rows (`Gemm::bf16_panel_nk(512, ..).with_panel_walk(512, n, false)`).
pub(super) const PREFILL_ROWS: u32 = 512;
/// Sub-block width for prefill attention (`16 * 64 = 1024` query rows per KV head, 8 sub-blocks per 512).
pub(super) const PF_SUB: u32 = 64;
pub(super) const PF_SUBS: usize = (PREFILL_ROWS / PF_SUB) as usize;
pub(super) const PF_M_ATTN: u32 = 16 * PF_SUB;
/// SWA prefill sub-block width (`16 * 64 = 1024` query rows per KV head, 8 sub-blocks per 512).
pub(super) const PF_SWA_SUB: u32 = 64;
pub(super) const PF_SWA_SUBS: usize = (PREFILL_ROWS / PF_SWA_SUB) as usize;
pub(super) const PF_SWA_M_ATTN: u32 = 16 * PF_SWA_SUB;
/// Number of drafted tokens per 16-row DFlash2 block (row 0 = anchor, rows 1..16 = drafts).
pub(super) const DRAFT_K: usize = (ROWS - 1) as usize;
/// Target layers whose residual-stream outputs feed the DFlash2 drafter
/// (`dflash_config.target_layer_ids` of the assistant checkpoint).
pub(super) const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
/// DFlash2 drafter geometry (`DFlash2DraftModel`, model_type qwen3).
pub(super) const DG_LAYERS: usize = 5;
pub(super) const DG_Q_HEADS: u32 = 32;
pub(super) const DG_KV_HEADS: u32 = 8;
pub(super) const DG_KV_DIM: u32 = DG_KV_HEADS * HEAD_DIM;
pub(super) const DG_Q_DIM: u32 = DG_Q_HEADS * HEAD_DIM;
pub(super) const DG_FC_IN: u32 = 5 * HIDDEN;
pub(super) const DG_KP: u32 = 1664;
pub(super) const DG_MASK_TOKEN: u32 = 201_818;
pub(super) const SELECTOR_RANK: u32 = 256;
pub(super) const SELECTOR_TOPK: usize = 16;

pub(super) fn default_kernels_dir() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var("GAUDIUM_MG_KERNELS") {
        return std::path::PathBuf::from(dir);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("mg-kernels");
            if candidate.is_dir() {
                return candidate;
            }
        }
    }
    std::path::PathBuf::from("build/mg-kernels")
}
