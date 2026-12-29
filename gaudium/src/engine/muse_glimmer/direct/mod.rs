//! Direct-SCAL engine for Meta Muse Glimmer 1.5 30B (BF16, 1 lane, up to 1,048,576 context, greedy or sampled).
//! One lane can verify 16-row blocks drafted by the DFlash2 assistant or a DFusion seed.
//! Uses stock `ea2502fe...` MME firmware via `g2cf-exec` with zero Synapse calls or fallback.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod abi;
pub mod batch;
mod catalog;
mod engine;
mod fusion;
mod joint;
mod layout;
mod product;
mod prompt;
mod rotate;
#[cfg(feature = "rapid-family")]
pub(crate) mod rapid;
mod runtime;
mod sample;
mod spec;
#[cfg(test)]
pub(crate) use spec::draft_headers;
#[cfg(test)]
pub(crate) fn assistant_spec_info_for_test() -> Option<crate::engine::shared::spec::SpecInfo> {
    fusion::Mode::Assistant.info(layout::Drafter::Bf16)
}
mod taps;
mod verify;
pub mod worker;

#[allow(unused_imports)]
pub(crate) use engine::{admit_load, drafter_fp8, formats_of, serving_lanes, with_assistant};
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
/// Columns of the vocabulary in one product of a readout. The walk of 16 rows or fewer takes as many in one go, so the
/// products of the blocks read the weights as one product does, and the cap of a block runs beside the product of the next.
pub(super) const HEAD_BLOCK: u32 = 32_768;
pub(super) const HEAD_BLOCKS: usize = VOCAB_PAD.div_ceil(HEAD_BLOCK) as usize;
/// The columns of block `j`.
// TODO(rusty-bends-overhaul): the blocks cover the padded vocabulary once, each a multiple of 512 columns.
pub(super) const fn head_columns(j: usize) -> u32 {
    let left = VOCAB_PAD - j as u32 * HEAD_BLOCK;
    if left < HEAD_BLOCK { left } else { HEAD_BLOCK }
}
pub(super) const SLIDING_WINDOW: u32 = 2048;
/// Physical ring size for all sliding-window KV caches (39 target SWA layers +
/// 5 DFlash2 drafter layers). Must be a multiple of 128 and >= SLIDING_WINDOW +
/// max block width (256) + max speculative rewind (16) so ring wrap never
/// aliases any key inside the active 2048-token window.
// TODO(rusty-bends-overhaul): prove SWA_RING >= SLIDING_WINDOW + MAX_BLOCK + MAX_REWIND
// and SWA_RING % 128 == 0 prevent ring wrap aliasing across partial spec acceptance.
pub(super) const SWA_RING: u32 = 2560;
/// Full model maximum context length (`max_position_embeddings` = 1,048,576).
pub(crate) const MAX_CTX: u32 = 1_048_576;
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
/// Blocks of columns the gate, up and activation of a prompt tile's MLP run in: the activation of one runs beside the products
/// of the next, so that only the last one's holds up the down projection.
pub(super) const PF_MLP_BLOCKS: usize = 3;
pub(super) const PF_MLP_BLOCK: u32 = INTER / PF_MLP_BLOCKS as u32;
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

/// The directory of this engine's kernels: `GAUDIUM_MG_KERNELS`, else `asked` (`--kernels`) where it
/// holds them, else `mg-kernels` beside the binary, else `build/mg-kernels`.
pub(super) fn kernels_dir(asked: &std::path::Path) -> std::path::PathBuf {
    let beside = std::env::current_exe().ok().and_then(|exe| Some(exe.parent()?.join("mg-kernels")));
    pick_kernels(std::env::var_os("GAUDIUM_MG_KERNELS").filter(|v| !v.is_empty()).map(Into::into), asked, beside)
}

fn pick_kernels(named: Option<std::path::PathBuf>, asked: &std::path::Path, beside: Option<std::path::PathBuf>) -> std::path::PathBuf {
    named
        .or_else(|| asked.join("mg_embed_gaudi2.o").is_file().then(|| asked.to_path_buf()))
        .or_else(|| beside.filter(|d| d.is_dir()))
        .unwrap_or_else(|| "build/mg-kernels".into())
}

#[test]
fn the_kernels_come_from_the_variable_then_the_option_then_beside_the_binary() {
    let root = std::env::temp_dir().join(format!("gaudium-mg-kernels-{}", std::process::id()));
    let (asked, beside, bare) = (root.join("asked"), root.join("beside"), root.join("bare"));
    for d in [&asked, &beside, &bare] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(asked.join("mg_embed_gaudi2.o"), "").unwrap();
    let pick = |named: Option<&str>, asked: &std::path::Path, beside: &std::path::Path| pick_kernels(named.map(Into::into), asked, Some(beside.into()));
    assert_eq!(pick(Some("named"), &asked, &beside), std::path::PathBuf::from("named"));
    assert_eq!(pick(None, &asked, &beside), asked);
    // a directory without this engine's kernels, or none, changes nothing
    assert_eq!(pick(None, &bare, &beside), beside);
    assert_eq!(pick(None, "".as_ref(), &beside), beside);
    assert_eq!(pick(None, &bare, &root.join("none")), std::path::PathBuf::from("build/mg-kernels"));
    std::fs::remove_dir_all(root).unwrap();
}
