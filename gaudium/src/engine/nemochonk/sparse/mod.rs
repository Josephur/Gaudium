//! Deep/Dynamic Sparse Attention (DSA) + 1M-context Lightning Indexer for NemoChonk (Mistral 5)
//! on the Direct engine.
//!
//! # Architecture (read from `spec::NemoChonkSpec`, never hardcoded)
//!
//! - **Sparse MQA (`*` blocks and MTP):** `n_kv_heads = 1`, `head_dim = 256`, NoPE, `n_heads`
//!   query heads (Nano 16, Flash 32). Supports published FP8 KV cache (`KvCacheFormat::Fp8Group128F32Scale`,
//!   528 B/tok: `K_fp8 {256, L}`, `V_fp8 {256, L}`, `KV_scale {4, L}` with per-128 exact power-of-two
//!   UE8M0 scales) and optional BF16 KV cache (`1,024 B/tok`).
//! - **Lightning Indexer (`dsa.sharing == Full`):** `n_heads` query heads (Nano 4, Flash 8) x
//!   `head_dim = 128`, single shared key head of 128, NoPE, LayerNorm(`1e-6`), signed head weights
//!   `w_eff[t, h] = w_raw[t, h] * q_scale[t, h] / sqrt(128 * H_idx)`.
//!   - **Gaudi 2 FP8 scale cap (Evidence A/B):** Gaudi 2 `fp8_143` (exponent bias 7) has max finite
//!     value `240.0` (exponent 15 is Inf/NaN, unlike NVIDIA's `448.0`). All UE8M0 quantization uses
//!     `FP8_MAX = 240.0` (`scale = 2^ceil(log2(max(|v|, 1e-30) / 240.0))`), preserving exact
//!     power-of-two scaling with zero overflow into NaN/Inf.
//! - **Exact 1M Top-2,048 Selection with Fixed Tie Rule:**
//!   - Signed scores `score(t, j) = k_scale[j] * sum_h w_eff[t, h] * max(0, q_h · k_j)` are mapped
//!     monotonically into 32-bit unsigned sort keys `ukey`: causal-masked (`j > p`) -> `0`,
//!     valid `NaN` -> `1`, finite/`±inf` (canonicalizing `-0.0 -> +0.0`) -> `>= 0x007FFFFF`.
//!   - **Single-stage (`L <= 65,536`):** exact 32-bit bit-plane top-2,048 in 80 KiB VLM (`dsa_idx_select`
//!     mode 0) -> `dsa_idx_pack0` -> ascending `out_pos {2048, T}` (`-1` padded when `p + 1 < 2048`).
//!   - **Two-stage (`65,536 < L <= 1,048,576`):** 32K-key chunks (`<= 32` chunks) -> `dsa_idx_select`
//!     (mode 1) -> `dsa_idx_pack1` emits 2,048 ascending `(cand_ukey, cand_pos)` per chunk ->
//!     `dsa_idx_select` (mode 2) -> `dsa_idx_pack2` merges `<= 65,536` position-sorted candidates into
//!     the exact global ascending `out_pos {2048, T}` (mathematically identical to global sort,
//!     including ties across chunks!).
//!   - **Sharing (`dsa.sharing == Shared`):** skips the entire indexer scan and consumes the
//!     `indexer_source_block`'s `out_pos {2048, T}` directly.

mod attention;
mod attention_contig;
mod attention_dense;
mod geometry;
mod indexer;
mod kernels;
mod reference;
mod steps;
mod stream;
mod stream_split;
mod validate;
#[cfg(test)]
mod card_tests;
#[cfg(test)]
mod stream_split_tests;
#[cfg(test)]
mod tests;

pub use attention::{
    balanced_gather_ns, lower_sparse_attention, lower_sparse_attention_decode,
    lower_sparse_attention_tiled, lower_sparse_attention_tiled_wave, DsaAttnDecodeWork,
    DsaAttnTiledWork,
};
pub use attention_contig::{
    lower_contig_kv_attention, lower_contig_kv_attention_wave, DsaContigKvWork,
};
pub use attention_dense::{
    lower_dense_short_attention, lower_dense_short_attention_wave, DsaDenseShortWork,
};
pub use geometry::{
    dsa_contig_kv_from_env, dsa_dense_short_from_env, dsa_fp8_mme_decode_from_env,
    dsa_fp8_mme_from_env, parse_dsa_contig_kv_env, parse_dsa_dense_short_env,
    parse_dsa_fp8_mme_decode_env, parse_dsa_fp8_mme_env, parse_idx_fastpath_env,
    resolve_sharing_plan, validate_dsa_contig_kv_config, DsaCostEstimate, DsaGeometry,
    DsaLayerCache, DsaSharingRole, DsaStep, DSA_CONTIG_KV_ENV, DSA_CONTIG_KV_MAX_KEYS,
    DSA_CONTIG_KV_MIN_ROWS, DSA_CONTIG_KV_SUB_Q, DSA_DENSE_SHORT_ENV, DSA_FP8_MME_DECODE_ENV, DSA_FP8_MME_DECODE_MAX_ROWS,
    DSA_FP8_MME_ENV, DSA_FP8_MME_MIN_ROWS, IDX_FASTPATH_ENV,
};
pub use indexer::lower_indexer_scan;
#[cfg(feature = "rapid-stage")]
pub(crate) use kernels::rapid_pins;
pub use reference::{encode_ukey, topk_single_stage, topk_two_stage, ue8m0_240};
pub use steps::{
    balanced_masked_softmax_hs, balanced_pack_ns, bitmap_groups, default_chunks_batch,
    even_chunks_batch, fastpath_chunks_batch, indexer_two_stage_batches, indexer_uses_two_stage,
    lower_gather, lower_gather_fp8_mme, lower_idx_pack0, lower_idx_pack1, lower_idx_pack2,
    lower_idx_prep, lower_idx_score, lower_idx_select, lower_kv_repack_fp8, lower_kv_unpack_bf16,
    lower_kv_write, lower_kv_zero_tail_bf16, lower_layernorm, lower_out, lower_q_quant_fp8,
    lower_softmax, lower_softmax_fp8, lower_softmax_linear, lower_softmax_masked_bf16,
    lower_softmax_masked_fp8, DsaIndexerWork,
};
pub(crate) use stream::dsa_step_access;
pub use stream::{
    dsa_dag_predecessors, lower_idx_stream_pack, lower_idx_stream_score, lower_idx_stream_sel,
    lower_indexer_sram_stream, lower_indexer_sram_stream_part, prefer_sram_stream, DsaSramStreamPlan,
};
pub use stream_split::{KeyReach, StreamSplit, STREAM_SPLIT_MIN_KEYS};
#[cfg(test)]
use crate::engine::direct_abi::Pinned;
#[cfg(test)]
use crate::engine::direct_graph::CORES;
#[cfg(test)]
use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
#[cfg(test)]
use g2cf_mme_desc::{BLayout, Bf16Matrix};

/// Sparse MQA attention head dimension (`256`, shared single KV head).
pub const DSA_HEAD_DIM: u32 = 256;
/// Lightning indexer head dimension (`128`, single shared key head).
pub const DSA_IDX_HEAD_DIM: u32 = 128;
/// Default number of attended positions selected per query token (`2,048`).
pub const DSA_TOPK: u32 = 2048;
/// Maximum keys processed in one Stage-1 chunk (`32,768` -> `32` chunks cover `1,048,576`).
pub const DSA_STAGE1_CHUNK: u32 = 32_768;
/// Maximum keys handled in a single bit-plane pass in 80 KiB VLM (`65,536 = 32 * 2,048`).
pub const DSA_SINGLE_STAGE_MAX: u32 = 65_536;
/// Maximum context supported by the two-stage 32 x 32K indexer (`1,048,576`).
pub const DSA_MAX_CONTEXT: u32 = 1_048_576;
/// Shared transient SRAM arena size agreed across `*` DSA (N3) and `E` MoE (N2) phases (`46 MiB`,
/// 0 B persistent across phases, fits both `open_stock_sram` and `open_compact_mme*` with 2 MiB headroom).
pub const DSA_SRAM_ARENA_BYTES: u64 = 46 << 20;
/// Keys per descending SRAM streaming tile (`4,096 = 2 * 2,048`, exact 1-tile MME `with_row_loop` width).
pub const DSA_STREAM_TILE_K: u32 = 4_096;
/// Maximum query tokens per SRAM streaming panel (`256`; wider tiles like `T = 1,024` run as `4 x 256`).
pub const DSA_STREAM_MAX_PANEL_ROWS: u32 = 256;
/// Default query-row tile size for ping-pong tiled sparse attention (`32 <= MAX_WAITS=64`,
/// 100% 24-TPC balanced with `ns_g = 3` -> `96 = 4 x 24`).
pub const DSA_ATTN_TILE_Q: u32 = 32;
/// Default wave width for [`DsaAttnTiledWork`] (`256 = 8 x 32` ping-pong tiles per DAG, matching
/// [`DSA_STREAM_MAX_PANEL_ROWS`], `209 MiB` total Flash scratch / `168.5 MiB` Nano vs `4,352 MiB`
/// untiled — `21x` smaller, `4` DAGs for `T = 1,024` and `1` DAG for `T <= 256`).
pub const DSA_ATTN_WAVE_Q: u32 = 256;
/// Gaudi 2 `fp8_143` (exponent bias 7) maximum finite magnitude (Evidence A/B).
pub const GAUDI2_FP8_143_MAX: f32 = 240.0;
/// Exponent bias used for Gaudi 2 `fp8_143` MME & TPC views.
pub const GAUDI2_FP8_BIAS: u8 = 7;
