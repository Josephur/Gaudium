//! Shapes of the attention and its indexer, which blocks share a selection, and what a step costs.

use super::{
    DSA_HEAD_DIM, DSA_IDX_HEAD_DIM, DSA_MAX_CONTEXT, DSA_SINGLE_STAGE_MAX, DSA_STAGE1_CHUNK,
    DSA_TOPK,
};
use super::steps::{
    balanced_pack_ns, default_chunks_batch, even_chunks_batch, fastpath_chunks_batch,
    indexer_uses_two_stage,
};
use crate::engine::direct_abi::Pinned;
use crate::engine::direct_graph::{Result, CORES};
use crate::engine::nemochonk::spec::{
    DsaConfig, DsaSharing, IndexerCacheFormat, KvCacheFormat, MixerSpec, NemoChonkSpec,
};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Operation;
use g2cf_exec::tpc::Tensor;

/// Environment variable opting into the long-context decode/verify HBM index fast path
/// (single-stage `32K < L <= 64K` where the caller rounds FP8 scores to BF16, 24-TPC-balanced
/// `fastpath_chunks_batch` and `balanced_pack_ns`, ping-pong `raw`/`raw_alt` two-stage scan, and `dsa_dag_predecessors`
/// overlap with attention Q/K/V + KV write). Defaults to OFF until card A/B qualification.
pub const IDX_FASTPATH_ENV: &str = "GAUDIUM_NEMO_IDX_FASTPATH";

/// Parses [`IDX_FASTPATH_ENV`] cleanly before opening a card (refusing unrecognized values).
pub fn parse_idx_fastpath_env(raw: Option<&str>) -> std::result::Result<bool, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(false),
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") => Ok(false),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") => Ok(true),
        Some(v) => Err(format!(
            "{IDX_FASTPATH_ENV}: expected 0|1|false|true, got {v:?}"
        )),
    }
}

/// Environment variable opting into the dense short-context bypass (`0|1`, default `0`):
/// when `active_keys <= topk` (all valid keys fit without gather), bypasses `dsa_gather` (and the
/// redundant indexer scan while still populating `idx_k_cache`) and runs dense batched MME QK/PV
/// directly against contiguous KV `0..active_keys`.
pub const DSA_DENSE_SHORT_ENV: &str = "GAUDIUM_NEMO_DSA_DENSE_SHORT";

/// Environment variable opting into FP8 MME prefill attention (`0|1`, default `0`):
/// when `KV = FP8` and prefill `rows >= DSA_FP8_MME_MIN_ROWS` (`16`), keeps gathered K/V in FP8
/// (`-49.2%` gather write HBM traffic), quantizes `Q` and `P` to FP8 per token/head, and runs
/// `Fp32Gemm::fp8_143` (`2x` Gaudi 2 MME throughput) with exact scale restoration.
pub const DSA_FP8_MME_ENV: &str = "GAUDIUM_NEMO_DSA_FP8_MME";

/// Minimum query row width for opt-in FP8 MME prefill attention (`GAUDIUM_NEMO_DSA_FP8_MME=1`).
pub const DSA_FP8_MME_MIN_ROWS: u32 = 16;

/// Environment variable opting into FP8 MME decode / verify / MTP-3 sparse attention (`0|1`,
/// default `0`): when `KV = FP8` and `1 <= rows <= DSA_FP8_MME_DECODE_MAX_ROWS`, keeps gathered
/// K/V in FP8 (`-49.2%` gather write HBM traffic, `-42.6%` Flash / `-45.6%` Nano scratch),
/// quantizes `Q` and `P` via Gaudi 2 `fp8_143` UE8M0, and runs `Fp32Gemm::fp8_143` (`bias 7`)
/// across trunk decode/verify (`T = 1..=8`, up to `16`) and built-in MTP-3 drafter sparse
/// attention. Byte-identical to BF16 default when `0`/unset or when `KV = BF16`.
pub const DSA_FP8_MME_DECODE_ENV: &str = "GAUDIUM_NEMO_DSA_FP8_MME_DECODE";

/// Maximum query row width for opt-in untiled FP8 MME decode / verify / MTP-3 attention.
pub const DSA_FP8_MME_DECODE_MAX_ROWS: u32 = 16;

/// Environment variable opting into Exact-Mask Contiguous-KV DSA (`0|1`, default `0`):
/// when `topk < active_keys <= DSA_CONTIG_KV_MAX_KEYS` (`2,048 < active_keys <= 8,192`), keeps the
/// exact top-2,048 selection from the DSA indexer (zero quality approximation) while bypassing
/// `dsa_gather` completely via contiguous batched MME QK/PV + `dsa_softmax_masked_{bf16,fp8}`.
pub const DSA_CONTIG_KV_ENV: &str = "GAUDIUM_NEMO_DSA_CONTIG_KV";

/// Maximum active key bucket supported by Exact-Mask Contiguous-KV DSA (`8,192` keys =
/// 1 KiB `MASK_BM[256]` in Gaudi 2 16 KiB SLM + 32 KiB `S_VLM[128]` in 80 KiB VLM).
pub const DSA_CONTIG_KV_MAX_KEYS: u32 = 8_192;

/// Query sub-tile rows reused inside one `DSA_ATTN_WAVE_Q` (`256`) wave of [`super::DsaContigKvWork`]
/// so peak HBM scratch at `active_keys = 8,192` stays `46–107 MiB` (`1.6x–3.4x` smaller than
/// `DsaAttnTiledWork`'s `104–209 MiB`) while issuing `1,024–2,048`-row batched MME GEMMs.
pub const DSA_CONTIG_KV_SUB_Q: u32 = 64;

/// Minimum query row width for opt-in Exact-Mask Contiguous-KV DSA (`16`, prefill tiles).
/// Decode/verify widths (`T = 1..=8`) stay on the gathered path where reading only `2,048` rows
/// avoids repacking/scanning `4,096–8,192` keys for a handful of tokens.
pub const DSA_CONTIG_KV_MIN_ROWS: u32 = 16;

fn parse_strict_zero_one_env(name: &str, raw: Option<&str>) -> std::result::Result<bool, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => Err(format!("{name}: expected 0 or 1, got {v:?}")),
    }
}

/// Parses [`DSA_DENSE_SHORT_ENV`] fail-closed before opening a card (`0|1`, default `0`).
pub fn parse_dsa_dense_short_env(raw: Option<&str>) -> std::result::Result<bool, String> {
    parse_strict_zero_one_env(DSA_DENSE_SHORT_ENV, raw)
}

/// Parses [`DSA_FP8_MME_ENV`] fail-closed before opening a card (`0|1`, default `0`).
pub fn parse_dsa_fp8_mme_env(raw: Option<&str>) -> std::result::Result<bool, String> {
    parse_strict_zero_one_env(DSA_FP8_MME_ENV, raw)
}

/// Parses [`DSA_FP8_MME_DECODE_ENV`] fail-closed before opening a card (`0|1`, default `0`).
pub fn parse_dsa_fp8_mme_decode_env(raw: Option<&str>) -> std::result::Result<bool, String> {
    parse_strict_zero_one_env(DSA_FP8_MME_DECODE_ENV, raw)
}

/// Parses [`DSA_CONTIG_KV_ENV`] fail-closed before opening a card (`0|1`, default `0`).
pub fn parse_dsa_contig_kv_env(raw: Option<&str>) -> std::result::Result<bool, String> {
    parse_strict_zero_one_env(DSA_CONTIG_KV_ENV, raw)
}

/// Reads and validates [`DSA_DENSE_SHORT_ENV`] from the process environment before card open.
pub fn dsa_dense_short_from_env() -> std::result::Result<bool, String> {
    let raw = std::env::var_os(DSA_DENSE_SHORT_ENV);
    parse_dsa_dense_short_env(raw.as_ref().map(|v| v.to_string_lossy()).as_deref())
}

/// Reads and validates [`DSA_FP8_MME_ENV`] from the process environment before card open.
pub fn dsa_fp8_mme_from_env() -> std::result::Result<bool, String> {
    let raw = std::env::var_os(DSA_FP8_MME_ENV);
    parse_dsa_fp8_mme_env(raw.as_ref().map(|v| v.to_string_lossy()).as_deref())
}

/// Reads and validates [`DSA_FP8_MME_DECODE_ENV`] from the process environment before card open.
pub fn dsa_fp8_mme_decode_from_env() -> std::result::Result<bool, String> {
    let raw = std::env::var_os(DSA_FP8_MME_DECODE_ENV);
    parse_dsa_fp8_mme_decode_env(raw.as_ref().map(|v| v.to_string_lossy()).as_deref())
}

/// Reads and validates [`DSA_CONTIG_KV_ENV`] from the process environment before card open.
pub fn dsa_contig_kv_from_env() -> std::result::Result<bool, String> {
    let raw = std::env::var_os(DSA_CONTIG_KV_ENV);
    parse_dsa_contig_kv_env(raw.as_ref().map(|v| v.to_string_lossy()).as_deref())
}

/// Validates that [`DSA_CONTIG_KV_ENV`] is compatible with the resolved KV cache format before
/// opening any card (`AGENTS.md §3b`: explicit fail-closed refusal, zero silent downgrade).
// TODO(rusty-bends-overhaul): prove `validate_dsa_contig_kv_config(true, kv_format)` accepts only
// `Bf16` and `Fp8Group128F32Scale` and rejects `Fp8Group128Ue8m0` before card acquisition.
pub fn validate_dsa_contig_kv_config(
    enabled: bool,
    kv_format: KvCacheFormat,
) -> std::result::Result<(), String> {
    if enabled && matches!(kv_format, KvCacheFormat::Fp8Group128Ue8m0) {
        return Err(format!(
            "{DSA_CONTIG_KV_ENV}=1 does not support KvCacheFormat::Fp8Group128Ue8m0; use Bf16 or Fp8Group128F32Scale"
        ));
    }
    Ok(())
}

/// Validated runtime Sparse MQA + Lightning Indexer geometry derived from [`NemoChonkSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DsaGeometry {
    pub dim: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub idx_heads: u32,
    pub idx_head_dim: u32,
    pub topk: u32,
    pub idx_norm_eps: f32,
    pub attn_scale: f32,
    pub idx_weights_scale: f32,
    pub kv_format: KvCacheFormat,
    pub indexer_format: IndexerCacheFormat,
    pub max_context: u32,
    /// Whether the scan of a decode step deals its key chunks out evenly over the cores
    /// ([`super::steps::even_chunks_batch`]). The selected positions are the same either way.
    pub even_batches: bool,
    /// Opt-in long-context decode HBM index fast path (`GAUDIUM_NEMO_IDX_FASTPATH=1`, default OFF).
    pub decode_idx_fastpath: bool,
    /// Opt-in dense short-context bypass (`GAUDIUM_NEMO_DSA_DENSE_SHORT=1`, default OFF).
    pub dsa_dense_short: bool,
    /// Opt-in FP8 MME prefill attention (`GAUDIUM_NEMO_DSA_FP8_MME=1`, default OFF).
    pub dsa_fp8_mme: bool,
    /// Opt-in FP8 MME decode / verify / MTP-3 attention (`GAUDIUM_NEMO_DSA_FP8_MME_DECODE=1`, default OFF).
    pub dsa_fp8_mme_decode: bool,
    /// Opt-in Exact-Mask Contiguous-KV DSA (`GAUDIUM_NEMO_DSA_CONTIG_KV=1`, default OFF) for `2,048 < kv_len <= 8,192`.
    pub dsa_contig_kv: bool,
}

impl DsaGeometry {
    /// Validates trunk sparse-attention + indexer geometry from [`NemoChonkSpec`] with explicit
    /// KV and indexer cache formats (defaulting to checkpoint settings or BF16 option).
    // TODO(rusty-bends-overhaul): prove validated DsaGeometry enforces kv_heads == 1, head_dim == 256,
    // idx_head_dim == 128, topk == 2048, dim % 128 == 0, idx_heads in 1..=16, max_context <= 1_048_576.
    pub fn from_spec(
        spec: &NemoChonkSpec,
        dsa: &DsaConfig,
        kv_format: KvCacheFormat,
        indexer_format: IndexerCacheFormat,
    ) -> Result<Self> {
        let dim = u32::try_from(spec.dim).map_err(|_| "dim overflows u32")?;
        let q_heads = u32::try_from(spec.n_heads).map_err(|_| "n_heads overflows u32")?;
        let kv_heads = u32::try_from(spec.n_kv_heads).map_err(|_| "n_kv_heads overflows u32")?;
        let head_dim = u32::try_from(spec.head_dim).map_err(|_| "head_dim overflows u32")?;
        let idx_heads = u32::try_from(dsa.n_heads).map_err(|_| "dsa.n_heads overflows u32")?;
        let idx_head_dim =
            u32::try_from(dsa.head_dim).map_err(|_| "dsa.head_dim overflows u32")?;
        let topk = u32::try_from(dsa.topk).map_err(|_| "dsa.topk overflows u32")?;
        let max_context = u32::try_from(spec.max_position_embeddings)
            .map_err(|_| "max_position_embeddings overflows u32")?;

        if dim == 0 || !dim.is_multiple_of(128) {
            return Err(format!("DSA requires dim ({dim}) positive multiple of 128").into());
        }
        if kv_heads != 1 || head_dim != DSA_HEAD_DIM {
            return Err(format!(
                "DSA Direct requires n_kv_heads=1, head_dim={DSA_HEAD_DIM}, got {kv_heads} x {head_dim}"
            )
            .into());
        }
        if q_heads == 0 || q_heads > 128 {
            return Err(format!("DSA Direct requires q_heads in 1..=128, got {q_heads}").into());
        }
        if idx_heads == 0 || idx_heads > 16 || idx_head_dim != DSA_IDX_HEAD_DIM {
            return Err(format!(
                "DSA Direct requires idx_heads in 1..=16 and idx_head_dim={DSA_IDX_HEAD_DIM}, got {idx_heads} x {idx_head_dim}"
            )
            .into());
        }
        if topk == 0 || !topk.is_multiple_of(128) || topk > DSA_TOPK {
            return Err(format!(
                "DSA Direct requires topk in 128..={DSA_TOPK} multiple of 128, got {topk}"
            )
            .into());
        }
        if !dsa.norm_eps.is_finite() || dsa.norm_eps <= 0.0 {
            return Err(format!("invalid dsa.norm_eps {}", dsa.norm_eps).into());
        }
        if max_context == 0 || max_context > DSA_MAX_CONTEXT {
            return Err(format!(
                "DSA Direct supports max_context in 1..={DSA_MAX_CONTEXT}, got {max_context}"
            )
            .into());
        }
        if matches!(kv_format, KvCacheFormat::Fp8Group128Ue8m0) {
            return Err(
                "DSA Direct KV cache supports Fp8Group128F32Scale (published) or Bf16; compact Ue8m0 byte scales are not lowered"
                    .into(),
            );
        }
        Ok(Self {
            dim,
            q_heads,
            kv_heads,
            head_dim,
            idx_heads,
            idx_head_dim,
            topk,
            idx_norm_eps: dsa.norm_eps as f32,
            attn_scale: 1.0f32 / (head_dim as f32).sqrt(),
            idx_weights_scale: dsa.weights_scale() as f32,
            kv_format,
            indexer_format,
            max_context,
            even_batches: false,
            decode_idx_fastpath: false,
            dsa_dense_short: false,
            dsa_fp8_mme: false,
            dsa_fp8_mme_decode: false,
            dsa_contig_kv: false,
        })
    }

    /// Returns a copy with `decode_idx_fastpath` set explicitly (default `false`).
    pub const fn with_decode_idx_fastpath(mut self, enabled: bool) -> Self {
        self.decode_idx_fastpath = enabled;
        self
    }

    /// Returns a copy with `dsa_dense_short` set explicitly (default `false`).
    pub const fn with_dsa_dense_short(mut self, enabled: bool) -> Self {
        self.dsa_dense_short = enabled;
        self
    }

    /// Returns a copy with `dsa_fp8_mme` set explicitly (default `false`).
    pub const fn with_dsa_fp8_mme(mut self, enabled: bool) -> Self {
        self.dsa_fp8_mme = enabled;
        self
    }

    /// Returns a copy with `dsa_fp8_mme_decode` set explicitly (default `false`).
    pub const fn with_dsa_fp8_mme_decode(mut self, enabled: bool) -> Self {
        self.dsa_fp8_mme_decode = enabled;
        self
    }

    /// Returns a copy with `dsa_contig_kv` set explicitly (default `false`).
    pub const fn with_dsa_contig_kv(mut self, enabled: bool) -> Self {
        self.dsa_contig_kv = enabled;
        self
    }

    /// True iff `GAUDIUM_NEMO_DSA_CONTIG_KV=1` is opted in, `rows >= DSA_CONTIG_KV_MIN_ROWS`
    /// (`16`, prefill tiles), `kv_format` is supported, and
    /// `self.topk < active_keys <= DSA_CONTIG_KV_MAX_KEYS` (`2,048 < active_keys <= 8,192`,
    /// multiple of `256` when `use_fp8_mme(rows)` so every `P_fp8` store is a full 256B
    /// `v_f8_st_tnsr` with `partialStore == 0`, else multiple of `128`) — where
    /// `GAUDIUM_NEMO_DSA_DENSE_SHORT=1` does not already cover `<= 2,048`.
    // TODO(rusty-bends-overhaul): prove `use_contig_kv(active_keys, rows)` implies
    // `self.topk < active_keys <= DSA_CONTIG_KV_MAX_KEYS`, `active_keys % align == 0`
    // (`align = 256` for FP8 MME, `128` for BF16 MME), `rows >= DSA_CONTIG_KV_MIN_ROWS`,
    // and `!matches!(self.kv_format, KvCacheFormat::Fp8Group128Ue8m0)`,
    // so `MASK_BM[256]` (1 KiB SLM) and `S_VLM[128]` (32 KiB VLM) never overflow and
    // every `P` store is 256B-aligned with `partialStore == 0`.
    pub const fn use_contig_kv(self, active_keys: u32, rows: u32) -> bool {
        let align = if self.use_fp8_mme(rows) { 256 } else { 128 };
        self.dsa_contig_kv
            && rows >= DSA_CONTIG_KV_MIN_ROWS
            && active_keys > self.topk
            && active_keys <= DSA_CONTIG_KV_MAX_KEYS
            && active_keys.is_multiple_of(align)
            && !matches!(self.kv_format, KvCacheFormat::Fp8Group128Ue8m0)
    }

    /// True iff `GAUDIUM_NEMO_DSA_DENSE_SHORT=1` is opted in and all `active_keys` fit without
    /// gather (`0 < active_keys <= self.topk`, multiple of 128).
    // TODO(rusty-bends-overhaul): prove `use_dense_short(active_keys)` implies
    // `active_keys <= self.topk <= DSA_TOPK` and `active_keys % 128 == 0`, so every valid causal
    // position `0..=p` (`p < active_keys`) is directly addressable in contiguous KV `0..active_keys`.
    pub const fn use_dense_short(self, active_keys: u32) -> bool {
        self.dsa_dense_short
            && active_keys > 0
            && active_keys <= self.topk
            && active_keys.is_multiple_of(128)
    }

    /// True iff `GAUDIUM_NEMO_DSA_FP8_MME=1` is opted in, KV cache is FP8, and `rows >= 16`.
    // TODO(rusty-bends-overhaul): prove `use_fp8_mme(rows)` implies `is_fp8_kv()` and
    // `rows >= DSA_FP8_MME_MIN_ROWS`, keeping BF16 KV and short decode steps untouched.
    pub const fn use_fp8_mme(self, rows: u32) -> bool {
        self.dsa_fp8_mme && self.is_fp8_kv() && rows >= DSA_FP8_MME_MIN_ROWS
    }

    /// True iff `GAUDIUM_NEMO_DSA_FP8_MME_DECODE=1` is opted in, KV cache is FP8, and
    /// `1 <= rows <= DSA_FP8_MME_DECODE_MAX_ROWS` (`16`, covering `T = 1..=8` decode/verify,
    /// untiled short steps, and single/batched MTP-3 drafter attention).
    // TODO(rusty-bends-overhaul): prove `use_fp8_mme_decode(rows)` implies `is_fp8_kv()` and
    // `1 <= rows <= DSA_FP8_MME_DECODE_MAX_ROWS`, keeping BF16 KV and wide prefill untouched.
    pub const fn use_fp8_mme_decode(self, rows: u32) -> bool {
        self.dsa_fp8_mme_decode
            && self.is_fp8_kv()
            && rows >= 1
            && rows <= DSA_FP8_MME_DECODE_MAX_ROWS
    }

    pub const fn is_fp8_kv(self) -> bool {
        matches!(self.kv_format, KvCacheFormat::Fp8Group128F32Scale)
    }

    pub const fn is_fp8_indexer(self) -> bool {
        matches!(self.indexer_format, IndexerCacheFormat::Fp8Group128)
    }

    /// Whether `context_len` uses the single-stage (<= 65,536) or two-stage (up to 1,048,576)
    /// indexer selection pipeline.
    pub const fn uses_two_stage(context_len: u32) -> bool {
        context_len > DSA_SINGLE_STAGE_MAX
    }

    /// Multi-row scans need a merge above one chunk because each row's keys must be contiguous.
    // TODO(rusty-bends-overhaul): a single pass fits the selector and never concatenates multi-row chunks.
    pub(crate) const fn scan_needs_merge(keys: u32, rows: u32) -> bool {
        Self::uses_two_stage(keys) || (keys > DSA_STAGE1_CHUNK && rows > 1)
    }

    /// Keep the single-row decoder's score precision even when verification needs a merge.
    /// Rounding the dot products before weighting can change which keys make the top K.
    // TODO(rusty-bends-overhaul): for each bucket, allocation and both estimators use K=0's raw score width.
    pub(crate) const fn decode_raw_bf16(self, keys: u32) -> bool {
        self.is_fp8_indexer() && Self::uses_two_stage(keys)
    }

    /// The score width of a prompt tile, whatever its width: an FP8 index rounds to BF16 at every
    /// length, so that a prompt selects the same keys however it is cut into tiles.
    // TODO(rusty-bends-overhaul): a prompt row's score width is the same for every tile width and bucket.
    pub(crate) const fn prompt_raw_bf16(self) -> bool {
        self.is_fp8_indexer()
    }

    /// Exact single-stage vs two-stage decision for `(active_keys, rows, raw_bf16)`, honoring
    /// `self.decode_idx_fastpath` (OFF is [`Self::scan_needs_merge`]). The caller chooses the
    /// precision: decode steps take [`Self::decode_raw_bf16`], prompt pieces round to BF16.
    pub const fn uses_two_stage_scan(self, active_keys: u32, rows: u32, raw_bf16: bool) -> bool {
        if self.decode_idx_fastpath {
            indexer_uses_two_stage(active_keys, rows, raw_bf16)
        } else {
            Self::scan_needs_merge(active_keys, rows)
        }
    }

    /// Stage-1 `chunks_batch` (`1..=8`) of a two-stage scan outside decode steps, honoring
    /// `self.decode_idx_fastpath`.
    pub const fn scan_chunks_batch(self, rows: u32, n_chunks: u32) -> u32 {
        if self.decode_idx_fastpath {
            fastpath_chunks_batch(rows, n_chunks)
        } else {
            default_chunks_batch(rows, n_chunks)
        }
    }

    /// Chunks per Stage-1 batch in a decode step of `rows` rows. The scratch estimates, the scratch
    /// itself and the programs all take it from here.
    // TODO(rusty-bends-overhaul): 1 <= step_chunks_batch(r, n) <= min(8, max(n, 1)) for every r and n.
    pub const fn step_chunks_batch(self, rows: u32, n_chunks: u32) -> u32 {
        if self.even_batches && !self.decode_idx_fastpath {
            even_chunks_batch(rows, n_chunks)
        } else {
            self.scan_chunks_batch(rows, n_chunks)
        }
    }

    /// Output-slice factor `NS` for `dsa_idx_pack{0,1,2}`, honoring `self.decode_idx_fastpath`.
    pub const fn pack_ns(self, work_items: u32) -> u32 {
        if self.decode_idx_fastpath {
            balanced_pack_ns(work_items, self.topk)
        } else if work_items == 0 {
            1
        } else {
            let q = CORES / work_items;
            if q == 0 { 1 } else { q }
        }
    }

    /// Number of 32K Stage-1 chunks needed to cover `context_len` keys (1..=32).
    pub const fn stage1_chunks(context_len: u32) -> u32 {
        context_len.div_ceil(DSA_STAGE1_CHUNK)
    }
}

/// Resolved indexer sharing assignment for one Sparse MQA (`*`) trunk block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsaSharingRole {
    /// Owns its own lightning indexer and writes `out_pos {topk, T}`.
    Full { block_idx: usize },
    /// Skips the indexer and reuses `source_block_idx`'s `out_pos {topk, T}`.
    Shared {
        block_idx: usize,
        source_block_idx: usize,
    },
}

/// Resolves `dsa.sharing` across all Sparse MQA blocks of a [`NemoChonkSpec`].
pub fn resolve_sharing_plan(spec: &NemoChonkSpec) -> Result<Vec<DsaSharingRole>> {
    let mut plan = Vec::new();
    let mut full_seen = Vec::new();
    for b in &spec.blocks {
        let MixerSpec::SparseMqa(mqa) = &b.mixer else {
            continue;
        };
        match mqa.sharing {
            DsaSharing::Full => {
                if mqa.indexer.is_none() || mqa.indexer_source_block != b.block_idx {
                    return Err(format!(
                        "block {} has sharing=Full but inconsistent indexer/source {}",
                        b.block_idx, mqa.indexer_source_block
                    )
                    .into());
                }
                full_seen.push(b.block_idx);
                plan.push(DsaSharingRole::Full {
                    block_idx: b.block_idx,
                });
            }
            DsaSharing::Shared => {
                if !full_seen.contains(&mqa.indexer_source_block) {
                    return Err(format!(
                        "block {} has sharing=Shared pointing to block {} which has no earlier Full indexer",
                        b.block_idx, mqa.indexer_source_block
                    )
                    .into());
                }
                plan.push(DsaSharingRole::Shared {
                    block_idx: b.block_idx,
                    source_block_idx: mqa.indexer_source_block,
                });
            }
            DsaSharing::Off => {
                return Err(format!(
                    "block {} is SparseMqa with sharing=Off (unsupported in sparse path)",
                    b.block_idx
                )
                .into());
            }
        }
    }
    Ok(plan)
}

/// Analytical per-token indexer + sparse-attention cost model on Gaudi 2.
///
/// **NOTE:** Values returned here are analytical estimates derived from HBM traffic and MME/TPC
/// throughput (Evidence B/D) until replaced by measured card timings (Evidence A).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DsaCostEstimate {
    pub context_len: u32,
    pub rows: u32,
    pub two_stage: bool,
    /// Active HBM bytes read+written per layer for `rows` tokens.
    pub total_hbm_bytes: u64,
    /// Analytical estimated microseconds per token per `*` layer (NOT card-measured).
    pub est_us_per_token_per_layer: f64,
}

impl DsaCostEstimate {
    /// Analytical per-token cost estimate for one `*` block (assuming ~2,000 GB/s effective
    /// large-stream HBM2e bandwidth and ~15 µs fixed launch/TPC reduction floor).
    pub fn estimate(geom: DsaGeometry, context_len: u32, rows: u32, raw_bf16: bool) -> Self {
        let l = u64::from(context_len);
        let t = u64::from(rows.max(1));
        let h_idx = u64::from(geom.idx_heads);
        let k_top = u64::from(geom.topk.min(context_len));
        let two_stage = DsaGeometry::uses_two_stage(context_len);

        // 1. Indexer K cache scan (read once for all `t` tokens)
        let k_idx_bytes = if geom.is_fp8_indexer() {
            l * (128 + 4) // FP8 keys + F32 scales
        } else {
            l * 256
        };
        // 2. Indexer raw scores MME write + TPC read + ukey write + select read
        let raw_el = if raw_bf16 { 2u64 } else { 4u64 };
        let raw_rw = 2 * t * h_idx * l * raw_el;
        let ukey_rw = 2 * t * l * 4;
        let stage2_rw = if two_stage {
            let nch = u64::from(DsaGeometry::stage1_chunks(context_len));
            2 * t * nch * 2048 * 8 // cand_ukey + cand_pos
        } else {
            0
        };
        // 3. Gather + sparse attention (fixed K_top = 2,048 per token)
        let kv_per_tok = if geom.is_fp8_kv() { 528u64 } else { 1024u64 };
        let gather_rw = t * k_top * (kv_per_tok + 1024); // read KV cache + write BF16 kg/vg
        let attn_rw = t * (k_top * 1024 + u64::from(geom.q_heads) * k_top * 6); // MME QK+PV + softmax

        let total_hbm_bytes = k_idx_bytes + raw_rw + ukey_rw + stage2_rw + gather_rw + attn_rw;
        let bw_us = (total_hbm_bytes as f64) / 2.0e6; // 2,000 GB/s = 2e6 B/us
        let fixed_us = if two_stage { 28.0 } else { 18.0 };
        let est_us_per_token_per_layer = (bw_us + fixed_us) / (t as f64);
        Self {
            context_len,
            rows,
            two_stage,
            total_hbm_bytes,
            est_us_per_token_per_layer,
        }
    }
}

/// One lowered operation of a DSA Sparse Attention / Indexer Direct program.
pub enum DsaStep {
    Product(Operation),
    Kernel(Pinned, Vec<Tensor>, Vec<u32>),
}

/// Device buffers for one Sparse MQA layer's KV cache (FP8 or BF16) and optional indexer cache.
#[derive(Debug, Clone, Copy)]
pub struct DsaLayerCache {
    /// Attention keys: FP8 `{256, Lmax}` or BF16 `{256, Lmax}`.
    pub k_cache: Span,
    /// Attention values: FP8 `{256, Lmax}` or BF16 `{256, Lmax}`.
    pub v_cache: Span,
    /// Per-128 UE8M0 FP32 scales `{4, Lmax}` (`[ks0, ks1, vs0, vs1]`) when FP8 KV, else `None`.
    pub kv_scale: Option<Span>,
    /// Indexer keys: FP8 `{128, Lmax}` or BF16 `{128, Lmax}` (`None` if `sharing == Shared`).
    pub idx_k_cache: Option<Span>,
    /// Indexer key scales `{Lmax}` in FP32 (`Some` iff `Full` + FP8 indexer).
    pub idx_k_scale: Option<Span>,
    /// Capacity `Lmax` (multiple of 128, `<= 1,048,576`).
    pub max_len: u32,
}
