//! Live Direct-SCAL per-card stage execution backend (`DirectStageBackend`) for NemoChonk.
//!
//! Executes one card's contiguous block slice (`block_start..block_end`, plus token embedding on
//! rank `0` and final readout/LM head + built-in 3-deep MTP drafter on rank `N - 1`) over real
//! Gaudi 2 silicon using N2's MXFP4/dense/wres/head/MTP-MoE lowering and N3's GDP recurrence,
//! 1M-context Sparse MQA + Lightning Indexer, and unified [`LaneStatePlan`].
//!
//! One codebase serves both `N = 1` (Nano on one HL-225) and `N = 4+` (Flash across four HL-225
//! cards) with zero hardcoded model dimensions.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod ahead;
mod backend;
mod decode;
#[cfg(test)]
pub(super) use decode::packed_prompt_segments;
mod draft;
mod heads;
pub(crate) mod insight;
mod live_worker;
pub(in crate::engine::nemochonk) use live_worker::spawn_with_readers;
pub(in crate::engine::nemochonk::cards) mod mixer_timing;
mod mixers;
mod pipeline_check;
mod prefill;
mod prefill_chain;
mod prefill_room;
mod reclaim;
mod ref_check;
mod route_capture;
mod session;
mod wire;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use draft::{pending_row_range, unprimed_rows};
pub use draft::MtpDraftBatchSlice;
pub use live_worker::{
    serve_live_card_worker, spawn_live_cluster, validate_live_transport_launch, LiveClusterLaunch,
};
pub use pipeline_check::run_pipeline_check;
use ref_check::read_meta_prompt_tokens;
pub use ref_check::{run_ref_check, serve_ref_worker};
pub use session::{border_buffers_wanted, BorderBanksLayout, LiveCardSession, SharedCardMemoryIo, SharedCardSession};
pub(crate) use session::{border_buffers_from_env, ASYNC_BORDERS_ENV};
pub(super) use session::{BankLauncher, KernelBank, ScratchBump};
use heads::try_argmax_from_lists;
use wire::*;

use super::decode_cache::{
    batch_chunk_sizes, compile_cached_mtp_batch_program, compile_cached_mtp_program, ctx_bucket_for,
    mtp_prime_max_rows_for_scratch, mtp_prime_only_bytes_needed, open_wide_moe_schedule_with_caps,
    pinned_row_cat, plan_mtp_prime_only_dag, prepare_wide_moe_program, probe_mtp_prime_only_dag,
    step_ctx_bucket, CachedMtpProgram, DecodeProgramKey, ExpertClass, MtpBatchCtrlLayout,
    MtpBatchDraftInput, MtpBatchKey, MtpBatchLaneKey, MtpCtrlLayout, MtpDraftHeadMode,
    MtpPrimeCtrlLayout, MtpProgramKey, MtpProgramKind, PreparedProgramCache, WideMoeCacheKey,
    DEFAULT_CACHE_CAPACITY, FINE_SCAN_ENV, MIN_FREE_CMD_PAGES_FOR_COMPILE, MTP_BATCH_MAX_ROWS,
    MTP_BATCH_MIN_LANES, MTP_CACHE_MAX_DEPTH, MTP_PRIME_BATCH_WIDTHS,
};
use super::decode_stage_join::{
    compile_unified_stage_writing, decode_blocked_fp32_logits, kept_scores,
    packed::{
        compile_packed_stage_writing, trunk_page_shares, DecodePackedCache, PackedLaneSlice,
        PackedProgramKey, DEFAULT_PACKED_CACHE_CAPACITY, DEFAULT_PACKED_MAX_COMMAND_PAGES,
        PACKED_MAX_ROWS, PACKED_MIN_LANES,
    },
    require_bf16_join,
    CachedUnifiedWritingProgram, HeadLogitsLayout, HeadPick, HeadPickKind, StageOrder,
    V2MoeBlockCounts, BF16_JOIN_ENV, STAGE_ORDER_ENV, UNIFIED_WRITING_MAX_ROWS,
};
use super::prefill_cache::{
    can_use_cached_prefill, CachedPrefillProgram,
    CachedPrefillStep, PrefillOptions, PrefillProgramKey, TileOptions, DEFAULT_PREFILL_CACHE_CAPACITY,
    SHORT_TILE_ROWS,
};
#[cfg(feature = "rapid-stage")]
use super::prefill_cache::{release_fixed_if_unique, CachedPrefillFixed};
use super::live_bench::spawn_scoped_card_process;
use super::window_fit::{
    inserted, settled, try_single_or_flush, try_single_or_flush_with_tables, undone, Admission,
    PrepareError, ReclaimMode, ReclaimTarget, Released,
};
use crate::engine::multi_card::telemetry::cluster_reporter;
use super::pci::{parse_pci_list, resolve_pci_cards};
use super::stage_loader::compact;
#[cfg(test)]
use super::placement::plan_placement;
use super::placement::{CardBudget, PlacementPlan, PlacementRequest, SpecPlacementOpts};
use super::stage_loader::{
    live::{upload_stage_weights_with_v2, StageUploadReport},
    FfnWeightsPlan, FormatSettings, GdpWeightsPlan, MixerWeightsPlan, MtpWeightSpans, SparseMqaWeightsPlan,
    StageArenaPlan, StageFormats,
};
use super::stage_vision::StageVision;
use super::transport::{
    live_scale_up_roce_refusal, BorderBank, CardMemoryIo, CardRank, CardSpan, CardTransport,
    HostMemoryTransport, ShmRingMapping, SingleCardTransport, TransferKind, TransferTag,
    TransportConfig, TransportKind,
};
use super::worker::{
    fd_pass, read_open_spec, serve_card_worker, write_open_spec, write_reply, CardCluster,
    CardStageBackend, DraftSampleSpec, NoBreak, Scores, StepOutput, TileBreak, WorkerHandle, WorkerOpenSpec, WorkerReply, CACHE_FMT_BF16,
    CACHE_FMT_DEFAULT, CACHE_FMT_FP8, CARD_WORKER_FLAG,
};
use crate::engine::direct_abi::Pinned;
use crate::engine::direct_close::{both, Teardown};
use crate::engine::direct_prefix::release;
use crate::engine::direct_refusal::left_something;
use crate::engine::direct_experts::routes::{self, RouteUser, Routes};
use crate::engine::direct_f32_rows;
use crate::engine::direct_row_list;
use crate::engine::multi_card::program_cache::ProgramCacheStats;
use crate::engine::draft_shortlist::{
    groups, needs_search_rounds, pack_draft_sample_ctrl, pack_draft_sample_ctrl_greedy,
    resolve_shortlist_max_oov, DraftShortlistGate, ShortlistLaneTracker,
};
use crate::engine::multi_card::sram_guard::{SramFlightGuard, SramRange};
use crate::engine::nemochonk::block::{LaneStepSlice, TileArgs};
#[cfg(test)]
use crate::engine::nemochonk::experts::dense::emit_final_head_chunks;
use crate::engine::nemochonk::experts::dense::{
    emit_dense_ffn, emit_embed_and_wres_init, emit_final_head_chunks_with_scratch, emit_wres_init,
    emit_wres_read_norm, emit_wres_write, DenseFfnConfig, DenseFfnScratchLayout,
};
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, KernelLauncher, DEFS, K};
use crate::engine::nemochonk::experts::moe::{
    emit_bf16_nk_rows, emit_mtp_moe, emit_shortcut_moe, MoeBlockConfig, MoeScratchLayout,
    MtpMoeConfig, MtpMoeScratchLayout, MAX_MOE_CHUNK_ROWS,
};
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, HeadWeightsPlan, MoeWeightsPlan, SpanSlice, V2Fp8MtpWeightsPlan,
    V2Fp8WeightsPlan,
};
use crate::engine::nemochonk::experts::wide::{
    check_v2_overlap, prefill_chain_from_env, BankStorage, WideMoeOptions, WideMtpSchedule,
    MAX_WIDE_MOE_ROWS, SRAM_BANK_BUDGET_BYTES, V2_COMPACT_MIN_ROWS, V2_MAX_WIDE_MOE_ROWS,
    V2_SRAM_BANK_MAX_BYTES,
};
use crate::engine::nemochonk::recurrent::{
    gdp_dag_predecessors, lower_gate_strided, lower_grid, lower_post, lower_prep,
    lower_prepj_wide, lower_preps, GdpGeometry, GdpStep, GdpTile, GdpTileEnd, GdpTileLayer,
    GDP_CHUNK_TOKENS, GDP_DK, GDP_DV, GDP_HOUSEHOLDER,
};
use crate::engine::nemochonk::reference::dump::{read_npy_f32, read_npy_i32};
use crate::engine::nemochonk::runtime::drafter::NullDrafter;
use crate::engine::nemochonk::runtime::engine::{
    arena_tile_rows, resolve_prefill_tile_policy, AUTO_CACHE_RESERVE_PAGES, POOL_PIN_DECODE_RESERVE_PAGES,
    SUPPORTED_PREFILL_TILE_ROWS,
};
use crate::engine::nemochonk::runtime::scheduler::{
    is_canonical_wide_prefill_rows, mask_tail_from_env, prefill_buckets_from_env, serve_pipelined, SchedulerConfig,
    CANONICAL_SHORT_PREFILL_BUCKETS, CANONICAL_WIDE_PREFILL_BUCKETS,
};
use crate::engine::nemochonk::runtime::tap_capture::{TapCaptureConfig, TapCaptureWriter, TapStepMeta};
use crate::engine::nemochonk::sparse::{
    bitmap_groups, dsa_dag_predecessors, indexer_two_stage_batches, lower_idx_prep,
    lower_indexer_scan, lower_indexer_sram_stream, lower_kv_write, lower_layernorm,
    lower_sparse_attention_tiled, parse_idx_fastpath_env, prefer_sram_stream, DsaAttnTiledWork,
    DsaGeometry, DsaIndexerWork, DsaLayerCache, DsaSramStreamPlan, DsaStep, DSA_ATTN_TILE_Q,
    DSA_ATTN_WAVE_Q, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM, DSA_SRAM_ARENA_BYTES,
    DSA_STAGE1_CHUNK, DSA_STREAM_MAX_PANEL_ROWS, DSA_STREAM_TILE_K, IDX_FASTPATH_ENV,
};
use crate::engine::nemochonk::spec::{
    DsaSharing, FfnSpec, IndexerCacheFormat, KvCacheFormat, NemoChonkSpec,
};
use crate::engine::nemochonk::state::BoundLaneState;
use crate::engine::{direct_load, direct_owner, GenParams, GenReport, LaneJob, LaneOut};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::json::{parse_json, JsonValue};
use crate::live_report::LiveReporter;
use crate::sampler::sample_row;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    kernel::Kernel as Object,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{
        CompactSetupPolicy, DagBinder, DagSession, PreparedDag, ResidentBuffer, StagedKernel,
        MME_REPORT_LIMIT,
    },
    tpc::{Cache, Coefficients, Element, KernelSpec, Launch, Tensor, H6_VERSION},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// CLI flag for end-to-end 1..=N card NemoChonk inference & CPU-reference verification.
pub const REF_CHECK_FLAG: &str = "--nemochonk-ref-check";
/// Internal per-card worker flag spawned by [`run_ref_check`].
pub const REF_WORKER_FLAG: &str = "--nemochonk-ref-worker";
/// CLI flag for 1..=N card multi-user pipeline + 3-deep MTP / prompt-lookup verification & profiling.
pub const PIPELINE_CHECK_FLAG: &str = "--nemochonk-pipeline-check";

/// Default canonical rows per wide prefill segment (`1,024`) used in host tests.
#[cfg(test)]
const STAGE_MAX_WIDE_SUB_ROWS: u32 = 1_024;
/// Maximum rows per mixer (GDP / Sparse MQA) or dense FFN sub-chunk inside a wide prefill tile.
pub(in crate::engine::nemochonk::cards) const PREFILL_MIXER_CHUNK_ROWS: u32 = 1_024;
#[cfg(test)]
/// Maximum rows per `GdpTile` sub-chunk inside [`DirectStageBackend::run_gdp_mixer`] (`4 x 256`
/// inside `T = 1,024`, keeping transient `GdpTile::apart()` scratch compact).
const GDP_MAX_WIDE_TILE_ROWS: u32 = 256;
/// Maximum rows per `run_final_head` chunk when `want_all_logits` is true (`<= 32 MiB` FP32 logits).
const HEAD_ALL_LOGITS_CHUNK: u32 = 64;
/// Maximum rows per MTP batch sub-chunk (keeps scratch bounded for any prompt length `1..=1M`).
const MTP_MAX_SUB_ROWS: u32 = 64;

/// Formats one complete `[PROFILE cache_close ...]` record as a single newline-terminated string.
fn format_cache_close_line(
    rank: usize,
    w: ProgramCacheStats,
    p: ProgramCacheStats,
    d: ProgramCacheStats,
    m: ProgramCacheStats,
) -> String {
    format!(
        "[PROFILE cache_close stage {rank}] wide={}/{}/{} prefill={}/{}/{} decode={}/{}/{} mtp={}/{}/{} (hits/misses/evictions)\n",
        w.hits, w.misses, w.evictions,
        p.hits, p.misses, p.evictions,
        d.hits, d.misses, d.evictions,
        m.hits, m.misses, m.evictions,
    )
}

/// Classification of one compiled or executed V2 FP8-143 MoE block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum V2MoeProgramKind {
    /// `rows >= 16` V2 FP8-143 SRAM-B block compiled with routed `CompactTrain::fp32_with_layout`.
    Routed,
    /// `rows >= 16` V2 FP8-143 block compiled with static `Operation::Fp32` (capability gate,
    /// `GAUDIUM_NEMO_V2_COMPACT_MME=0`, paired `D_exp_live <= 640`, or route-arena fallback).
    StaticWide,
    /// `rows < 16` single-chunk V2 FP8-143 block compiled with static `Operation::Fp32`.
    StaticShort,
}

impl V2MoeProgramKind {
    pub(crate) fn of(rows: u32, routed: bool) -> Self {
        if routed {
            Self::Routed
        } else if rows >= V2_COMPACT_MIN_ROWS {
            Self::StaticWide
        } else {
            Self::StaticShort
        }
    }
}

/// Cumulative runtime compilation and execution evidence for V2 FP8-143 MoE program selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct V2MoeSelectionStats {
    pub compiled_routed: u64,
    pub compiled_static_wide: u64,
    pub compiled_static_short: u64,
    pub executed_routed: u64,
    pub executed_static_wide: u64,
    pub executed_static_short: u64,
}

impl V2MoeSelectionStats {
    pub(crate) fn note_compiled(&mut self, kind: V2MoeProgramKind, blocks: u64) {
        match kind {
            V2MoeProgramKind::Routed => self.compiled_routed += blocks,
            V2MoeProgramKind::StaticWide => self.compiled_static_wide += blocks,
            V2MoeProgramKind::StaticShort => self.compiled_static_short += blocks,
        }
    }

    pub(crate) fn note_executed(&mut self, kind: V2MoeProgramKind, blocks: u64) {
        match kind {
            V2MoeProgramKind::Routed => self.executed_routed += blocks,
            V2MoeProgramKind::StaticWide => self.executed_static_wide += blocks,
            V2MoeProgramKind::StaticShort => self.executed_static_short += blocks,
        }
    }

    pub(crate) fn note_compiled_counts(&mut self, counts: V2MoeBlockCounts) {
        self.compiled_routed += u64::from(counts.routed);
        self.compiled_static_wide += u64::from(counts.static_wide);
        self.compiled_static_short += u64::from(counts.static_short);
    }

    pub(crate) fn note_executed_counts(&mut self, counts: V2MoeBlockCounts) {
        self.executed_routed += u64::from(counts.routed);
        self.executed_static_wide += u64::from(counts.static_wide);
        self.executed_static_short += u64::from(counts.static_short);
    }

    pub(crate) fn plus(self, other: Self) -> Self {
        Self {
            compiled_routed: self.compiled_routed + other.compiled_routed,
            compiled_static_wide: self.compiled_static_wide + other.compiled_static_wide,
            compiled_static_short: self.compiled_static_short + other.compiled_static_short,
            executed_routed: self.executed_routed + other.executed_routed,
            executed_static_wide: self.executed_static_wide + other.executed_static_wide,
            executed_static_short: self.executed_static_short + other.executed_static_short,
        }
    }

    pub(crate) fn format_named_close_line(
        &self,
        rank: usize,
        label: &str,
        route_arena_bytes: u64,
    ) -> String {
        format!(
            "[stage {rank}] {label}: compiled_routed={} compiled_static_wide={} compiled_static_short={} executed_routed={} executed_static_wide={} executed_static_short={} route_arena_bytes={route_arena_bytes}\n",
            self.compiled_routed,
            self.compiled_static_wide,
            self.compiled_static_short,
            self.executed_routed,
            self.executed_static_wide,
            self.executed_static_short,
        )
    }

    #[cfg(test)]
    pub(crate) fn format_close_line(&self, rank: usize, route_arena_bytes: u64) -> String {
        self.format_named_close_line(rank, "v2_moe_selection", route_arena_bytes)
    }
}

/// Emits one complete newline-terminated diagnostic record in a single `write_all` call so
/// concurrent multi-card worker processes sharing one open file description (`>"$log" 2>&1`) or
/// pipe (`<= PIPE_BUF`) never interleave format fragments mid-line.
// TODO(proof #1217): every stage stderr record ends in `'\n'`, contains no interior
// newline, and is emitted via one `write_all` call (`<= PIPE_BUF` bytes).
fn write_single_line(dst: &mut impl Write, line: &str) {
    debug_assert!(line.ends_with('\n'));
    debug_assert!(!line[..line.len().saturating_sub(1)].contains('\n'));
    let _ = dst.write_all(line.as_bytes());
}

pub(super) fn write_stage_stderr_line(line: &str) {
    let mut err = std::io::stderr().lock();
    write_single_line(&mut err, line);
}
/// FP32 LM head column tile block size matching `experts::dense::HEAD_F32_COLS_BLOCK`.
const HEAD_F32_COLS_BLOCK: u32 = 16_384;

/// Splits `rows` consecutive tokens starting at `start_pos` into wide prefill segments
/// `(cur_pos, sub_rows, use_wide)` of at most `max_wide_sub_rows` (`1,024`).
///
/// Any prompt width `1..=1,024` (including `T = 27`, `T = 32`, and unaligned continuations) stays
/// in ONE single segment across all trunk blocks (`run_gdp_mixer` sub-tiles the recurrence core
/// internally into `<= 256`-row `GdpTile` / padded `GdpTileEnd` / `< 16`-row `gdp_grid` sub-chunks
/// with bit-exact state handoff).
// TODO(proof #1217): segments partition `[start_pos, start_pos + rows)` contiguously with
// `1 <= sub_rows <= max_wide` and `use_wide == (sub_rows >= GDP_CHUNK_TOKENS)`.
/// Splits `rows` tokens starting at `start_pos` into stage segments `(cur_pos, sub_rows, use_wide)`.
/// When `snapshot_for_rollback` is true and `rows <= GDP_CHUNK_TOKENS`, keeps the entire verify
/// block as ONE unsplit `gdp_preps + gdp_grid(SLOTS=2)` segment so a 16-token boundary crossing
/// never overwrites `S[par]` or `prev_conv_slot` before rollback.
// TODO(proof #1217): speculative verify (`snapshot_for_rollback && rows <= 16`)
// always emits exactly one non-wide segment covering `[start_pos, start_pos + rows)`.
pub(crate) fn plan_stage_segments_for(
    start_pos: u64,
    rows: u32,
    max_wide_sub_rows: u32,
    snapshot_for_rollback: bool,
) -> Vec<(u64, u32, bool)> {
    if snapshot_for_rollback && rows > 0 && rows <= GDP_CHUNK_TOKENS {
        return vec![(start_pos, rows, false)];
    }
    plan_stage_segments(start_pos, rows, max_wide_sub_rows)
}

// TODO(proof #1217): the segments cover the rows once, in order, each of `max_wide`, a
// supported tile width, or at most 1,024 rows.
pub(crate) fn plan_stage_segments(
    start_pos: u64,
    rows: u32,
    max_wide_sub_rows: u32,
) -> Vec<(u64, u32, bool)> {
    let max_wide = (max_wide_sub_rows / GDP_CHUNK_TOKENS).max(1) * GDP_CHUNK_TOKENS;
    let mut out = Vec::new();
    let mut done = 0u32;
    while done < rows {
        let cur_pos = start_pos + u64::from(done);
        // (a rest of a rare width above 1,024 rows would need programs of its own)
        let sub_rows = match rows - done {
            left if left >= max_wide => max_wide,
            left if left <= PREFILL_MIXER_CHUNK_ROWS || SUPPORTED_PREFILL_TILE_ROWS.contains(&left) => left,
            _ => PREFILL_MIXER_CHUNK_ROWS,
        };
        let use_wide = sub_rows >= GDP_CHUNK_TOKENS;
        out.push((cur_pos, sub_rows, use_wide));
        done += sub_rows;
    }
    out
}

/// One bit-exact recurrence sub-chunk inside [`DirectStageBackend::run_gdp_mixer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GdpSubChunk {
    /// Short unaligned lead, `< 16`-row tail, or decode step (`gdp_prep + gdp_grid`).
    Grid { off: u32, pos: u64, rows: u32 },
    /// Exact 16-aligned wide `GdpTile(rows).apart()` (`rows` multiple of 16, `<= 256`).
    WideFull { off: u32, pos: u64, rows: u32 },
    /// Padded wide `GdpTile(padded_rows).apart()` + `GdpTileEnd` (`pos % 32 == 0`, `bg.slots == 2`,
    /// `16 < valid_rows < padded_rows <= 256`), avoiding a `16 + rem` split for prompts like `T = 27`.
    WidePadded {
        off: u32,
        pos: u64,
        valid_rows: u32,
        padded_rows: u32,
    },
}

/// Plans bit-exact GDP recurrence sub-chunks partitioning `[cur_pos, cur_pos + sub_rows)`.
// TODO(proof #1217): sub-chunks partition `0..sub_rows` contiguously; `WideFull` has
// `pos % 16 == 0 && rows % 16 == 0 && rows <= 256`; `WidePadded` has `pos % 32 == 0 && can_pad_tile`
// so `gdp_last`'s local `par = (valid >> 4) & 1` equals global `((pos + valid) >> 4) & 1`.
pub(crate) fn plan_gdp_subchunks(
    geom: GdpGeometry,
    cur_pos: u64,
    sub_rows: u32,
    can_pad_tile: bool,
) -> Vec<GdpSubChunk> {
    let mut out = Vec::new();
    let mut off = 0u32;
    while off < sub_rows {
        let pos = cur_pos + u64::from(off);
        let rem = sub_rows - off;
        let pad = can_pad_tile && pos.is_multiple_of(u64::from(2 * GDP_CHUNK_TOKENS));
        let chunks = if pad { rem.div_ceil(GDP_CHUNK_TOKENS) } else { rem / GDP_CHUNK_TOKENS };
        let max_wave = geom.wave_rows(chunks);
        if !pos.is_multiple_of(u64::from(GDP_CHUNK_TOKENS)) {
            let to_align = GDP_CHUNK_TOKENS - (pos % u64::from(GDP_CHUNK_TOKENS)) as u32;
            let take = rem.min(to_align);
            out.push(GdpSubChunk::Grid {
                off,
                pos,
                rows: take,
            });
            off += take;
        } else if rem < GDP_CHUNK_TOKENS {
            out.push(GdpSubChunk::Grid {
                off,
                pos,
                rows: rem,
            });
            off += rem;
        } else if pad && rem <= max_wave && !rem.is_multiple_of(GDP_CHUNK_TOKENS) {
            let padded = rem.next_multiple_of(GDP_CHUNK_TOKENS);
            out.push(GdpSubChunk::WidePadded {
                off,
                pos,
                valid_rows: rem,
                padded_rows: padded,
            });
            off += rem;
        } else {
            let take = ((rem / GDP_CHUNK_TOKENS) * GDP_CHUNK_TOKENS).min(max_wave);
            out.push(GdpSubChunk::WideFull {
                off,
                pos,
                rows: take,
            });
            off += take;
        }
    }
    out
}

/// Minimum row count to allocate for `s_qkv`, `s_dec`, `s_beta_in`, `s_eg`, `s_beta`, `s_o`
/// so any trailing `WidePadded` sub-chunk has valid padded row slices without OOB tensor views.
pub(crate) fn gdp_subchunks_alloc_rows(chunks: &[GdpSubChunk], sub_rows: u32) -> u32 {
    match chunks.last() {
        Some(&GdpSubChunk::WidePadded {
            off, padded_rows, ..
        }) => (off + padded_rows).max(sub_rows),
        _ => sub_rows,
    }
}

/// Returns the HBM scan sub-chunk row count (`rt`) for `lower_indexer_scan` so raw score scratch
/// stays `<= 48 MiB` while maximizing key reuse across every context class.
pub(crate) fn hbm_scan_chunk_rows(active_keys: u32, sub_rows: u32, raw_bf16: bool) -> u32 {
    if active_keys <= 8_192 && raw_bf16 {
        sub_rows.min(128)
    } else if active_keys <= DSA_STAGE1_CHUNK && raw_bf16 {
        sub_rows.min(64)
    } else if active_keys <= 4_096 {
        sub_rows.min(64)
    } else {
        sub_rows.min(16)
    }
}

/// Carves [`DsaIndexerWork`] and appends any reused spans matching [`lower_indexer_scan`]'s exact
/// single-stage vs two-stage boundary ([`DsaGeometry::uses_two_stage_scan`]).
// TODO(proof #1217): prove `raw_alt` is allocated only when `geom.decode_idx_fastpath`,
// `n_batches >= 2`, and `scan_sc.remaining_bytes() >= raw_bytes` so tight scratch degrades
// cleanly to single-bank `raw_alt: None` without OOM, and every allocated `raw_alt` is pushed to
// `scan_reuse`.
pub(super) fn plan_hbm_indexer_scan(
    geom: DsaGeometry,
    active_keys: u32,
    rt: u32,
    raw_bf16: bool,
    scan_sc: &mut ScratchBump,
    scan_reuse: &mut Vec<Span>,
) -> Result<DsaIndexerWork, String> {
    let raw_el = if raw_bf16 { 2u64 } else { 4u64 };
    let h_idx = geom.idx_heads;
    let use_two_stage = geom.uses_two_stage_scan(active_keys, rt, raw_bf16);
    if !use_two_stage {
        let s_raw = scan_sc.take(active_keys, h_idx * rt, raw_el)?;
        let s_uk = scan_sc.take(active_keys, rt, 4)?;
        let s_bm = scan_sc.take(64, bitmap_groups(active_keys) * rt, 4)?;
        Ok(DsaIndexerWork {
            chunks_batch: 1,
            raw: s_raw,
            raw_alt: None,
            ukey: s_uk,
            bm1: s_bm,
            cand_ukey: None,
            cand_pos: None,
            bm2: None,
        })
    } else {
        let n_chunks = active_keys.div_ceil(DSA_STAGE1_CHUNK);
        let batch = geom.scan_chunks_batch(rt, n_chunks);
        let n_batches = indexer_two_stage_batches(active_keys, batch);
        let batch_keys = batch * DSA_STAGE1_CHUNK;
        let s_raw = scan_sc.take(batch_keys, h_idx * rt, raw_el)?;
        let s_uk = scan_sc.take(batch_keys, rt, 4)?;
        let ng1 = bitmap_groups(DSA_STAGE1_CHUNK);
        let s_bm1 = scan_sc.take(64, ng1 * batch * rt, 4)?;
        let s_cand_uk = scan_sc.take(geom.topk, n_chunks * rt, 4)?;
        let s_cand_pos = scan_sc.take(geom.topk, n_chunks * rt, 4)?;
        let ng2 = bitmap_groups(n_chunks * geom.topk);
        let s_bm2 = scan_sc.take(64, ng2 * rt, 4)?;
        let raw_bytes = u64::from(batch_keys)
            .saturating_mul(u64::from(h_idx * rt))
            .saturating_mul(raw_el);
        let s_raw_alt = if geom.decode_idx_fastpath
            && n_batches >= 2
            && scan_sc.remaining_bytes() >= raw_bytes
        {
            let alt = scan_sc.take(batch_keys, h_idx * rt, raw_el)?;
            scan_reuse.push(alt);
            Some(alt)
        } else {
            None
        };
        scan_reuse.extend([s_raw, s_uk, s_bm1, s_cand_uk, s_cand_pos, s_bm2]);
        Ok(DsaIndexerWork {
            chunks_batch: batch,
            raw: s_raw,
            raw_alt: s_raw_alt,
            ukey: s_uk,
            bm1: s_bm1,
            cand_ukey: Some(s_cand_uk),
            cand_pos: Some(s_cand_pos),
            bm2: Some(s_bm2),
        })
    }
}

// ===========================================================================
// Per-lane mutable tracking inside a card stage
// ===========================================================================

#[derive(Clone, Debug)]
struct GdpRollbackSnap {
    start_pos: u64,
    prev_conv_slot: Vec<u32>,
    /// Base slot index (`0` or `side`) where `gdp_preps` wrote per-token checkpoints `0..wrote_rows`.
    wrote_side_base: Vec<u32>,
    wrote_rows: u32,
}

/// Host-RAM snapshot of one lane's hosted GDP recurrent & conv states at prompt position `pos`.
/// Takes ~14 MiB of host RAM per Flash stage and **0 extra HBM**; Sparse MQA KV/indexer caches
/// are append-only by position and need no copy to rewind back to `pos`.
#[derive(Clone, Debug)]
struct LaneGdpCheckpoint {
    conv_slot: Vec<u32>,
    gdp_state: Vec<Vec<u8>>,
    gdp_conv: Vec<Vec<u8>>,
    gdp_kp: Vec<Option<Vec<u8>>>,
    gdp_p: Vec<Option<Vec<u8>>>,
    /// The hidden rows up to `pos` that MTP has not consumed, and always the last one (rank
    /// `N - 1`), with the position of the first.
    mtp_h_base: u64,
    mtp_h: Vec<u16>,
}

#[derive(Clone, Debug)]
struct LaneRuntimeState {
    import: Option<(u64, u64, u64)>,
    pos: u64,
    /// Active conv ring slot (`0..conv_total_slots()`) per hosted GDP block on this stage.
    conv_slot: Vec<u32>,
    /// Committed MTP KV cursor on rank `N - 1`.
    mtp_pos: u64,
    /// Saved GDP two-sided conv checkpoints for exact speculative rollback (`0..=drafts`).
    rollback_snap: Option<GdpRollbackSnap>,
    /// First trunk position represented by `pending_mtp_h[0..dim]` on rank `N - 1`.
    pending_mtp_h_base: u64,
    /// Normalized BF16 trunk hidden states cached locally on rank `N - 1` for MTP prime & draft.
    pending_mtp_h: Vec<u16>,
    /// Optional stage-0 soft-token embeddings (`pos -> [dim] BF16`) overriding `tok_embeddings`.
    soft_embeddings: BTreeMap<u64, Vec<u16>>,
    /// Optional host-RAM READ-only prompt-end checkpoints (cap 2: earliest first prompt + latest
    /// turn prompt) for multi-turn prefix reuse under split reading/writing arithmetic.
    checkpoints: BTreeMap<u64, LaneGdpCheckpoint>,
    /// Observed token shortlist membership window for script-agnostic adaptive head selection.
    shortlist_tracker: ShortlistLaneTracker,
    /// Rows of the rare tokens this request used last, for the grouped draft head.
    recent_tiles: groups::RecentTiles,
}

impl LaneRuntimeState {
    fn new(num_gdp_blocks: usize) -> Self {
        Self {
            import: None,
            pos: 0,
            conv_slot: vec![0u32; num_gdp_blocks],
            mtp_pos: 0,
            rollback_snap: None,
            pending_mtp_h_base: 0,
            pending_mtp_h: Vec::new(),
            soft_embeddings: BTreeMap::new(),
            checkpoints: BTreeMap::new(),
            shortlist_tracker: ShortlistLaneTracker::default(),
            recent_tiles: groups::RecentTiles::default(),
        }
    }
}

/// Per-step host/device timing breakdown recorded inside [`DirectStageBackend`] when
/// `GAUDIUM_NEMO_PROFILE=1` is active (AGENTS.md §1a).
#[derive(Clone, Copy, Debug, Default)]
pub struct StageStepProfile {
    pub prepare_us: f64,
    pub run_us: f64,
    pub release_us: f64,
    pub upload_us: f64,
    pub download_us: f64,
    pub embed_us: f64,
    pub gdp_us: f64,
    pub sparse_us: f64,
    pub dense_us: f64,
    pub moe_us: f64,
    pub head_us: f64,
    pub mtp_us: f64,
    pub dag_count: u32,
    pub edma_count: u32,
}

/// Optional per-step output returned by [`DirectStageBackend::exec_lane_rows`].
#[derive(Clone, Debug, Default)]
pub struct LaneRowsOutput {
    /// Greedy argmax tokens on rank `N - 1` (empty on earlier stages or when logits not requested).
    pub argmax_tokens: Vec<i32>,
    /// Full FP32 logits `[rows, vocab]` on rank `N - 1` when `want_logits` is true.
    pub logits_f32: Vec<f32>,
    /// The lists of the rows' best scores, where they were asked for ([`Scores::Lists`]).
    pub lists: Vec<u8>,
    /// Final normalized BF16 hidden states `[rows, dim]` on rank `N - 1` when head/norm runs
    /// (when online MTP priming consumed the leading `online_mtp_primed_rows` directly from HBM,
    /// only the rows after them, and always the last row).
    pub last_hidden_bf16: Vec<u16>,
    /// Leading prompt rows in `[start_pos, start_pos + online_mtp_primed_rows)` already primed
    /// into MTP's KV/indexer cache directly from HBM during this tile (0 when unprimed).
    pub online_mtp_primed_rows: u32,
    /// Optional per-block `streams_out` (`[rows, S, dim]` BF16) captured when `probe_blocks` is set.
    pub block_streams_bf16: BTreeMap<usize, Vec<u16>>,
}

/// Live Direct-SCAL stage runtime implementing [`CardStageBackend`] for `N >= 1` cards.
pub struct DirectStageBackend {
    spec: NemoChonkSpec,
    arena: StageArenaPlan,
    border_banks_layout: Option<BorderBanksLayout>,
    shared: SharedCardSession,
    bank: KernelBank,
    routes: Option<Routes>,
    has_compact_mme: bool,
    v2_dispatch: crate::engine::nemochonk::experts::wide::V2Dispatch,
    moe_scales_normal: BTreeMap<usize, [bool; 2]>,
    moe_v2_plans: BTreeMap<usize, V2Fp8WeightsPlan>,
    mtp_scales_normal: Vec<[bool; 2]>,
    mtp_v2_plans: Vec<V2Fp8MtpWeightsPlan>,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    mtp_dsa_geom: Option<DsaGeometry>,
    dense_cfgs: BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: BTreeMap<usize, MoeBlockConfig>,
    mtp_moe_cfgs: Vec<MtpMoeConfig>,
    /// Maps trunk `block_idx` -> index into `BoundLaneState::gdp`.
    gdp_index_of_block: BTreeMap<usize, usize>,
    /// Maps trunk `block_idx` -> index into `BoundLaneState::sparse`.
    sparse_index_of_block: BTreeMap<usize, usize>,
    lane_states: Vec<LaneRuntimeState>,
    tap_writer: Option<TapCaptureWriter>,
    observations: Option<Box<insight::Observations>>,
    _reader_lease: Option<(crate::engine::shared::lease::Exclusive, crate::engine::shared::lease::Lease)>,
    live: LiveReporter,
    profile_enabled: bool,
    step_profile: StageStepProfile,
    decode_cache: PreparedProgramCache<DecodeProgramKey, CachedUnifiedWritingProgram>,
    decode_packed_cache: DecodePackedCache,
    prefill_cache: PreparedProgramCache<PrefillProgramKey, CachedPrefillProgram>,
    wide_moe_cache: PreparedProgramCache<WideMoeCacheKey, Vec<PreparedDag>>,
    wide_moe_v2_kinds: BTreeMap<WideMoeCacheKey, V2MoeProgramKind>,
    v2_moe_selection: V2MoeStageSelection,
    mtp_cache: PreparedProgramCache<MtpProgramKey, CachedMtpProgram>,
    bypass_decode_cache: bool,
    packed_step_enabled: bool,
    stage_order: StageOrder,
    prefill_chain: bool,
    /// The commands that may bind programs while their input is in flight.
    prepares_ahead: crate::decisions::WaitingPrograms,
    /// Whether exact experts join the writing programs ([`BF16_JOIN_ENV`]).
    bf16_join: bool,
    prefill_options: PrefillOptions,
    /// Opt-in canonical partial-tail prefill bucketing (`GAUDIUM_NEMO_PREFILL_BUCKETS=1`).
    prefill_buckets: bool,
    /// When `true` (`GAUDIUM_NEMO_PREFILL_POOL_PIN=1`), proactively drop stale `prefill_cache`
    /// buckets before compiling the next bucket so `wide_moe_cache` and `decode_cache` suffer
    /// zero evictions, and throttle `prepare_ahead` before it can evict `wide_moe_cache`.
    prefill_pool_pin: bool,
    shortlist_gate: Option<DraftShortlistGate>,
    /// The tile of every token's row in the grouped draft head (empty without one).
    draft_group_tiles: Vec<u32>,
    shortlist_is_identity: bool,
    has_full_fp8_draft: bool,
    default_draft_head_mode: MtpDraftHeadMode,
    vision: Option<StageVision>,
    /// When `false` (greedy decode/tile), `decode_head_outputs` computes argmax directly from
    /// raw downloaded bytes without allocating or returning a `rows * vocab` `Vec<f32>`.
    return_head_logits_f32: bool,
    /// Whether the lists of the best scores do in place of the scores.
    take_head_lists: bool,
    /// Rows of the steps that ran inside the running tile, for its profile line.
    steps_in_tile: Vec<u32>,
    /// Optional single-shot served prefill route capture (`GAUDIUM_NEMO_SERVED_ROUTE_CAPTURE`).
    served_route_capture: Option<Box<route_capture::ServedRouteCapture>>,
    /// Coordinates of the currently executing prefill tile when `served_route_capture` is active.
    active_served_tile: Option<route_capture::ActiveServedTile>,
    /// Detached control prefill donors kept for Rapid selective DAG reuse on kernel-only edits (#1314).
    #[cfg(feature = "rapid-stage")]
    rapid_prefill_donors: Vec<Arc<CachedPrefillFixed>>,
    /// Per-entry kernel usage maps for Rapid selective invalidation (#1314).
    #[cfg(feature = "rapid-stage")]
    rapid_prefill_kernels: BTreeMap<PrefillProgramKey, BTreeMap<String, usize>>,
    #[cfg(feature = "rapid-stage")]
    rapid_wide_moe_kernels: BTreeMap<WideMoeCacheKey, BTreeMap<String, usize>>,
    #[cfg(feature = "rapid-stage")]
    rapid_decode_kernels: BTreeMap<DecodeProgramKey, BTreeMap<String, usize>>,
}

/// The served tile and its load-time program must request the same final-stage outputs.
/// Every last-stage tile runs the head and an attached drafter needs all hidden rows.
fn tile_outputs(last_stage: bool, has_mtp: bool) -> (bool, bool) {
    (last_stage, last_stage && has_mtp)
}

/// Per-stage V2 FP8-143 MoE selection split between reading/prefill and writing/decode passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct V2MoeStageSelection {
    pub prefill: V2MoeSelectionStats,
    pub writing: V2MoeSelectionStats,
}

impl V2MoeStageSelection {
    pub(crate) fn of_mut(&mut self, class: ExpertClass) -> &mut V2MoeSelectionStats {
        match class {
            ExpertClass::Reading => &mut self.prefill,
            ExpertClass::Writing => &mut self.writing,
        }
    }

    pub(crate) fn total(&self) -> V2MoeSelectionStats {
        self.prefill.plus(self.writing)
    }
}

fn wide_moe_key(
    block_idx: usize,
    sub_rows: u32,
    expert_class: ExpertClass,
    [r_block_in, r_post_mixer, r_out, work_base]: [Span; 4],
) -> WideMoeCacheKey {
    WideMoeCacheKey {
        block_idx,
        sub_rows,
        expert_class,
        r_block_in_addr: r_block_in.address(),
        r_post_mixer_addr: r_post_mixer.address(),
        r_out_addr: r_out.address(),
        scratch_addr: work_base.address(),
    }
}

/// On a full expert cache, prefer to displace reading programs that no resident tile calls.
/// A caller without coverage spares those of its own row count, so an uncached tile can keep a
/// full pass too.
/// Page pressure still uses the shared age order. No extra pins survive insertion.
// TODO(proof #1217): coverage requires the exact block, class, row count and four
// addresses, and can only change the choice among idle, unprotected eviction candidates.
fn cache_wide_moe<V>(
    wide: &mut PreparedProgramCache<WideMoeCacheKey, V>,
    prefill: &PreparedProgramCache<PrefillProgramKey, CachedPrefillProgram>,
    flight: &SramFlightGuard,
    key: WideMoeCacheKey,
    value: V,
    release: impl FnMut(V),
) -> Result<(), (V, String)> {
    let covered = |k: &WideMoeCacheKey| {
        prefill.iter().any(|(tile, program)| {
            tile.sub_rows == k.sub_rows && tile.expert_class == k.expert_class
                && program.steps.iter().any(|step| match step {
                    CachedPrefillStep::WideMoe(w) => wide_moe_key(
                        w.block_idx, tile.sub_rows, tile.expert_class,
                        [w.r_block_in, w.r_post_mixer, w.r_out, w.work_base],
                    ) == *k,
                    CachedPrefillStep::Prepared(_) | CachedPrefillStep::SplitLoop(_) => false,
                })
        })
    };
    let prefer = wide.stats().entries == wide.capacity() && key.expert_class == ExpertClass::Reading;
    let incoming_covered = prefer && covered(&key);
    // The rest of a prompt runs in widths without a prompt program. Two such widths together would
    // push out the experts of full tiles, and the next prompt would build those again.
    // TODO(proof #1217): without coverage of its own, an incoming expert replaces a covered one only
    // when every idle, unprotected Reading expert is covered or of the incoming row count.
    wide.try_insert_preferring_if_idle(
        flight, key, value, &[],
        |old| !prefer || (old.expert_class == ExpertClass::Reading && !covered(old)
            && (incoming_covered || old.sub_rows != key.sub_rows)),
        release,
    ).map(|_| ())
}

/// Result of pool-aware prefill-only reclamation under `GAUDIUM_NEMO_PREFILL_POOL_PIN=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PrefillPoolPinCheck {
    /// Required free command pages before compiling the incoming `prefill_cache` entry.
    pub target_free: usize,
    /// Number of stale/inactive `prefill_cache` entries evicted to make room.
    pub evicted_prefill: usize,
    /// `true` iff `free_pages >= target_free` after evicting only unprotected `prefill_cache` entries.
    pub fits_without_touching_pinned_caches: bool,
}

/// Computes required free command pages before compiling a `prefill_cache` entry of size
/// `need_prefill_pages` while strictly preserving `all_moe_pages` (`wide_moe_cache`) and
/// `decode_reserve` (`decode_cache` / `mtp_cache`).
// TODO(proof #1217): target_free >= need_prefill_pages + missing_moe + missing_decode,
// so whenever free_pages >= target_free, compiling the prefill entry cannot displace wide_moe_cache
// or decode_cache entries from the 32,766-page SCAL command pool.
pub(super) fn prefill_pool_pin_target_free(
    need_prefill_pages: usize,
    all_moe_pages: usize,
    wide_moe_resident_pages: usize,
    decode_reserve: usize,
    decode_resident_pages: usize,
) -> usize {
    let missing_moe = all_moe_pages.saturating_sub(wide_moe_resident_pages);
    let missing_decode = decode_reserve.saturating_sub(decode_resident_pages);
    need_prefill_pages
        .saturating_add(missing_moe)
        .saturating_add(missing_decode)
}

/// Under `GAUDIUM_NEMO_PREFILL_POOL_PIN=1`, proactively drops stale/inactive `prefill_cache`
/// entries BEFORE compiling a new `prefill_cache` bucket whenever keeping `>= 2` buckets would
/// drop free pages below `target_free` (preserving `wide_moe_cache` and `decode_cache` with
/// **0** evictions). Never touches `wide_moe_cache`, `decode_cache`, or `mtp_cache`.
///
/// The `optional` programs go first, whatever their age: a tile runs without them, in the program
/// they stand beside.
// TODO(proof #1217): only idle, unpinned, unspared `prefill_cache` entries are released
// (exactly once each); `wide_moe_cache` and `decode_cache` eviction counts remain strictly unchanged;
// no other program is released while an idle, unspared optional one is left.
#[allow(clippy::too_many_arguments)]
pub(super) fn reclaim_prefill_only_for_pool_pin<K: Ord + Copy, V, S>(
    prefill_cache: &mut PreparedProgramCache<K, V>,
    flight: &SramFlightGuard,
    spare_prefill: &[K],
    optional: impl Fn(&K) -> bool,
    pool: &mut S,
    free_pages: impl Fn(&S) -> usize,
    target_free: usize,
    mut release_one: impl FnMut(&mut S, V),
) -> Result<PrefillPoolPinCheck, String> {
    let before = prefill_cache.stats().evictions;
    let room = |s: &S| free_pages(s) >= target_free;
    let fits = optional_prefill_room(prefill_cache, flight, spare_prefill, optional, pool, &room, &mut release_one)?
        || prefill_cache.make_room_if_idle(flight, spare_prefill, pool, &room, release_one)?;
    let evicted_prefill = (prefill_cache.stats().evictions - before) as usize;
    Ok(PrefillPoolPinCheck {
        target_free,
        evicted_prefill,
        fits_without_touching_pinned_caches: fits,
    })
}

/// Makes `room` by releasing `optional` prompt programs alone, oldest first.
// TODO(proof #1217): releases idle, unpinned, unspared optional programs and nothing else.
pub(super) fn optional_prefill_room<K: Ord + Copy, V, S>(
    prefill_cache: &mut PreparedProgramCache<K, V>,
    flight: &SramFlightGuard,
    spare_prefill: &[K],
    optional: impl Fn(&K) -> bool,
    pool: &mut S,
    room: impl Fn(&S) -> bool,
    release_one: impl FnMut(&mut S, V),
) -> Result<bool, String> {
    let kept: Vec<K> = prefill_cache.iter().map(|(k, _)| *k).filter(|k| !optional(k) || spare_prefill.contains(k)).collect();
    prefill_cache.make_room_if_idle(flight, &kept, pool, room, release_one)
}

/// Evicts unprotected programs across all four stage caches (`wide_moe_cache`,
/// `prefill_cache`, `mtp_cache`, `decode_cache`) as far as `mode` goes ([`reclaim::idle`]),
/// failing closed if `live.sram_guard` reports any in-flight program and strictly sparing pinned
/// and caller-spared entries.
// TODO(proof #1217): no eviction occurs while `!live.sram_guard.is_idle()`, every
// evicted PreparedDag is released exactly once on `live.session`, and no pinned or spared key is
// evicted while actively executing.
#[allow(clippy::too_many_arguments)]
fn make_all_caches_room(
    live: &mut LiveCardSession,
    mode: ReclaimMode,
    rank: usize,
    reason: &str,
    profile_enabled: bool,
    wide_moe_cache: &mut PreparedProgramCache<WideMoeCacheKey, Vec<PreparedDag>>,
    prefill_cache: &mut PreparedProgramCache<PrefillProgramKey, CachedPrefillProgram>,
    decode_cache: &mut PreparedProgramCache<DecodeProgramKey, CachedUnifiedWritingProgram>,
    mtp_cache: &mut PreparedProgramCache<MtpProgramKey, CachedMtpProgram>,
    spare_prefill: &[PrefillProgramKey],
    spare_mtp: &[MtpProgramKey],
    prefill_before_wide: bool,
) -> Result<bool, String> {
    let before = wide_moe_cache.stats().evictions
        + prefill_cache.stats().evictions
        + decode_cache.stats().evictions
        + mtp_cache.stats().evictions;
    let flight = &live.sram_guard;
    let session = &mut live.session;
    // Finish returning every DAG of a selected entry, but stop selecting victims on an error.
    let gone = Released::default();
    let room = |s: &DagSession, goal| gone.failed() || s.free_command_pages() >= goal;
    let release_wide = |s: &mut DagSession, old: Vec<PreparedDag>| gone.note(release(s, old));
    let ok = gone.behind(reclaim::idle(
        mode, flight, session, room, prefill_before_wide,
        wide_moe_cache, prefill_cache, decode_cache, mtp_cache, spare_prefill, spare_mtp,
        release_wide, |s, old| gone.note(old.release(s)),
        |s, old| release_wide(s, old.dags), |s, old| release_wide(s, old.dags),
    ))?;
    let after = wide_moe_cache.stats().evictions
        + prefill_cache.stats().evictions
        + decode_cache.stats().evictions
        + mtp_cache.stats().evictions;
    let freed = after.saturating_sub(before);
    if profile_enabled && freed > 0 {
        write_stage_stderr_line(&format!(
            "[PROFILE evict stage {rank} reason={reason}] freed={freed} free_pages={} wide={} prefill={} decode={} mtp={} tier={mode:?}\n",
            session.free_command_pages(),
            wide_moe_cache.stats().entries,
            prefill_cache.stats().entries,
            decode_cache.stats().entries,
            mtp_cache.stats().entries,
        ));
    }
    Ok(ok)
}

#[derive(Clone, Copy)]
enum PrepareMode {
    Step { demand: bool },
    Prompt,
    /// Other prompt programs go first, the experts stay as long as they can. With `all`, every other
    /// idle prompt program goes before anything else is touched.
    PinnedPrompt { all: bool },
}

impl PrepareMode {
    /// `GAUDIUM_NEMO_PREFILL_POOL_PIN=1` keeps one context length, `GAUDIUM_NEMO_CROSS_LANE_CACHE=1`
    /// the programs of the other users while they fit.
    fn of_prompt(tiles: TileOptions, all: bool) -> Self {
        if tiles.pool_pin || tiles.share_lanes {
            Self::PinnedPrompt { all: all && tiles.pool_pin }
        } else {
            Self::Prompt
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn reclaim_step_pages(
    live: &mut LiveCardSession, mode: ReclaimMode, rank: usize, reason: &str, profile_enabled: bool,
    wide: &mut PreparedProgramCache<WideMoeCacheKey, Vec<PreparedDag>>,
    prefill: &mut PreparedProgramCache<PrefillProgramKey, CachedPrefillProgram>,
    decode: &mut PreparedProgramCache<DecodeProgramKey, CachedUnifiedWritingProgram>,
    mtp: &mut PreparedProgramCache<MtpProgramKey, CachedMtpProgram>,
    packed: &mut DecodePackedCache, beside: &[MtpProgramKey], prefill_before_wide: bool,
) -> Result<bool, String> {
    let gone = Released::default();
    // TODO(proof #1217): only idle, unpinned packed programs participate in a refusal retry.
    match mode {
        ReclaimMode::Incremental(target) => {
            if make_all_caches_room(
                live, mode, rank, reason, profile_enabled, wide, prefill, decode, mtp, &[], beside, prefill_before_wide,
            )? {
                return Ok(true);
            }
            gone.behind(packed.make_room_if_idle(&live.sram_guard, &mut live.session,
                |s| s.free_command_pages() >= target, |s, old| gone.note(old.release(s))))
        }
        ReclaimMode::Full => {
            let released = release_all_caches_sparing(
                live, rank, reason, profile_enabled, wide, prefill, decode, mtp, &[], beside,
            )?;
            let before = packed.used_command_pages();
            gone.behind(packed.make_room_if_idle(&live.sram_guard, &mut live.session, |_| false, |s, old| gone.note(old.release(s))))?;
            Ok(released || packed.used_command_pages() < before)
        }
        _ => make_all_caches_room(
            live, mode, rank, reason, profile_enabled, wide, prefill, decode, mtp, &[], beside, prefill_before_wide,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn reclaim_step_compact_tables(
    live: &mut LiveCardSession,
    mode: ReclaimMode,
    before: (usize, usize),
    rank: usize,
    reason: &str,
    profile_enabled: bool,
    wide: &mut PreparedProgramCache<WideMoeCacheKey, Vec<PreparedDag>>,
    prefill: &mut PreparedProgramCache<PrefillProgramKey, CachedPrefillProgram>,
    decode: &mut PreparedProgramCache<DecodeProgramKey, CachedUnifiedWritingProgram>,
    mtp: &mut PreparedProgramCache<MtpProgramKey, CachedMtpProgram>,
    packed: &mut DecodePackedCache,
    beside: &[MtpProgramKey],
) -> Result<bool, String> {
    let ev_before = wide.stats().evictions
        + prefill.stats().evictions
        + decode.stats().evictions
        + mtp.stats().evictions
        + packed.stats().evictions;
    let flight = &live.sram_guard;
    let session = &mut live.session;
    let ok = reclaim::compact_tables_across_caches(
        mode,
        before,
        flight,
        session,
        |s| (s.free_compact_table_runs(), s.largest_compact_table_runs()),
        wide,
        prefill,
        decode,
        mtp,
        &[],
        beside,
        |dags| dags.iter().any(|d| d.compact_records().is_some()),
        CachedPrefillProgram::holds_compact_tables,
        |p: &CachedUnifiedWritingProgram| {
            p.dags.iter().any(|d| d.compact_records().is_some())
        },
        |m| m.dags.iter().any(|d| d.compact_records().is_some()),
        |s, old| release(s, old),
        |s, old| old.release(s),
        |s, old| release(s, old.dags),
        |s, old| release(s, old.dags),
        |p: &super::decode_stage_join::packed::CachedPackedWritingProgram| {
            p.dags.iter().any(|d| d.compact_records().is_some())
        },
        |f, m, s, r, rel| packed.make_room_matching_if_idle(f, m, s, r, rel),
        |s, old| old.release(s),
    )?;
    let ev_after = wide.stats().evictions
        + prefill.stats().evictions
        + decode.stats().evictions
        + mtp.stats().evictions
        + packed.stats().evictions;
    let freed = ev_after.saturating_sub(ev_before);
    if profile_enabled && freed > 0 {
        write_stage_stderr_line(&format!(
            "[PROFILE evict_tables stage {rank} reason={reason}] freed={freed} free_runs={} largest_runs={} wide={} prefill={} decode={} mtp={} tier={mode:?}\n",
            session.free_compact_table_runs(),
            session.largest_compact_table_runs(),
            wide.stats().entries,
            prefill.stats().entries,
            decode.stats().entries,
            mtp.stats().entries,
        ));
    }
    Ok(ok)
}

/// Single plain windows use the actual owner allocation. Discovery can decline before staging
/// anything. Split programs keep their own lowering and release all partial DAGs on failure.
// TODO(proof #1217): only a pure discovery refusal can enter the conservative path after a probe.
#[allow(clippy::too_many_arguments)]
fn prepare_stage_program<T>(
    live: &mut LiveCardSession,
    rank: usize,
    reason: &str,
    profile_enabled: bool,
    wide: &mut PreparedProgramCache<WideMoeCacheKey, Vec<PreparedDag>>,
    prefill: &mut PreparedProgramCache<PrefillProgramKey, CachedPrefillProgram>,
    decode: &mut PreparedProgramCache<DecodeProgramKey, CachedUnifiedWritingProgram>,
    mtp: &mut PreparedProgramCache<MtpProgramKey, CachedMtpProgram>,
    packed: &mut DecodePackedCache,
    beside: &[MtpProgramKey],
    #[cfg(feature = "rapid-stage")] detached: &mut Vec<Arc<CachedPrefillFixed>>,
    mode: PrepareMode,
    mut compile: impl FnMut(&mut DagSession, Admission) -> Result<T, PrepareError>,
) -> Result<T, String> {
    // (ahead of a prompt, prompt programs stay and the wide ones go; the pool pin gives up prompts first)
    let mut reclaim = |live: &mut LiveCardSession, target: ReclaimTarget| {
        // The retry loop samples the resource before arriving here. Releasing a
        // donor during compilation would hide that gain and could lose the retry.
        #[cfg(feature = "rapid-stage")]
        if !detached.is_empty() && super::window_fit::reclaim_detached(
            &mut live.session, target, DagSession::free_command_pages,
            |s| (s.free_compact_table_runs(), s.largest_compact_table_runs()),
            |s| prefill::release_detached_donors(detached, s).map_err(|e| e.to_string()),
        )? {
            return Ok(true);
        }
        match target {
            ReclaimTarget::CommandPages(request) => {
                let gone = Released::default();
                if matches!(
                    (&request, &mode),
                    (ReclaimMode::Reading(_), PrepareMode::PinnedPrompt { all: true })
                ) && gone.behind(prefill.release_unpinned_if_idle(
                    &live.sram_guard,
                    &[],
                    |old| gone.note(old.release(&mut live.session)),
                ))? > 0
                {
                    return Ok(true);
                }
                reclaim_step_pages(
                    live,
                    request,
                    rank,
                    reason,
                    profile_enabled,
                    wide,
                    prefill,
                    decode,
                    mtp,
                    packed,
                    beside,
                    !matches!(mode, PrepareMode::Prompt),
                )
            }
            ReclaimTarget::CompactTables { mode: request, before } => reclaim_step_compact_tables(
                live,
                request,
                before,
                rank,
                reason,
                profile_enabled,
                wide,
                prefill,
                decode,
                mtp,
                packed,
                beside,
            ),
        }
    };
    if matches!(mode, PrepareMode::Step { demand: true }) {
        if let Some(program) = try_single_or_flush_with_tables(
            live,
            |s| &s.sram_guard,
            |s| s.session.free_command_pages(),
            |s| (s.session.free_compact_table_runs(), s.session.largest_compact_table_runs()),
            |s| compile(&mut s.session, Admission::Single),
            &mut reclaim,
        )? {
            return Ok(program);
        }
    }
    // Split compilers stage before preparing DAGs and release partial programs on failure.
    // TODO(proof #1217): retry a released sequence only on a room refusal, keeping the same pinned and spared keys.
    try_single_or_flush_with_tables(
        live,
        |s| &s.sram_guard,
        |s| s.session.free_command_pages(),
        |s| (s.session.free_compact_table_runs(), s.session.largest_compact_table_runs()),
        |s| compile(&mut s.session, Admission::Conservative),
        reclaim,
    )?
    .ok_or_else(|| "unexpected split during conservative preparation".into())
}

/// Releases every unpinned, non-spared entry across all four stage caches as a last-resort retry
/// after a failed compile, failing closed if `live.sram_guard` reports any in-flight program.
/// Returns `Ok(true)` iff at least one cached entry was actually released.
#[allow(clippy::too_many_arguments)]
fn release_all_caches_sparing(
    live: &mut LiveCardSession,
    rank: usize,
    reason: &str,
    profile_enabled: bool,
    wide_moe_cache: &mut PreparedProgramCache<WideMoeCacheKey, Vec<PreparedDag>>,
    prefill_cache: &mut PreparedProgramCache<PrefillProgramKey, CachedPrefillProgram>,
    decode_cache: &mut PreparedProgramCache<DecodeProgramKey, CachedUnifiedWritingProgram>,
    mtp_cache: &mut PreparedProgramCache<MtpProgramKey, CachedMtpProgram>,
    spare_prefill: &[PrefillProgramKey],
    spare_mtp: &[MtpProgramKey],
) -> Result<bool, String> {
    let flight = &live.sram_guard;
    let session = &mut live.session;
    let mut released = 0usize;
    let gone = Released::default();
    released += wide_moe_cache.release_unpinned_if_idle(flight, &[], |old| gone.note(release(session, old)))?;
    released += prefill_cache.release_unpinned_if_idle(flight, spare_prefill, |old| gone.note(old.release(session)))?;
    released += mtp_cache.release_unpinned_if_idle(flight, spare_mtp, |old| gone.note(old.release(session)))?;
    released += decode_cache.release_unpinned_if_idle(flight, &[], |old| gone.note(old.release(session)))?;
    gone.behind(Ok(()))?;
    if profile_enabled && released > 0 {
        write_stage_stderr_line(&format!(
            "[PROFILE evict stage {rank} reason={reason}_full] freed={released} free_pages={} wide={} prefill={} decode={} mtp={}\n",
            session.free_command_pages(),
            wide_moe_cache.stats().entries,
            prefill_cache.stats().entries,
            decode_cache.stats().entries,
            mtp_cache.stats().entries,
        ));
    }
    Ok(released > 0)
}

/// The runner of `tools/rapid`: one load, many programs. Only its own binary has it.
#[cfg(feature = "rapid-stage")]
#[path = "../../../rapid/mod.rs"]
pub mod rapid;

#[cfg(test)]
pub(in crate::engine::nemochonk) mod reclaim_for_tests {
    pub(in crate::engine::nemochonk) use super::reclaim::compact_tables_across_caches;
}
