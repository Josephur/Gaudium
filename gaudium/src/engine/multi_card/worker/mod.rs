//! Multi-card worker cluster coordinator and per-card worker loop (all Direct families).
//!
//! # Architecture: one worker subprocess per card
//!
//! Each card in the pipeline (`rank 0..N`, chosen strictly by canonical PCI address) runs in
//! its own isolated worker process (or in-process test harness sharing the exact same protocol
//! and state machine):
//!
//! 1. **Fault isolation:** Matches Gaudium's `direct_left` / `gaudium-fault` teardown discipline.
//!    A card fault on rank `k` never crashes sibling workers; the coordinator aborts every
//!    inter-card ring immediately, orders all `N` workers to drain compute/H2D/D2H queues and
//!    close SCAL, and waits for every worker to exit (never `SIGKILL`).
//! 2. **Per-card live telemetry & counters:** `LiveReporter` writes `{tag}.{pid}.json` and
//!    `card_meter::Card::open()` requires exactly one `/dev/accel/accel*` fd per process. One
//!    worker PID per card gives every card its own live record (`GAUDI_LIVE_TAG` tagged with
//!    stage rank and PCI address) and hardware memory-controller counter.
//! 3. **Vendor library isolation:** `libscal.so` / `libhl-thunk.so` read process-wide
//!    environment variables (`SCAL_CFG_OVERRIDE_PATH`, `HABANA_SCAL_BIN_PATH`,
//!    `GAUDI_CARDLOCK_DIR`, `GAUDI_CARD_OWNER`, `GAUDI_CARD_ACCEL_INDEX`). One process per card
//!    isolates all of these cleanly.
//! 4. **Unified `N = 1` path:** Nano on one card is literally `CardCluster` with `N = 1`, zero
//!    inter-card rings, and `SingleCardTransport`.

use super::describe::{LaneStepSlice, TileArgs};
use super::pci::PciAddr;
use super::placement::{CardStagePlan, PlacementPlan};
use super::transport::{HopTiming, TransportConfig, TransportKind};
use crate::live_report::CardCounts;
use std::path::PathBuf;

mod cluster;
mod launch;
mod prefix_bytes;
mod serve;
mod wire_cmd;
mod wire_io;
#[cfg(test)]
mod tests;

pub use cluster::{CardCluster, ClusterMember, ClusterStepResult, ClusterTileResult};
pub use launch::{
    build_chain_rings, configure_worker_command, configure_worker_command_with_flag, pump_card,
    WorkerHandle,
};
pub(crate) use launch::pump_card_peer;
pub use serve::{serve_card_worker, serve_card_worker_with, CardStageBackend, NoBreak, TileBreak};
pub use prefix_bytes::PrefixBytes;
pub use wire_cmd::{read_cmd, read_reply, write_cmd, write_reply};
#[cfg(target_os = "linux")]
pub use wire_io::fd_pass;
pub use wire_io::{read_open_spec, write_open_spec};
#[cfg(test)]
use serve::Inbox;
#[cfg(test)]
use wire_io::{get_counts, put_counts};

/// Default CLI flag passed to `/proc/self/exe` to enter the per-card worker loop.
pub const CARD_WORKER_FLAG: &str = "--multi-card-worker";

/// Wire protocol version for coordinator <-> card-worker control sockets.
const WIRE_MAGIC: u64 = 0x4e43_574b_0001_0005; // "NCWK\0\x01\0\x05"

/// Cache format tag carried over the family-agnostic worker wire protocol:
/// `0` = model family default, `1` = BF16, `2` = FP8.
pub const CACHE_FMT_DEFAULT: u8 = 0;
pub const CACHE_FMT_BF16: u8 = 1;
pub const CACHE_FMT_FP8: u8 = 2;

/// Per-card worker configuration sent from coordinator to worker at startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerOpenSpec {
    pub rank: usize,
    pub world_size: usize,
    pub pci: PciAddr,
    pub accel_index: u32,
    pub module_id: Option<u8>,
    pub block_start: usize,
    pub block_end: usize,
    pub has_embedding: bool,
    pub has_vision: bool,
    pub has_final_head: bool,
    pub has_drafter: bool,
    pub max_ctx: u64,
    pub lanes: usize,
    pub max_step_rows: u32,
    pub tile_rows: u32,
    pub border_token_bytes: u64,
    pub planned_hbm_bytes: u64,
    pub transport_kind: TransportKind,
    pub allow_network_firmware: bool,
    pub ring_slots: usize,
    pub max_slot_bytes: usize,
    /// Attention K/V cache format tag (`CACHE_FMT_DEFAULT` / `CACHE_FMT_BF16` / `CACHE_FMT_FP8`).
    pub kv_format_tag: u8,
    /// Auxiliary search/indexer cache format tag (`CACHE_FMT_DEFAULT` / `CACHE_FMT_BF16` / `CACHE_FMT_FP8`).
    pub indexer_format_tag: u8,
    /// Maximum patches for the on-card vision tower (`0` = text-only, no vision tower loaded).
    pub vision_max_patches: u64,
    pub model_dir: PathBuf,
    pub kernels_dir: PathBuf,
}

impl WorkerOpenSpec {
    /// Builds the worker open spec for stage `stage` from a validated [`PlacementPlan`].
    pub fn from_stage(
        plan: &PlacementPlan,
        stage: &CardStagePlan,
        accel_index: u32,
        module_id: Option<u8>,
        max_step_rows: u32,
        transport: &TransportConfig,
        model_dir: PathBuf,
        kernels_dir: PathBuf,
    ) -> Result<Self, String> {
        let kind = transport.validate(plan.stages.len())?;
        Ok(Self {
            rank: stage.rank,
            world_size: plan.stages.len(),
            pci: stage.pci.clone(),
            accel_index,
            module_id,
            block_start: stage.block_start,
            block_end: stage.block_end,
            has_embedding: stage.has_embedding,
            has_vision: stage.has_vision,
            has_final_head: stage.has_final_head,
            has_drafter: stage.has_drafter,
            max_ctx: plan.max_ctx,
            lanes: plan.lanes,
            max_step_rows,
            tile_rows: plan.tile_rows,
            border_token_bytes: plan.border_token_bytes,
            planned_hbm_bytes: stage.total_hbm_bytes,
            transport_kind: kind,
            allow_network_firmware: transport.allow_network_firmware,
            ring_slots: transport.ring_slots,
            max_slot_bytes: transport.max_slot_bytes,
            kv_format_tag: CACHE_FMT_DEFAULT,
            indexer_format_tag: CACHE_FMT_DEFAULT,
            vision_max_patches: 0,
            model_dir,
            kernels_dir,
        })
    }

    /// Sets explicit attention K/V and indexer cache format tags (`CACHE_FMT_*`).
    pub fn with_cache_formats(mut self, kv_format_tag: u8, indexer_format_tag: u8) -> Self {
        self.kv_format_tag = kv_format_tag;
        self.indexer_format_tag = indexer_format_tag;
        self
    }

    /// Sets the on-card vision tower patch cap (`0` = disabled).
    pub fn with_vision_max_patches(mut self, vision_max_patches: u64) -> Self {
        self.vision_max_patches = vision_max_patches;
        self
    }

    /// Computes the per-card `GAUDI_LIVE_TAG` so each card publishes a distinct live dashboard
    /// record `{tag}.{pid}.json`.
    pub fn live_tag(&self, base_tag: &str) -> String {
        let base = if base_tag.is_empty() { "multi-card" } else { base_tag };
        format!("{base}-s{}-{}", self.rank, self.pci.file_tag())
    }
}

/// Compact, bit-exact wire encoding of request sampling parameters for coupled on-card drafting
/// (shared across all multi-card model families; `None` selects greedy argmax drafting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftSampleSpec {
    pub temperature_bits: u32,
    pub top_k: u64,
    pub top_p_bits: u32,
    pub min_p_bits: u32,
    pub seed: u64,
    pub coupled: bool,
    pub draft_trunc: bool,
}

impl DraftSampleSpec {
    /// Returns `Some(spec)` for non-greedy temperature requests (`temperature > 0.0`), forcing
    /// `coupled: true, draft_trunc: true` so drafts share the target's exact `(seed, pos, token)`
    /// Gumbel-max noise (`crate::sampler::sample_row`), keeping output tokens identical to `K = 0`.
    pub fn from_gen_params(p: &crate::engine::GenParams) -> Option<Self> {
        if p.temperature.is_nan() || p.temperature <= 0.0 {
            return None;
        }
        Some(Self {
            temperature_bits: p.temperature.to_bits(),
            top_k: p.top_k,
            top_p_bits: p.top_p.to_bits(),
            min_p_bits: p.min_p.to_bits(),
            seed: p.seed,
            coupled: true,
            draft_trunc: true,
        })
    }

    pub fn to_sample_params(self) -> crate::sampler::SampleParams {
        crate::sampler::SampleParams {
            temperature: f32::from_bits(self.temperature_bits),
            top_k: self.top_k,
            top_p: f32::from_bits(self.top_p_bits),
            min_p: f32::from_bits(self.min_p_bits),
            seed: self.seed,
            coupled: self.coupled,
            draft_trunc: self.draft_trunc,
        }
    }
}

/// What the coordinator needs of a step's scores beside the greedy tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Scores {
    #[default]
    None = 0,
    /// The lists of each row's best scores. A card that makes none sends the rows.
    Lists = 1,
    Rows = 2,
}

/// What the last card makes of a step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepOutput {
    pub tokens: Vec<i32>,
    /// FP32 `[rows, vocab]`, where the rows were asked for or the card makes no lists.
    pub logits_f32: Vec<f32>,
    /// A list a row, one behind the other.
    pub lists: Vec<u8>,
}

/// Maximum requests in one draft wire frame (transport allocation guard, decoupled from user slot
/// count; backends chunk larger batches to their own hardware width).
pub(crate) const MAX_DRAFT_BATCH: usize = 64;

/// One lane's input to the final stage. A zero depth only primes the cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftRequest {
    pub lane: usize,
    /// Newly committed tokens since the last MTP prime (paired with locally cached trunk `h`).
    pub prime_tokens: Vec<i32>,
    /// Trunk sequence position of `anchor_token` (`>= 1`).
    pub anchor_pos: u64,
    /// Last committed target token (`x_{anchor_pos}`).
    pub anchor_token: i32,
    /// Number of autoregressive draft tokens to propose (`1..=3`).
    pub depth: usize,
    /// Stop token IDs; drafting stops early if a draft proposes any EOS token.
    pub eos_tokens: Vec<i32>,
    /// Optional coupled sampling specification (`None` = greedy argmax drafting).
    pub sample: Option<DraftSampleSpec>,
}

/// One bounded frame at a time on a stage's existing control socket.
pub const PREFIX_CHUNK: usize = 4 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefixOp {
    /// Query the destination geometry without consulting a saved checkpoint.
    Layout,
    Measure,
    Read { offset: u64 },
    /// None returns old/new field lengths. Some reads a compact state + row suffix frame.
    Delta { base: u64, shifted: u64, offset: Option<u64> },
    Write { offset: u64, total: u64, bytes: PrefixBytes },
}

impl PrefixOp {
    pub(crate) fn reads_frame(&self) -> bool {
        matches!(self, Self::Read { .. } | Self::Delta { offset: Some(_), .. })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixPart {
    pub lane: usize,
    pub pos: u64,
    /// Number of leading shifted slots whose inputs are entirely inside the saved prefix.
    pub valid: u64,
    pub op: PrefixOp,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixData {
    pub total: u64,
    pub rows_bytes: u64,
    pub bytes: Vec<u8>,
}

/// Bound the combined layer planes as well as each rank's message before allocating.
pub const OBSERVATION_BYTES: usize = 128 << 20;

/// Request-scoped observations. A commit names only target rows retained by verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Observation {
    /// Only the radar owner may prepare complete prompt chunks. The ordinary
    /// Begin still supplies the prompt and starts publication after reading.
    Prefill,
    Begin { prompt: Vec<i32>, cached: u64, base: Option<u64> },
    /// Only the reader rank receives committed BF16 planes from the other stages.
    Commit { pos: u64, inputs: Vec<i32>, outputs: Vec<i32>, layers: Vec<u8> },
    End,
}

/// Control-plane commands sent from coordinator to one card worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerCmd {
    /// One operation of the Rapid runner.
    #[cfg(feature = "rapid-stage")]
    Rapid(String),
    Observe { step_seq: u64, lane: usize, request: u64, event: Observation },
    Prefix { step_seq: u64, epoch: u64, part: PrefixPart },
    /// Execute one decode or speculative-verify step for the given lane slices.
    RunStep {
        step_seq: u64,
        /// Input token IDs (only populated on rank 0; empty on ranks > 0).
        input_tokens: Vec<i32>,
        slices: Vec<LaneStepSlice>,
        snapshot_for_rollback: bool,
        /// What rank `N - 1` returns beside the greedy tokens, so that the coordinator can run
        /// seeded, penalised or constrained picks.
        scores: Scores,
    },
    /// The BF16 scores of rows `first..first + rows` of the last step of `lane`, which sent their
    /// lists. They stay on the card until the lane's next step.
    ReadScores { step_seq: u64, lane: usize, first: u32, rows: u32 },
    /// Execute one wide prefill tile for a single lane.
    RunTile {
        step_seq: u64,
        /// Input token IDs for this tile (only populated on rank 0; empty on ranks > 0).
        input_tokens: Vec<i32>,
        tile: TileArgs,
        /// If true, rank `N - 1` returns last-row FP32 logits `[vocab]` for non-greedy sampling.
        want_logits: bool,
    },
    /// Prime any newly committed tokens into the built-in MTP block on rank `N - 1` and propose
    /// up to `depth` draft tokens locally on card `N - 1` (zero inter-card border hops!).
    MtpDraft { step_seq: u64, request: DraftRequest },
    /// Independent requests, answered in the same order on the final stage.
    MtpDraftBatch { step_seq: u64, requests: Vec<DraftRequest> },
    /// Reset a lane's KV caches and recurrent states (new request or cancellation).
    ResetLane { lane: usize },
    /// Roll back a lane's append-only cursor and restore recurrent state snapshot after partial
    /// speculative draft acceptance (`accepted_pos` is the new committed token count).
    RollbackLane { lane: usize, accepted_pos: u64 },
    /// Toggle reusable prepared-program decode cache on/off (for live bit-exact parity tests).
    SetDecodeCache { enabled: bool },
    /// Stage precomputed BF16 soft-token embeddings (e.g. encoded vision patches) for specific
    /// prompt positions on rank `0`, overriding `tok_embeddings[tok]` at those positions.
    StageSoftEmbeddings {
        lane: usize,
        positions: Vec<u64>,
        /// Row-major BF16 `[positions.len() * dim]`.
        hidden_bf16: Vec<u16>,
    },
    /// Save a lane's recurrent/conv state at `pos` into host RAM (0 extra HBM) so a subsequent
    /// turn can restore to `pos` and reuse the entire append-only KV prefix `0..pos`.
    SaveLaneCheckpoint { lane: usize, pos: u64 },
    /// Restore a lane's recurrent/conv state saved at `pos` and rewind the lane cursor to `pos`.
    RestoreLaneCheckpoint { lane: usize, pos: u64 },
    /// Encode one or more whole prepared images on this card's local vision tower (zero inter-card
    /// exchanges inside the vision layers) and return row-major BF16 decoder embeddings.
    EncodeImages {
        images: Vec<crate::vision::PreparedImage>,
    },
    /// A request begins or ends on a lane. Changes nothing on the card: its record and its counters
    /// follow the requests.
    LaneNote { lane: usize, note: LaneNote },
    /// Drain all queues, close transport, release SCAL/device cleanly, and exit 0.
    Close,
}

/// What [`WorkerCmd::LaneNote`] says of a lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneNote {
    /// A prompt of `prompt` tokens, of which the lane has `cached` already.
    Begin { prompt: u64, cached: u64 },
    End(Outcome),
    /// The retiring lane keeps its card for post-reply prefix reads.
    ExportStart,
    /// The reads have drained and the lane can take another request.
    ExportEnd,
}

/// How a request ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Done,
    Cancelled,
    Error,
}

impl Outcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }
}

/// Control-plane replies sent from one card worker back to the coordinator.
#[derive(Clone, Debug, PartialEq)]
pub enum WorkerReply {
    /// The answer to one operation of the Rapid runner, with the scores it asked for.
    #[cfg(feature = "rapid-stage")]
    Rapid(String, Vec<f32>),
    Observed { step_seq: u64, lane: usize, request: u64, bytes: Vec<u8> },
    Prefix { step_seq: u64, epoch: u64, rank: usize, data: PrefixData },
    /// Worker opened its PCI card, loaded weights, staged kernels, and is ready for work.
    Ready {
        rank: usize,
        pci: String,
        hbm_used_bytes: u64,
        prewarm_compiled_entries: u64,
        live_tag: String,
    },
    /// Step completed on this card stage.
    StepDone {
        step_seq: u64,
        /// Sampled / argmax token IDs per active row (only populated on the last stage `rank == N-1`).
        output_tokens: Vec<i32>,
        /// Optional FP32 logits `[rows * vocab]` (populated only on the last stage, see [`Scores`]).
        logits_f32: Vec<f32>,
        /// Optional lists of the best scores, one a row (last stage, [`Scores::Lists`]).
        lists: Vec<u8>,
        compute_us: f64,
        rx_hop: Option<HopTiming>,
        tx_hop: Option<HopTiming>,
        /// What the card counted since its last answer.
        counts: Option<CardCounts>,
    },
    /// Wide prompt tile completed on this card stage.
    TileDone {
        step_seq: u64,
        /// Optional first-token prediction on the last tile of a prompt (last stage only).
        output_token: Option<i32>,
        /// Optional last-row FP32 logits `[vocab]` (last stage when `want_logits`).
        logits_f32: Vec<f32>,
        compute_us: f64,
        rx_hop: Option<HopTiming>,
        tx_hop: Option<HopTiming>,
        /// What the card counted since its last answer.
        counts: Option<CardCounts>,
    },
    /// The BF16 rows of [`WorkerCmd::ReadScores`], one behind the other.
    ScoresRead { step_seq: u64, rows_bf16: Vec<u16> },
    /// Built-in MTP draft proposal completed locally on rank `N - 1`.
    DraftDone {
        step_seq: u64,
        draft_tokens: Vec<i32>,
        compute_us: f64,
        /// What the card counted since its last answer.
        counts: Option<CardCounts>,
    },
    DraftBatchDone {
        step_seq: u64,
        drafts: Vec<Vec<i32>>,
        compute_us: f64,
        counts: Option<CardCounts>,
    },
    /// `LaneNote` of this lane acknowledged.
    LaneNoted { lane: usize, counts: Option<CardCounts> },
    /// Whole-image vision encoding completed locally on this card.
    ImagesEncoded {
        embeddings_bf16: Vec<Vec<u16>>,
        compute_us: f64,
    },
    /// `ResetLane` or `RollbackLane` acknowledged.
    Ack,
    /// Worker drained all device queues and closed its card cleanly.
    Closed,
    /// Fatal or recoverable error; worker will now drain and close cleanly.
    Error(String),
}
