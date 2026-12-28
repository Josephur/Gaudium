//! Shared block-kind interface for NemoChonk Direct execution.
//!
//! Every NemoChonk transformer block (gated recurrence `M`, sparse attention `*`,
//! routed MXFP4 experts `E`, or dense feed-forward `-`) implements [`BlockKindImpl`].
//! This keeps placement, multi-card worker orchestration, pipeline scheduling, and
//! offline DAG verification independent of each block's internal arithmetic.
//!
//! Inter-block activation contract:
//! Every block consumes and produces the full residual-stream tensor
//! `[rows, num_streams, hidden_size]` in BF16 (a contiguous HBM span). Cutting the
//! block chain between any two blocks across N cards therefore transfers one uniform
//! contiguous span of `rows * num_streams * hidden_size * 2` bytes.

use super::spec::{NemoChonkSpec, TensorDtype};
pub use super::spec::BlockKind;
pub use crate::engine::multi_card::describe::{
    BlockBytes, BoundaryBytes, LaneStepSlice, ResidualContract, TileArgs,
};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Node;
use std::collections::BTreeMap;

/// Individual sublayer kind inside a logical [`BlockKind`] (`M`, `*`, `E`, `-`).
///
/// N2 implements [`SublayerKind::Experts`] and [`SublayerKind::DenseFfn`] (plus residual
/// read/write/retention and head); N3 implements [`SublayerKind::Recurrent`] and
/// [`SublayerKind::SparseAttention`]. Paired logical blocks compose one mixer plus zero or one FFN.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SublayerKind {
    /// Gated DeltaProduct linear recurrence (`M`).
    Recurrent,
    /// Sparse MQA attention with Lightning Indexer and top-K selection (`*`).
    SparseAttention,
    /// Shortcut latent routed MXFP4 experts plus shared expert (`E`).
    Experts,
    /// Dense clamped squared-ReLU feed-forward block (`-`).
    DenseFfn,
}

impl SublayerKind {
    /// Single-character pattern code used in `hybrid_layer_pattern` (`M`, `*`, `E`, `-`).
    pub const fn code(self) -> char {
        match self {
            Self::Recurrent => 'M',
            Self::SparseAttention => '*',
            Self::Experts => 'E',
            Self::DenseFfn => '-',
        }
    }

    /// Parses one pattern character (`M`, `*`, `E`, `-`).
    pub const fn from_code(c: char) -> Option<Self> {
        match c {
            'M' => Some(Self::Recurrent),
            '*' => Some(Self::SparseAttention),
            'E' => Some(Self::Experts),
            '-' => Some(Self::DenseFfn),
            _ => None,
        }
    }

    /// Human-readable short label for memory reports and diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Recurrent => "recurrent",
            Self::SparseAttention => "sparse_attn",
            Self::Experts => "experts",
            Self::DenseFfn => "dense_ffn",
        }
    }
}

impl ResidualContract {
    /// Derives the BF16 inter-block residual-stream contract directly from [`NemoChonkSpec`].
    pub fn from_spec(spec: &NemoChonkSpec, dtype: TensorDtype) -> Result<Self, String> {
        let num_streams = u32::try_from(spec.wide_residual.num_residuals)
            .map_err(|_| "num_residuals exceeds u32")?;
        let hidden_size = u32::try_from(spec.dim).map_err(|_| "dim exceeds u32")?;
        let elem_bytes = u32::try_from(dtype.elem_bytes()).map_err(|_| "dtype width exceeds u32")?;
        Self::new(num_streams, hidden_size, elem_bytes)
    }
}

/// Inputs to [`BlockKindImpl::plan_bytes`] and [`BlockKindImpl::state_layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockPlanRequest {
    /// Zero-based block index in the model's full block sequence.
    pub block_index: usize,
    pub kind: SublayerKind,
    /// Maximum sequence length per lane (e.g. up to 1,048,576).
    pub max_ctx: u64,
    /// Number of concurrent request lanes planned on the card.
    pub lanes: usize,
    /// Maximum token rows in one decode/verify step (`1` for K=0 one lane; `1 + draft_k` for speculation;
    /// scaled by concurrent microbatch rows when lanes share a step).
    pub max_step_rows: u32,
    /// Token rows processed by one wide prefill tile (e.g. 128, 256, 512).
    pub tile_rows: u32,
    /// Extra on-card prefix-reuse slots reserved for this block's state (`0` if disabled).
    pub prefix_slots: usize,
    /// Extra rollback snapshots per lane for fixed-overwrite recurrent states during speculation
    /// (`0` for K=0, `>= 1` when drafting).
    pub rollback_slots_per_lane: usize,
}

impl BlockPlanRequest {
    /// Checks invariants before handing a request to a block planner.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_ctx == 0 {
            return Err("block plan requires max_ctx > 0".into());
        }
        if self.lanes == 0 {
            return Err("block plan requires lanes > 0".into());
        }
        if self.max_step_rows == 0 {
            return Err("block plan requires max_step_rows > 0".into());
        }
        if self.tile_rows == 0 {
            return Err("block plan requires tile_rows > 0".into());
        }
        Ok(())
    }
}

/// How a per-lane state buffer behaves on speculative rollback and prefix reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateKind {
    /// Append-only sequence buffer (K/V cache). Rolling back to `pos` only rewinds the cursor.
    AppendOnlyKv,
    /// Append-only indexer key buffer (for sparse attention top-K lookup).
    IndexerKeys,
    /// Fixed-size overwritten state (gated recurrence matrix, short conv ring). Needs explicit
    /// snapshot/restore for speculative verification rollback and prefix reuse.
    FixedRecurrent,
}

/// Descriptor of one named per-lane state buffer owned by a block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBufferDesc {
    /// Unique buffer name within the block (e.g. `"k_cache"`, `"v_cache"`, `"idx_k"`, `"rec_state"`, `"conv_ring"`).
    pub name: String,
    pub kind: StateKind,
    /// Aligned HBM byte size for one lane at the requested `max_ctx`.
    pub bytes_per_lane: u64,
    /// Required HBM address alignment in bytes (power of two, >= 128).
    pub align: u64,
    /// Whether this buffer must be zeroed before a lane starts a new request.
    pub zero_on_reset: bool,
}

/// Role of one prepared program exposed by a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramRole {
    /// Single-row (K=0) or multi-row batched decode step.
    DecodeStep { rows: u32 },
    /// Speculative verification step (`1 + draft_k` rows).
    VerifyStep { rows: u32 },
    /// Wide prefill tile (`tile_rows` rows).
    PrefillTile { tile_rows: u32 },
    /// Optional lane state reset / snapshot / restore helper program.
    StateOp,
}

/// Static declaration of a program a block will emit, used for offline sizing and diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramSpec {
    pub name: String,
    pub role: ProgramRole,
    /// Upper bound on DAG nodes emitted by this program.
    pub max_nodes: usize,
    /// Upper bound on SCAL `hbm_shared` command bytes consumed by this program.
    pub command_bytes: u64,
}

/// Runtime metadata for one decode/verify step (`emit_step`).
#[derive(Clone, Debug)]
pub struct StepArgs<'a> {
    /// Total rows in the step buffer (`>= sum of slice.row_count`; may include alignment padding).
    pub total_rows: u32,
    /// Active lane slices participating in this step.
    pub slices: &'a [LaneStepSlice],
    /// Whether fixed-overwrite recurrent states should snapshot before advancing (speculative verify).
    pub snapshot_for_rollback: bool,
}

/// Bound HBM spans passed to a block when emitting DAG nodes for one step or one wide tile.
///
/// Every span is pre-validated to lie within the card's resident arena and strictly above the
/// protected first 128 MiB of HBM.
pub struct BlockExecCtx<'a> {
    pub block_index: usize,
    pub residual: ResidualContract,
    /// Input residual streams `[rows, num_streams, hidden_size]` BF16.
    pub stream_in: Span,
    /// Output residual streams `[rows, num_streams, hidden_size]` BF16 (may alias `stream_in` only if the block supports in-place update; default ping-pong buffers are disjoint).
    pub stream_out: Span,
    /// Named weight spans owned by this block.
    pub weights: &'a BTreeMap<String, Span>,
    /// Per-lane state spans indexed by `[lane][state_name]`.
    pub lane_states: &'a [BTreeMap<String, Span>],
    /// Transient scratch HBM arena span shared across blocks on this card.
    pub scratch: Span,
    /// Optional Compact MME route/run table span (for routed expert blocks).
    pub routes: Option<Span>,
    /// Optional small device metadata buffer for dynamic cursors/lengths updated by host before submit.
    pub meta: Option<Span>,
}

impl BlockExecCtx<'_> {
    /// Looks up a required weight span by name.
    pub fn weight(&self, name: &str) -> Result<Span, String> {
        self.weights
            .get(name)
            .copied()
            .ok_or_else(|| format!("block {} missing weight buffer '{name}'", self.block_index))
    }

    /// Looks up a required per-lane state span by lane index and name.
    pub fn state(&self, lane: usize, name: &str) -> Result<Span, String> {
        self.lane_states
            .get(lane)
            .and_then(|m| m.get(name))
            .copied()
            .ok_or_else(|| {
                format!(
                    "block {} missing state buffer '{name}' for lane {lane}",
                    self.block_index
                )
            })
    }

    /// Checks that `span` lies within one of this block's owned buffers (streams, weights, states,
    /// scratch, routes, or meta).
    pub fn owns_span(&self, span: Span) -> bool {
        self.stream_in.contains(span)
            || self.stream_out.contains(span)
            || self.scratch.contains(span)
            || self.routes.is_some_and(|r| r.contains(span))
            || self.meta.is_some_and(|m| m.contains(span))
            || self.weights.values().any(|w| w.contains(span))
            || self
                .lane_states
                .iter()
                .any(|m| m.values().any(|s| s.contains(span)))
    }
}

/// Sink that accepts Direct-SCAL DAG nodes emitted by a [`BlockKindImpl`].
///
/// On a live card, the card worker backs this with `g2cf_exec::runtime::dag::DagBinder`
/// and staged TPC kernels. In host tests, [`OfflineDagEmitter`] validates kernel names,
/// dependency indices, and node counts without opening any device.
pub trait DagEmitter {
    /// Emits a raw `g2cf_exec` DAG [`Node`] and returns its node index in the current program.
    fn push_node(&mut self, label: &str, node: Node) -> Result<usize, String>;

    /// Looks up the staged kernel handle metadata or verifies that `kernel_name` was staged on this card.
    fn require_kernel(&self, kernel_name: &str) -> Result<(), String>;

    /// Current number of emitted nodes in this program (useful as a dependency barrier index).
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Host-only [`DagEmitter`] used by offline unit tests to verify DAG structure, dependency ordering,
/// and required kernel declarations without hardware.
#[derive(Default)]
pub struct OfflineDagEmitter {
    staged_kernels: Vec<String>,
    pub labels: Vec<String>,
    pub nodes: Vec<Node>,
}

impl OfflineDagEmitter {
    pub fn new<'a>(kernels: impl IntoIterator<Item = &'a str>) -> Self {
        Self {
            staged_kernels: kernels.into_iter().map(str::to_owned).collect(),
            labels: Vec::new(),
            nodes: Vec::new(),
        }
    }
}

impl DagEmitter for OfflineDagEmitter {
    fn push_node(&mut self, label: &str, node: Node) -> Result<usize, String> {
        let idx = self.nodes.len();
        for &dep in &node.after {
            if dep >= idx {
                return Err(format!(
                    "DAG node {idx} ('{label}') depends on future or self node {dep}"
                ));
            }
        }
        self.labels.push(label.to_owned());
        self.nodes.push(node);
        Ok(idx)
    }

    fn require_kernel(&self, kernel_name: &str) -> Result<(), String> {
        if self.staged_kernels.iter().any(|k| k == kernel_name) {
            Ok(())
        } else {
            Err(format!("kernel '{kernel_name}' is not staged on this card"))
        }
    }

    fn len(&self) -> usize {
        self.nodes.len()
    }
}

/// The agreed interface every NemoChonk block kind (`M`, `*`, `E`, `-`) implements.
///
/// N2 implements `Experts` and `DenseFfn` (plus residual-stream read/write/retention and head).
/// N3 implements `Recurrent` and `SparseAttention`.
/// N4 uses this trait for N-card placement, worker buffer allocation, program compilation,
/// pipeline scheduling, and block-by-block reference checks.
pub trait BlockKindImpl: Send + Sync {
    /// Which sublayer kind (`M`, `*`, `E`, `-`) this implementation handles.
    fn kind(&self) -> SublayerKind;

    /// Exact HBM, scratch, command, route, and host-staging byte counts for this block.
    fn plan_bytes(&self, req: &BlockPlanRequest) -> Result<BlockBytes, String>;

    /// Per-lane state buffers this block owns (empty for stateless blocks like `Experts` and `DenseFfn`).
    fn state_layout(&self, req: &BlockPlanRequest) -> Result<Vec<StateBufferDesc>, String>;

    /// TPC kernel object filenames this block kind needs staged once per card.
    fn required_kernels(&self) -> &'static [&'static str];

    /// Programs this block emits for offline validation and command-pool budgeting.
    fn program_specs(&self, req: &BlockPlanRequest) -> Result<Vec<ProgramSpec>, String>;

    /// Emits Direct-SCAL DAG nodes for one decode or speculative-verify step (`1..=max_step_rows`).
    fn emit_step(
        &self,
        ctx: &BlockExecCtx<'_>,
        step: &StepArgs<'_>,
        out: &mut dyn DagEmitter,
    ) -> Result<(), String>;

    /// Emits Direct-SCAL DAG nodes for one wide prefill tile (`tile_rows` rows).
    fn emit_tile(
        &self,
        ctx: &BlockExecCtx<'_>,
        tile: &TileArgs,
        out: &mut dyn DagEmitter,
    ) -> Result<(), String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sublayer_pattern_codes_roundtrip() {
        for (c, kind) in [
            ('M', SublayerKind::Recurrent),
            ('*', SublayerKind::SparseAttention),
            ('E', SublayerKind::Experts),
            ('-', SublayerKind::DenseFfn),
        ] {
            assert_eq!(SublayerKind::from_code(c), Some(kind));
            assert_eq!(kind.code(), c);
        }
        assert_eq!(SublayerKind::from_code('X'), None);
    }

    #[test]
    fn residual_contract_computes_exact_border_bytes_without_hardcoding() {
        let flash = ResidualContract::new(3, 5632, 2).unwrap();
        assert_eq!(flash.bytes_per_row().unwrap(), 33_792);
        assert_eq!(flash.bytes_for_rows(256).unwrap(), 33_792 * 256);

        let nano = ResidualContract::new(3, 3072, 2).unwrap();
        assert_eq!(nano.bytes_per_row().unwrap(), 18_432);
        assert_eq!(nano.bytes_for_rows(16).unwrap(), 18_432 * 16);

        assert!(ResidualContract::new(0, 3072, 2).is_err());
        assert!(ResidualContract::new(3, 0, 2).is_err());
        assert!(ResidualContract::new(u32::MAX, u32::MAX, u32::MAX).is_err());
    }

    #[test]
    fn block_bytes_resident_and_overflow_checks() {
        let b = BlockBytes {
            weights: 2 << 30,
            kv_cache_per_lane: 512 << 20,
            state_per_lane: 16 << 20,
            prefix_state_per_slot: 16 << 20,
            step_scratch: 64 << 20,
            tile_scratch: 320 << 20,
            command_bytes: 2 << 20,
            route_bytes: 4 << 20,
            host_upload_scratch: 256 << 20,
            shared_resident: 0,
        };
        let total = b.resident_hbm(4, 2).unwrap();
        assert_eq!(
            total,
            (2 << 30) + 4 * ((512 << 20) + (16 << 20)) + 2 * (16 << 20) + (4 << 20)
        );
        assert_eq!(b.peak_scratch(), 320 << 20);

        let huge = BlockBytes { weights: u64::MAX, route_bytes: 1, ..Default::default() };
        assert!(huge.resident_hbm(1, 0).is_err());
    }

    #[test]
    fn offline_dag_emitter_rejects_unstaged_kernels_and_forward_deps() {
        let mut em = OfflineDagEmitter::new(["nc_relu2_gaudi2.o"]);
        assert!(em.require_kernel("nc_relu2_gaudi2.o").is_ok());
        assert!(em.require_kernel("missing.o").is_err());
        let mut arena = g2cf_exec::arena::Arena::hbm(0x1001_6008_0000_0000, 1 << 20).unwrap();
        let s0 = arena.persistent(128, 128).unwrap();
        let s1 = arena.persistent(128, 128).unwrap();
        let bad = Node {
            op: g2cf_exec::packets::dag::Operation::Edma(
                g2cf_exec::packets::dag::EdmaTransfer::linear(
                    s0,
                    s1,
                    128,
                    g2cf_exec::tpc::Element::Bf16,
                )
                .unwrap(),
            ),
            after: vec![0],
        };
        assert!(em.push_node("self_dep", bad).is_err());
    }
}
