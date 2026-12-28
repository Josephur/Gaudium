//! Family-agnostic multi-card model description, layout selection, and tensor-split validation.
//!
//! Each Direct model family fills in [`ModelClusterDesc`] once:
//! - Its sequential block list with measured weight/KV/state/scratch/command bytes.
//! - For every weight tensor inside each block, how it may be split across `N` cards
//!   ([`TensorShardSpec`]) and which collective exchange follows ([`ExchangeOp`]).
//!
//! Zero card counts or model-specific geometry appear in this module. Before opening any card,
//! [`validate_tensor_split`] verifies every tensor's divisibility for `world_size` (`1..=8`) and
//! refuses unsupported card counts with an exact message naming the tensor, dimension, alignment,
//! and supported card counts in `1..=8`.

use std::fmt;

/// Maximum card count supported by the shared multi-card layer (`1..=8` HL-225 cards).
pub const MAX_WORLD_SIZE: usize = 8;

/// Multi-card execution layout selectable per served alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClusterLayout {
    /// Cards in turn (pipeline parallelism): optimal for `B >= 4` concurrent users and very large
    /// models (only `N - 1` inter-stage hops per step).
    Pipeline,
    /// Every layer split across all `N` cards (tensor/head/expert-slice parallelism): optimal for
    /// 1-user low latency.
    ///
    /// `strict_bit_equal = true` (the default) restricts every split to output-row/head sharding
    /// plus `AllGather` only so every output element computes the exact same FP32 reduction tree on
    /// one card with 0 differing bits against `Pipeline` and `N = 1`.
    TensorSplit { strict_bit_equal: bool },
}

impl Default for ClusterLayout {
    fn default() -> Self {
        Self::Pipeline
    }
}

impl ClusterLayout {
    /// Default strict bit-equal tensor-split layout (0 differing bits vs 1-card and Pipeline).
    pub const fn strict_tensor_split() -> Self {
        Self::TensorSplit {
            strict_bit_equal: true,
        }
    }
}

/// Collective or point-to-point exchange required after executing a sharded tensor operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExchangeOp {
    /// No inter-card communication required (local or replicated output).
    None,
    /// Point-to-point transfer between adjacent pipeline stages (`rank -> rank + 1`).
    Send,
    /// Gather disjoint rank slices into identical full tensors on all `N` cards (0 differing bits).
    AllGather,
    /// Reduce partial outputs across cards and scatter disjoint slices to each rank.
    ReduceScatter,
    /// Reduce partial outputs across all `N` cards. `fixed_rank_order = true` guarantees
    /// deterministic `((c0 + c1) + ... + c_{N-1})` FP32 summation independent of packet arrival.
    AllReduce { fixed_rank_order: bool },
    /// Broadcast one rank's tensor to all `N` cards.
    Broadcast,
}

/// How one weight or state tensor may be partitioned across `N` cards in [`ClusterLayout::TensorSplit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorShardSpec {
    /// Full copy kept on every card (e.g. RMSNorm weights, wide-residual logits, router weights).
    Replicated,
    /// Split along output rows (`N_out`): each card owns `total_rows / world_size` contiguous
    /// output rows aligned to `tile_align` (e.g. 128 or 256). Preserves 0 differing bits when
    /// followed by [`ExchangeOp::AllGather`].
    RowShard { total_rows: u64, tile_align: u64 },
    /// Split along input columns (`K_in`): each card owns `total_cols / world_size` contiguous
    /// input columns aligned to `tile_align`. Produces partial outputs requiring reduction.
    ColShard { total_cols: u64, tile_align: u64 },
    /// Split independent attention or recurrence heads across cards (`total_heads / world_size`).
    HeadShard {
        total_heads: u32,
        min_heads_per_card: u32,
    },
    /// Split long-context search keys across cards (`total_len / world_size`), aligned to
    /// `block_align`. When `newest_first_ties` is true, cross-border candidate merging must
    /// preserve exact newest-first tie breaking across card borders.
    ContextShard {
        total_len: u64,
        block_align: u64,
        newest_first_ties: bool,
    },
    /// Expert-Tensor Parallelism (ETP): every card holds a slice of every expert's hidden width
    /// (`hidden_dim / world_size`, aligned to `tile_align`). Zero routing load imbalance.
    ExpertSlice {
        num_experts: u32,
        hidden_dim: u64,
        tile_align: u64,
    },
    /// Expert Parallelism (EP): each card holds `num_experts / world_size` whole experts.
    ExpertSubset { num_experts: u32 },
}

/// Per-card slice size returned by [`TensorShardSpec::check_divisible`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorShardSlice {
    pub local_extent: u64,
    pub per_card_bytes: u64,
}

impl TensorShardSpec {
    /// Returns true if `world_size` (`1..=MAX_WORLD_SIZE`) evenly divides this tensor under its
    /// alignment constraints.
    pub fn supports_world_size(&self, world_size: usize) -> bool {
        if world_size == 0 || world_size > MAX_WORLD_SIZE {
            return false;
        }
        if world_size == 1 {
            return true;
        }
        let n = world_size as u64;
        match *self {
            Self::Replicated => true,
            Self::RowShard {
                total_rows,
                tile_align,
            } => {
                let a = tile_align.max(1);
                total_rows > 0 && total_rows.is_multiple_of(n) && (total_rows / n).is_multiple_of(a)
            }
            Self::ColShard {
                total_cols,
                tile_align,
            } => {
                let a = tile_align.max(1);
                total_cols > 0 && total_cols.is_multiple_of(n) && (total_cols / n).is_multiple_of(a)
            }
            Self::HeadShard {
                total_heads,
                min_heads_per_card,
            } => {
                let n32 = world_size as u32;
                total_heads > 0
                    && total_heads.is_multiple_of(n32)
                    && (total_heads / n32) >= min_heads_per_card.max(1)
            }
            Self::ContextShard {
                total_len,
                block_align,
                ..
            } => {
                let a = block_align.max(1);
                total_len > 0 && total_len.is_multiple_of(n) && (total_len / n).is_multiple_of(a)
            }
            Self::ExpertSlice {
                num_experts,
                hidden_dim,
                tile_align,
            } => {
                let a = tile_align.max(1);
                num_experts > 0
                    && hidden_dim > 0
                    && hidden_dim.is_multiple_of(n)
                    && (hidden_dim / n).is_multiple_of(a)
            }
            Self::ExpertSubset { num_experts } => {
                let n32 = world_size as u32;
                num_experts > 0 && num_experts.is_multiple_of(n32)
            }
        }
    }

    /// Lists every supported card count in `1..=MAX_WORLD_SIZE` for this tensor.
    pub fn supported_world_sizes(&self) -> Vec<usize> {
        (1..=MAX_WORLD_SIZE)
            .filter(|&n| self.supports_world_size(n))
            .collect()
    }

    /// Validates that `world_size` divides this tensor cleanly, computing the local per-card
    /// extent and byte count, or returning a clear pre-open refusal naming the tensor, dimension,
    /// alignment, and supported card counts in `1..=8`.
    // TODO(rusty-bends-overhaul): every accepted `TensorShardSlice` partitions `total_bytes`
    // evenly across `world_size` cards with `local_extent % tile_align == 0` (when `world_size > 1`).
    pub fn check_divisible(
        &self,
        tensor_name: &str,
        total_bytes: u64,
        world_size: usize,
    ) -> Result<TensorShardSlice, String> {
        if world_size == 0 || world_size > MAX_WORLD_SIZE {
            return Err(format!(
                "tensor '{tensor_name}': unsupported card count {world_size} (must be in 1..={MAX_WORLD_SIZE})"
            ));
        }
        if !self.supports_world_size(world_size) {
            let ok = self.supported_world_sizes();
            let detail = match *self {
                Self::Replicated => "replicated".to_string(),
                Self::RowShard {
                    total_rows,
                    tile_align,
                } => format!(
                    "RowShard({total_rows} rows, tile_align={tile_align}): {total_rows}/{world_size} is not an exact multiple of {tile_align}"
                ),
                Self::ColShard {
                    total_cols,
                    tile_align,
                } => format!(
                    "ColShard({total_cols} cols, tile_align={tile_align}): {total_cols}/{world_size} is not an exact multiple of {tile_align}"
                ),
                Self::HeadShard {
                    total_heads,
                    min_heads_per_card,
                } => format!(
                    "HeadShard({total_heads} heads, min={min_heads_per_card}/card): cannot evenly divide {total_heads} heads across {world_size} cards"
                ),
                Self::ContextShard {
                    total_len,
                    block_align,
                    ..
                } => format!(
                    "ContextShard({total_len} tokens, block_align={block_align}): {total_len}/{world_size} is not an exact multiple of {block_align}"
                ),
                Self::ExpertSlice {
                    num_experts,
                    hidden_dim,
                    tile_align,
                } => format!(
                    "ExpertSlice({num_experts} experts x {hidden_dim}, tile_align={tile_align}): {hidden_dim}/{world_size} is not an exact multiple of {tile_align}"
                ),
                Self::ExpertSubset { num_experts } => format!(
                    "ExpertSubset({num_experts} experts): {num_experts} is not divisible by {world_size} cards"
                ),
            };
            return Err(format!(
                "cannot split tensor '{tensor_name}' across {world_size} card(s): {detail}; supported card counts in 1..={MAX_WORLD_SIZE}: {ok:?}"
            ));
        }
        let n = world_size as u64;
        let (local_extent, per_card_bytes) = match *self {
            Self::Replicated => (1, total_bytes),
            Self::RowShard { total_rows, .. } => (total_rows / n, total_bytes.div_ceil(n)),
            Self::ColShard { total_cols, .. } => (total_cols / n, total_bytes.div_ceil(n)),
            Self::HeadShard { total_heads, .. } => (u64::from(total_heads) / n, total_bytes.div_ceil(n)),
            Self::ContextShard { total_len, .. } => (total_len / n, total_bytes.div_ceil(n)),
            Self::ExpertSlice { hidden_dim, .. } => (hidden_dim / n, total_bytes.div_ceil(n)),
            Self::ExpertSubset { num_experts } => (u64::from(num_experts) / n, total_bytes.div_ceil(n)),
        };
        Ok(TensorShardSlice {
            local_extent,
            per_card_bytes,
        })
    }
}

/// One weight or state tensor's sharding and post-op exchange contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDesc {
    pub name: String,
    pub total_bytes: u64,
    pub shard: TensorShardSpec,
    /// Collective exchange executed after this tensor's operator when `world_size > 1`.
    pub post_op_exchange: ExchangeOp,
    /// Per-token payload bytes exchanged per card when `post_op_exchange != ExchangeOp::None`.
    pub exchange_bytes_per_token: u64,
}

/// Geometry of the inter-block residual tensor passed between adjacent blocks and across
/// inter-card pipeline borders. Derived from model metadata, never hardcoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidualContract {
    /// Number of parallel residual streams (1 for standard transformers, >1 for wide residual).
    pub num_streams: u32,
    /// Hidden width per stream.
    pub hidden_size: u32,
    /// Element width in bytes on the wire / in HBM (e.g. 2 for BF16).
    pub elem_bytes: u32,
}

impl ResidualContract {
    pub fn new(num_streams: u32, hidden_size: u32, elem_bytes: u32) -> Result<Self, String> {
        if num_streams == 0 || hidden_size == 0 || elem_bytes == 0 {
            return Err(format!(
                "invalid residual contract: streams={num_streams} hidden={hidden_size} elem_bytes={elem_bytes}"
            ));
        }
        let c = Self {
            num_streams,
            hidden_size,
            elem_bytes,
        };
        let _ = c.bytes_per_row()?;
        Ok(c)
    }

    /// Bytes of one token's residual streams (`num_streams * hidden_size * elem_bytes`).
    // TODO(rusty-bends-overhaul): bytes_per_row == num_streams * hidden_size * elem_bytes without overflow.
    pub fn bytes_per_row(&self) -> Result<u64, String> {
        u64::from(self.num_streams)
            .checked_mul(u64::from(self.hidden_size))
            .and_then(|n| n.checked_mul(u64::from(self.elem_bytes)))
            .ok_or_else(|| "residual stream row bytes overflow u64".to_string())
    }

    /// Bytes of `rows` contiguous token residual streams.
    // TODO(rusty-bends-overhaul): bytes_for_rows(r) == r * bytes_per_row() without overflow.
    pub fn bytes_for_rows(&self, rows: u32) -> Result<u64, String> {
        self.bytes_per_row()?
            .checked_mul(u64::from(rows))
            .ok_or_else(|| format!("residual stream bytes overflow u64 for {rows} rows"))
    }
}

/// Exact device and host memory requirements of one logical transformer block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockBytes {
    /// Resident weight tensors (packed quantized codes + scales, dense/norm/residual weights).
    pub weights: u64,
    /// Append-only context-scaling cache bytes per lane (e.g. attention K/V + indexer keys).
    pub kv_cache_per_lane: u64,
    /// Fixed-size per-lane state bytes independent of `max_ctx` (e.g. recurrence matrix + conv ring).
    pub state_per_lane: u64,
    /// Fixed-size state bytes per on-card prefix slot (0 if stateless or prefix slots == 0).
    pub prefix_state_per_slot: u64,
    /// Peak transient HBM scratch needed during one decode/verify step. Shared across blocks on a card.
    pub step_scratch: u64,
    /// Peak transient HBM scratch needed during one wide prefill tile. Shared across blocks on a card.
    pub tile_scratch: u64,
    /// Command-buffer bytes in SCAL `hbm_shared` for this block's prepared DAG programs.
    pub command_bytes: u64,
    /// Compact MME route-table / dynamic run-table bytes (nonzero for routed expert blocks).
    pub route_bytes: u64,
    /// Peak transient host RAM needed while packing/uploading this block's weights.
    pub host_upload_scratch: u64,
    /// Resident bytes a stage holds once for all of its blocks that need them (constants such blocks
    /// share, as the zeroes of scaled writes). A stage is counted the largest of its blocks', not
    /// their sum, so `weights` leaves them out.
    pub shared_resident: u64,
}

impl BlockBytes {
    /// Total resident HBM bytes owned exclusively by this block for `lanes` lanes and `prefix_slots`
    /// prefix slots (weights + per-lane state/KV + prefix slots + route tables).
    // TODO(rusty-bends-overhaul): resident_hbm accounts for weights, lanes*(kv+state), prefix_slots, and routes with checked arithmetic.
    pub fn resident_hbm(&self, lanes: usize, prefix_slots: usize) -> Result<u64, String> {
        let per_lane = self
            .kv_cache_per_lane
            .checked_add(self.state_per_lane)
            .ok_or("block per-lane state bytes overflow")?;
        let lane_total = per_lane
            .checked_mul(lanes as u64)
            .ok_or("block multi-lane state bytes overflow")?;
        let prefix_total = self
            .prefix_state_per_slot
            .checked_mul(prefix_slots as u64)
            .ok_or("block prefix state bytes overflow")?;
        self.weights
            .checked_add(lane_total)
            .and_then(|v| v.checked_add(prefix_total))
            .and_then(|v| v.checked_add(self.route_bytes))
            .ok_or_else(|| "block resident HBM bytes overflow".to_string())
    }

    /// Peak transient HBM scratch across both single-step and wide-tile execution.
    pub const fn peak_scratch(&self) -> u64 {
        if self.step_scratch >= self.tile_scratch {
            self.step_scratch
        } else {
            self.tile_scratch
        }
    }
}

/// Memory footprint of a non-block boundary component (embedding, vision tower, LM head, drafter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoundaryBytes {
    pub weights: u64,
    pub kv_cache_per_lane: u64,
    pub state_per_lane: u64,
    pub step_scratch: u64,
    pub tile_scratch: u64,
    pub command_bytes: u64,
    pub route_bytes: u64,
    pub host_upload_scratch: u64,
    /// Relative decode compute cost (e.g. estimated µs per step; `0` = HBM-only placement).
    pub step_cost: u64,
}

impl BoundaryBytes {
    pub fn resident_hbm(&self, lanes: usize) -> Result<u64, String> {
        let per_lane = self
            .kv_cache_per_lane
            .checked_add(self.state_per_lane)
            .ok_or("boundary per-lane bytes overflow")?;
        let lane_total = per_lane
            .checked_mul(lanes as u64)
            .ok_or("boundary multi-lane bytes overflow")?;
        self.weights
            .checked_add(lane_total)
            .and_then(|v| v.checked_add(self.route_bytes))
            .ok_or_else(|| "boundary resident HBM bytes overflow".to_string())
    }

    pub const fn peak_scratch(&self) -> u64 {
        if self.step_scratch >= self.tile_scratch {
            self.step_scratch
        } else {
            self.tile_scratch
        }
    }
}

/// One active request lane's slice within a multi-lane decode or verify step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneStepSlice {
    /// Serving lane index (`0..lanes`).
    pub lane: usize,
    /// Starting row inside this step's contiguous token batch (`0..total_rows`).
    pub row_offset: u32,
    /// Number of token rows for this lane (`1` for K=0, `1 + draft_k` for verify).
    pub row_count: u32,
    /// First token position in this lane's sequence (`0..max_ctx`).
    pub start_pos: u64,
}

/// Arguments for executing a wide prompt tile (`prefill`) through one stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileArgs {
    /// Serving lane index being prefilled (`0..lanes`).
    pub lane: usize,
    /// Starting token position in the lane's sequence (`0..max_ctx`).
    pub start_pos: u64,
    /// Number of valid prompt tokens in this tile (`1..=tile_rows`).
    pub active_rows: u32,
    /// Fixed compiled tile capacity (`>= active_rows`).
    pub tile_rows: u32,
}

/// One sequential block's cost, state, and tensor sharding description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockDesc {
    pub block_index: usize,
    /// Short family-provided label for diagnostics and memory reports (e.g. `"recurrent"`, `"attn"`, `"moe"`).
    pub kind_label: &'static str,
    pub bytes: BlockBytes,
    /// Relative compute cost weight (e.g. FLOPs or active weight bytes) for load-balanced placement.
    pub compute_cost: u64,
    /// Sharding specification of each weight/state tensor inside this block (for `TensorSplit`).
    pub tensors: Vec<TensorDesc>,
}

/// Complete model-agnostic multi-card description supplied by any model family.
#[derive(Clone, Debug)]
pub struct ModelClusterDesc {
    /// Short display label for logs and refusal messages (supplied by the caller, never hardcoded here).
    pub label: String,
    pub residual: ResidualContract,
    pub max_ctx: u64,
    pub lanes: usize,
    pub max_step_rows: u32,
    pub tile_rows: u32,
    pub prefix_slots: usize,
    pub kernel_code_bytes_per_card: u64,
    pub border_buffers: u32,
    pub blocks: Vec<BlockDesc>,
    pub embedding: BoundaryBytes,
    pub vision: BoundaryBytes,
    pub final_head: BoundaryBytes,
    pub drafter: BoundaryBytes,
    /// Boundary tensors (embedding, LM head, drafter) sharded in `TensorSplit` mode.
    pub boundary_tensors: Vec<TensorDesc>,
}

/// Validated per-card tensor-split plan returned by [`validate_tensor_split`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSplitPlan {
    pub label: String,
    pub world_size: usize,
    pub strict_bit_equal: bool,
    pub per_card_weight_bytes: u64,
    pub exchanges_per_token: usize,
    pub exchange_bytes_per_token_per_card: u64,
    /// True if any tensor uses context sharding with newest-first cross-border tie breaking.
    pub has_context_shard_ties: bool,
}

impl fmt::Display for TensorSplitPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} TensorSplit({} cards, strict={}): {:.2} GiB weights/card, {} exchanges/tok ({:.1} KiB/tok/card)",
            self.label,
            self.world_size,
            self.strict_bit_equal,
            self.per_card_weight_bytes as f64 / (1u64 << 30) as f64,
            self.exchanges_per_token,
            self.exchange_bytes_per_token_per_card as f64 / 1024.0,
        )
    }
}

/// Validates every tensor in `desc` for `ClusterLayout::TensorSplit` across `world_size` cards
/// BEFORE opening any card.
///
/// Refuses immediately if:
/// - `world_size` is outside `1..=8`,
/// - any tensor cannot be evenly divided by `world_size` under its alignment constraint (listing
///   the exact supported card counts in `1..=8`), or
/// - `strict_bit_equal` is true and a tensor requires an order-dependent reduction (`ColShard` or
///   non-fixed-order `AllReduce`/`ReduceScatter`).
pub fn validate_tensor_split(
    desc: &ModelClusterDesc,
    world_size: usize,
    strict_bit_equal: bool,
) -> Result<TensorSplitPlan, String> {
    if world_size == 0 || world_size > MAX_WORLD_SIZE {
        return Err(format!(
            "{}: unsupported card count {world_size} for TensorSplit (must be in 1..={MAX_WORLD_SIZE})",
            desc.label
        ));
    }
    let mut per_card_weight_bytes = 0u64;
    let mut exchanges_per_token = 0usize;
    let mut exchange_bytes_per_token_per_card = 0u64;
    let mut has_context_shard_ties = false;

    let mut check_tensor = |t: &TensorDesc| -> Result<(), String> {
        let slice = t.shard.check_divisible(&t.name, t.total_bytes, world_size)?;
        per_card_weight_bytes = per_card_weight_bytes
            .checked_add(slice.per_card_bytes)
            .ok_or_else(|| "TensorSplit per-card weight bytes overflow".to_string())?;
        if let TensorShardSpec::ContextShard {
            newest_first_ties: true,
            ..
        } = t.shard
        {
            has_context_shard_ties = true;
        }
        if world_size > 1 {
            if strict_bit_equal {
                if matches!(t.shard, TensorShardSpec::ColShard { .. }) {
                    return Err(format!(
                        "{}: tensor '{}' uses ColShard, which splits reduction trees and is disallowed in strict bit-equal TensorSplit mode (use RowShard + AllGather)",
                        desc.label, t.name
                    ));
                }
                if matches!(
                    t.post_op_exchange,
                    ExchangeOp::AllReduce { .. } | ExchangeOp::ReduceScatter
                ) {
                    return Err(format!(
                        "{}: tensor '{}' requires {:?}, which is disallowed in strict bit-equal TensorSplit mode (use AllGather)",
                        desc.label, t.name, t.post_op_exchange
                    ));
                }
            }
            if t.post_op_exchange != ExchangeOp::None {
                exchanges_per_token += 1;
                exchange_bytes_per_token_per_card = exchange_bytes_per_token_per_card
                    .saturating_add(t.exchange_bytes_per_token);
            }
        }
        Ok(())
    };

    for blk in &desc.blocks {
        for t in &blk.tensors {
            check_tensor(t)?;
        }
    }
    for t in &desc.boundary_tensors {
        check_tensor(t)?;
    }

    Ok(TensorSplitPlan {
        label: desc.label.clone(),
        world_size,
        strict_bit_equal,
        per_card_weight_bytes,
        exchanges_per_token,
        exchange_bytes_per_token_per_card,
        has_context_shard_ties,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_moe_model_desc(w2_tile_align: u64) -> ModelClusterDesc {
        let block = BlockDesc {
            block_index: 0,
            kind_label: "attn_moe",
            bytes: BlockBytes {
                weights: 5 << 30,
                kv_cache_per_lane: 1 << 30,
                ..BlockBytes::default()
            },
            compute_cost: 5 << 30,
            tensors: vec![
                TensorDesc {
                    name: "blk0.attn.wq".into(),
                    total_bytes: 64 << 20,
                    shard: TensorShardSpec::HeadShard {
                        total_heads: 32,
                        min_heads_per_card: 1,
                    },
                    post_op_exchange: ExchangeOp::AllGather,
                    exchange_bytes_per_token: 16_384,
                },
                TensorDesc {
                    name: "blk0.attn.wo".into(),
                    total_bytes: 64 << 20,
                    shard: TensorShardSpec::RowShard {
                        total_rows: 5_632,
                        tile_align: 128,
                    },
                    post_op_exchange: ExchangeOp::AllGather,
                    exchange_bytes_per_token: 11_264,
                },
                TensorDesc {
                    name: "blk0.moe.w1".into(),
                    total_bytes: 2_688 << 20,
                    shard: TensorShardSpec::ExpertSlice {
                        num_experts: 512,
                        hidden_dim: 7_168,
                        tile_align: 128,
                    },
                    post_op_exchange: ExchangeOp::AllGather,
                    exchange_bytes_per_token: 35_840,
                },
                TensorDesc {
                    name: "blk0.moe.w2".into(),
                    total_bytes: 2_688 << 20,
                    shard: TensorShardSpec::RowShard {
                        total_rows: 1_536,
                        tile_align: w2_tile_align,
                    },
                    post_op_exchange: ExchangeOp::AllGather,
                    exchange_bytes_per_token: 3_072,
                },
                TensorDesc {
                    name: "blk0.norm".into(),
                    total_bytes: 11_264,
                    shard: TensorShardSpec::Replicated,
                    post_op_exchange: ExchangeOp::None,
                    exchange_bytes_per_token: 0,
                },
            ],
        };
        ModelClusterDesc {
            label: "generic-moe".into(),
            residual: ResidualContract::new(1, 5_632, 2).unwrap(),
            max_ctx: 131_072,
            lanes: 4,
            max_step_rows: 8,
            tile_rows: 256,
            prefix_slots: 0,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
            blocks: vec![block],
            embedding: BoundaryBytes::default(),
            vision: BoundaryBytes::default(),
            final_head: BoundaryBytes::default(),
            drafter: BoundaryBytes::default(),
            boundary_tensors: vec![TensorDesc {
                name: "lm_head".into(),
                total_bytes: 1_476_395_008,
                shard: TensorShardSpec::RowShard {
                    total_rows: 131_072,
                    tile_align: 128,
                },
                post_op_exchange: ExchangeOp::AllGather,
                exchange_bytes_per_token: 16,
            }],
        }
    }

    #[test]
    fn validates_strict_128_row_split_on_1_2_4_cards_and_refuses_unsplittable_counts() {
        let desc_128 = sample_moe_model_desc(128);
        for n in [1usize, 2, 4] {
            let plan = validate_tensor_split(&desc_128, n, true)
                .unwrap_or_else(|e| panic!("n={n} failed: {e}"));
            assert_eq!(plan.world_size, n);
            assert!(plan.strict_bit_equal);
            if n == 1 {
                assert_eq!(plan.exchanges_per_token, 0);
            } else {
                assert_eq!(plan.exchanges_per_token, 5);
            }
        }
        // 5,632 = 44 * 128 is NOT divisible by 8 * 128 -> must refuse 8 cards cleanly with supported list!
        let err8 = validate_tensor_split(&desc_128, 8, true).unwrap_err();
        assert!(err8.contains("blk0.attn.wo"), "{err8}");
        assert!(err8.contains("supported card counts"), "{err8}");
        assert!(err8.contains("[1, 2, 4]"), "{err8}");

        // With 256-row alignment on w2 (1,536 = 6 * 256), 4 cards MUST refuse cleanly before opening any card!
        let desc_256 = sample_moe_model_desc(256);
        let err4 = validate_tensor_split(&desc_256, 4, true).unwrap_err();
        assert!(err4.contains("blk0.moe.w2"), "{err4}");
        assert!(err4.contains("1536/4"), "{err4}");
        assert!(err4.contains("[1, 2, 3, 6]"), "{err4}");
    }

    #[test]
    fn strict_mode_rejects_col_shard_and_all_reduce_while_fast_mode_allows_fixed_order() {
        let mut desc = sample_moe_model_desc(128);
        desc.blocks[0].tensors.push(TensorDesc {
            name: "blk0.fast.w2".into(),
            total_bytes: 256 << 20,
            shard: TensorShardSpec::ColShard {
                total_cols: 7_168,
                tile_align: 128,
            },
            post_op_exchange: ExchangeOp::AllReduce {
                fixed_rank_order: true,
            },
            exchange_bytes_per_token: 6_144,
        });
        // Strict mode refuses ColShard + AllReduce on 4 cards.
        let err = validate_tensor_split(&desc, 4, true).unwrap_err();
        assert!(err.contains("strict bit-equal"), "{err}");
        // Non-strict mode accepts it.
        let fast = validate_tensor_split(&desc, 4, false).unwrap();
        assert!(!fast.strict_bit_equal);
        assert_eq!(fast.exchanges_per_token, 6);
        // 1 card has zero exchanges even in strict mode.
        let one = validate_tensor_split(&desc, 1, true).unwrap();
        assert_eq!(one.exchanges_per_token, 0);
    }

    #[test]
    fn context_shard_tracks_newest_first_ties_and_validates_alignment() {
        let mut desc = sample_moe_model_desc(128);
        desc.blocks[0].tensors.push(TensorDesc {
            name: "blk0.indexer.k".into(),
            total_bytes: 132 << 20,
            shard: TensorShardSpec::ContextShard {
                total_len: 1_048_576,
                block_align: 128,
                newest_first_ties: true,
            },
            post_op_exchange: ExchangeOp::AllGather,
            exchange_bytes_per_token: 32_768,
        });
        let plan = validate_tensor_split(&desc, 4, true).unwrap();
        assert!(plan.has_context_shard_ties);
        // 3 cards cannot evenly divide 1,048,576 context keys!
        let ctx_t = desc.blocks[0].tensors.last().unwrap();
        let err3 = ctx_t.shard.check_divisible(&ctx_t.name, ctx_t.total_bytes, 3).unwrap_err();
        assert!(err3.contains("blk0.indexer.k"), "{err3}");
        assert!(err3.contains("[1, 2, 4, 8]"), "{err3}");
    }
}
