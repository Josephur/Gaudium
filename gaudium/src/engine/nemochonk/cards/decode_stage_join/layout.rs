//! The control memory of a writing program, and how its scores are laid out and picked from.

use crate::engine::direct_experts::routes::Routes;
use crate::engine::direct_f32_rows::Readout;
use crate::engine::direct_row_list;
use crate::engine::direct_prefix::release;
use crate::engine::nemochonk::cards::decode_cache::{ExpertClass, StageDecodeUnit};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::stage_loader::{StageArenaPlan, KEPT_SCORE_ROWS};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{
    MoeWeightSpans, V2Fp8WeightSpans, V2Fp8WeightsPlan,
};
use crate::engine::nemochonk::experts::wide::{
    JoinedWords, WideMoeBackend, WideMoeOptions, WideMoeSchedule, DEFAULT_PREFILL_SLOT_H,
};
use crate::engine::nemochonk::recurrent::GDP_CHUNK_TOKENS;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::Node,
    runtime::dag::{DagSession, PreparedDag},
};
use std::collections::BTreeMap;

/// The host comparison and the live cached program use the same class selector.
#[cfg(test)]
pub(super) fn cached_moe_schedule(
    class: ExpertClass,
    cfg: &MoeBlockConfig,
    scratch: Span,
    routes: Option<&mut Routes>,
    rows: u32,
    options: WideMoeOptions,
    backend: WideMoeBackend,
) -> Result<WideMoeSchedule, String> {
    cached_moe_schedule_with_caps(
        class,
        cfg,
        scratch,
        routes,
        [u32::MAX, u32::MAX],
        rows,
        options,
        backend,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cached_moe_schedule_with_caps(
    class: ExpertClass,
    cfg: &MoeBlockConfig,
    scratch: Span,
    routes: Option<&mut Routes>,
    pair_caps: [u32; 2],
    rows: u32,
    options: WideMoeOptions,
    backend: WideMoeBackend,
) -> Result<WideMoeSchedule, String> {
    match class {
        ExpertClass::Reading => WideMoeSchedule::for_reading_with_caps_and_slot_h(
            cfg,
            scratch,
            routes,
            pair_caps,
            rows,
            options,
            backend,
            DEFAULT_PREFILL_SLOT_H,
        ),
        ExpertClass::Writing => WideMoeSchedule::for_batched_writing_with_caps(
            cfg,
            scratch,
            routes,
            pair_caps,
            rows,
            options,
            backend,
        ),
    }
}

/// Per-program counts of V2 FP8-143 MoE blocks compiled as routed `CompactTrain`, static wide
/// (`StageDecodeUnit::WideMoe` with `rows >= 16` falling back to static `Operation::Fp32`), or
/// static short (single-chunk embedded `vp.n_chunks() == 1` or `rows < 16`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct V2MoeBlockCounts {
    pub routed: u32,
    pub static_wide: u32,
    pub static_short: u32,
}

impl V2MoeBlockCounts {
    pub(super) fn note_wide_unit(&mut self, rows: u32, routed: bool) {
        if routed {
            self.routed += 1;
        } else if rows >= crate::engine::nemochonk::experts::wide::V2_COMPACT_MIN_ROWS {
            self.static_wide += 1;
        } else {
            self.static_short += 1;
        }
    }

    pub(super) fn finish_with_embedded(&mut self, total_v2_blocks: usize, wide_v2_blocks: usize) {
        // Single-chunk embedded blocks (`vp.n_chunks() == 1`, e.g. Flash top-k=10 up to 16 rows)
        // stay static inside `StageDecodeUnit::Plain` by design rather than falling back from wide.
        self.static_short += total_v2_blocks.saturating_sub(wide_v2_blocks) as u32;
    }
}

/// Maximum row width supported by [`plan_unified_stage_writing`].
pub(crate) const UNIFIED_WRITING_MAX_ROWS: u32 = 64;

/// Conservative per-`PreparedDag` logical-node ceiling for trunk blocks, leaving safe headroom
/// below `g2cf_exec::MAX_WINDOWED_NODES (4,096)` for the Final LM Head (~67 nodes).
pub(crate) const MAX_JOINED_STAGE_NODES: usize = 3_950;

/// Maximum logical nodes in a single `PreparedDag` after joining the Final LM Head
/// (strictly below `g2cf_exec::MAX_WINDOWED_NODES = 4,096`).
// TODO(proof #1217): MAX_JOINED_STAGE_NODES < MAX_JOINED_WITH_HEAD_NODES <= 4_096.
pub(crate) const MAX_JOINED_WITH_HEAD_NODES: usize = 4_080;

/// Column block width for FP32 LM head (`output_w` tiles per `Fp32Gemm`, matching `dense.rs`).
pub(crate) const HEAD_F32_COL_BLOCK: u32 = 4_096;

/// Fixed HBM control slab for a unified stage writing program (`T = 1..=64`).
///
/// For `sub_rows <= conv_side` (`gdp_chunks.len() == 1`), the slab uses one cursor and one
/// conv-slot word per GDP block, preserving exact two-sided drafted rollback. For wider writing batches
/// (`sub_rows > conv_side`, e.g. `T = 5, 8, 16, 64`), packs one cursor + per-GDP conv slot per
/// sequential GDP sub-chunk so no `conv_side` fallback cliff exists.
#[derive(Clone, Debug)]
pub(crate) struct UnifiedCtrlLayout {
    pub slab: Span,
    pub toks_off: usize,
    pub cur_offs: Vec<usize>,
    /// `slot_offs[gdp_idx][sub_idx]` byte offset inside `slab`.
    pub slot_offs: Vec<Vec<usize>>,
    /// `(row_offset, chunk_rows)` partitioning `0..sub_rows` (`<= min(conv_side, 16)` each).
    pub gdp_chunks: Vec<(u32, u32)>,
    pub num_gdp: usize,
    pub sub_rows: u32,
    pub s_toks: Span,
    pub s_cur_4: Span,
    pub s_gdp_curs: Vec<Span>,
    pub s_val_4: Span,
    pub s_gdp_slots: Vec<Vec<Span>>,
}

impl UnifiedCtrlLayout {
    pub(in crate::engine::nemochonk::cards) fn allocate(
        sc: &mut ScratchBump,
        sub_rows: u32,
        num_gdp: usize,
        conv_side: u32,
    ) -> Result<Self, String> {
        if sub_rows == 0 || sub_rows > UNIFIED_WRITING_MAX_ROWS {
            return Err(format!(
                "UnifiedCtrlLayout requires 1 <= sub_rows <= {UNIFIED_WRITING_MAX_ROWS}, got {sub_rows}"
            ));
        }
        let step_cap = if num_gdp == 0 {
            sub_rows
        } else {
            if conv_side == 0 {
                return Err("UnifiedCtrlLayout requires two-sided conv_side >= 1 for GDP".into());
            }
            conv_side.min(GDP_CHUNK_TOKENS)
        };
        let mut gdp_chunks = Vec::new();
        let mut off_r = 0u32;
        while off_r < sub_rows {
            let take = (sub_rows - off_r).min(step_cap);
            gdp_chunks.push((off_r, take));
            off_r += take;
        }
        let n_sub = gdp_chunks.len();

        let line = CACHE_LINE as usize;
        let toks_bytes = ((sub_rows as usize) * 4).max(4).next_multiple_of(line);
        let mut byte_at = toks_bytes;
        let mut cur_offs = Vec::with_capacity(n_sub);
        for _ in 0..n_sub {
            cur_offs.push(byte_at);
            byte_at += line;
        }
        let val_off = byte_at;
        byte_at += line;

        let mut slot_offs = Vec::with_capacity(num_gdp);
        for _ in 0..num_gdp {
            let mut per_sub = Vec::with_capacity(n_sub);
            for _ in 0..n_sub {
                per_sub.push(byte_at);
                byte_at += line;
            }
            slot_offs.push(per_sub);
        }

        let slab = sc.alloc(byte_at as u64)?;
        let s_toks = slab
            .subspan(0, u64::from(sub_rows) * 4)
            .map_err(|e| format!("unified ctrl s_toks: {e}"))?;
        let mut s_gdp_curs = Vec::with_capacity(n_sub);
        for (k, &co) in cur_offs.iter().enumerate() {
            s_gdp_curs.push(
                slab.subspan(co as u64, 4)
                    .map_err(|e| format!("unified ctrl s_gdp_curs[{k}]: {e}"))?,
            );
        }
        let s_cur_4 = s_gdp_curs[0];
        let s_val_4 = slab
            .subspan(val_off as u64, 4)
            .map_err(|e| format!("unified ctrl s_val_4: {e}"))?;
        let mut s_gdp_slots = Vec::with_capacity(num_gdp);
        for g in 0..num_gdp {
            let mut per_sub = Vec::with_capacity(n_sub);
            for k in 0..n_sub {
                per_sub.push(
                    slab.subspan(slot_offs[g][k] as u64, 8)
                        .map_err(|e| format!("unified ctrl s_gdp_slots[{g}][{k}]: {e}"))?,
                );
            }
            s_gdp_slots.push(per_sub);
        }

        Ok(Self {
            slab,
            toks_off: 0,
            cur_offs,
            slot_offs,
            gdp_chunks,
            num_gdp,
            sub_rows,
            s_toks,
            s_cur_4,
            s_gdp_curs,
            s_val_4,
            s_gdp_slots,
        })
    }

    /// Validates EVERY dynamic per-step control word and packs the entire slab for one PDMA upload.
    // TODO(proof #1217): every uploaded cursor satisfies `cur_pos + sub_rows <= ctx_bucket <= max_ctx`,
    // every rank-0 token lies in `0..vocab_size`, and every per-subchunk `conv_slot < 2 * conv_side`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_and_pack(
        &self,
        cur_pos: u64,
        max_ctx: u64,
        ctx_bucket: u32,
        vocab_size: u64,
        is_first_stage: bool,
        input_tokens: &[i32],
        conv_slots: &[u32],
        conv_side: u32,
    ) -> Result<Vec<u8>, String> {
        let pos_end = cur_pos
            .checked_add(u64::from(self.sub_rows))
            .ok_or("cur_pos + sub_rows overflow")?;
        if pos_end > u64::from(ctx_bucket) {
            return Err(format!(
                "unified writing cur_pos+rows ({pos_end}) exceeds prepared ctx_bucket ({ctx_bucket})"
            ));
        }
        if pos_end > max_ctx {
            return Err(format!(
                "unified writing cur_pos+rows ({pos_end}) exceeds max_ctx ({max_ctx})"
            ));
        }
        if cur_pos > u64::from(u32::MAX) {
            return Err(format!("cur_pos {cur_pos} exceeds u32"));
        }
        if conv_slots.len() != self.num_gdp {
            return Err(format!(
                "conv_slots len {} != stage num_gdp {}",
                conv_slots.len(),
                self.num_gdp
            ));
        }
        if self.num_gdp > 0 {
            let max_slot = conv_side
                .checked_mul(2)
                .ok_or("conv_side * 2 overflow")?;
            let max_chunk = self
                .gdp_chunks
                .iter()
                .map(|&(_, r)| r)
                .max()
                .unwrap_or(0);
            if conv_side < max_chunk {
                return Err(format!(
                    "unified writing conv_side ({conv_side}) < gdp chunk ({max_chunk})"
                ));
            }
            for (g, &slot) in conv_slots.iter().enumerate() {
                if slot >= max_slot {
                    return Err(format!(
                        "GDP block {g} conv_slot {slot} out of bounds (2*conv_side={max_slot})"
                    ));
                }
            }
        }
        if is_first_stage {
            if input_tokens.len() < self.sub_rows as usize {
                return Err(format!(
                    "rank 0 expected {} tokens, got {}",
                    self.sub_rows,
                    input_tokens.len()
                ));
            }
            for (i, &tok) in input_tokens[..self.sub_rows as usize].iter().enumerate() {
                if tok < 0 || (tok as u64) >= vocab_size {
                    return Err(format!(
                        "input token[{i}]={tok} out of vocab range 0..{vocab_size}"
                    ));
                }
            }
        }

        let mut buf = vec![0u8; self.slab.bytes() as usize];
        if is_first_stage {
            for (i, &tok) in input_tokens[..self.sub_rows as usize].iter().enumerate() {
                let off = self.toks_off + i * 4;
                buf[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        }
        for (k, &(row_off, _)) in self.gdp_chunks.iter().enumerate() {
            let co = self.cur_offs[k];
            let pos_k = (cur_pos as u32) + row_off;
            buf[co..co + 4].copy_from_slice(&pos_k.to_le_bytes());
        }
        // val_off remains 0 (all rows valid).
        for g in 0..self.num_gdp {
            let mut slot = conv_slots[g];
            for (k, &(_, chunk_rows)) in self.gdp_chunks.iter().enumerate() {
                let off = self.slot_offs[g][k];
                buf[off..off + 4].copy_from_slice(&slot.to_le_bytes());
                let next_side = if slot < conv_side { conv_side } else { 0 };
                slot = next_side + chunk_rows - 1;
            }
        }
        Ok(buf)
    }

    /// Advances host-tracked `conv_slots` (and optional rollback snapshot side base when single-chunk)
    /// identically to the on-card `gdp_preps` sequence.
    pub(crate) fn advance_conv_slots(
        &self,
        conv_slots: &mut [u32],
        conv_side: u32,
        mut wrote_side_base: Option<&mut [u32]>,
    ) {
        for (g, slot) in conv_slots.iter_mut().enumerate() {
            for &(_, chunk_rows) in &self.gdp_chunks {
                let next_side = if *slot < conv_side { conv_side } else { 0 };
                if let Some(ref mut bases) = wrote_side_base {
                    if g < bases.len() {
                        bases[g] = next_side;
                    }
                }
                *slot = next_side + chunk_rows - 1;
            }
        }
    }
}

/// Output storage layout of `head_logits` on rank `N - 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum HeadLogitsLayout {
    /// Standard row-major `[rows, vocab]`.
    #[default]
    RowMajor,
    /// Disjoint column-block-packed FP32 `[col_block_len, rows]` concatenated across
    /// `col0 = 0, HEAD_F32_COL_BLOCK, ... < vocab` so all 32 `Fp32Gemm(rows, D, cols)` blocks
    /// live inside the last stage's single `PreparedDag` without reading `output_w` multiple times.
    BlockedFp32 { col_block: u32 },
}

/// Scan each row in vocabulary order, even when the last column block is short.
/// Greedy requests need only the token IDs. Sampling also needs the row-major scores.
// TODO(proof #1217): every (row, token) maps to one in-bounds FP32 value and the first maximum wins.
pub(crate) fn decode_blocked_fp32_logits(
    raw: &[u8],
    rows: u32,
    vocab: u32,
    col_block: u32,
    return_logits: bool,
) -> Result<(Vec<i32>, Vec<f32>), String> {
    let (rows, vocab, block) = (rows as usize, vocab as usize, col_block as usize);
    if rows == 0 || vocab == 0 || vocab > i32::MAX as usize || block == 0
        || rows.checked_mul(vocab).and_then(|n| n.checked_mul(4)) != Some(raw.len())
    {
        return Err(format!(
            "invalid blocked FP32 logits shape {rows}x{vocab}, block {block}, {} bytes",
            raw.len()
        ));
    }
    let mut tokens = Vec::with_capacity(rows);
    let mut logits = if return_logits {
        Vec::with_capacity(rows * vocab)
    } else {
        Vec::new()
    };
    for r in 0..rows {
        let mut best = f32::NEG_INFINITY;
        let mut token = 0;
        for col in (0..vocab).step_by(block) {
            let width = block.min(vocab - col);
            let start = (col * rows + r * width) * 4;
            let bytes = &raw[start..start + width * 4];
            for (i, b) in bytes.chunks_exact(4).enumerate() {
                let value = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if value > best {
                    best = value;
                    token = (col + i) as i32;
                }
                if return_logits {
                    logits.push(value);
                }
            }
        }
        tokens.push(token);
    }
    Ok((tokens, logits))
}

/// Binds every block's [`V2Fp8WeightsPlan`] on `arena` into `(MoeWeightSpans, V2Fp8WeightSpans)`
/// spans inside `arena_base`.
pub(crate) fn bind_stage_v2_weights(
    arena: &StageArenaPlan,
    arena_base: Span,
    moe_v2_plans: &BTreeMap<usize, V2Fp8WeightsPlan>,
) -> Result<BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>, String> {
    let mut out = BTreeMap::new();
    for bp in &arena.blocks {
        if let Some(v2p) = moe_v2_plans.get(&bp.block_idx) {
            let fsl = bp
                .ffn_slice
                .ok_or_else(|| format!("block {} has V2 plan without ffn_slice", bp.block_idx))?;
            let block_span = fsl.bind(arena_base)?;
            let bound = v2p.bind(block_span)?;
            out.insert(bp.block_idx, bound);
        }
    }
    Ok(out)
}

/// How the card summarizes a readout into small PCIe-friendly buffers.
#[derive(Clone, Copy, Debug)]
pub(crate) enum HeadPickKind {
    /// FP32 readout: [`direct_f32_rows`] extracts exact FP32 argmax (`best`) + BF16 rows (`rows`),
    /// then [`direct_row_list`] builds top-lane `lists`.
    F32 { of: Readout, best: Span },
    /// BF16 row-major readout (FP8 target LM head): [`direct_row_list`] directly lists `rows` into
    /// `lists` (3,584 B/row) for both greedy argmax and sampled verification.
    Bf16ListsOnly { rows: u32, vocab: u32 },
}

/// What the card makes of a readout ([`direct_f32_rows`] + [`direct_row_list`], or
/// [`direct_row_list`] directly on BF16 rows from an FP8 target head).
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeadPick {
    pub kind: HeadPickKind,
    /// The rows in BF16.
    pub rows: Span,
    /// Contiguous download buffer: `[best | lists]` for `F32`, or `[lists]` for `Bf16ListsOnly`.
    pub out: Span,
    /// The lists of the best scores (`rows * LIST_BYTES`).
    pub lists: Span,
    /// Whether `rows` stays in `arena.kept_scores` until the lane's next step.
    pub kept: bool,
}

/// Whether the card can name and list the best of `vocab` FP32 scores.
pub(crate) fn listable(vocab: u32) -> bool {
    Readout::of(vocab, HEAD_F32_COL_BLOCK, 1).is_some() && direct_row_list::lists(vocab)
}

/// Where the BF16 scores of `rows` rows of `lane` stay, if they do.
// TODO(proof #1217): two lanes never share a byte, and all of it lies in the arena's kept scores.
pub(crate) fn kept_scores(
    arena: &StageArenaPlan,
    arena_base: Span,
    lane: usize,
    vocab: u32,
    first: u32,
    rows: u32,
) -> Result<Option<Span>, String> {
    let Some(all) = arena.kept_scores else { return Ok(None) };
    if lane >= arena.lanes || first.checked_add(rows).is_none_or(|n| n > KEPT_SCORE_ROWS) || rows == 0 {
        return Ok(None);
    }
    let row = u64::from(vocab) * 2;
    let at = (lane as u64 * u64::from(KEPT_SCORE_ROWS) + u64::from(first)) * row;
    let span = all.bind(arena_base)?.subspan(at, u64::from(rows) * row);
    span.map(Some).map_err(|e| format!("kept scores of lane {lane}: {e}"))
}

/// Pure offline/live plan of a unified whole-stage WRITING program.
pub(crate) struct PlannedUnifiedWriting {
    pub ctrl: UnifiedCtrlLayout,
    pub(in crate::engine::nemochonk::cards) readers: Option<super::observed::ReaderOutputs>,
    pub units: Vec<StageDecodeUnit>,
    pub head_chunks: Vec<Vec<Node>>,
    pub head_hfinal: Option<Span>,
    pub head_logits: Option<Span>,
    pub head_layout: HeadLogitsLayout,
    pub head_pick: Option<HeadPick>,
    /// The route words of joined exact experts.
    pub expert_words: Option<JoinedWords>,
}

/// Compiled reusable whole-stage WRITING program resident on a `DagSession`.
pub(crate) struct CachedUnifiedWritingProgram {
    pub ctrl: UnifiedCtrlLayout,
    pub(in crate::engine::nemochonk::cards) readers: Option<super::observed::ReaderOutputs>,
    pub dags: Vec<PreparedDag>,
    pub head_hfinal: Option<Span>,
    pub head_logits: Option<Span>,
    pub head_layout: HeadLogitsLayout,
    pub head_pick: Option<HeadPick>,
    /// The route words of joined exact experts, which the host checks after every run.
    pub expert_words: Option<JoinedWords>,
    /// Actual V2 FP8-143 MoE block compilation selection counts inside this writing program.
    pub v2_moe_counts: V2MoeBlockCounts,
    pub total_nodes: usize,
}

impl CachedUnifiedWritingProgram {
    pub(crate) fn release(self, session: &mut DagSession) -> Result<(), Box<dyn std::error::Error>> {
        release(session, self.dags)
    }
}
