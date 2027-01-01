//! Keys, safety validation, and fixed HBM control slab for packed multi-lane writing steps.

use super::super::layout::{HeadLogitsLayout, HeadPick, UNIFIED_WRITING_MAX_ROWS, V2MoeBlockCounts};
use crate::engine::direct_prefix::release;
use crate::engine::nemochonk::cards::decode_cache::{ExpertClass, StageDecodeUnit};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::stage_loader::StageArenaPlan;
use crate::engine::nemochonk::recurrent::GDP_CHUNK_TOKENS;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::Node,
    runtime::dag::{DagSession, PreparedDag},
};

/// Minimum concurrent lanes in one packed multi-lane trunk writing step.
pub(crate) const PACKED_MIN_LANES: usize = 2;
/// Maximum total packed rows (`sum(row_count)`) across all slices in one packed writing step,
/// matching the hardware writing-kernel ceiling [`UNIFIED_WRITING_MAX_ROWS`] (further bounded at
/// runtime by each stage's `max_step_rows` / `border_rows`).
pub(crate) const PACKED_MAX_ROWS: u32 = UNIFIED_WRITING_MAX_ROWS;
/// Default packed verify-row floor reserved at placement when `lanes > 1` and packed steps are
/// enabled (matches 4 lanes x 4 rows for MTP-3 without enlarging HBM scratch).
pub(crate) const PACKED_STEP_DEFAULT_ROWS: u32 = 16;
/// Opt-in environment variable enabling packed multi-lane trunk writing steps (default OFF).
pub(crate) const PACKED_STEP_ENV: &str = "GAUDIUM_NEMO_PACKED_STEP";

/// Whether the text of [`PACKED_STEP_ENV`] asks for packed steps (`1` or `true`).
pub(crate) fn parse_packed_step_env(value: Option<&str>) -> bool {
    matches!(value, Some(v) if v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Runtime descriptor of one lane slice inside a packed multi-lane trunk writing step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PackedLaneSlice {
    pub lane: usize,
    pub row_offset: u32,
    pub row_count: u32,
    pub start_pos: u64,
    pub ctx_bucket: u32,
}

/// Static cache-key slice descriptor (`start_pos` lives in the dynamic control slab).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PackedSliceKey {
    pub lane: usize,
    pub row_offset: u32,
    pub row_count: u32,
    pub ctx_bucket: u32,
}

impl From<PackedLaneSlice> for PackedSliceKey {
    fn from(s: PackedLaneSlice) -> Self {
        Self {
            lane: s.lane,
            row_offset: s.row_offset,
            row_count: s.row_count,
            ctx_bucket: s.ctx_bucket,
        }
    }
}

/// `Copy + Ord` cache key for one compiled packed multi-lane writing step (`M >= 2`, bounded by
/// hardware row limits [`PACKED_MAX_ROWS`] and stage `max_step_rows`).
///
/// Inline fixed storage sized by the hardware writing-kernel ceiling [`PACKED_MAX_ROWS`] keeps
/// cache hits (`keep`, `get_hit`, `pin`, `unpin`) allocation-free without capping the scheduler's
/// concurrent slot count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PackedProgramKey {
    pub count: u8,
    pub entries: [PackedSliceKey; PACKED_MAX_ROWS as usize],
    pub border_row_offset: u32,
    pub want_all_logits: bool,
    pub expert_class: ExpertClass,
}

impl PackedProgramKey {
    /// Builds a `PackedProgramKey` from `>= 2` runtime [`PackedLaneSlice`]s (up to
    /// [`PACKED_MAX_ROWS`] slices, since each slice consumes at least one row).
    pub(crate) fn from_slices(
        slices: &[PackedLaneSlice],
        border_row_offset: u32,
        want_all_logits: bool,
        expert_class: ExpertClass,
    ) -> Result<Self, String> {
        let max_slices = PACKED_MAX_ROWS as usize;
        let count = slices.len();
        if !(PACKED_MIN_LANES..=max_slices).contains(&count) {
            return Err(format!(
                "packed writing step requires {PACKED_MIN_LANES}..={max_slices} slices, got {count}"
            ));
        }
        let mut entries = [PackedSliceKey::default(); PACKED_MAX_ROWS as usize];
        for (i, &s) in slices.iter().enumerate() {
            entries[i] = PackedSliceKey::from(s);
        }
        Ok(Self {
            count: count as u8,
            entries,
            border_row_offset,
            want_all_logits,
            expert_class,
        })
    }

    pub(crate) fn slices(&self) -> &[PackedSliceKey] {
        &self.entries[..self.count as usize]
    }

    /// Validates all structural, disjoint-lane, row-budget, border-capacity, and context-bucket
    /// invariants before planning, compiling, or launching hardware.
    /// Row and border bounds match the OpenRattle-proved `bounds::checked_packed_rows` contract.
    pub(crate) fn validate(
        &self,
        arena: &StageArenaPlan,
        max_step_rows: u32,
    ) -> Result<u32, String> {
        let n = self.count as usize;
        let max_slices = PACKED_MAX_ROWS as usize;
        if !(PACKED_MIN_LANES..=max_slices).contains(&n) {
            return Err(format!(
                "packed writing key requires {PACKED_MIN_LANES}..={max_slices} slices, got {n}"
            ));
        }
        if self.expert_class != ExpertClass::Writing {
            return Err(format!(
                "packed multi-lane step only supports ExpertClass::Writing, got {:?}",
                self.expert_class
            ));
        }
        let sls = self.slices();
        let cap_len = arena.lane_state.capacity_len as u32;
        let mut total_rows = 0u32;

        for (i, s) in sls.iter().enumerate() {
            if s.lane >= arena.lanes {
                return Err(format!(
                    "packed slice[{i}] lane {} >= arena.lanes {}",
                    s.lane, arena.lanes
                ));
            }
            for (j, prev) in sls[..i].iter().enumerate() {
                if prev.lane == s.lane {
                    return Err(format!(
                        "packed step refused: duplicate lane {} in slices[{j}] and slices[{i}]",
                        s.lane
                    ));
                }
            }
            if s.row_count == 0 {
                return Err(format!("packed slice[{i}] (lane {}) has row_count == 0", s.lane));
            }
            if s.row_offset != total_rows {
                return Err(format!(
                    "packed slice[{i}] (lane {}) row_offset {} != expected contiguous offset {total_rows}",
                    s.lane, s.row_offset
                ));
            }
            total_rows = total_rows
                .checked_add(s.row_count)
                .ok_or("packed total_rows overflow")?;
            if s.ctx_bucket == 0 || s.ctx_bucket > cap_len {
                return Err(format!(
                    "packed slice[{i}] (lane {}) ctx_bucket {} outside 1..={cap_len}",
                    s.lane, s.ctx_bucket
                ));
            }
        }
        let is_first = arena.rank == 0;
        let is_last = arena.rank + 1 == arena.world_size;
        let check_border = !is_first || !is_last;
        let row_cap = PACKED_MAX_ROWS.min(max_step_rows);
        if !gaudium_base::rattle_bounds::checked_packed_rows(
            u64::from(total_rows),
            u64::from(row_cap),
            u64::from(self.border_row_offset),
            u64::from(arena.border_rows),
            check_border,
        ) {
            if total_rows > PACKED_MAX_ROWS {
                return Err(format!(
                    "packed total_rows {total_rows} exceeds PACKED_MAX_ROWS ({PACKED_MAX_ROWS})"
                ));
            }
            if total_rows > max_step_rows {
                return Err(format!(
                    "packed total_rows {total_rows} exceeds max_step_rows ({max_step_rows})"
                ));
            }
            return Err(format!(
                "packed border rows {}+{} exceed arena.border_rows {}",
                self.border_row_offset, total_rows, arena.border_rows
            ));
        }
        Ok(total_rows)
    }
}

/// Fixed HBM control slab for a packed multi-lane writing step (`M >= 2`).
///
/// Packs flat rank-0 `input_tokens [total_rows]`, one shared zero `valid` word, and independent
/// per-slice cursors and per-GDP conv ring slots so ONE PDMA upload updates all `M` lanes atomically.
#[derive(Clone, Debug)]
pub(crate) struct PackedCtrlLayout {
    pub slab: Span,
    pub toks_off: usize,
    /// `cur_offs[m][k]` byte offset inside `slab`.
    pub cur_offs: Vec<Vec<usize>>,
    /// `slot_offs[m][gdp_idx][k]` byte offset inside `slab`.
    pub slot_offs: Vec<Vec<Vec<usize>>>,
    /// `slice_gdp_chunks[m]` holds `(rel_row_offset, chunk_rows)` partitioning `0..row_count_m`.
    pub slice_gdp_chunks: Vec<Vec<(u32, u32)>>,
    pub slices: Vec<PackedSliceKey>,
    pub total_rows: u32,
    pub num_gdp: usize,
    pub s_toks: Span,
    pub s_val_4: Span,
    /// `s_cur_4[m]` = primary 4-byte cursor span for slice `m` (Sparse MQA + GDP chunk 0).
    pub s_cur_4: Vec<Span>,
    /// `s_gdp_curs[m][k]` = 4-byte cursor span for slice `m`, GDP chunk `k`.
    pub s_gdp_curs: Vec<Vec<Span>>,
    /// `s_gdp_slots[m][gdp_idx][k]` = 8-byte slot span for slice `m`, GDP block `gdp_idx`, chunk `k`.
    pub s_gdp_slots: Vec<Vec<Vec<Span>>>,
}

impl PackedCtrlLayout {
    /// Allocates cache-line-aligned per-slice control spans from `sc`.
    pub(in crate::engine::nemochonk::cards) fn allocate(
        sc: &mut ScratchBump,
        slices: &[PackedSliceKey],
        total_rows: u32,
        num_gdp: usize,
        conv_sides: &[u32],
    ) -> Result<Self, String> {
        let m_count = slices.len();
        let max_slices = PACKED_MAX_ROWS as usize;
        if !(PACKED_MIN_LANES..=max_slices).contains(&m_count) {
            return Err(format!(
                "PackedCtrlLayout requires {PACKED_MIN_LANES}..={max_slices} slices, got {m_count}"
            ));
        }
        if total_rows == 0 || total_rows > PACKED_MAX_ROWS {
            return Err(format!(
                "PackedCtrlLayout requires 1 <= total_rows <= {PACKED_MAX_ROWS}, got {total_rows}"
            ));
        }
        if conv_sides.len() != m_count {
            return Err(format!(
                "PackedCtrlLayout conv_sides len {} != slice count {m_count}",
                conv_sides.len()
            ));
        }

        let mut slice_gdp_chunks = Vec::with_capacity(m_count);
        for (m, sl) in slices.iter().enumerate() {
            let step_cap = if num_gdp == 0 {
                sl.row_count
            } else {
                if conv_sides[m] == 0 {
                    return Err(format!(
                        "PackedCtrlLayout slice[{m}] (lane {}) requires conv_side >= 1 for GDP",
                        sl.lane
                    ));
                }
                conv_sides[m].min(GDP_CHUNK_TOKENS)
            };
            let mut chunks = Vec::new();
            let mut rel = 0u32;
            while rel < sl.row_count {
                let take = (sl.row_count - rel).min(step_cap);
                chunks.push((rel, take));
                rel += take;
            }
            slice_gdp_chunks.push(chunks);
        }

        let line = CACHE_LINE as usize;
        let toks_bytes = ((total_rows as usize) * 4).max(4).next_multiple_of(line);
        let mut byte_at = toks_bytes;
        let val_off = byte_at;
        byte_at += line;

        let mut cur_offs = Vec::with_capacity(m_count);
        let mut slot_offs = Vec::with_capacity(m_count);
        for chunks in &slice_gdp_chunks {
            let n_sub = chunks.len();
            let mut m_curs = Vec::with_capacity(n_sub);
            for _ in 0..n_sub {
                m_curs.push(byte_at);
                byte_at += line;
            }
            cur_offs.push(m_curs);

            let mut m_slots = Vec::with_capacity(num_gdp);
            for _ in 0..num_gdp {
                let mut per_sub = Vec::with_capacity(n_sub);
                for _ in 0..n_sub {
                    per_sub.push(byte_at);
                    byte_at += line;
                }
                m_slots.push(per_sub);
            }
            slot_offs.push(m_slots);
        }

        let slab = sc.alloc(byte_at as u64)?;
        let s_toks = slab
            .subspan(0, u64::from(total_rows) * 4)
            .map_err(|e| format!("packed ctrl s_toks: {e}"))?;
        let s_val_4 = slab
            .subspan(val_off as u64, 4)
            .map_err(|e| format!("packed ctrl s_val_4: {e}"))?;

        let mut s_cur_4 = Vec::with_capacity(m_count);
        let mut s_gdp_curs = Vec::with_capacity(m_count);
        let mut s_gdp_slots = Vec::with_capacity(m_count);
        for m in 0..m_count {
            let n_sub = slice_gdp_chunks[m].len();
            let mut m_curs = Vec::with_capacity(n_sub);
            for (k, &co) in cur_offs[m].iter().enumerate() {
                m_curs.push(
                    slab.subspan(co as u64, 4)
                        .map_err(|e| format!("packed ctrl s_gdp_curs[{m}][{k}]: {e}"))?,
                );
            }
            s_cur_4.push(m_curs[0]);
            s_gdp_curs.push(m_curs);

            let mut m_slots = Vec::with_capacity(num_gdp);
            for g in 0..num_gdp {
                let mut per_sub = Vec::with_capacity(n_sub);
                for (k, &so) in slot_offs[m][g].iter().enumerate() {
                    per_sub.push(
                        slab.subspan(so as u64, 8)
                            .map_err(|e| format!("packed ctrl s_gdp_slots[{m}][{g}][{k}]: {e}"))?,
                    );
                }
                m_slots.push(per_sub);
            }
            s_gdp_slots.push(m_slots);
        }

        Ok(Self {
            slab,
            toks_off: 0,
            cur_offs,
            slot_offs,
            slice_gdp_chunks,
            slices: slices.to_vec(),
            total_rows,
            num_gdp,
            s_toks,
            s_val_4,
            s_cur_4,
            s_gdp_curs,
            s_gdp_slots,
        })
    }

    /// Validates EVERY slice's dynamic cursor, token IDs, and GDP conv slots, then packs the
    /// complete control slab for ONE host->card PDMA upload.
    // TODO(proof #1217): for every slice `m`, `start_pos + row_count <= ctx_bucket <= max_ctx`,
    // every rank-0 input token lies in `0..vocab_size`, every `conv_slot < 2 * conv_side_m`, and
    // no slice writes outside its own cache-line-isolated slab slots.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_and_pack(
        &self,
        slices: &[PackedLaneSlice],
        max_ctx: u64,
        vocab_size: u64,
        is_first_stage: bool,
        input_tokens: &[i32],
        lane_conv_slots: &[&[u32]],
        conv_sides: &[u32],
    ) -> Result<Vec<u8>, String> {
        let m_count = self.slices.len();
        if slices.len() != m_count
            || lane_conv_slots.len() != m_count
            || conv_sides.len() != m_count
        {
            return Err(format!(
                "packed ctrl slice count mismatch: expected {m_count}, got slices={} slots={} conv_sides={}",
                slices.len(),
                lane_conv_slots.len(),
                conv_sides.len()
            ));
        }

        if is_first_stage {
            if input_tokens.len() < self.total_rows as usize {
                return Err(format!(
                    "packed rank 0 expected {} tokens, got {}",
                    self.total_rows,
                    input_tokens.len()
                ));
            }
            for (i, &tok) in input_tokens[..self.total_rows as usize].iter().enumerate() {
                if tok < 0 || (tok as u64) >= vocab_size {
                    return Err(format!(
                        "packed input token[{i}]={tok} out of vocab range 0..{vocab_size}"
                    ));
                }
            }
        }

        let mut buf = vec![0u8; self.slab.bytes() as usize];
        if is_first_stage {
            for (i, &tok) in input_tokens[..self.total_rows as usize].iter().enumerate() {
                let off = self.toks_off + i * 4;
                buf[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        }

        for (m, (&rt, &compiled)) in slices.iter().zip(&self.slices).enumerate() {
            if PackedSliceKey::from(rt) != compiled {
                return Err(format!(
                    "packed ctrl slice[{m}] mismatch: runtime {:?} != compiled {:?}",
                    PackedSliceKey::from(rt),
                    compiled
                ));
            }
            let pos_end = rt
                .start_pos
                .checked_add(u64::from(rt.row_count))
                .ok_or("packed slice start_pos + row_count overflow")?;
            if pos_end > u64::from(rt.ctx_bucket) {
                return Err(format!(
                    "packed slice[{m}] (lane {}) pos_end ({pos_end}) exceeds ctx_bucket ({})",
                    rt.lane, rt.ctx_bucket
                ));
            }
            if pos_end > max_ctx {
                return Err(format!(
                    "packed slice[{m}] (lane {}) pos_end ({pos_end}) exceeds max_ctx ({max_ctx})",
                    rt.lane
                ));
            }
            if rt.start_pos > u64::from(u32::MAX) {
                return Err(format!(
                    "packed slice[{m}] (lane {}) start_pos {} exceeds u32",
                    rt.lane, rt.start_pos
                ));
            }
            let slots = lane_conv_slots[m];
            if slots.len() != self.num_gdp {
                return Err(format!(
                    "packed slice[{m}] conv_slots len {} != stage num_gdp {}",
                    slots.len(),
                    self.num_gdp
                ));
            }
            let cside = conv_sides[m];
            if self.num_gdp > 0 {
                let max_slot = cside.checked_mul(2).ok_or("packed conv_side * 2 overflow")?;
                let max_chunk = self.slice_gdp_chunks[m]
                    .iter()
                    .map(|&(_, r)| r)
                    .max()
                    .unwrap_or(0);
                if cside < max_chunk {
                    return Err(format!(
                        "packed slice[{m}] conv_side ({cside}) < gdp chunk ({max_chunk})"
                    ));
                }
                for (g, &slot) in slots.iter().enumerate() {
                    if slot >= max_slot {
                        return Err(format!(
                            "packed slice[{m}] GDP block {g} conv_slot {slot} >= 2*conv_side ({max_slot})"
                        ));
                    }
                }
            }

            for (k, &(rel_off, _)) in self.slice_gdp_chunks[m].iter().enumerate() {
                let co = self.cur_offs[m][k];
                let pos_k = (rt.start_pos as u32) + rel_off;
                buf[co..co + 4].copy_from_slice(&pos_k.to_le_bytes());
            }
            for g in 0..self.num_gdp {
                let mut slot = slots[g];
                for (k, &(_, chunk_rows)) in self.slice_gdp_chunks[m].iter().enumerate() {
                    let off = self.slot_offs[m][g][k];
                    buf[off..off + 4].copy_from_slice(&slot.to_le_bytes());
                    let next_side = if slot < cside { cside } else { 0 };
                    slot = next_side + chunk_rows - 1;
                }
            }
        }
        Ok(buf)
    }

    /// Advances host-tracked `conv_slots` (and optional rollback snapshot side base) for slice `m`
    /// identically to its on-card `gdp_preps` sequence.
    pub(crate) fn advance_conv_slots(
        &self,
        m: usize,
        conv_slots: &mut [u32],
        conv_side: u32,
        mut wrote_side_base: Option<&mut [u32]>,
    ) {
        let Some(chunks) = self.slice_gdp_chunks.get(m) else {
            return;
        };
        for (g, slot) in conv_slots.iter_mut().enumerate() {
            for &(_, chunk_rows) in chunks {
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

/// Pure offline/live plan of a packed multi-lane whole-stage WRITING program.
pub(crate) struct PlannedPackedWriting {
    pub ctrl: PackedCtrlLayout,
    pub units: Vec<StageDecodeUnit>,
    pub head_chunks: Vec<Vec<Node>>,
    pub head_hfinal: Option<Span>,
    pub head_logits: Option<Span>,
    pub head_layout: HeadLogitsLayout,
    pub head_pick: Option<HeadPick>,
}

/// Compiled reusable packed multi-lane WRITING program resident on a `DagSession`.
pub(crate) struct CachedPackedWritingProgram {
    pub ctrl: PackedCtrlLayout,
    pub dags: Vec<PreparedDag>,
    pub head_hfinal: Option<Span>,
    pub head_logits: Option<Span>,
    pub head_layout: HeadLogitsLayout,
    pub head_pick: Option<HeadPick>,
    pub v2_moe_counts: V2MoeBlockCounts,
    pub total_nodes: usize,
    pub command_pages: usize,
}

impl CachedPackedWritingProgram {
    pub(crate) fn release(self, session: &mut DagSession) -> Result<(), Box<dyn std::error::Error>> {
        release(session, self.dags)
    }
}
