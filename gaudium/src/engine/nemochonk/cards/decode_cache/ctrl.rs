//! What names a cached stage program, and the control words that change with each step.

use super::wide_moe::ExpertClass;
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct DecodeProgramKey {
    pub lane: usize,
    pub sub_rows: u32,
    pub border_row_offset: u32,
    pub ctx_bucket: u32,
    pub want_all_logits: bool,
    pub expert_class: ExpertClass,
}

/// Lane- and position-independent cache key for wide (`T = 17..=1,024`) [`WideMoeSchedule`]
/// sub-programs. Because `WideMoeSchedule` reads only `(r_block_in, r_post_mixer)` and static
/// block weights, one compiled entry per `(block_idx, sub_rows)` serves all tiles, all context
/// lengths `0..1M`, and all lanes with `0.00 ms` host prepare after first use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct WideMoeCacheKey {
    pub block_idx: usize,
    pub sub_rows: u32,
    pub expert_class: ExpertClass,
    pub r_block_in_addr: u64,
    pub r_post_mixer_addr: u64,
    pub r_out_addr: u64,
    pub scratch_addr: u64,
}

/// Fixed HBM control slab uploaded once per cached decode step (~128–256 B).
#[derive(Clone, Debug)]
pub(crate) struct DecodeCtrlLayout {
    pub slab: Span,
    pub toks_off: usize,
    pub cur_off: usize,
    pub val_off: usize,
    pub slots_off: usize,
    pub num_gdp: usize,
    pub sub_rows: u32,
    pub s_toks: Span,
    pub s_cur_4: Span,
    pub s_val_4: Span,
    pub s_gdp_slots: Vec<Span>,
}

impl DecodeCtrlLayout {
    pub(in crate::engine::nemochonk::cards) fn allocate(sc: &mut ScratchBump, sub_rows: u32, num_gdp: usize) -> Result<Self, String> {
        let line = CACHE_LINE as usize;
        let toks_bytes = ((sub_rows as usize) * 4).max(4).next_multiple_of(line);
        let cur_off = toks_bytes;
        let val_off = cur_off + line;
        let slots_off = val_off + line;
        let slab_bytes = (slots_off + num_gdp * line) as u64;
        let slab = sc.alloc(slab_bytes)?;

        let s_toks = slab
            .subspan(0, (sub_rows as u64) * 4)
            .map_err(|e| format!("ctrl s_toks: {e}"))?;
        let s_cur_4 = slab
            .subspan(cur_off as u64, 4)
            .map_err(|e| format!("ctrl s_cur_4: {e}"))?;
        let s_val_4 = slab
            .subspan(val_off as u64, 4)
            .map_err(|e| format!("ctrl s_val_4: {e}"))?;
        let mut s_gdp_slots = Vec::with_capacity(num_gdp);
        for g in 0..num_gdp {
            let off = (slots_off + g * line) as u64;
            s_gdp_slots.push(
                slab.subspan(off, 8)
                    .map_err(|e| format!("ctrl s_gdp_slots[{g}]: {e}"))?,
            );
        }

        Ok(Self {
            slab,
            toks_off: 0,
            cur_off,
            val_off,
            slots_off,
            num_gdp,
            sub_rows,
            s_toks,
            s_cur_4,
            s_val_4,
            s_gdp_slots,
        })
    }

    /// Validates EVERY dynamic per-step control value against static/bucket bounds and packs the
    /// entire control slab into one contiguous host buffer for a single PDMA upload.
    // TODO(rusty-bends-overhaul): every uploaded control word satisfies `cur_pos + sub_rows <= ctx_bucket <= max_ctx`,
    // `tok in 0..vocab` on rank 0, and `conv_slot < 2 * conv_side` for every GDP block.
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
                "cached decode cur_pos+rows ({pos_end}) exceeds prepared ctx_bucket ({ctx_bucket})"
            ));
        }
        if pos_end > max_ctx {
            return Err(format!(
                "cached decode cur_pos+rows ({pos_end}) exceeds max_ctx ({max_ctx})"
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
        let max_slot = conv_side
            .checked_mul(2)
            .ok_or("conv_side * 2 overflow")?;
        if conv_side < self.sub_rows {
            return Err(format!(
                "cached decode requires conv_side ({conv_side}) >= sub_rows ({})",
                self.sub_rows
            ));
        }
        for (g, &slot) in conv_slots.iter().enumerate() {
            if slot >= max_slot {
                return Err(format!(
                    "GDP block {g} conv_slot {slot} out of bounds (2*conv_side={max_slot})"
                ));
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
        buf[self.cur_off..self.cur_off + 4].copy_from_slice(&(cur_pos as u32).to_le_bytes());
        // val_off stays [0, 0] (all `sub_rows` valid).
        let line = CACHE_LINE as usize;
        for (g, &slot) in conv_slots.iter().enumerate() {
            let off = self.slots_off + g * line;
            buf[off..off + 4].copy_from_slice(&slot.to_le_bytes());
        }
        Ok(buf)
    }
}

/// Prepared reusable stage program covering `Embed` + all blocks + optional `Head`.
#[allow(dead_code)]
pub(crate) struct CachedStageProgram {
    pub ctrl: DecodeCtrlLayout,
    pub dags: Vec<PreparedDag>,
    pub head_hfinal: Option<Span>,
    pub head_logits: Option<Span>,
    pub joined_groups: usize,
    pub total_nodes: usize,
}

#[allow(dead_code)]
impl CachedStageProgram {
    pub(crate) fn release(self, session: &mut DagSession) {
        for dag in self.dags {
            let _ = session.release(dag);
        }
    }
}
