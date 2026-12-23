//! Prompt reuse of the Qwen4 Direct block verifiers (DFlash2 and the DFusion seed) on the shared
//! Direct prefix code (`engine/direct_prefix.rs`): its table of kept positions and its copies.
//!
//! - **Rows in place.** The attention caches and the indexer's key rows and block entries are
//!   append-only: they stay where the prompt pass wrote them, and a later request that starts
//!   like the held prompt reads them there. A kept position is the end of a full prompt block,
//!   a multiple of the widest prompt width the load has (64, 32 or 8 rows), so every indexer
//!   block entry below it is complete and was written by the prompt pass. Rows past it hold
//!   what an earlier request wrote there instead of zeros; the readers mask them as they mask
//!   the rows a rejected draft leaves behind the cursor (causal attention, and the indexer's
//!   complete blocks below the cursor only).
//! - **Everything else a request reset clears is kept**: both copies of the recurrent state, the
//!   replay checkpoints and the step inputs before the gathers, the token lines, and the
//!   drafter's context rings, block state, activations and residual taps. A resume restores
//!   all of it and clears nothing; on the host the cursor, the state copy in use, the replay
//!   start and the PLE context come back with it.
//! - **Only where a cold read gets there.** A position is kept behind a full text block that is
//!   not the prompt's last: every block before it is then the one a cold read of any longer
//!   prompt that starts the same way runs, and the drafter has read it as context. A position
//!   the plan keeps that a block goes past (an image block, a narrower block) is dropped.
//!
//! Every copy is an eDMA program prepared at load; nothing is allocated per request.
use super::*;
use crate::engine::{
    direct_prefix::{self, Linear, Snapshots},
    qwen4::direct::planner::Layout,
    qwen3::prefix_cache::{ImageId, Plan, PrefixCache, PrefixStats},
};

/// Bytes of one kept position of a load whose target state is laid out as `layout`, with
/// `draft` bytes of drafter state (0: a DFusion seed).
// TODO(rusty-bends-overhaul): a kept position holds every byte a request reset clears except
// the append-only K/V and indexer rows, and nothing else.
pub(super) fn slot_bytes(layout: &Layout, ids: u64, draft: u64) -> Result<u64> {
    let state = target_state(layout)?;
    state
        .1
        .checked_add(ids)
        .and_then(|n| n.checked_add(draft))
        .filter(|&n| n.is_multiple_of(CACHE_LINE) && ids > 0)
        .ok_or_else(|| "invalid Direct block verifier prefix slot".into())
}

/// `(offset, bytes)` of the target's state past its append-only rows: the recurrent pairs, the
/// replay checkpoints and the step inputs before the gathers.
fn target_state(layout: &Layout) -> Result<(u64, u64)> {
    let start = layout.weights.checked_add(layout.kv).ok_or("Direct prefix state overflow")?;
    if layout.weights == 0 || layout.kv == 0 || start >= layout.gather_offset || !start.is_multiple_of(CACHE_LINE) {
        return Err("invalid Direct block verifier state boundary".into());
    }
    Ok((start, layout.gather_offset - start))
}

/// The live state a kept position copies, in copy order: the target's, the token lines and
/// the drafter's (`draft`).
pub(super) fn live(model: Span, ids: Span, layout: &Layout, draft: &[Span]) -> Result<Vec<Span>> {
    let (offset, bytes) = target_state(layout)?;
    let mut spans = vec![model.subspan(offset, bytes)?, ids];
    spans.extend_from_slice(draft);
    Ok(spans)
}

/// The kept positions of a block verifier, and the host side of each: its lane.
pub(super) struct Kept {
    snaps: Snapshots,
    lanes: Vec<Option<Lane>>,
    /// A request has begun and not yet ended the table.
    open: bool,
}

impl Kept {
    pub(super) fn off() -> Self {
        Self { snaps: Snapshots::off(), lanes: Vec::new(), open: false }
    }

    /// `slots` positions, each a copy of `live`, on the narrowest prompt blocks until
    /// [`Self::set_tile`] says which prompt widths the load has.
    pub(super) fn prepare(s: &mut Session<'_, '_>, slots: u64, live: &[Span]) -> Result<Self> {
        if slots == 0 {
            return Ok(Self::off());
        }
        let bytes = direct_prefix::slot_bytes(live);
        let table = PrefixCache::new(8, slots, bytes, true, 0);
        let lease = s.lease;
        let free = s.s.free_command_pages();
        let snaps = Snapshots::prepare(s.s, table, &Linear(live), &|| lease.verify())?;
        eprintln!(
            "[gaudium] Qwen4 Direct prefix cache: {slots} kept position(s) of {:.2} GiB, {} command pages ({} free)",
            bytes as f64 / (1u64 << 30) as f64,
            free.saturating_sub(s.s.free_command_pages()),
            s.s.free_command_pages(),
        );
        Ok(Self { snaps, lanes: vec![None; slots as usize], open: false })
    }

    /// Positions fall on multiples of `tile` rows, the widest prompt block the load runs. Only
    /// before the first request: the table starts empty.
    // TODO(rusty-bends-overhaul): the table's tile is the widest loaded prompt block, the only
    // block behind which a position is kept.
    pub(super) fn set_tile(&mut self, tile: u64) {
        let table = self.snaps.table_mut();
        if table.enabled() {
            *table = retiled(table, tile);
        }
    }

    pub(super) fn stats(&self) -> Option<PrefixStats> {
        self.snaps.stats()
    }

    pub(super) fn verify(&self, s: &mut Session<'_, '_>) -> Result<()> {
        self.snaps.verify(s.s)
    }

    /// Plan a request and restore the state of its resume position: the lane to go on with
    /// (`None`: a cold read, after the request reset).
    // TODO(rusty-bends-overhaul): a lane comes back only with the device state of its own slot,
    // and its replay control word is uploaded again before the next step reads it.
    pub(super) fn begin(
        &mut self,
        s: &mut Session<'_, '_>,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
    ) -> Result<(Plan, Option<Lane>)> {
        let lease = s.lease;
        self.open = true;
        let plan = self.snaps.begin(s.s, prompt, images, wanted, &|| lease.verify())?;
        let lane = match plan.resume_slot {
            None => None,
            Some(i) => {
                let mut lane = self.lanes.get(i).cloned().flatten().ok_or("a kept position without its lane")?;
                if lane.pos as u64 != plan.resume {
                    return Err("a kept lane is not at its position".into());
                }
                lane.device_rp_first = None;
                Some(lane)
            }
        };
        Ok((plan, lane))
    }

    /// A prompt block drained the rows from `from` to the lane's cursor: keep the state there if
    /// the plan asks for it and the block is `eligible` (a full text block, not the last).
    pub(super) fn drained(&mut self, s: &mut Session<'_, '_>, plan: &Plan, from: usize, lane: &Lane, eligible: bool) -> Result<()> {
        let lease = s.lease;
        if let Some(i) = self.snaps.drained(s.s, plan, from as u64, lane.pos as u64, eligible, &|| lease.verify())? {
            self.lanes[i] = Some(lane.clone());
        }
        Ok(())
    }

    /// The prompt pass was cancelled with the rows up to the lane's cursor drained; `consistent`:
    /// the device state is the one a cold read reaches there (the last block was eligible, or
    /// the pass has run no block).
    pub(super) fn stopped(&mut self, s: &mut Session<'_, '_>, prompt: &[i32], images: &[ImageId], lane: &Lane, consistent: bool) -> Result<()> {
        let lease = s.lease;
        if let Some(i) = self.snaps.stopped(s.s, prompt, images, lane.pos as u64, consistent, &|| lease.verify())? {
            self.lanes[i] = Some(lane.clone());
        }
        self.open = false;
        Ok(())
    }

    /// The whole prompt ran; generation writes behind it only.
    pub(super) fn finished(&mut self, prompt: &[i32], images: &[ImageId]) {
        self.snaps.finished(prompt, images, prompt.len() as u64);
        self.open = false;
    }

    /// The request failed before it ended the table: its rows and slots may be partly written.
    /// (One that fails while it generates has written behind its prompt only.)
    pub(super) fn failed(&mut self) {
        if std::mem::take(&mut self.open) {
            self.snaps.failed();
        }
    }
}

/// An empty table like `table`, with positions on multiples of `tile` rows.
fn retiled(table: &PrefixCache, tile: u64) -> PrefixCache {
    let s = table.stats();
    PrefixCache::new(tile, s.slots, s.slot_bytes, true, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen4::{
        direct::planner::{RowsPlan, RING},
        tests::spec_35b,
    };
    use g2cf_exec::arena::Arena;

    #[test]
    fn the_table_keeps_its_slots_on_the_widest_loaded_block() {
        for tile in [8, 32, 64] {
            let mut t = retiled(&PrefixCache::new(8, 3, 77, true, 0), tile);
            let s = t.stats();
            assert_eq!((t.tile(), s.slots, s.slot_bytes, t.enabled()), (tile, 3, 77, true));
            let plan = t.plan(&vec![1; 1000], &[], true, false);
            assert!(!plan.captures.is_empty() && plan.captures.iter().all(|&(k, _)| k * tile < 1000), "{tile}");
        }
    }

    // A kept position holds the target's state past its rows (both copies of the recurrent
    // state, the replay checkpoints and the step inputs before the gathers), the token lines and
    // the drafter's state; the weights, the K/V and indexer rows and the gathers stay out.
    #[test]
    fn a_kept_position_holds_the_state_past_the_rows_and_nothing_else() {
        let spec = spec_35b();
        // (context, widest prompt block): 4,096 positions run 64-row blocks, longer ones 8
        for (ctx, widest) in [(4096, RING), (262_144, 8)] {
            let plan = RowsPlan::build_ctx_capped(&spec, 8, ctx, widest).unwrap();
            let l = &plan.layout;
            let ids = line_bytes(RING);
            let draft = [13_107_968, 19_961_856, 1_310_720];
            let state = 922_779_776 + 497_792;
            assert_eq!(l.recurrent, 922_779_776);
            let bytes = slot_bytes(l, ids, draft.iter().sum()).unwrap();
            assert_eq!(bytes, state + ids + draft.iter().sum::<u64>());
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, l.bytes() + (64 << 20)).unwrap();
            let model = arena.persistent(l.bytes(), CACHE_LINE).unwrap();
            let lines = arena.persistent(ids, CACHE_LINE).unwrap();
            let drafter = draft.map(|n| arena.persistent(n, CACHE_LINE).unwrap());
            let spans = live(model, lines, l, &drafter).unwrap();
            assert_eq!(direct_prefix::slot_bytes(&spans), bytes);
            let target = spans[0];
            assert_eq!(target.address(), model.address() + l.weights + l.kv);
            assert_eq!(target.address() + target.bytes(), model.address() + l.gather_offset);
            let rows = model.subspan(l.weights, l.kv).unwrap();
            assert!(!target.overlaps(rows) && !target.overlaps(model.subspan(0, l.weights).unwrap()));
            assert_eq!(&spans[1..], &[[lines].as_slice(), &drafter].concat()[..]);
        }
        // At 1,048,576 positions, where the rest of the plan nearly fills the card, the default
        // count gives way to the context with the sizes the plan gives a position, and an
        // explicit count is left to the refusal that names them.
        let ctx = 1 << 20;
        let l = RowsPlan::build_ctx_capped(&spec, 8, ctx, 8).unwrap().layout;
        let draft = 13_107_968 + 19_961_856 + 1_310_720;
        let each = slot_bytes(&l, line_bytes(RING), draft).unwrap();
        let rest = l.bytes() + draft;
        let usable = rest + each * 5 / 2;
        let plan = |n: u64| Ok(rest + n * each);
        let fit = |asked| direct_prefix::fit_kept("test", 8, asked, || Some(usable), plan).unwrap();
        assert_eq!((fit(false), fit(true)), (2, 8));
        assert!(plan(8).unwrap() > usable && plan(2).unwrap() <= usable);
        // a layout without rows or state past them has no kept position
        let plan = RowsPlan::build_ctx_capped(&spec, 8, 4096, RING).unwrap();
        let mut l = plan.layout.clone();
        l.gather_offset = l.weights + l.kv;
        assert!(slot_bytes(&l, 128, 0).is_err());
        let mut l = plan.layout.clone();
        l.kv = 0;
        assert!(slot_bytes(&l, 128, 0).is_err());
        assert!(slot_bytes(&plan.layout, 0, 0).is_err());
    }
}
