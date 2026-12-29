//! Prompt reuse of the Qwen4 Direct block verifiers (DFlash2 and the DFusion seed) on the shared
//! Direct prefix code (`engine/direct_prefix.rs`): its table of kept positions and its copies.
//!
//! - **Rows in place.** The attention caches and the indexer's key rows and block entries are
//!   append-only: they stay where the prompt pass wrote them, and a later request that starts
//!   like the held prompt reads them there. A kept position is the end of a full prompt block on
//!   the load's grid ([`grid`]: 64 rows, or its widest prompt width below that), so every indexer
//!   block entry below it is complete and was written by the prompt pass. Rows past it hold
//!   what an earlier request wrote there instead of zeros; the readers mask them as they mask
//!   the rows a rejected draft leaves behind the cursor (causal attention, and the indexer's
//!   complete blocks below the cursor only).
//! - **Of the recurrence a position keeps what the next step reads**: the lane is settled first
//!   ([`settle::ahead`]: even, at slot 0), and that step reads the first row of the convolution states of
//!   side 0 and the state in front of its chunk ([`Layout::committed_state`]). The rings and checkpoints
//!   behind them are written before they are read, so they stay out: they are nine tenths of the state.
//!   The step inputs before the gathers, the token lines and all that the drafter keeps go with it. A
//!   resume clears nothing; on the host the cursor and the PLE context come back.
//! - **The state at a position does not depend on the blocks that led there.** The recurrence groups
//!   its sums by the position in the prompt alone, so blocks of any size leave the same bits, and a
//!   request may go on from a position that its cold read would cross inside a wide block. The prompt
//!   pass picks its blocks to end on the positions the plan keeps (`request::prompt_block`). A position is kept
//!   behind any full block, text or image, that is not the prompt's last and that the drafter has read
//!   as context.
//!
//! Every copy is an eDMA program prepared at load; nothing is allocated per request.
//!
//! The host side of a position is its lane. It lies in device memory beside the state
//! ([`record`]), so whatever moves a position moves its lane: the slots, host memory
//! (`--cache-ram`, [`Kept::idle`]) and the files of `--prompt-store` ([`Disk`]).
use super::*;
use crate::engine::{
    direct_host::SavedRows,
    direct_files::{self, Contents, Disk},
    direct_prefix::{self, Partly, Rows, Snapshots},
    insight::direct::InPlace,
    qwen4::{direct::planner::{Layout, RING}, KV_CHUNK},
};
use crate::engine::shared::park::{ParkPlan, ParkReport};
use crate::engine::shared::prefix_cache::{ImageId, Plan, PrefixCache, PrefixStats, Reuse, StopPlan};

/// Bytes of one kept position of a load whose target state is laid out as `layout`, with
/// `draft` bytes of drafter state (0: a DFusion seed).
// TODO(rusty-bends-overhaul): a kept position holds every byte that a step behind a settled lane reads
// before it is written, except the append-only K/V and indexer rows.
pub(super) fn slot_bytes(layout: &Layout, ids: u64, draft: u64) -> Result<u64> {
    let state = target_state(layout)?.iter().try_fold(0u64, |sum, s| sum.checked_add(s.1)).ok_or("Direct prefix state overflow")?;
    state
        .checked_add(ids)
        .and_then(|n| n.checked_add(draft))
        .and_then(|n| n.checked_add(RECORD as u64))
        .filter(|&n| n.is_multiple_of(CACHE_LINE) && ids > 0)
        .ok_or_else(|| "invalid Direct block verifier prefix slot".into())
}

/// `(offset, bytes)` of what a settled lane's next step reads of the target's state past its append-only
/// rows, on a multiple of [`SAVED_GRID`]: the recurrence, whose next chunk is an even one, and the step
/// inputs before the gathers.
pub(super) fn target_state(layout: &Layout) -> Result<Vec<(u64, u64)>> {
    let start = layout.weights.checked_add(layout.kv).ok_or("Direct prefix state overflow")?;
    let inputs = start.checked_add(layout.recurrent).ok_or("Direct prefix state overflow")?;
    if layout.weights == 0 || layout.kv == 0 || layout.recurrent == 0 || inputs >= layout.gather_offset || !start.is_multiple_of(CACHE_LINE) {
        return Err("invalid Direct block verifier state boundary".into());
    }
    let mut out: Vec<(u64, u64)> = layout.committed_state(false, 0).into_iter().map(|(at, bytes)| (at[0], bytes)).collect();
    if out.is_empty() || out.iter().any(|&(at, bytes)| at < start || at + bytes > inputs) {
        return Err("a recurrent state outside its part of the layout".into());
    }
    out.push((inputs, layout.gather_offset - inputs));
    Ok(out)
}

/// The live state a kept position copies, in copy order: the target's, the token lines, the
/// drafter's (`draft`) and the lane's `record`.
pub(super) fn live(model: Span, ids: Span, layout: &Layout, draft: &[Span], record: Span) -> Result<Vec<Span>> {
    let mut spans = target_state(layout)?.into_iter().map(|(at, n)| Ok(model.subspan(at, n)?)).collect::<Result<Vec<_>>>()?;
    spans.push(ids);
    spans.extend_from_slice(draft);
    spans.push(record);
    Ok(spans)
}

/// Bytes of a lane's record.
pub(super) const RECORD: usize = CACHE_LINE as usize;

/// The lane of a kept position but for what the request itself says: the prompt gives its PLE
/// context and the load its limit.
fn record(lane: &Lane) -> Vec<u8> {
    let mut out: Vec<u8> = [lane.pos, usize::from(lane.odd), lane.prev, lane.slot]
        .iter()
        .flat_map(|&n| (n as u64).to_le_bytes())
        .collect();
    out.resize(RECORD, 0);
    out
}

/// The lane that [`record`] wrote behind the tokens `read`, on from `fresh`, a lane at the start
/// of a prompt.
// TODO(rusty-bends-overhaul): a recorded lane comes back equal to the one that was saved, or not
// at all; its cursor is the number of rows the position covers.
fn recorded(record: &[u8], read: &[i32], fresh: Lane) -> Result<Lane> {
    let n: Vec<usize> = record.chunks_exact(8).map(|w| u64::from_le_bytes(w.try_into().unwrap()) as usize).collect();
    let [pos, odd, prev, slot, ref rest @ ..] = n[..] else {
        return Err("a kept position without its lane".into());
    };
    // (a prompt block may be wider than the ring: its lane settled at slot 0)
    if pos != read.len() || pos > fresh.limit || odd > 1 || !(1..=pos).contains(&prev) || slot >= prev.min(RING as usize) || rest.iter().any(|&w| w != 0) {
        return Err("the lane of a kept position is not one of this engine".into());
    }
    let mut lane = Lane { pos, odd: odd == 1, prev, slot, device_rp_first: None, ..fresh };
    lane.ctx.advance(read);
    Ok(lane)
}

/// How a load reads its prompts, for the key of the saved ones: `(rows, whether the width's tile
/// settles its lane)` of every loaded width, and the position up to which they read the cache in place
/// (0: none do), where the sums behind a state change their order.
// TODO(rusty-bends-overhaul): two loads that read one prompt row in different forms have different names.
pub(super) fn tiles(widths: impl Iterator<Item = (u64, bool)>, in_place: usize) -> String {
    let mut wide: Vec<_> = widths.filter(|&(t, _)| t >= 8).collect();
    wide.sort_unstable();
    let name = |&(t, commits): &(u64, bool)| format!("{t} rows{}", if commits { " with state commit" } else { "" });
    let mut all: Vec<_> = wide.iter().rev().map(name).collect();
    if in_place > 0 {
        all.push(format!("in place up to {in_place}"));
    }
    all.join(", ")
}

/// The key of the files of a load that keeps its state in the order `state` names: all that decides the
/// bytes behind a prompt block but the tokens. `weights`: their format; `bytes`: what they take;
/// `tiles`: [`tiles`] of the widths that found room.
// TODO(rusty-bends-overhaul): two loads of one build with equal keys write the same bytes for the
// same prompt.
pub(super) fn store_key(state: &str, [kernels, target]: [&Path; 2], draft: Option<&Path>, weights: &str, bytes: u64, tiles: String, of: &Contents) -> Result<Vec<(&'static str, String)>> {
    let mut key = direct_files::identity(state, kernels, &["GAUDIUM_DIRECT_", "GAUDIUM_Q4_DIRECT_"], target)?;
    key.extend([
        // (the target's state has a drafter's replay in it: a load takes only its own drafter's files)
        ("drafter", draft.map_or(Ok("none".into()), |d| direct_files::fingerprint(d, false))?),
        ("prompt tiles", tiles),
        ("weights", format!("{weights}, {bytes} bytes")),
        ("layout", of.layout()),
    ]);
    Ok(key)
}

/// The append-only rows of a load whose target state is laid out as `layout` at `model`. The
/// caches of one kind follow one another: one lies as far behind the next in every layer, so a
/// chunk of all layers is one transfer a kind.
pub(super) fn rows(model: Span, layout: &Layout, max_ctx: u64) -> Result<Rows> {
    let caches: Vec<Span> = CACHES
        .iter()
        .flat_map(|kind| layout.named_caches(kind))
        .map(|(at, n)| model.subspan(at, n))
        .collect::<std::result::Result<_, _>>()?;
    if caches.len() != layout.row_caches().len() {
        return Err("an append-only cache of an unknown kind".into());
    }
    Ok(Rows { caches, chunks: max_ctx / KV_CHUNK, chunk_rows: KV_CHUNK, compact: Some(model) })
}

/// The kinds of append-only caches: K, V, and the indexer's key rows and block entries.
const CACHES: [&str; 4] = ["_kcache", "_vcache", "_ikcache", "_ibcache"];

/// What parks beside the kept positions of a load (`--prefix-park-gb`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::engine::qwen4::direct) struct Parked {
    /// Parking slots, and rows a slot holds (none: nothing is parked).
    pub slots: u64,
    pub rows: u64,
}

impl Parked {
    /// The plan of these slots for a load that keeps `kept` positions of `slot` bytes on a grid of
    /// `tile` rows (`None`: nothing is parked).
    fn plan(self, rows: &Rows, tile: u64, slot: u64, kept: u64) -> Result<Option<ParkPlan>> {
        direct_prefix::park_from(WHAT, Some((self.slots, self.rows)), None, rows, tile, slot, kept, 0, None)
    }

    /// HBM bytes of these slots (the same on every grid).
    // TODO(rusty-bends-overhaul): the arena the load allocates for them has just these bytes.
    pub(super) fn bytes(self, layout: &Layout, max_ctx: u64, slot: u64) -> Result<u64> {
        if self.slots == 0 {
            return Ok(0);
        }
        Ok(self.plan(&planned_rows(layout, max_ctx)?, RING, slot, 1)?.map_or(0, |p| p.bytes()))
    }

    /// What `ask` gets beside `base` bytes of a load that keeps `kept` positions of `slot` bytes,
    /// in `usable` bytes of the card.
    pub(super) fn grant(
        ask: &crate::prefix_park::Config,
        layout: &Layout,
        max_ctx: u64,
        [kept, slot]: [u64; 2],
        base: u64,
        usable: Option<u64>,
    ) -> Result<Self> {
        let rows = planned_rows(layout, max_ctx)?;
        let plan = direct_prefix::park_from(WHAT, None, Some(ask), &rows, RING, slot, kept, base, usable)?;
        Ok(plan.map_or(Self::default(), |p| Self { slots: p.slots, rows: p.slot_rows() }))
    }
}

const WHAT: &str = "Qwen4 Direct";

/// [`rows`] at a place that only a plan knows.
fn planned_rows(layout: &Layout, max_ctx: u64) -> Result<Rows> {
    const BASE: u64 = 0x1001_6000_0000_0000;
    rows(g2cf_exec::arena::Arena::hbm(BASE, layout.bytes())?.backing(), layout, max_ctx)
}

/// The append-only rows as host memory takes them. K and V lie page by page, each head's rows
/// together, V permuted in blocks of 128 rows; the indexer has one key row a position and one
/// block entry for four of them, both in order.
pub(super) fn saved_rows(model: Span, layout: &Layout, heads: u64, max_ctx: u64) -> Result<Vec<SavedRows>> {
    saved_rows_at(|at, n| Ok(model.subspan(at, n)?), layout, heads, max_ctx)
}

/// [`saved_rows`] of a lane whose caches, laid out as in `layout`, lie where `place` has the one at an
/// offset of it.
pub(super) fn saved_rows_at(place: impl Fn(u64, u64) -> Result<Span>, layout: &Layout, heads: u64, max_ctx: u64) -> Result<Vec<SavedRows>> {
    CACHES
        .into_iter()
        .zip([heads, heads, 1, 1])
        .map(|(kind, heads)| {
            let caches: Vec<Span> = layout.named_caches(kind).into_iter().map(|(at, n)| place(at, n)).collect::<Result<_>>()?;
            let row_bytes = caches.first().ok_or("an attention cache is missing")?.bytes() / (heads * max_ctx);
            Ok(SavedRows { caches, chunk_rows: KV_CHUNK, heads, row_bytes, block: SAVED_GRID })
        })
        .collect()
}

/// Rows between the kept positions of a load with host memory behind them: rows are saved in
/// whole blocks of the V permutation.
pub(super) const SAVED_GRID: u64 = 128;

/// Rows between the positions a load with these prompt widths keeps: its widest prompt block, but
/// no more than 64 rows, or 128 rows when they are `saved` in host memory. A wider tile covers
/// several of them.
// TODO(rusty-bends-overhaul): every loaded prompt width divides the grid or is a multiple of it.
pub(super) fn grid(widths: impl Iterator<Item = u64>, saved: bool) -> u64 {
    if saved { SAVED_GRID } else { widths.max().unwrap_or(8).min(RING) }
}

/// The table of a load with these prompt widths: positions on [`SAVED_GRID`], where the next chunk of the
/// recurrence is an even one ([`target_state`]), those well behind the prompt's end on whole blocks of the
/// widest width.
pub(super) fn table(widths: &[u64], slots: u64, slot_bytes: u64) -> PrefixCache {
    let tile = SAVED_GRID;
    let wide = widths.iter().max().map_or(1, |w| (w / tile).max(1));
    PrefixCache::new(tile, slots, slot_bytes, true, 0).keep_behind_images().wide_blocks(wide)
}

/// The kept positions of a block verifier.
pub(super) struct Kept {
    snaps: Snapshots,
    /// The record of the lane whose state is live, part of that state ([`live`]).
    lane: Option<ResidentBuffer>,
    /// A request has begun and not yet ended the table.
    open: bool,
}

impl Kept {
    pub(super) fn off() -> Self {
        Self { snaps: Snapshots::off(), lane: None, open: false }
    }

    /// `slots` positions, each a copy of `live` (which ends with the record in `lane`), or as many
    /// as the command space has room for. Where they fall follows from the prompt `widths` that
    /// loaded ([`table`]). `saved`, `rows`: the append-only rows, which lie in `areas`, as host
    /// memory and as the `parked` slots take them.
    pub(super) fn prepare(
        s: &mut Session<'_, '_>,
        slots: u64,
        live: &[Span],
        lane: ResidentBuffer,
        widths: &[u64],
        saved: &[SavedRows],
        areas: &[ResidentBuffer],
        rows: Rows,
        parked: Parked,
    ) -> Result<Self> {
        if slots == 0 {
            return Ok(Self::off());
        }
        if live.last() != Some(&lane.span()) || lane.span().bytes() != RECORD as u64 {
            return Err("a kept position without its lane".into());
        }
        let bytes = direct_prefix::slot_bytes(live);
        let table = table(widths, slots, bytes);
        let table_rows = table.tile();
        let lease = s.lease;
        let free = s.s.free_command_pages();
        let plan = parked.plan(&rows, table.tile(), bytes, slots)?;
        let state = Partly { live, within: s.buf.model.span() };
        let mut snaps = Snapshots::prepare(s.s, table, &state, &|| lease.before_program())?;
        eprintln!(
            "[gaudium] Qwen4 Direct prefix cache: {} kept position(s) of {:.2} GiB, {} command pages ({} free)",
            snaps.stats().map_or(0, |t| t.slots),
            bytes as f64 / (1u64 << 30) as f64,
            free.saturating_sub(s.s.free_command_pages()),
            s.s.free_command_pages(),
        );
        // (last: a kept position goes before a parking slot where the command space is short)
        if let Some(plan) = plan {
            snaps = snaps.with_parking(s.s, rows, &state, plan, &|| lease.before_program())?;
        }
        let reach = widths.iter().copied().max().unwrap_or(0).max(table_rows);
        let snaps = snaps.with_host(s.s, saved, areas, &|| lease.verify())?.saving_behind(reach);
        Ok(Self { snaps, lane: Some(lane), open: false })
    }

    /// While no request waits: copies the held prompt to host memory and disk until `stop` says one does.
    pub(super) fn idle(&mut self, s: &mut Session<'_, '_>, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        let lease = s.lease;
        self.snaps.idle(s.s, true, stop, &|| lease.verify())
    }

    /// Before a step that writes from row `row` on ([`Snapshots::before_step`]).
    pub(super) fn before_step(&mut self, s: &mut Session<'_, '_>, row: usize) -> Result<()> {
        let lease = s.lease;
        self.snaps.before_step(s.s, row as u64, &|| lease.verify())
    }

    /// The live state is that of `lane`, settled, and its record says so.
    // TODO(rusty-bends-overhaul): no position is saved of a lane that is not even at slot 0.
    fn stamp(&self, s: &mut Session<'_, '_>, lane: &mut Lane) -> Result<()> {
        s.lease.verify()?;
        if !lane.settled() {
            settle::ahead(s.s, s.buf.model, &s.pairs[0].plan.layout, lane)?;
        }
        let at = self.lane.ok_or("a kept position without its lane")?;
        Ok(s.s.upload_range(at, 0, &record(lane))?)
    }

    /// Keeps prompts on `disk` too, where the load keeps a position.
    pub(super) fn set_disk(&mut self, disk: Disk) -> Result<()> {
        self.snaps = std::mem::replace(&mut self.snaps, Snapshots::off()).with_disk(Some(disk))?;
        Ok(())
    }

    /// Where the live state's record lies.
    pub(super) fn lane(&self) -> Option<ResidentBuffer> {
        self.lane
    }

    pub(super) fn enabled(&mut self) -> bool {
        self.snaps.table_mut().enabled()
    }

    /// Rows between the positions this load keeps.
    pub(super) fn tile(&self) -> usize {
        self.snaps.table_ref().tile().max(1) as usize
    }

    /// The next row behind `pos` whose state the plan keeps: a prompt block must not end past it.
    // TODO(rusty-bends-overhaul): no row to keep lies strictly between `pos` and it.
    pub(super) fn next(&self, plan: &Plan, pos: usize) -> Option<usize> {
        direct_prefix::next_capture(plan, self.tile() as u64, pos as u64).map(|at| at as usize)
    }

    pub(super) fn stats(&self) -> Option<PrefixStats> {
        self.snaps.stats()
    }

    /// What parking did for the last request (`None`: this load parks nothing).
    pub(super) fn park_last(&self) -> Option<ParkReport> {
        self.snaps.park_last()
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
        reuse: impl Into<Reuse>,
    ) -> Result<(Plan, Option<Lane>)> {
        let lease = s.lease;
        self.open = true;
        let plan = self.snaps.begin(s.s, prompt, images, reuse, &|| lease.verify())?;
        if plan.resume_slot.is_none() {
            return Ok((plan, None));
        }
        let at = self.lane.ok_or("a kept position without its lane")?;
        let lane = recorded(&s.s.download_range(at, 0, RECORD as u64)?, &prompt[..plan.resume as usize], Lane::new(s))?;
        Ok((plan, Some(lane)))
    }

    /// How many of the `rows` rows the request goes on from lay in the caches before it.
    pub(super) fn in_place(&self, rows: u64) -> InPlace {
        self.snaps.in_place(rows)
    }

    /// A prompt block drained the rows from `from` to the lane's cursor: keep the state there if
    /// the plan asks for it and the block is `eligible` (`request::keeps_position`).
    pub(super) fn drained(&mut self, s: &mut Session<'_, '_>, plan: &Plan, from: usize, lane: &mut Lane, eligible: bool) -> Result<()> {
        let lease = s.lease;
        let keeps = eligible && direct_prefix::block_captures(plan, self.tile() as u64, from as u64, lane.pos as u64, true).0.is_some();
        if keeps {
            self.stamp(s, lane)?;
        }
        self.snaps.drained(s.s, plan, from as u64, lane.pos as u64, eligible, &|| lease.verify()).map(|_| ())
    }

    /// What stopping a cancelled prompt after `rows` drained rows will do at that boundary
    /// ([`PrefixCache::stop_plan`]).
    pub(super) fn stop_plan(&self, rows: usize) -> StopPlan {
        self.snaps.stop_plan(rows as u64)
    }

    /// Whether `plan` schedules a capture at `to` for the block `from..to`.
    pub(super) fn has_planned_capture(&self, plan: &Plan, from: usize, to: usize) -> bool {
        direct_prefix::block_captures(plan, self.tile() as u64, from as u64, to as u64, true).0.is_some()
    }

    /// The prompt pass was cancelled with the rows up to the lane's cursor drained; `consistent`:
    /// the device state is the one a cold read reaches there (the last block was eligible, or
    /// the pass has run no block).
    pub(super) fn stopped(&mut self, s: &mut Session<'_, '_>, prompt: &[i32], images: &[ImageId], lane: &mut Lane, consistent: bool) -> Result<()> {
        let lease = s.lease;
        let will_copy = consistent && self.stop_plan(lane.pos) == StopPlan::CopyNew;
        if will_copy {
            self.stamp(s, lane)?;
        }
        self.snaps.stopped(s.s, prompt, images, lane.pos as u64, will_copy, &|| lease.verify())?;
        self.open = false;
        Ok(())
    }

    /// The whole prompt ran; generation writes behind it only.
    pub(super) fn finished(&mut self, prompt: &[i32], images: &[ImageId]) {
        self.snaps.finished(prompt, images, prompt.len() as u64);
        self.open = false;
    }

    /// Rows of the request are not finite, or may not be: nothing on the card is gone on from.
    pub(super) fn spoiled(&mut self) {
        self.open = false;
        self.snaps.failed();
    }

    /// The request failed before it ended the table: its rows and slots may be partly written.
    /// (One that fails while it generates has written behind its prompt only.)
    pub(super) fn failed(&mut self) {
        if std::mem::take(&mut self.open) {
            self.snaps.failed();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_files::Contents;
    use crate::engine::qwen4::{
        direct::planner::RowsPlan,
        tests::spec_35b,
    };
    use g2cf_exec::arena::Arena;

    #[test]
    fn the_table_keeps_its_slots_on_a_grid_of_64_rows_at_most() {
        for (widths, tile) in [(&[][..], 8), (&[32], 32), (&[64], 64), (&[64, 32], 64), (&[64, 256, 32], 64), (&[64, 128], 64)] {
            assert_eq!(grid(widths.iter().copied(), false), tile);
            // with host memory: whole blocks of the V permutation, which every width fits too
            let saved = grid(widths.iter().copied(), true);
            assert!(saved == 128 && widths.iter().all(|&w| saved.is_multiple_of(w) || w.is_multiple_of(saved)));
            assert_eq!(table(widths, 3, 77).tile(), 128);
            assert!(widths.iter().all(|&w: &u64| tile.is_multiple_of(w) || w.is_multiple_of(tile)));
            let mut t = PrefixCache::new(tile, 3, 77, true, 0);
            let s = t.stats();
            assert_eq!((t.tile(), s.slots, s.slot_bytes, t.enabled()), (tile, 3, 77, true));
            let plan = t.plan(&vec![1; 1000], &[], true, false);
            assert!(!plan.captures.is_empty() && plan.captures.iter().all(|&(k, _)| k * tile < 1000), "{tile}");
        }
    }

    #[test]
    fn a_lane_comes_back_from_its_record_or_is_refused() {
        let json = crate::json::parse_json(r#"{"ple_layer_ids":[1],"vocab_size":1000,"eos_token_id":7}"#).unwrap();
        let cfg = crate::engine::qwen4_ple::PleConfig::from_text_config(&json).unwrap().unwrap();
        let prompt: Vec<i32> = (100..900).collect();
        let fresh = || Lane::with_limit(&cfg, 4096);
        for blocks in [1, 3, 12] {
            let mut lane = fresh();
            for b in prompt.chunks_exact(64).take(blocks) {
                lane.advance(b, 64).unwrap();
            }
            let back = recorded(&record(&lane), &prompt[..64 * blocks], fresh()).unwrap();
            let state = |l: &Lane| (l.limit, l.pos, l.odd, l.prev, l.slot, l.ctx.tokens().to_vec());
            assert_eq!(state(&back), state(&lane));
            // the control word on the card is another request's
            assert_eq!(back.device_rp_first, None);
            // a longer context takes it, a shorter one and another number of rows do not
            assert!(recorded(&record(&lane), &prompt[..64 * blocks], Lane::with_limit(&cfg, 8192)).is_ok());
            assert!(recorded(&record(&lane), &prompt[..64 * blocks], Lane::with_limit(&cfg, 32)).is_err());
            assert!(recorded(&record(&lane), &prompt[..64 * blocks + 1], fresh()).is_err());
        }
        // a tile wider than the ring, settled
        let mut lane = fresh();
        lane.advance(&prompt[..256], 256).unwrap();
        (lane.odd, lane.slot) = (false, 0);
        let (good, read) = (record(&lane), &prompt[..256]);
        assert_eq!(good.len(), RECORD);
        let back = recorded(&good, read, fresh()).unwrap();
        assert_eq!((back.pos, back.odd, back.prev, back.slot), (256, false, 256, 0));
        for (word, value) in [(0, 255), (1, 2), (2, 0), (2, 257), (3, 64), (4, 1), (15, 1u64)] {
            let mut bad = good.clone();
            bad[8 * word..][..8].copy_from_slice(&value.to_le_bytes());
            assert!(recorded(&bad, read, fresh()).is_err(), "{word} {value}");
        }
    }

    // A step may end an 8-row block, which does not settle its lane, on either side of the state pairs. The
    // record brings its side and slot back. (A position is saved of a settled lane only: [`Kept::stamp`].)
    #[test]
    fn a_lane_behind_an_unsettled_block_goes_through_its_record_whole() {
        let json = crate::json::parse_json(r#"{"ple_layer_ids":[1],"vocab_size":1000,"eos_token_id":7}"#).unwrap();
        let cfg = crate::engine::qwen4_ple::PleConfig::from_text_config(&json).unwrap().unwrap();
        let prompt: Vec<i32> = (100..900).collect();
        let fresh = || Lane::with_limit(&cfg, 4096);
        let mut sides = [0; 2];
        // committed tiles that settled, then blocks that did not commit up to the grid
        for (committed, narrow) in [(0, 8), (0, 16), (1, 8), (2, 24), (0, 40), (0, 1), (0, 3), (0, 12)] {
            for first in [0, 1] {
                if first == 1 && narrow < 5 {
                    continue;
                }
                let mut lane = fresh();
                for b in prompt.chunks_exact(64).take(committed) {
                    lane.advance(b, 64).unwrap();
                    (lane.odd, lane.slot) = (false, 0);
                }
                let mut rest = &prompt[64 * committed..64 * committed + 8 * narrow];
                if first == 1 {
                    lane.advance(&rest[..32], 32).unwrap();
                    (lane.odd, lane.slot) = (false, 0);
                    rest = &rest[32..];
                }
                for b in rest.chunks_exact(8) {
                    lane.advance(b, 8).unwrap();
                }
                assert!(!lane.settled());
                assert!(!lane.odd || !lane.pos.is_multiple_of(64));
                sides[usize::from(lane.odd)] += 1;
                let back = recorded(&record(&lane), &prompt[..lane.pos], fresh()).unwrap();
                assert_eq!((back.pos, back.odd, back.prev, back.slot), (lane.pos, lane.odd, 8, 7));
                assert_eq!(back.ctx.tokens(), lane.ctx.tokens());
                assert!(!back.settled(), "no wide tile starts from it");
                assert_eq!(back.device_rp_first, None, "the control word is sent again");
            }
        }
        assert!(sides[0] > 0 && sides[1] > 0, "{sides:?}");
    }

    // The rows of a file are K, V and the indexer's rows of every attention layer, and a file of
    // one context fits a load of another.
    #[test]
    fn a_saved_prompt_holds_every_append_only_cache_in_whole_chunks() {
        let spec = spec_35b();
        let mut layouts = Vec::new();
        for ctx in [4096, 32_768, 262_144] {
            let l = RowsPlan::build_ctx_capped(&spec, 8, ctx, 8).unwrap().layout;
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, l.bytes() + (257 << 20)).unwrap();
            let model = arena.persistent(l.bytes(), CACHE_LINE).unwrap();
            let place = arena.persistent(256 << 20, CACHE_LINE).unwrap();
            let r = rows(model, &l, ctx).unwrap();
            assert_eq!((r.caches.len(), r.chunks), (4 * 10, ctx / KV_CHUNK));
            // the caches fill the region between the weights and the state, but for its padding
            assert_eq!(r.caches.iter().map(|c| c.bytes().next_multiple_of(CACHE_LINE)).sum::<u64>(), l.kv);
            assert!(r.caches.iter().any(|c| c.address() == model.address() + l.weights));
            // a chunk of every layer is one transfer a kind, or two where the layers lie more than
            // 4 GiB apart
            let moves: Vec<_> = r.caches.iter().scan(0, |at, c| {
                let n = c.bytes() / r.chunks;
                let to = place.subspan(*at, n).unwrap();
                *at += n;
                Some((c.subspan(0, n).unwrap(), to))
            }).collect();
            assert_eq!(direct_prefix::transfers(&moves, [model, place]).unwrap().len(), if ctx > 100_000 { 8 } else { 4 });
            // a parking slot of one chunk: the rows of all caches, and the state
            let parked = Parked { slots: 2, rows: KV_CHUNK };
            assert_eq!(parked.bytes(&l, ctx, 128 * 9).unwrap(), 2 * (KV_CHUNK * 23_680 + 128 * 9));
            assert_eq!(Parked::default().bytes(&l, ctx, 128 * 9).unwrap(), 0);
            for tile in [64, 128] {
                assert_eq!(parked.plan(&r, tile, 128 * 9, 3).unwrap().unwrap().bytes(), parked.bytes(&l, ctx, 128 * 9).unwrap());
            }
            let ask = crate::prefix_park::Config { bytes: 1 << 30, rows: 1, copy: Default::default() };
            assert_eq!(Parked::grant(&ask, &l, ctx, [3, 1 << 28], 0, None).unwrap(), Parked { slots: 2, rows: KV_CHUNK });
            assert_eq!(Parked::grant(&ask, &l, ctx, [3, 1 << 28], 100, Some(200)).unwrap(), Parked::default());
            // host memory and files take the same caches, by rows
            let saved = saved_rows(model, &l, spec.n_kv_heads, ctx).unwrap();
            layouts.push(Contents { rows: saved.clone(), group: SAVED_GRID, state: vec![], drafter: vec![] }.layout());
            assert_eq!(saved.iter().map(|s| (s.caches.len(), s.heads, s.row_bytes)).collect::<Vec<_>>(), [(10, 2, 512), (10, 2, 512), (10, 1, 256), (10, 1, 64)]);
            let mut all: Vec<Span> = saved.iter().flat_map(|s| s.caches.clone()).collect();
            all.sort_by_key(|c| c.address());
            let mut mine = r.caches.clone();
            mine.sort_by_key(|c| c.address());
            assert_eq!(all, mine);
            for s in &saved {
                assert!(s.caches.iter().all(|c| c.bytes() == ctx * s.heads * s.row_bytes));
                s.layout(grid([8].into_iter(), true)).unwrap();
            }
        }
        assert!(layouts.iter().all(|l| *l == layouts[0]), "{layouts:?}");
    }

    #[test]
    fn the_key_of_a_saved_prompt_names_each_prompt_width() {
        assert_eq!(tiles([(1, false), (8, false), (32, true), (64, true)].into_iter(), 0), "64 rows with state commit, 32 rows with state commit, 8 rows");
        assert_eq!(tiles([(8, false), (64, false)].into_iter(), 0), "64 rows, 8 rows");
        assert_eq!(tiles([(8, false), (64, true), (256, true)].into_iter(), 0), "256 rows with state commit, 64 rows with state commit, 8 rows");
    }

    /// A load without the workspace for the common order adds every row in the other one, so a prompt that
    /// it saved is no prompt of a usual load, nor the other way round.
    #[test]
    fn the_key_of_a_saved_prompt_names_where_the_gather_begins() {
        let key = |at| tiles([(8, false), (64, true), (512, true)].into_iter(), at);
        assert_ne!(key(0), key(16_384));
    }

    // A kept position holds what the next step of a settled lane reads of the recurrent state, the step
    // inputs before the gathers, the token lines and the drafter's state; the weights, the K/V and indexer
    // rows, the rings and checkpoints behind the state and the gathers stay out.
    #[test]
    fn a_kept_position_holds_what_the_next_step_reads_past_the_rows() {
        let spec = spec_35b();
        // (context, widest prompt block): 4,096 positions run 64-row blocks, longer ones 8
        for (ctx, widest) in [(4096, RING), (262_144, 8)] {
            let plan = RowsPlan::build_ctx_capped(&spec, 8, ctx, widest).unwrap();
            let l = &plan.layout;
            let ids = line_bytes(RING);
            let draft = [13_107_968, 19_961_856, 1_310_720];
            assert_eq!(l.recurrent, 701_595_776);
            let recurrence: u64 = l.committed_state(false, 0).iter().map(|s| s.1).sum();
            assert!(recurrence > 0 && recurrence * 9 < l.recurrent, "{recurrence}");
            let state = recurrence + 497_792 + RECORD as u64;
            let bytes = slot_bytes(l, ids, draft.iter().sum()).unwrap();
            assert_eq!(bytes, state + ids + draft.iter().sum::<u64>());
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, l.bytes() + plan.scratch_bytes + (64 << 20)).unwrap();
            let model = arena.persistent(l.bytes(), CACHE_LINE).unwrap();
            let lines = arena.persistent(ids, CACHE_LINE).unwrap();
            let lane = arena.persistent(RECORD as u64, CACHE_LINE).unwrap();
            let drafter = draft.map(|n| arena.persistent(n, CACHE_LINE).unwrap());
            let spans = live(model, lines, l, &drafter, lane).unwrap();
            assert_eq!(direct_prefix::slot_bytes(&spans), bytes);
            let (target, others) = spans.split_at(spans.len() - 5);
            assert_eq!(others, &[[lines].as_slice(), &drafter, &[lane]].concat()[..]);
            let past = model.subspan(l.weights + l.kv, l.gather_offset - l.weights - l.kv).unwrap();
            let inside = |s: &Span| s.address() >= past.address() && s.address() + s.bytes() <= past.address() + past.bytes();
            assert!(target.iter().all(inside));
            assert!(target.iter().enumerate().all(|(i, a)| target[..i].iter().all(|b| !a.overlaps(*b))));
            // what a step of either kind reads at slot 0 of side 0, layer by layer
            let scratch = arena.persistent(plan.scratch_bytes, CACHE_LINE).unwrap();
            let step = plan.bind(model, scratch).unwrap();
            let mut read = 0;
            for layer in 0..40 {
                for (name, parts) in [("cs_in", RING), ("ps_in", RING), ("gs", 2)] {
                    let Ok(all) = step.tensor(&format!("L{layer}_{name}"), false) else { continue };
                    let first = all.subspan(0, all.bytes() / parts).unwrap();
                    assert!(target.contains(&first), "L{layer}_{name}");
                    read += 1;
                }
            }
            // (the last one is the step inputs)
            assert_eq!(read + 1, target.len());
        }
        // At 1,048,576 positions, where the rest of the plan nearly fills the card, the
        // count gives way to the context with the sizes the plan gives a position.
        let ctx = 1 << 20;
        let l = RowsPlan::build_ctx_capped(&spec, 8, ctx, 8).unwrap().layout;
        let draft = 13_107_968 + 19_961_856 + 1_310_720;
        let each = slot_bytes(&l, line_bytes(RING), draft).unwrap();
        let rest = l.bytes() + draft;
        let usable = rest + each * 5 / 2;
        let plan = |n: u64| Ok(rest + n * each);
        assert_eq!(direct_prefix::fit_kept("test", 8, || Some(usable), plan).unwrap(), 2);
        assert!(plan(8).unwrap() > usable && plan(2).unwrap() <= usable);
        // a layout without rows or state past them has no kept position
        let plan = RowsPlan::build_ctx_capped(&spec, 8, 4096, RING).unwrap();
        let mut l = plan.layout.clone();
        l.gather_offset = l.weights + l.kv;
        assert!(slot_bytes(&l, 128, 0).is_err());
        let mut l = plan.layout.clone();
        l.kv = 0;
        assert!(slot_bytes(&l, 128, 0).is_err());
        let mut l = plan.layout.clone();
        l.recurrent = 0;
        assert!(slot_bytes(&l, 128, 0).is_err());
        assert!(slot_bytes(&plan.layout, 0, 0).is_err());
    }
}
