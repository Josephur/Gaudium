//! Prompt reuse of the Direct engines: device copies of the state later rows overwrite (attention
//! rings, recurrent state), and the shared table of which prompt position each copy belongs to
//! ([`PrefixCache`]).
//!
//! An engine names its live state as a few disjoint spans. A slot holds one copy of all of them,
//! written behind a drained prompt tile and read before the first tile of a request that starts
//! like the held prompt. Rows an engine only ever appends (full-attention K/V) need no copy: a
//! kept position is never behind the held prompt's end, and generation writes past that end.
use super::qwen3::prefix_cache::{ImageId, Plan, PrefixCache, PrefixStats};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag},
    tpc::Element,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Asked before every use of the card.
type Guard<'a> = &'a dyn Fn() -> std::result::Result<(), String>;

/// Most positions an engine keeps.
pub(crate) const MAX_SLOTS: u64 = 16;

struct Slot {
    save: PreparedDag,
    restore: PreparedDag,
}

pub(super) struct Snapshots {
    table: PrefixCache,
    slots: Vec<Slot>,
}

/// Bytes of one copy of `live`.
pub(super) fn slot_bytes(live: &[Span]) -> u64 {
    live.iter().map(|s| s.bytes()).sum()
}

// TODO(rusty-bends-overhaul): the slots are disjoint parts of the pool, no slot overlaps the
// live state, and a slot's pieces cover the live spans once, in order.
fn pieces(live: &[Span], pool: Span, count: u64) -> Result<Vec<Vec<[Span; 2]>>> {
    let bytes = slot_bytes(live);
    let aligned = |s: Span| s.address().is_multiple_of(CACHE_LINE) && s.bytes().is_multiple_of(CACHE_LINE);
    if bytes == 0
        || bytes.checked_mul(count) != Some(pool.bytes())
        || !aligned(pool)
        || live.iter().any(|&s| s.bytes() == 0 || !aligned(s) || s.overlaps(pool))
    {
        return Err("invalid Direct prefix allocation".into());
    }
    (0..count)
        .map(|n| {
            let mut at = n * bytes;
            live.iter()
                .map(|&from| {
                    let to = pool.subspan(at, from.bytes())?;
                    at += from.bytes();
                    Ok([from, to])
                })
                .collect()
        })
        .collect()
}

fn copy(session: &mut DagSession, pieces: &[[Span; 2]], save: bool) -> Result<PreparedDag> {
    let nodes = pieces
        .iter()
        .map(|&[live, kept]| {
            let (from, to) = if save { (live, kept) } else { (kept, live) };
            // A copy of bytes: the state may mix formats.
            let op = EdmaTransfer::linear(from, to, u32::try_from(from.bytes())?, Element::U32)?;
            Ok(Node { op: Operation::Edma(op), after: vec![] })
        })
        .collect::<Result<Vec<_>>>()?;
    let program = session.prepare_edma_pipeline_host_clear(|_| Ok(nodes))?;
    if program.uses_compact_mme() || program.edma_workers() == 0 || program.increments() == 0 {
        return Err("invalid Direct prefix transfer".into());
    }
    session.verify_program(&program)?;
    Ok(program)
}

impl Snapshots {
    /// No reuse.
    pub(super) fn off() -> Self {
        Self { table: PrefixCache::off(), slots: Vec::new() }
    }

    #[cfg(test)]
    pub(super) fn of_table(table: PrefixCache) -> Self {
        Self { table, slots: Vec::new() }
    }

    #[cfg(test)]
    pub(super) fn table(&mut self) -> &mut PrefixCache {
        &mut self.table
    }

    /// Allocate a slot for each position `table` keeps, and prepare its copies of `live`.
    pub(super) fn prepare(session: &mut DagSession, table: PrefixCache, live: &[Span], guard: Guard) -> Result<Self> {
        let count = table.slot_count();
        if count == 0 {
            return Ok(Self::off());
        }
        guard()?;
        let pool = session.alloc_hbm(slot_bytes(live) * count)?;
        let mut slots = Vec::with_capacity(count as usize);
        for pieces in pieces(live, pool.span(), count)? {
            guard()?;
            slots.push(Slot { save: copy(session, &pieces, true)?, restore: copy(session, &pieces, false)? });
        }
        Ok(Self { table, slots })
    }

    pub(super) fn stats(&self) -> Option<PrefixStats> {
        self.table.enabled().then(|| self.table.stats())
    }

    pub(super) fn verify(&self, session: &mut DagSession) -> Result<()> {
        for slot in &self.slots {
            session.verify_program(&slot.save)?;
            session.verify_program(&slot.restore)?;
        }
        Ok(())
    }

    fn run(&self, session: &mut DagSession, index: usize, save: bool, guard: Guard) -> Result<()> {
        let slot = self.slots.get(index).ok_or("invalid Direct prefix slot")?;
        guard()?;
        let r = session.run(if save { &slot.save } else { &slot.restore })?;
        if r.mme_patched != 0 || r.mme_skipped != 0 || r.mme_passthrough != 0 {
            return Err("unexpected matrix work during Direct prefix copy".into());
        }
        Ok(())
    }

    /// Plan a request and bring the state of its resume position back.
    // TODO(rusty-bends-overhaul): only an exact strict prefix is reused, and at least one row of
    // the prompt runs again: the first pick needs its readout.
    pub(super) fn begin(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        guard: Guard,
    ) -> Result<Plan> {
        if self.slots.is_empty() {
            return Ok(Plan::default());
        }
        let plan = self.table.plan(prompt, images, wanted, false);
        if plan.resume >= prompt.len() as u64
            || (plan.resume > 0) != plan.resume_slot.is_some()
            || plan.resume > 0 && (!wanted || plan.resume >= plan.lcp)
        {
            return Err("invalid Direct prefix match".into());
        }
        if let Some(index) = plan.resume_slot {
            self.run(session, index, false, guard)?;
        }
        Ok(plan)
    }

    /// The prompt is drained up to `rows`: keep the state there if the plan asks for it.
    pub(super) fn capture(&self, session: &mut DagSession, plan: &Plan, rows: u64, guard: Guard) -> Result<()> {
        let tile = self.table.tile().max(1);
        match plan.capture_at(rows / tile).filter(|_| rows.is_multiple_of(tile)) {
            Some(index) => self.run(session, index, true, guard),
            None => Ok(()),
        }
    }

    /// A cancelled prompt pass, drained after `rows` rows: keep them, and the state behind them,
    /// for the request that asks again. The live state must still be the one at `rows`.
    // TODO(rusty-bends-overhaul): a slot becomes readable only behind its finished copy.
    pub(super) fn stopped(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        rows: u64,
        guard: Guard,
    ) -> Result<()> {
        let tiles = rows / self.table.tile().max(1);
        self.table.tiles_done(prompt, images, tiles);
        self.table.prefill_end(prompt, images, rows);
        if let Some(index) = self.table.keep_stop(prompt, images) {
            self.run(session, index, true, guard)?;
            self.table.tiles_done(prompt, images, tiles);
        }
        self.table.request_end(true, rows);
        Ok(())
    }

    /// The request ran its whole prompt and wrote no row at or past `written`.
    pub(super) fn finished(&mut self, prompt: &[i32], images: &[ImageId], written: u64) {
        if self.table.enabled() {
            let rows = prompt.len() as u64;
            self.table.tiles_done(prompt, images, rows / self.table.tile());
            self.table.prefill_end(prompt, images, rows);
            self.table.request_end(true, written);
        }
    }

    /// The request failed: its rows and slots may be partly written.
    pub(super) fn failed(&mut self) {
        self.table.request_end(false, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    #[test]
    fn slots_are_disjoint_copies_of_every_live_span() {
        let (a, b) = (4096, 128 * 7);
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 20).unwrap();
        let live = [arena.persistent(a, CACHE_LINE).unwrap(), arena.persistent(b, CACHE_LINE).unwrap()];
        let pool = arena.persistent(3 * (a + b), CACHE_LINE).unwrap();
        let slots = pieces(&live, pool, 3).unwrap();
        let mut end = pool.address();
        for slot in &slots {
            assert_eq!(slot.len(), live.len());
            for (&[from, to], &want) in slot.iter().zip(&live) {
                assert_eq!((from.address(), from.bytes()), (want.address(), want.bytes()));
                assert_eq!((to.address(), to.bytes()), (end, from.bytes()));
                end += to.bytes();
            }
        }
        assert_eq!(end, pool.address() + pool.bytes());
        assert!(pieces(&live, pool, 2).is_err());
        assert!(pieces(&[], pool, 3).is_err());
        assert!(pieces(&[live[0], pool.subspan(0, b).unwrap()], pool, 3).is_err());
    }
}
