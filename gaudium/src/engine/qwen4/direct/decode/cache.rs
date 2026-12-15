//! Owner-local T=1 snapshots. The common prefix planner owns the replacement
//! policy. The device owns private copies of KV, indexer and recurrent state.
//! Only a drained prompt creates readable slots. Generation never writes them.
use super::*;
use crate::engine::qwen3::prefix_cache::{Plan, PrefixCache, PrefixStats};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::PreparedDag,
    tpc::Element,
};

pub(super) type Stats = Arc<Mutex<Option<PrefixStats>>>;

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Layout {
    count: u64,
    bytes: u64,
    pub total: u64,
}

impl Layout {
    // TODO(rusty-bends-overhaul): Each slot covers the identical live interval
    // and is a disjoint checked eDMA destination in the owner's HBM budget.
    pub fn new(plan: &DecodePlan, count: u64) -> Result<Self> {
        if count == 0 {
            return Ok(Self::default());
        }
        if count > 16 {
            return Err("--q4-direct accepts --prefix-cache 0..16".into());
        }
        let bytes = plan.storage.prefix_bytes()?;
        if bytes == 0 || bytes > u64::from(u32::MAX) || !bytes.is_multiple_of(CACHE_LINE) {
            return Err("invalid Direct prefix extent".into());
        }
        let total = bytes.checked_mul(count).ok_or("prefix budget overflow")?;
        Ok(Self {
            count,
            bytes,
            total,
        })
    }

    fn spans(self, model: Span, weights: u64, pool: Span) -> Result<(Span, Vec<Span>)> {
        let live = model.subspan(weights, self.bytes)?;
        if pool.bytes() != self.total
            || pool.overlaps(model)
            || !live.address().is_multiple_of(CACHE_LINE)
            || !pool.address().is_multiple_of(CACHE_LINE)
        {
            return Err("invalid Direct prefix allocation".into());
        }
        let slots = (0..self.count)
            .map(|n| {
                let start = n.checked_mul(self.bytes).ok_or("slot offset overflow")?;
                Ok(pool.subspan(start, self.bytes)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((live, slots))
    }

    pub fn prepare(
        self,
        session: &mut DagSession,
        model: ResidentBuffer,
        weights: u64,
        lease: &Lease,
    ) -> Result<Cache> {
        let mut slots = Vec::new();
        if self.count > 0 {
            lease.verify()?;
            let pool = session.alloc_hbm(self.total)?;
            let (live, copies) = self.spans(model.span(), weights, pool.span())?;
            for dst in copies {
                lease.verify()?;
                slots.push(Slot {
                    save: transfer(session, live, dst)?,
                    restore: transfer(session, dst, live)?,
                });
            }
        }
        Ok(Cache {
            table: PrefixCache::single_row(self.count, self.bytes),
            slots,
        })
    }
}

fn transfer(session: &mut DagSession, src: Span, dst: Span) -> Result<PreparedDag> {
    if src.bytes() != dst.bytes() {
        return Err("partial Direct prefix copy".into());
    }
    // Byte copy. Both endpoints contain BF16 and FP32, with no conversion.
    let copy = EdmaTransfer::linear(src, dst, src.bytes().try_into()?, Element::U32)?;
    let program = session.prepare_edma_pipeline_host_clear(|_| {
        Ok(vec![Node {
            op: Operation::Edma(copy),
            after: vec![],
        }])
    })?;
    if program.uses_compact_mme() || program.edma_workers() == 0 || program.increments() == 0 {
        return Err("invalid Direct prefix transfer".into());
    }
    session.verify_program(&program)?;
    Ok(program)
}

struct Slot {
    save: PreparedDag,
    restore: PreparedDag,
}

pub(super) struct Cache {
    table: PrefixCache,
    slots: Vec<Slot>,
}

impl Cache {
    pub fn stats(&self) -> Option<PrefixStats> {
        self.table.enabled().then(|| self.table.stats())
    }

    pub fn verify(&self, session: &mut DagSession) -> Result<()> {
        for slot in &self.slots {
            session.verify_program(&slot.save)?;
            session.verify_program(&slot.restore)?;
        }
        Ok(())
    }

    fn copy(
        &self,
        session: &mut DagSession,
        index: usize,
        save: bool,
        lease: &Lease,
    ) -> Result<()> {
        let slot = self.slots.get(index).ok_or("invalid Direct prefix slot")?;
        let program = if save { &slot.save } else { &slot.restore };
        lease.verify()?;
        let r = session.run(program)?;
        if r.mme_patched != 0 || r.mme_skipped != 0 || r.mme_passthrough != 0 {
            return Err("unexpected matrix work during Direct prefix copy".into());
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): Only an exact strict prefix is reusable.
    // Cursor parity follows the absolute position and PLE replays the same
    // prompt IDs. A mismatched suffix must re-enter through a real input row.
    pub fn begin(&mut self, session: &mut DagSession, r: &Request, lease: &Lease) -> Result<Plan> {
        if self.slots.is_empty() {
            return Ok(Plan::default());
        }
        let plan = self
            .table
            .plan(&r.prompt, &[], r.params.cache_prompt, false);
        if plan.resume >= r.prompt.len() as u64
            || (plan.resume > 0) != plan.resume_slot.is_some()
            || plan.resume > 0 && (!r.params.cache_prompt || plan.resume >= plan.lcp)
        {
            return Err("invalid Direct prefix match".into());
        }
        if let Some(index) = plan.resume_slot {
            self.copy(session, index, false, lease)?;
        }
        Ok(plan)
    }

    pub fn capture(
        &self,
        session: &mut DagSession,
        plan: &Plan,
        rows: u64,
        lease: &Lease,
    ) -> Result<()> {
        if let Some(index) = plan.capture_at(rows) {
            self.copy(session, index, true, lease)?;
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): A skipped step, error or cancellation can
    // leave partially overwritten slots. Publish only after successful drain.
    pub fn end(&mut self, prompt: &[i32], result: &Result<GenReport>) {
        if !self.table.enabled() {
            return;
        }
        if let Ok(report) = result {
            if !report.stopped_by_cancel {
                let rows = prompt.len() as u64;
                self.table.tiles_done(prompt, &[], rows);
                self.table.prefill_end(prompt, &[], rows);
                self.table
                    .request_end(true, rows + report.generated_tokens.len() as u64);
                return;
            }
        }
        self.table.request_end(false, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> DecodePlan {
        DecodePlan::token(&crate::engine::qwen4::tests::spec_35b())
            .unwrap()
            .0
    }

    #[test]
    fn snapshots_exclude_weights_scratch_and_transient_checkpoints() {
        let plan = plan();
        let layout = Layout::new(&plan, 16).unwrap();
        let expected = 96_993_280 + 2 * (30 * (2_097_152 + 98_304) + 294_912);
        assert_eq!(layout.bytes, expected);
        assert_eq!(layout.total, 16 * expected);
        let size = plan.storage.bytes();
        let weights = plan.storage.weights;
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, size + layout.total).unwrap();
        let model = arena.persistent(size, CACHE_LINE).unwrap();
        let pool = arena.persistent(layout.total, CACHE_LINE).unwrap();
        let (live, copies) = layout.spans(model, weights, pool).unwrap();
        assert_eq!(live.address(), model.address() + weights);
        assert_eq!(live.bytes(), expected);
        assert!(live.bytes() < size - weights - plan.storage.step_io);
        assert_eq!(copies.len(), 16);
        for (i, &copy) in copies.iter().enumerate() {
            assert!(pool.contains(copy));
            assert_eq!(copy.bytes(), expected);
            assert!(!copy.overlaps(model));
            assert!(copies[..i].iter().all(|s| !copy.overlaps(*s)));
            for (a, b) in [(copy, live), (live, copy)] {
                EdmaTransfer::linear(a, b, expected as u32, Element::U32).unwrap();
            }
        }
        assert!(layout
            .spans(model, weights, pool.subspan(0, expected).unwrap())
            .is_err());
        assert!(layout
            .spans(model, weights, model.subspan(0, layout.total).unwrap())
            .is_err());
        assert!(layout.spans(model, weights + 1, pool).is_err());
        assert_eq!(Layout::new(&plan, 0).unwrap().total, 0);
        assert!(Layout::new(&plan, 17).is_err());
        assert!(Layout::new(&plan, u64::MAX).is_err());
    }

    #[test]
    fn single_row_reuse_is_strict_and_publishes_only_after_success() {
        for len in [1, 2, 3, 9, 31, 128, 4095] {
            let prompt = (0..len).collect::<Vec<i32>>();
            let mut cache = Cache {
                table: PrefixCache::single_row(8, 128),
                slots: vec![],
            };
            let first = cache.table.plan(&prompt, &[], true, false);
            assert_eq!(first.resume, 0);
            assert!(first
                .captures
                .iter()
                .all(|&(pos, index)| pos > 0 && pos < len as u64 && index < 8));
            let ok = Ok(GenReport::default());
            cache.end(&prompt, &ok);
            assert_eq!(
                cache.table.peek(&prompt, &[], true, false).resume,
                len as u64 - 1
            );
            assert_eq!(cache.table.peek(&prompt, &[], false, false).resume, 0);
            let mut fork = prompt.clone();
            fork[len as usize / 2] = 10000;
            assert!(cache.table.peek(&fork, &[], true, false).resume <= (len / 2) as u64);
            cache.table.plan(&prompt, &[], true, false);
            cache.end(
                &prompt,
                &Ok(GenReport {
                    stopped_by_cancel: true,
                    ..Default::default()
                }),
            );
            assert_eq!(cache.table.stats().held_positions, 0);
            cache.table.plan(&prompt, &[], true, false);
            cache.end(&prompt, &Err("rejected".into()));
            assert_eq!(cache.table.stats().held_positions, 0);
        }
    }
}
