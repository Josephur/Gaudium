//! Prompt reuse of the one-row decode loop. The slots, their copies and the common planner are
//! shared ([`Snapshots`]); this file says which state of the model they hold.
//! Only a drained prompt creates readable slots. Generation never writes them.
//!
//! A kept position holds the whole prompt state: the K/V and indexer rows of the one 4,096-row
//! chunk and the recurrent pairs after them. This loop parks nothing.
use super::*;
use crate::engine::direct_prefix::{Linear, Snapshots, MAX_SLOTS};
use crate::engine::shared::prefix_cache::{Plan, PrefixCache, PrefixStats};
use g2cf_exec::arena::{Span, CACHE_LINE};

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
        if count > MAX_SLOTS {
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

    fn live(self, model: Span, weights: u64) -> Result<Span> {
        Ok(model.subspan(weights, self.bytes)?)
    }

    pub fn prepare(
        self,
        session: &mut DagSession,
        model: ResidentBuffer,
        weights: u64,
        lease: &Lease,
    ) -> Result<Cache> {
        if self.count == 0 {
            return Ok(Cache(Snapshots::off()));
        }
        let table = PrefixCache::single_row(self.count, self.bytes);
        let live = self.live(model.span(), weights)?;
        let guard = || lease.before_program();
        Ok(Cache(Snapshots::prepare(session, table, &Linear(&[live]), &guard)?))
    }
}

pub(super) struct Cache(Snapshots);

impl Cache {
    pub fn stats(&self) -> Option<PrefixStats> {
        self.0.stats()
    }

    pub fn verify(&self, session: &mut DagSession) -> Result<()> {
        self.0.verify(session)
    }

    // TODO(rusty-bends-overhaul): Only an exact strict prefix is reusable.
    // Cursor parity follows the absolute position and PLE replays the same
    // prompt IDs. A mismatched suffix must re-enter through a real input row.
    pub fn begin(&mut self, session: &mut DagSession, r: &Request, lease: &Lease) -> Result<Plan> {
        self.0.begin(session, &r.prompt, &[], r.params.reuse(), &|| lease.verify())
    }

    pub fn capture(&mut self, session: &mut DagSession, plan: &Plan, rows: u64, lease: &Lease) -> Result<()> {
        self.0.capture(session, plan, rows, &|| lease.verify())
    }

    // TODO(rusty-bends-overhaul): A skipped step, error or cancellation can
    // leave partially overwritten slots. Publish only after successful drain.
    pub fn end(&mut self, prompt: &[i32], result: &Result<GenReport>) {
        match result {
            Ok(r) if !r.stopped_by_cancel => {
                self.0.finished(prompt, &[], (prompt.len() + r.generated_tokens.len()) as u64)
            }
            _ => self.0.failed(),
        }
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
        let expected = 96_993_280 + 2 * (30 * 98_304 + 294_912) + 30 * (4_194_304 + 2_097_152 + 3_145_728);
        assert_eq!(layout.bytes, expected);
        assert_eq!(layout.total, 16 * expected);
        let size = plan.storage.bytes();
        let weights = plan.storage.weights;
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, size).unwrap();
        let model = arena.persistent(size, CACHE_LINE).unwrap();
        let live = layout.live(model, weights).unwrap();
        assert_eq!(live.address(), model.address() + weights);
        assert_eq!(live.bytes(), expected);
        assert!(live.bytes() < size - weights - plan.storage.step_io);
        assert!(layout.live(model, size).is_err());
        assert_eq!(Layout::new(&plan, 0).unwrap().total, 0);
        assert!(Layout::new(&plan, 17).is_err());
        assert!(Layout::new(&plan, u64::MAX).is_err());
    }

    #[test]
    fn single_row_reuse_is_strict_and_publishes_only_after_success() {
        for len in [1, 2, 3, 9, 31, 128, 4095] {
            let prompt = (0..len).collect::<Vec<i32>>();
            let mut cache = Cache(Snapshots::of_table(PrefixCache::single_row(8, 128)));
            let first = cache.0.table().plan(&prompt, &[], true, false);
            assert_eq!(first.resume, 0);
            assert!(first
                .captures
                .iter()
                .all(|&(pos, index)| pos > 0 && pos < len as u64 && index < 8));
            let ok = Ok(GenReport::default());
            cache.end(&prompt, &ok);
            assert_eq!(
                cache.0.table().peek(&prompt, &[], true, false).resume,
                len as u64 - 1
            );
            assert_eq!(cache.0.table().peek(&prompt, &[], false, false).resume, 0);
            let mut fork = prompt.clone();
            fork[len as usize / 2] = 10000;
            assert!(cache.0.table().peek(&fork, &[], true, false).resume <= (len / 2) as u64);
            cache.0.table().plan(&prompt, &[], true, false);
            cache.end(
                &prompt,
                &Ok(GenReport {
                    stopped_by_cancel: true,
                    ..Default::default()
                }),
            );
            assert_eq!(cache.0.table().stats().held_positions, 0);
            cache.0.table().plan(&prompt, &[], true, false);
            cache.end(&prompt, &Err("rejected".into()));
            assert_eq!(cache.0.table().stats().held_positions, 0);
        }
    }
}
