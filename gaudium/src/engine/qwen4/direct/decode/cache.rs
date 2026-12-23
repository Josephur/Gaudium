//! Prompt reuse of the T=1 decode loop. The slots, their copies, the common planner and prefix
//! parking are shared ([`Snapshots`]); this file says which state of the model they hold.
//! Only a drained prompt creates readable slots. Generation never writes them.
//!
//! A kept position holds the whole prompt state: the K/V and indexer rows of the one 4,096-row
//! chunk and the recurrent pairs after them. A parked prompt (`--prefix-park-gb`) takes the
//! same bytes in the tier's two parts: the rows, as one cache of one chunk, and the recurrent
//! pairs as its state. Parking and restoring go through a kept position, so the rows a parked
//! prompt holds are the ones its kept position held, not rows a later generation wrote.
use super::*;
use crate::engine::{
    direct_prefix::{park_from, Linear, Rows, Snapshots, MAX_SLOTS},
    qwen3::{
        park_tier::{ParkPlan, ParkReport},
        prefix_cache::{Plan, PrefixCache, PrefixStats},
    },
};
use g2cf_exec::arena::{Span, CACHE_LINE};

/// Rows of a prompt tile of the one-row table (`PrefixCache::single_row`).
const TILE: u64 = 1;
/// Where the spans of a plan made before the card is opened lie.
const PLAN_BASE: u64 = 0x1001_6000_0000_0000;

pub(super) type Stats = Arc<Mutex<Option<PrefixStats>>>;

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Layout {
    count: u64,
    bytes: u64,
    /// The K/V and indexer rows at the start of a kept state.
    kv: u64,
    park: Option<ParkPlan>,
    /// The kept positions and the parking arena.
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
        let kv = plan.storage.kv;
        if kv == 0 || kv >= bytes || !kv.is_multiple_of(CACHE_LINE) {
            return Err("invalid Direct K/V extent".into());
        }
        Ok(Self {
            count,
            bytes,
            kv,
            park: None,
            total,
        })
    }

    /// This layout with prefix parking on an arena of `park` beside the kept positions.
    // TODO(rusty-bends-overhaul): a parking slot holds the rows and the recurrent state of one
    // kept position, both arenas are billed once, and a load that keeps no position parks
    // nothing.
    pub fn with_park(mut self, park: Option<ParkPlan>) -> Result<Self> {
        let Some(p) = park else {
            return Ok(self);
        };
        if self.count == 0
            || p.slots == 0
            || p.tile != TILE
            || p.runs != 1
            || p.ring_bytes != 0
            || p.state_bytes != self.bytes - self.kv
            || p.slot_rows() != KV_CHUNK
            || p.slot_bytes != self.bytes
        {
            return Err("the parking plan is not this Direct load's".into());
        }
        self.total = self.total.checked_add(p.bytes()).ok_or("prefix budget overflow")?;
        self.park = Some(p);
        Ok(self)
    }

    /// Bytes of the kept positions.
    pub fn kept(self) -> u64 {
        self.count * self.bytes
    }

    /// Bytes of the parking arena.
    pub fn parked(self) -> u64 {
        self.park.map_or(0, |p| p.bytes())
    }

    /// The prompt state of a model at `model` as the parking tier copies it: the K/V and
    /// indexer rows, one cache of one chunk, and the recurrent pairs after them.
    fn parts(self, model: Span, weights: u64) -> Result<(Rows, Span)> {
        let live = self.live(model, weights)?;
        let rows = Rows {
            caches: vec![live.subspan(0, self.kv)?],
            chunks: 1,
            chunk_rows: KV_CHUNK,
            compact: None,
        };
        Ok((rows, live.subspan(self.kv, self.bytes - self.kv)?))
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
        let kept = Snapshots::prepare(session, table, &Linear(&[live]), &guard)?;
        Ok(Cache(match self.park {
            None => kept,
            Some(plan) => {
                let (rows, state) = self.parts(model.span(), weights)?;
                kept.with_parking(session, rows, &Linear(&[state]), plan, &guard)?
            }
        }))
    }
}

/// Prefix parking of a load of `plan` that keeps `slots` positions: `(parking slots, rows per
/// slot)` a worker was `told`, or what `ask` (`--prefix-park-gb`) gets beside `base` bytes of
/// the rest of the plan in `usable` HBM (`None`: what is asked).
pub(super) fn park(
    plan: &DecodePlan,
    slots: u64,
    told: Option<(u64, u64)>,
    ask: Option<&crate::prefix_park::Config>,
    base: u64,
    usable: Option<u64>,
) -> Result<Option<ParkPlan>> {
    let layout = Layout::new(plan, slots)?;
    let model = Arena::hbm(PLAN_BASE, plan.storage.bytes())?.backing();
    let (rows, state) = layout.parts(model, plan.storage.weights)?;
    park_from("Qwen4 Direct", told, ask, &rows, TILE, state.bytes(), slots, base, usable)
}

pub(super) struct Cache(Snapshots);

impl Cache {
    pub fn stats(&self) -> Option<PrefixStats> {
        self.0.stats()
    }

    /// What parking did for the last request (`None`: this load parks nothing).
    pub fn park_last(&self) -> Option<ParkReport> {
        self.0.park_last()
    }

    pub fn verify(&self, session: &mut DagSession) -> Result<()> {
        self.0.verify(session)
    }

    // TODO(rusty-bends-overhaul): Only an exact strict prefix is reusable.
    // Cursor parity follows the absolute position and PLE replays the same
    // prompt IDs. A mismatched suffix must re-enter through a real input row.
    pub fn begin(&mut self, session: &mut DagSession, r: &Request, lease: &Lease) -> Result<Plan> {
        self.0.begin(session, &r.prompt, &[], r.params.cache_prompt, &|| lease.verify())
    }

    pub fn capture(&self, session: &mut DagSession, plan: &Plan, rows: u64, lease: &Lease) -> Result<()> {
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
        let expected = 96_993_280 + 2 * (30 * (2_097_152 + 98_304) + 294_912);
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

    // A parking slot is the bytes of one kept position, split into the rows and the recurrent
    // pairs after them; a plan of another load, or parking without a kept position, is refused.
    #[test]
    fn parking_splits_a_kept_state_into_rows_and_recurrent_pairs() {
        let plan = plan();
        let layout = Layout::new(&plan, 2).unwrap();
        let ask = crate::prefix_park::Config { bytes: 1 << 30, rows: 4096, copy: Default::default() };
        let park = park(&plan, 2, None, Some(&ask), 0, None).unwrap().unwrap();
        let with = layout.with_park(Some(park)).unwrap();
        assert_eq!((with.kept(), with.parked()), (layout.total, park.bytes()));
        assert_eq!(with.total, layout.total + park.bytes());
        assert_eq!(layout.with_park(None).unwrap().total, layout.total);
        let size = plan.storage.bytes();
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, size).unwrap();
        let model = arena.persistent(size, CACHE_LINE).unwrap();
        let (rows, state) = with.parts(model, plan.storage.weights).unwrap();
        let live = with.live(model, plan.storage.weights).unwrap();
        assert_eq!(rows.caches, vec![live.subspan(0, 96_993_280).unwrap()]);
        assert_eq!(rows.chunk_bytes().unwrap(), (96_993_280, 23_680));
        assert_eq!((state.address(), state.address() + state.bytes()), (rows.caches[0].address() + 96_993_280, live.address() + live.bytes()));
        assert_eq!(state.bytes(), park.state_bytes);
        assert!(Layout::new(&plan, 0).unwrap().with_park(Some(park)).is_err());
        for bad in [
            ParkPlan { state_bytes: park.state_bytes + 128, ..park },
            ParkPlan { tile: 512, ..park },
            ParkPlan { slots: 0, ..park },
            ParkPlan { ring_bytes: 128, ..park },
        ] {
            assert!(layout.with_park(Some(bad)).is_err());
        }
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
