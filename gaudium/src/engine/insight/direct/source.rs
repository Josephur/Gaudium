//! The one interface a Direct engine implements for Radar, Mind Reader and
//! the Observatory. A model describes itself ([`TapModel`]) and says where a
//! step's rows live ([`TapSource`]). [`Taps`] owns every reader on top of it.
//!
//! The engine never names a feature. It binds once, calls [`Taps::begin`] per
//! request and [`Taps::stage`] per drained step, and closes before its
//! session. Which unit is read, the NIC workspace, staging, scoring and frame
//! delivery are decided here from the description and the process options.
use super::{lanes::Shape, observer, Delivery, DirectPlan, DirectStep, DirectTaps, InPlace, KeyViews, VerifiedArcs, View};
use crate::core::kv_cache;
use crate::engine::direct_trace::take_reports;
use crate::engine::insight::TapModel;
use crate::nic::insight::InsightTap;
use g2cf_exec::runtime::dag::DagSession;
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// How the rows of a key cache or of a query block lie: `count` blocks of rows one after the other,
/// with `row` bytes from one row to the next. Each head has a block, or a single one has rows with
/// every head side by side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Blocks {
    pub(crate) count: u64,
    pub(crate) row: u64,
}

/// Where a Direct engine keeps the rows of one step. Every view must stay
/// intact from the node that writes it until the step's drain has been read:
/// a recycled scratch plane is not a tap.
pub(crate) trait TapSource {
    /// Step widths (rows per target program) the engine can run. An engine
    /// whose lanes take every step together has none ([`Self::shared`]).
    fn widths(&self) -> Vec<u32>;

    /// Whether a program's planes depend on the state parity of its step.
    fn parities(&self) -> &'static [bool] {
        &[false]
    }

    /// Output rows of `unit` for a `width`-row step: `width` rows, each
    /// `TapModel::hidden_stride` bytes apart, BF16 values first.
    fn hidden(&self, unit: u64, lane: usize, width: u32, odd: bool) -> Result<View, String>;

    /// Query block of attention `unit` for a `width`-row step, in the order
    /// `TapModel::query_order` names.
    fn query(&self, unit: u64, lane: usize, width: u32, odd: bool) -> Result<View, String>;

    /// The whole key cache of attention `unit` for `lane`: every position up
    /// to the context limit, rounded up to a cache chunk.
    fn keys(&self, unit: u64, lane: usize) -> Result<View, String>;

    /// Per-row BF16 step scales for packed 8-bit key rows of attention `unit` on `lane`
    /// (`None`: keys are not packed).
    fn key_steps(&self, _unit: u64, _lane: usize) -> Result<Option<View>, String> {
        Ok(None)
    }

    /// How the keys of attention `unit` lie in every run of positions, and the
    /// queries of a step. The layout says it, as it gives them to the kernels:
    /// a source never repeats the `TapModel`, which is held against it.
    fn attention_blocks(&self, unit: u64) -> Result<[Blocks; 2], String>;

    /// The key cache that the prompts of several lanes are read in, one at a
    /// time, before a lane's own has their rows (`None`: they are read in the
    /// lanes' own). Its keys lie as those do.
    fn staged_keys(&self, _unit: u64) -> Result<Option<View>, String> {
        Ok(None)
    }

    /// Per-row BF16 step scales for [`Self::staged_keys`] when keys are packed
    /// (`None`: keys are not packed or prompts are read in the lanes' own caches).
    fn staged_key_steps(&self, _unit: u64) -> Result<Option<View>, String> {
        Ok(None)
    }

    /// Rows a lane has in each kind of step that all lanes take together
    /// (an engine of one lane has none).
    fn shared(&self) -> Vec<u32> {
        Vec::new()
    }

    /// Every kind of step that several of `lanes` lanes take together. An
    /// engine whose steps have some of the lanes names them here, and their
    /// planes with the three functions below; one whose steps have all lanes
    /// gives [`Self::shared`] and the functions `*_of_all`.
    fn sets(&self, lanes: u32) -> Vec<Shape> {
        self.shared().into_iter().map(|each| (lanes, each)).collect()
    }

    /// Output rows of `unit` in such a step: those of its first lane, then
    /// those of the next one.
    fn hidden_of_set(&self, unit: u64, (_, each): Shape) -> Result<View, String> {
        self.hidden_of_all(unit, each)
    }

    /// The queries of attention `unit` in such a step: one block with the
    /// rows of all its lanes in that order, or a block for each of them.
    fn query_of_set(&self, unit: u64, (_, each): Shape) -> Result<Vec<View>, String> {
        self.query_of_all(unit, each)
    }

    /// The routed experts of `unit` in such a step (`[top_k, rows]` i32), as
    /// [`Self::routes_of_all`].
    fn routes_of_set(&self, unit: u64, (_, each): Shape) -> Result<Option<View>, String> {
        self.routes_of_all(unit, each)
    }

    /// Output rows of `unit` in such a step of `each` rows a lane: those of
    /// the first lane, then those of the next one.
    fn hidden_of_all(&self, _unit: u64, _each: u32) -> Result<View, String> {
        Err("this engine has no step of several lanes".into())
    }

    /// The queries of attention `unit` in such a step: one block with the
    /// rows of all lanes in that order, or a block for each lane.
    fn query_of_all(&self, _unit: u64, _each: u32) -> Result<Vec<View>, String> {
        Err("this engine has no step of several lanes".into())
    }

    /// Routed expert IDs (`[top_k, width]` i32) of `unit` in a step one lane takes alone
    /// (`None`: dense model or model without per-row `L{l}_rid`).
    fn routes(&self, _unit: u64, _lane: usize, _width: u32, _odd: bool) -> Result<Option<View>, String> {
        Ok(None)
    }

    /// Routed expert IDs (`[top_k, lanes * each]` i32) of `unit` in a step all lanes share
    /// (`None`: dense model or model without per-row `L{l}_rid`).
    fn routes_of_all(&self, _unit: u64, _each: u32) -> Result<Option<View>, String> {
        Ok(None)
    }
}

/// One drained target step of one lane.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Step {
    pub lane: usize,
    /// Context position of the step's first input row.
    pub pos: usize,
    /// Rows the program ran.
    pub width: u32,
    /// Leading rows whose predictions were committed (1..=width).
    pub committed: usize,
    pub odd: bool,
}

/// The query block and the output rows of a step, as far as they are read.
pub(super) type Planes = (Option<View>, Option<View>);

/// The key cache of every lane, and by lane, width and parity the planes of
/// the steps it takes alone.
type LanePlanes = (Vec<KeyViews>, BTreeMap<(usize, u32, bool), Planes>);

pub(super) fn own_planes(plan: &DirectPlan, source: &dyn TapSource) -> Result<LanePlanes, String> {
    let (radar, probes) = (plan.radar_unit(), plan.probe_unit());
    let (query_row, hidden_row) = plan.row_bytes();
    let widths = source.widths();
    if widths.contains(&0) || (widths.is_empty() && source.sets(plan.lanes() as u32).is_empty()) {
        return Err("Direct tap source names no step width".into());
    }
    if let Some(unit) = radar {
        plan.reads(source.attention_blocks(unit)?)?;
    }
    let mut keys = Vec::new();
    let mut planes = BTreeMap::new();
    for lane in 0..plan.lanes() as usize {
        if let Some(unit) = radar {
            keys.push(KeyViews {
                rows: source.keys(unit, lane)?,
                steps: source.key_steps(unit, lane)?,
            });
        }
        for &width in &widths {
            for &odd in source.parities() {
                let query = radar
                    .map(|unit| source.query(unit, lane, width, odd))
                    .transpose()?;
                let hidden = probes
                    .map(|unit| source.hidden(unit, lane, width, odd))
                    .transpose()?;
                check(query, query_row, width, "query")?;
                check(hidden, hidden_row, width, "hidden")?;
                planes.insert((lane, width, odd), (query, hidden));
            }
        }
    }
    Ok((keys, planes))
}

pub(crate) struct Taps {
    active: DirectTaps,
    planes: BTreeMap<(usize, u32, bool), Planes>,
    max_ctx: u64,
    /// When the current request's programs started.
    clock: Instant,
}

// TODO(proof #1217): only the committed prefix of one step becomes
// final KV, and no committed row past the context reaches a NIC core. Rows
// after the prefix are the owner's own: a program may run past the served
// context inside a cache its owner sized larger.
fn committed(limit: u64, step: Step) -> Result<(u64, Vec<u32>), String> {
    let width = step.width as usize;
    if step.committed == 0
        || step.committed > width
        || step
            .pos
            .checked_add(step.committed)
            .is_none_or(|end| end as u64 > limit)
    {
        return Err("invalid tap cursor, width or accepted prefix".into());
    }
    Ok((
        (step.pos + step.committed) as u64,
        (0..step.committed as u32).collect(),
    ))
}

impl Taps {
    /// Resolve every plane the plan reads, for each lane, width and parity,
    /// then authenticate and configure the readers. Call after discovery and
    /// before the first target program.
    pub(crate) fn bind(
        plan: DirectPlan,
        source: &dyn TapSource,
        session: &mut DagSession,
        verified: &VerifiedArcs,
        mut observe: Option<observer::Source>,
    ) -> Result<Self, String> {
        let (keys, planes) = own_planes(&plan, source)?;
        let max_ctx = plan.max_ctx();
        if let Some(obs) = observe.as_mut() {
            if obs.model.kind == observer::Kind::Dense {
                obs.model.hidden = plan.model().hidden as usize;
            }
        }
        let active = plan.bind(session, verified, &keys, observe)?;
        Ok(Self {
            active,
            planes,
            max_ctx,
            clock: Instant::now(),
        })
    }

    // The calls below are the whole step protocol of an owner that leaves
    // the row reader with the taps (it does not `split_observer`): `run`,
    // `rewrite` before each program that writes a tapped plane, `prefilled`,
    // then `step` per drained decode step, and `end`. An owner runs the
    // program after a step through `beside`, so the step's readouts are
    // published while the card works.

    /// A request's programs start on a prompt of `prompt` rows.
    pub(crate) fn run(&mut self, prompt: usize) {
        self.clock = Instant::now();
        if let Some(reader) = self.active.observer.as_mut() {
            take_reports(); // (of programs before this request)
            reader.begin(prompt);
        }
    }

    /// Before a program may write a tapped plane again: rows a reader has
    /// not finished with are no longer published.
    pub(crate) fn rewrite(&self) {
        if let Some(reader) = self.active.observer.as_ref() {
            reader.invalidate(None);
        }
    }

    /// The prompt's rows are in the cache (`reused` of them were kept) and
    /// the first reply token is chosen.
    pub(crate) fn prefilled(&mut self, prompt: usize, reused: u64) {
        let elapsed = self.clock.elapsed();
        if let Some(reader) = self.active.observer.as_mut() {
            let [target, draft] = take_reports();
            reader.commit(elapsed, 0, prompt as u32, 1, reused, target, draft);
        }
    }

    fn observe(&mut self, session: &mut DagSession, step: Step) {
        let elapsed = self.clock.elapsed();
        if let Some(reader) = self.active.observer.as_mut() {
            let [target, draft] = take_reports();
            reader.sample(Some(session), step.width, step.odd);
            reader.commit(elapsed, step.pos, step.width, step.committed, 0, target, draft);
        }
    }

    /// One drained decode step: sample its rows, record it and copy the
    /// rows its readouts need to the readers. The readouts are published
    /// while the owner's next program runs ([`Taps::beside`]), or else
    /// before the next step is staged or the request ends.
    pub(crate) fn step(&mut self, session: &mut DagSession, step: Step) -> Result<(), String> {
        self.observe(session, step);
        let (valid, rows) = committed(self.max_ctx, step)?;
        self.active.keys_read(session, valid, false)?;
        let &(query, hidden) = self
            .planes
            .get(&(step.lane, step.width, self.parity(step)))
            .ok_or("Direct step width or lane has no bound tap planes")?;
        self.active.stage_held(
            session,
            DirectStep {
                lane: step.lane,
                valid,
                trows: u64::from(step.width),
                rows: &rows,
                query,
                hidden,
            },
        )
    }

    /// Run the owner's next `program`. A held step's readouts are published
    /// meanwhile on a thread of their own, which is joined before the
    /// program's result is returned.
    // TODO(proof #1217): the reader thread touches no DAG state:
    // it works on the copies `step` made and on the readers' links.
    pub(crate) fn beside<R>(&mut self, program: impl FnOnce() -> R) -> Result<R, String> {
        let (ran, took) = self.during(Some(Instant::now()), program)?;
        self.active.step_took(took);
        Ok(ran)
    }

    /// The same around a prompt tile. The key chunks of the rows before it are summed up meanwhile, where the
    /// owner leaves them to its programs ([`DirectTaps::beside_programs`]).
    pub(crate) fn beside_tile<R>(&mut self, program: impl FnOnce() -> R) -> Result<R, String> {
        self.during(None, program).map(|(ran, _)| ran)
    }

    /// What `program` returned, and how long it took.
    fn during<R>(&mut self, since: Option<Instant>, program: impl FnOnce() -> R) -> Result<(R, Duration), String> {
        if !self.active.holds() && !self.active.keys_wait(since.is_none()) {
            let since = Instant::now();
            return Ok((program(), since.elapsed()));
        }
        let (active, over) = (&mut self.active, &AtomicBool::new(false));
        beside_reader(move || active.settle_held().and_then(|()| active.keys_beside(since, over)), over, program)
    }

    /// The request ended: a held step is published and the last records
    /// are handed over.
    pub(crate) fn end(&mut self) -> Result<(), String> {
        let held = self.active.settle_held();
        let records = match self.active.observer.as_mut() {
            Some(reader) => reader.finish(),
            None => Ok(()),
        };
        held.and(records)
    }

    pub(crate) fn observer(&mut self) -> Option<&mut observer::Observer> {
        self.active.observer.as_mut()
    }

    /// For an owner that samples from a borrow separate from the readouts.
    /// Hand it back to [`Taps::close`].
    pub(crate) fn split_observer(&mut self) -> Option<observer::Observer> {
        self.active.observer.take()
    }

    /// A request starts on `lane`. The key summaries of the rows `retained` in place stay valid.
    pub(crate) fn begin(
        &mut self,
        lane: usize,
        tap: Option<InsightTap>,
        retained: InPlace,
    ) -> Result<(), String> {
        self.active.begin_with_keys(lane, tap, retained)
    }

    /// Summarise the key chunks completed below `valid` while the caller runs
    /// its next prompt tile on the disjoint suffix.
    pub(crate) fn previous<'a>(
        &'a mut self,
        session: &mut DagSession,
        lane: usize,
        valid: u64,
    ) -> Result<Option<impl FnOnce() -> Result<(), String> + Send + 'a>, String> {
        self.active.completed_keys(session, lane, valid)
    }

    /// The step hook: after the target drain and before any plane is written
    /// again. Settle the returned delivery now, or after submitting the next
    /// step when its readers work on private copies.
    pub(crate) fn stage(
        &mut self,
        session: &mut DagSession,
        step: Step,
    ) -> Result<Delivery<'_>, String> {
        let (valid, rows) = committed(self.max_ctx, step)?;
        let &(query, hidden) = self
            .planes
            .get(&(step.lane, step.width, self.parity(step)))
            .ok_or("Direct step width or lane has no bound tap planes")?;
        self.active.stage(
            session,
            DirectStep {
                lane: step.lane,
                valid,
                trows: u64::from(step.width),
                rows: &rows,
                query,
                hidden,
            },
        )
    }

    fn parity(&self, step: Step) -> bool {
        // A source with parity-free planes binds them once, under `false`.
        step.odd
            && self
                .planes
                .contains_key(&(step.lane, step.width, true))
    }

    pub(crate) fn close(mut self, observer: Option<observer::Observer>) -> Result<(), String> {
        if observer.is_some() {
            self.active.observer = observer;
        }
        self.active.close()
    }
}

/// The readers of an owner of one lane (none: nothing reads its steps), with the calls of its whole step
/// protocol: [`OneLane::begin`] when a request starts, [`OneLane::run`] around every program that writes a
/// tapped plane, [`OneLane::before_tile`] and [`OneLane::tile`] around a prompt tile, [`OneLane::prefilled`] with the first reply token, [`OneLane::step`] behind a step whose
/// tokens are part of the reply, and [`OneLane::end`].
#[derive(Default)]
pub(crate) struct OneLane(Option<Taps>);

impl OneLane {
    pub(crate) fn new(taps: Taps) -> Self {
        Self(Some(taps))
    }

    /// The same for an owner that tells what it reads ([`OneLane::tile`]) and what it kept: the radar's keys are
    /// summed up beside its programs, and no step waits for them.
    pub(crate) fn beside_programs(mut taps: Taps) -> Self {
        taps.active.beside_programs();
        Self(Some(taps))
    }

    /// Prepare only key summaries before a request starts publishing. A previous
    /// request may have been replaced or restored at exactly the same addresses.
    pub(crate) fn start_key_prefill(&mut self) -> Result<(), String> {
        let t = self.0.as_mut().ok_or("no prompt radar")?;
        if t.active.beside.is_some() || t.active.holds() {
            return Err("prompt radar still busy".into());
        }
        t.active.keep_keys(0, InPlace::default())?;
        t.active.beside_programs();
        Ok(())
    }

    /// Return to synchronous completion for the first query. Only acknowledged
    /// chunks of this same prompt count. A cancelled prompt passes zero rows.
    pub(crate) fn finish_key_prefill(&mut self, rows: u64) -> Result<InPlace, String> {
        let t = self.0.as_mut().ok_or("no prompt radar")?;
        let b = t.active.beside.take().ok_or("no prompt radar in progress")?;
        if rows != 0 && b.rows > rows {
            return Err("prompt radar advanced beyond the prompt".into());
        }
        let kept = InPlace::of(rows, false);
        t.active.keep_keys(0, kept)?;
        Ok(kept)
    }

    /// A request starts on a prompt of `prompt` rows, of which `kept` lay in the caches before it. `tap`
    /// receives its readouts, if it asked.
    pub(crate) fn begin(&mut self, tap: Option<InsightTap>, prompt: usize, kept: InPlace) -> Result<(), String> {
        let Some(taps) = &mut self.0 else { return Ok(()) };
        let job = tap.as_ref().and_then(InsightTap::job);
        taps.begin(0, tap, kept)?;
        taps.run(prompt);
        if let Some(reader) = taps.active.observer.as_mut() {
            reader.set_job(job);
        }
        Ok(())
    }

    /// The request reads its prompt again, behind the rows `kept` in place.
    pub(crate) fn again(&mut self, kept: InPlace) -> Result<(), String> {
        self.0.as_mut().map_or(Ok(()), |taps| taps.active.keep_keys(0, kept))
    }

    /// The prompt's first `rows` rows are in the caches, and the next tile of it is about to run.
    pub(crate) fn before_tile(&mut self, session: &mut DagSession, rows: u64) -> Result<(), String> {
        self.0.as_mut().map_or(Ok(()), |taps| taps.active.keys_read(session, rows, true))
    }

    /// Runs `program`, a part of the prompt tile behind [`OneLane::before_tile`]'s rows.
    pub(crate) fn tile<R>(&mut self, program: impl FnOnce() -> R) -> Result<R, String> {
        match &mut self.0 {
            Some(taps) => taps.beside_tile(program),
            None => Ok(program()),
        }
    }

    /// The prompt is in the caches, `reused` rows of it from an earlier one, and its first reply token is
    /// chosen.
    pub(crate) fn prefilled(&mut self, prompt: usize, reused: u64) {
        if let Some(taps) = &mut self.0 {
            taps.prefilled(prompt, reused);
        }
    }

    /// Runs `program`, which writes tapped planes again. The readouts of the step before are published
    /// meanwhile, from copies of its rows.
    pub(crate) fn run<R>(&mut self, program: impl FnOnce() -> R) -> Result<R, String> {
        let Some(taps) = &mut self.0 else { return Ok(program()) };
        taps.rewrite();
        taps.beside(program)
    }

    /// A buffered producer already ran the full step. Consecutive accepted
    /// rows can reuse one plane with no device work in between. Settle the
    /// preceding read before invalidating its ticket and overwriting the plane.
    pub(crate) fn before_buffered_row(&mut self, consecutive: bool) -> Result<(), String> {
        let Some(taps) = &mut self.0 else { return Ok(()) };
        taps.active.settle_held()?;
        if consecutive {
            if let Some(observer) = taps.observer() {
                observer.finish()?;
            }
        }
        taps.rewrite();
        Ok(())
    }

    /// The step of `width` rows from position `pos` on is over, and its first `committed` rows stay: the
    /// readers take them before the next program writes over them.
    pub(crate) fn step(&mut self, session: &mut DagSession, pos: usize, width: u32, committed: usize) -> Result<(), String> {
        let Some(taps) = &mut self.0 else { return Ok(()) };
        taps.step(session, Step { lane: 0, pos, width, committed, odd: false })
    }

    /// The request ended, however it ended: its last readouts are published.
    pub(crate) fn end(&mut self) -> Result<(), String> {
        self.0.as_mut().map_or(Ok(()), Taps::end)
    }

    /// Before a program or the session is released.
    pub(crate) fn close(&mut self) -> Result<(), String> {
        self.0.take().map_or(Ok(()), |taps| taps.close(None))
    }
}

/// HBM the readers of `plan` allocate beside the layout, in whole pages.
pub(crate) fn workspace_bytes(plan: Option<&DirectPlan>) -> Result<u64, String> {
    let bytes = plan.map_or(0, DirectPlan::hbm_bytes).checked_next_multiple_of(4096);
    bytes.ok_or_else(|| "Direct tap workspace overflow".into())
}

impl DirectPlan {
    /// Whether the radar reads the keys and the queries of a load the way they `lie`. Rows of another
    /// order have the same bytes in all, so nothing else would notice: the scores would be wrong.
    // TODO(proof #1217): a load is served with the radar only where its keys and queries have
    // the blocks and rows the radar's core walks over.
    pub(crate) fn reads(&self, lie: [Blocks; 2]) -> Result<(), String> {
        let m: &TapModel = self.model();
        let key_elem = if m.kstep_name.is_some() { 1 } else { kv_cache::elem_bytes(m.kv_dtype) };
        let q_elem = kv_cache::elem_bytes(m.kv_dtype);
        let read = [
            Blocks { count: self.key_groups, row: m.dh * key_elem },
            Blocks { count: m.nkv * m.gq, row: m.dh * q_elem },
        ];
        if lie == read {
            return Ok(());
        }
        let say = |[keys, queries]: [Blocks; 2]| {
            format!("{} blocks of {}-byte keys and {} of {}-byte queries", keys.count, keys.row, queries.count, queries.row)
        };
        Err(format!("the context radar would read {}, and {} Direct keeps {}", say(read), m.family, say(lie)))
    }
}

fn check(plane: Option<View>, row: u64, width: u32, what: &str) -> Result<(), String> {
    match plane {
        None => Ok(()),
        Some((buffer, span))
            if row != 0
                && span.bytes() == row * u64::from(width)
                && buffer.span().contains(span) =>
        {
            Ok(())
        }
        Some(_) => Err(format!(
            "Direct {what} tap of a {width}-row step is not {row} bytes per row inside its owner"
        )),
    }
}

/// Runs `program` while `read` runs on a thread of its own, which finds `over` set once the program is done.
/// Returns behind both what the program returned and how long it took alone.
// TODO(proof #1217): the time ends with the program, whatever the reader still needs: it is what the
// next step may give to waiting work, and must not grow by that work.
fn beside_reader<R>(read: impl FnOnce() -> Result<(), String> + Send, over: &AtomicBool, program: impl FnOnce() -> R) -> Result<(R, Duration), String> {
    crate::threads::scope_result(|scope| {
        let reader = crate::threads::spawn_scoped_on(std::thread::Builder::new().name("direct-readouts".into()), scope, read)
            .map_err(|e| format!("start the Direct readout thread: {e}"))?;
        let since = Instant::now();
        let ran = program();
        let took = since.elapsed();
        over.store(true, Ordering::Release);
        crate::threads::wait(reader).map_err(|_| "Direct readout thread panicked".to_string())??;
        Ok((ran, took))
    })
}

#[cfg(test)]
mod timing_tests {
    use super::*;

    /// A reader that goes on behind the program does not lengthen the step the next one is planned by (#1305).
    #[test]
    fn a_step_is_timed_without_its_reader() {
        let (over, slow) = (AtomicBool::new(false), Duration::from_millis(200));
        let read = || {
            while !over.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            std::thread::sleep(slow);
            Ok(())
        };
        let since = Instant::now();
        let (ran, took) = beside_reader(read, &over, || 7).unwrap();
        assert!(ran == 7 && since.elapsed() >= slow && took < slow / 2, "{took:?}");
        assert_eq!(beside_reader(|| Err("a reader's fault".into()), &over, || ()).unwrap_err(), "a reader's fault");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(pos: usize, width: u32, committed: usize) -> Step {
        Step {
            lane: 0,
            pos,
            width,
            committed,
            odd: false,
        }
    }

    #[test]
    fn only_committed_rows_inside_the_context() {
        for t in [1u32, 2, 4, 8, 16] {
            for n in 1..=t {
                assert_eq!(
                    committed(4096, step(17, t, n as usize)).unwrap(),
                    (17 + u64::from(n), (0..n).collect())
                );
            }
            assert!(committed(4096, step(17, t, 0)).is_err());
            assert!(committed(4096, step(17, t, t as usize + 1)).is_err());
            assert!(committed(4096, step(usize::MAX, t, 1)).is_err());
            // The committed prefix ends inside the context; later rows of
            // the program are not final and may lie past it.
            assert!(committed(4096, step(4096, t, 1)).is_err());
            assert!(committed(4096, step(4096 - t as usize, t, t as usize)).is_ok());
            assert!(committed(4096, step(4097 - t as usize, t, t as usize)).is_err());
            assert!(committed(4096, step(4095, t, 1)).is_ok());
        }
    }
}
