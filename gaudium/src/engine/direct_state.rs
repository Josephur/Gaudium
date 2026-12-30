//! The state a prompt leaves on the card, described once for a model family ([`PromptState`]). From the
//! description come the plan of what a load keeps, the copies of a kept position, parked prompts, host
//! memory (`--cache-ram`), files (`--prompt-store`), and the same for the lanes of a load that serves
//! several. A new family writes the description and no copies, tables or files of its own.
//!
//! What a prompt leaves is of three kinds, whatever the model:
//!
//! - **Rows that are only appended** ([`PromptState::rows`]): the K/V of full or sparse attention, the
//!   rows and block entries of an indexer. They stay where the prompt wrote them, and a prompt that goes on
//!   from row `n` finds the first `n` there. Caches of one form are one [`SavedRows`].
//! - **State that later rows overwrite** ([`PromptState::state`]): the state of a recurrence, the rows of
//!   a convolution, the ring of a sliding window, a cursor. A kept position holds a copy of all of it.
//! - **What a drafter adds** to the second kind ([`PromptState::drafter`]), by itself, so that a load
//!   without the drafter can take the rest from a file.
//!
//! A family with a recurrence and sparse attention, for example, names its sparse K/V and indexer caches as
//! rows, and the recurrences' states with their convolution rows as state; the tests of this file hold one.
//! Where its state has several forms (banks that take turns), it says in which form a position is kept: its
//! prompt tiles must end in that form every [`PromptState::every`] rows.
//!
//! [`Prompts`] is the order of a request's calls for an engine that reads one prompt at a time.
use super::direct_files::{self, Contents, Disk, Files};
use super::direct_host::{HostSide, LaneRows, SavedRows};
use super::direct_lanes::StagePairs;
use super::lane_reuse::Shelves;
use super::direct_prefix::{self, Compact, Kept, Linear, LiveState, Rows, Snapshots};
use super::qwen3::park_tier::{ParkPlan, ParkReport};
use super::qwen3::prefix_cache::{ImageId, Plan, PrefixCache, PrefixStats, Reuse};
use super::EngineConfig;
use crate::prompt_store::{Config, Key, Store, FLAG_DIR};
use g2cf_exec::arena::Span;
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Asked before every use of the card.
type Guard<'a> = &'a dyn Fn() -> std::result::Result<(), String>;

/// A position a Rapid token replay returns to, on the copies of a kept position.
#[cfg(feature = "rapid-family")]
pub(super) mod replay;

/// What one prompt tile leaves for the next: everything a request can go on from.
#[derive(Clone)]
pub(super) struct PromptState {
    /// The engine, for the log.
    pub what: &'static str,
    /// The caches whose rows are only appended, by form, each form's by layer: the order of a file.
    pub rows: Vec<SavedRows>,
    /// Rows of a chunk of those caches, in which prompts are parked and lanes take them: whole chunks of
    /// every form's own ([`SavedRows::chunk_rows`]).
    pub chunk_rows: u64,
    /// What later rows overwrite, of the target and of its drafter: the order of a file, which must not
    /// follow from the context of the load.
    pub state: Vec<Span>,
    pub drafter: Vec<Span>,
    /// Rows between two positions a request can go on from: always the end of a prompt tile of a cold
    /// read, whose state is the one described here.
    pub every: u64,
    /// Rows of a group of a file: a part of `every` in every load of the model, whatever its prompt tiles.
    pub group: u64,
    /// The allocation the state lies in, where its evenly spaced parts are to move in one transfer
    /// (`None`: each part is copied for itself).
    pub packed: Option<Span>,
}

/// What decides the bytes behind a prompt tile but the tokens: the key of a load's files.
pub(super) struct FileKey<'a> {
    /// The format of the state. Raise its number when the order or the meaning of the bytes changes.
    pub engine: &'static str,
    /// What the names of the switches start with that change them.
    pub switches: &'a [&'a str],
    pub kernels: &'a Path,
    pub target: &'a Path,
    /// The rest, by name: prompt tiles, the formats of weights and K/V.
    pub facts: Vec<(&'static str, String)>,
    /// The checkpoint of a drafter that adds state, and the format of its weights.
    pub drafter: Option<(&'a Path, String)>,
}

impl FileKey<'_> {
    /// The files of a load with one lane or several, which write the same bytes for a prompt.
    // TODO(rusty-bends-overhaul): two loads of one build with equal keys write the same bytes for the same
    // prompt.
    fn store(&self, cfg: &Config, of: &Contents) -> Result<Store> {
        let mut key = direct_files::identity(self.engine, self.kernels, self.switches, self.target)?;
        key.extend(self.facts.iter().cloned());
        key.push(("layout", of.layout()));
        let drafter = match &self.drafter {
            Some((dir, format)) => of.drafter(Some(dir), format)?,
            None if !of.drafter.is_empty() => return Err(format!("{FLAG_DIR}: a drafter's state without its checkpoint").into()),
            None => String::new(),
        };
        Ok(Store::new(cfg, Key(key)).with_drafter(drafter))
    }
}

/// `pairs` as few copies: those that lie behind one another on both sides are one.
// TODO(rusty-bends-overhaul): the pairs cover the bytes of the ones given, each once and with the same
// partner.
fn joined(pairs: impl IntoIterator<Item = (Span, Span)>, within: [Span; 2]) -> Result<Vec<(Span, Span)>> {
    let end = |s: Span| s.address() + s.bytes();
    let mut out: Vec<(Span, Span)> = vec![];
    for (a, b) in pairs {
        match out.last_mut() {
            Some(l) if end(l.0) == a.address() && end(l.1) == b.address() => {
                let grown = |all: Span, s: Span, more: Span| all.subspan(s.address() - all.address(), s.bytes() + more.bytes());
                *l = (grown(within[0], l.0, a)?, grown(within[1], l.1, b)?);
            }
            _ => out.push((a, b)),
        }
    }
    Ok(out)
}

impl PromptState {
    /// The same state at another place, a lane's or a shelf's: its append-only caches, in the order of
    /// [`Self::caches`], and the parts of the rest, in the order of a file (none for a shelf, whose state is a
    /// kept position's).
    // TODO(rusty-bends-overhaul): every form has as many caches there, each of whole chunks, and every part
    // of the state its size.
    pub(super) fn at(&self, caches: &[Span], state: &[Span]) -> Result<Self> {
        let same = state.is_empty() || self.parts().map(|s| s.bytes()).eq(state.iter().map(|s| s.bytes()));
        if !same || caches.len() != self.rows.iter().map(|p| p.caches.len()).sum::<usize>() {
            return Err(format!("{}: a lane's state is not the one its prompts are read on", self.what).into());
        }
        let mut left = caches.iter().copied();
        let rows = self.rows.iter().map(|p| SavedRows { caches: left.by_ref().take(p.caches.len()).collect(), ..p.clone() }).collect();
        let (own, drafter) = state.split_at(if state.is_empty() { 0 } else { self.state.len() });
        let to = Self { rows, state: own.to_vec(), drafter: drafter.to_vec(), ..self.clone() };
        to.held()?;
        Ok(to)
    }

    /// Whether every reader of this description can take it.
    // TODO(rusty-bends-overhaul): no byte is described twice, and the rows of a position end a group of a
    // file and lie in whole chunks.
    pub(super) fn check(&self) -> std::result::Result<(), String> {
        let no = |why: &str| Err(format!("{} prompt state: {why}", self.what));
        if self.every == 0 || self.group == 0 || !self.every.is_multiple_of(self.group) || !self.chunk_rows.is_multiple_of(self.every) {
            return no(&format!("positions {} rows apart, groups of {}, chunks of {}", self.every, self.group, self.chunk_rows));
        }
        if self.rows.iter().any(|p| p.chunk_rows == 0 || !self.chunk_rows.is_multiple_of(p.chunk_rows)) {
            return no("a chunk that is no whole chunks of a cache");
        }
        self.held()?;
        let mut all: Vec<&Span> = self.rows.iter().flat_map(|p| &p.caches).chain(&self.state).chain(&self.drafter).collect();
        all.sort_by_key(|s| s.address());
        if all.windows(2).any(|w| w[0].overlaps(*w[1])) {
            return no("two of its parts overlap");
        }
        Ok(())
    }

    /// The rows every cache holds.
    // TODO(rusty-bends-overhaul): no cache is shorter than this, and none longer.
    fn held(&self) -> std::result::Result<u64, String> {
        let mut rows = self.rows.iter().flat_map(|p| p.caches.iter().map(|c| {
            let row = p.heads * p.row_bytes;
            (row > 0 && c.bytes() % row == 0).then(|| c.bytes() / row)
        }));
        let first = rows.next().flatten().ok_or_else(|| format!("{} prompt state: no K/V rows", self.what))?;
        if rows.any(|n| n != Some(first)) || !first.is_multiple_of(self.chunk_rows.max(1)) {
            return Err(format!("{} prompt state: its caches hold different numbers of rows, or no whole chunks of {}", self.what, self.chunk_rows));
        }
        Ok(first)
    }

    /// The append-only caches, as parked prompts and lanes take them.
    pub(super) fn caches(&self) -> std::result::Result<Rows, String> {
        Ok(Rows {
            caches: self.rows.iter().flat_map(|p| p.caches.iter().copied()).collect(),
            chunks: self.held()? / self.chunk_rows,
            chunk_rows: self.chunk_rows,
            compact: None,
        })
    }

    /// What a kept position copies, in the order its copy lies in.
    fn live(&self) -> Vec<Span> {
        let mut live: Vec<Span> = self.parts().copied().collect();
        if self.packed.is_some() {
            live.sort_by_key(|s| s.address());
        }
        live
    }

    /// What a kept position holds, in the order of a file.
    fn parts(&self) -> impl Iterator<Item = &Span> {
        self.state.iter().chain(&self.drafter)
    }

    /// Bytes of one kept position.
    pub(super) fn each(&self) -> u64 {
        self.parts().map(|s| s.bytes()).sum()
    }

    /// Where the copy of a position at `place` has each part of the state, in the order of a file.
    // TODO(rusty-bends-overhaul): the parts tile `place`, each where the copies of a kept position put it.
    pub(super) fn copied(&self, place: Span) -> Result<Vec<Span>> {
        let moves = direct_prefix::moves(&self.live(), place)?;
        self.parts().map(|part| moves.iter().find(|m| m.0 == *part).map(|m| m.1).ok_or_else(|| "a part of the state without its copy".into())).collect()
    }

    /// The `[save, restore]` programs of one kept position at `place` ([`Self::each`] bytes), as
    /// [`Self::open`] prepares them for each of its slots. The caller runs and releases them.
    #[cfg(feature = "rapid-family")]
    pub(super) fn copies(&self, session: &mut DagSession, place: Span) -> Result<[Vec<g2cf_exec::runtime::dag::PreparedDag>; 2]> {
        let spans = self.live();
        match self.packed {
            Some(within) => Compact { live: &spans, within }.copies(session, place),
            None => Linear(&spans).copies(session, place),
        }
    }

    /// What a load of `cfg` keeps beside `base` bytes of the rest of its plan on a card of `card` bytes
    /// (`None`: what is asked): [`direct_prefix::plan_kept`].
    pub(super) fn plan_kept(&self, cfg: &EngineConfig, base: u64, card: Option<u64>) -> std::result::Result<Kept, String> {
        direct_prefix::plan_kept(self.what, cfg, &self.caches()?, self.every, self.each(), base, card)
    }

    /// What a file holds of a prompt.
    // TODO(rusty-bends-overhaul): loads of one checkpoint and one set of formats write the same bytes for a
    // prompt, whatever their contexts, lanes and prompt tiles.
    pub(super) fn contents(&self) -> Contents {
        Contents { rows: self.rows.clone(), group: self.group, state: self.state.clone(), drafter: self.drafter.clone() }
    }

    /// The prompts of a load of one lane on disk. `None`: it is asked for none, or keeps no position to
    /// save, which the log then says.
    pub(super) fn disk(&self, cfg: Option<&Config>, key: &FileKey, areas: &[ResidentBuffer], slots: u64) -> Result<Option<Disk>> {
        let Some(cfg) = cfg else { return Ok(None) };
        if slots == 0 {
            eprintln!("[gaudium] saved prompts: off ({FLAG_DIR} needs a kept prompt position, and this load keeps none)");
            return Ok(None);
        }
        let of = self.contents();
        Disk::new(cfg, vec![key.store(cfg, &of)?], areas.to_vec(), of).map(Some)
    }

    /// All that a load of one lane keeps of its prompts, prepared at load: the table of kept positions
    /// and the copies behind it, parked prompts, host memory and `disk`. `areas`: the allocations the
    /// state and the rows lie in.
    pub(super) fn open(&self, session: &mut DagSession, areas: &[ResidentBuffer], slots: u64, park: Option<ParkPlan>, disk: Option<Disk>, guard: Guard) -> Result<Snapshots> {
        self.check()?;
        let table = PrefixCache::new(self.every, slots, self.each(), true, 0);
        let spans = self.live();
        let (linear, compact) = (Linear(&spans), self.packed.map(|within| Compact { live: &spans, within }));
        let live: &dyn LiveState = compact.as_ref().map_or(&linear, |c| c);
        let mut kept = Snapshots::prepare(session, table, live, guard)?;
        if let Some(plan) = park {
            kept = kept.with_parking(session, self.caches()?, live, plan, guard)?;
        }
        kept.with_host(session, &self.rows, areas, guard)?.saving_behind(self.every).with_disk(disk)
    }

    /// What host memory saves of a lane with this state, whose kept positions are at `slots`.
    pub(super) fn lane_rows(&self, slots: &[Span]) -> Result<LaneRows> {
        Ok(LaneRows { rows: self.rows.clone(), first: vec![], slots: slots.iter().map(|&s| self.copied(s)).collect::<Result<_>>()? })
    }

    /// What a file holds of a prompt of the lane that host memory saves as `lane`.
    pub(super) fn contents_of(&self, lane: LaneRows) -> Result<Contents> {
        let mut state = lane.slots.into_iter().next().ok_or("a lane keeps no position")?;
        let drafter = state.split_off(self.state.len());
        Ok(Contents { rows: lane.rows, group: self.group, state, drafter })
    }

    /// Host memory behind the prompts of several lanes, and their files. `lanes`: each lane's state and the
    /// places of its kept positions, as many for each (no lane: a load that keeps none).
    pub(super) fn open_lanes(session: &mut DagSession, lanes: &[(Self, Vec<Span>)], areas: &[ResidentBuffer], cfg: Option<&Config>, key: &FileKey, guard: Guard) -> Result<(Option<Vec<HostSide>>, Option<Files>)> {
        lanes.iter().try_for_each(|(lane, _)| lane.check())?;
        let every = lanes.first().map_or(1, |l| l.0.every);
        let hosts = if lanes.iter().all(|l| l.1.is_empty()) { None } else {
            let rows = lanes.iter().map(|(lane, slots)| lane.lane_rows(slots)).collect::<Result<Vec<_>>>()?;
            HostSide::open_lanes(session, &rows, every, areas.to_vec(), guard)?
        };
        let contents = || {
            let (first, slots) = lanes.first().ok_or("a load without lanes")?;
            first.contents_of(first.lane_rows(slots)?)
        };
        let files = Files::open(cfg, hosts.as_deref(), contents, every, |cfg, of| Ok(vec![key.store(cfg, of)?]))?;
        Ok((hosts, files))
    }

    /// What a load with `count` shelves tells its lanes of them, each with this state (a load without a
    /// shelf has none to describe).
    // TODO(rusty-bends-overhaul): a prompt of this many rows has a place in every cache of a shelf.
    pub(super) fn shelves(&self, count: usize) -> Shelves {
        match self.held() {
            Ok(rows) if count > 0 => Shelves { count, rows, row_bytes: self.rows.iter().map(|p| p.caches.len() as u64 * p.heads * p.row_bytes).sum() },
            _ => Shelves::default(),
        }
    }

    /// What moves between this state, which the prompts are read on, and `to`, that of a lane or a shelf
    /// ([`Self::at`]): the state whole, the caches by chunks. `more`: what else goes with the state; `within`: the
    /// allocations of the two sides.
    // TODO(rusty-bends-overhaul): the pairs hold every part and every cache of `to` once, and chunk `c`
    // holds the rows of chunk `c` of each cache.
    pub(super) fn stage_pairs(&self, to: &Self, more: Option<(Span, Span)>, within: [Span; 2]) -> Result<StagePairs> {
        let mut state = joined(self.parts().copied().zip(to.parts().copied()), within)?;
        state.extend(more);
        let (from, own) = (self.caches()?, to.caches()?);
        let same = to.parts().next().is_none() || self.parts().map(|s| s.bytes()).eq(to.parts().map(|s| s.bytes()));
        if !same || from.caches.len() != own.caches.len() || own.chunks > from.chunks {
            return Err(format!("{}: a lane's state is not the one its prompts are read on", self.what).into());
        }
        let chunk = |c: u64| -> Result<Vec<(Span, Span)>> {
            let of = |s: &Span, chunks: u64| s.subspan(c * (s.bytes() / chunks), s.bytes() / chunks);
            from.caches.iter().zip(&own.caches).map(|(a, b)| Ok((of(a, from.chunks)?, of(b, own.chunks)?))).collect()
        };
        let chunks = (0..own.chunks).map(chunk).collect::<Result<_>>()?;
        let state = if state.is_empty() { vec![] } else { vec![state] };
        Ok(StagePairs { save: state.clone(), load: state, chunks, spared: vec![], within: Some(within) })
    }

    /// The copies of the state the prompts leave into each of `places`, kept positions of lanes or shelves.
    pub(super) fn kept_pairs(&self, places: &[Span], within: [Span; 2]) -> Result<Vec<Vec<(Span, Span)>>> {
        places.iter().map(|&place| joined(self.parts().copied().zip(self.copied(place)?), within)).collect()
    }
}

/// Where the tile that starts at row `from` ends at the latest: at the prompt's end, or, for one that is
/// read ahead, at the next row a request may stop it at.
pub(super) fn tile_end(plan: &Plan, every: u64, from: u64, len: u64) -> u64 {
    match direct_prefix::next_capture(plan, every, from) {
        Some(at) if plan.stops > 0 => at.min(len),
        _ => len,
    }
}

/// Prompt reuse of one load as its server calls it: [`Self::admit`] before the first prompt tile,
/// [`Self::read`] after every one, and [`Self::stopped`] or [`Self::failed`] when the request ends
/// before its last. One request at a time.
pub(super) struct Prompts {
    what: &'static str,
    kept: Snapshots,
    every: u64,
    /// The request whose prompt is being read: its tokens, its marks (that of the dose first), what it reuses.
    reading: Option<(Vec<i32>, Vec<ImageId>, Plan)>,
}

impl Prompts {
    /// Those of a load of `state`, which `kept` keeps ([`PromptState::open`]).
    pub(super) fn new(state: &PromptState, kept: Snapshots) -> Self {
        Self { what: state.what, kept, every: state.every, reading: None }
    }

    /// A request with this prompt starts: its state is on the card up to row `resume` of the
    /// result, where its first tile starts. `marks`: what its rows hold beside the tokens, the mark of the
    /// dose first, then the pictures'. `reuse`: whether it may start from an earlier prompt.
    pub(super) fn admit(&mut self, session: &mut DagSession, prompt: &[i32], marks: Vec<ImageId>, reuse: Reuse, guard: Guard) -> std::result::Result<Plan, String> {
        // (a request that ended without a word may have left half a state)
        self.dropped();
        let plan = self.kept.begin(session, prompt, &marks, reuse, guard).map_err(|e| {
            self.kept.failed();
            format!("{}: start from a kept prompt: {e}", self.what)
        })?;
        self.reading = Some((prompt.to_vec(), marks, plan.clone()));
        Ok(plan)
    }

    /// Where the tile that starts at row `from` ends at the latest: at the prompt's end, or, for one that is
    /// read ahead, at the next row a request may stop it at.
    // TODO(rusty-bends-overhaul): no tile of a prompt that is read ahead has more than `AHEAD_BLOCK` rows,
    // and every other prompt is read in the tiles it always was.
    pub(super) fn tile_end(&self, from: u64, len: u64) -> u64 {
        match &self.reading {
            Some((_, _, plan)) => tile_end(plan, self.every, from, len),
            None => len,
        }
    }

    /// The tile of the rows `from .. to` is drained: keeps the state behind it where that is due.
    /// Behind the prompt's last row the request is done here: generation only writes further on.
    pub(super) fn read(&mut self, session: &mut DagSession, from: u64, to: u64, guard: Guard) -> std::result::Result<(), String> {
        let Some((prompt, _, plan)) = &self.reading else { return Err(format!("{}: a prompt tile without a request", self.what)) };
        let done = to == prompt.len() as u64;
        if let Err(e) = self.kept.drained(session, plan, from, to, true, guard) {
            self.failed();
            return Err(format!("{}: keep the prompt up to row {to}: {e}", self.what));
        }
        if done {
            self.whole(to);
        }
        Ok(())
    }

    /// The prompt is read to its last row, `rows`.
    fn whole(&mut self, rows: u64) {
        if let Some((prompt, marks, _)) = self.reading.take() {
            self.kept.finished(&prompt, &marks, rows);
        }
    }

    /// The request was cancelled, its tiles drained up to row `rows`: keeps them for the request
    /// that asks again. After its prompt's last row there is nothing left to do.
    // TODO(rusty-bends-overhaul): the state is kept only at a position a cold read is resumed at.
    pub(super) fn stopped(&mut self, session: &mut DagSession, rows: u64, guard: Guard) -> std::result::Result<(), String> {
        let Some((prompt, marks, _)) = self.reading.take() else { return Ok(()) };
        let whole = rows.is_multiple_of(self.every);
        self.kept.stopped(session, &prompt, &marks, rows, whole, guard).map(|_| ()).map_err(|e| {
            self.kept.failed();
            format!("{}: keep a cancelled prompt: {e}", self.what)
        })
    }

    /// The request failed, while its prompt was read or behind it: nothing the lane holds is kept.
    // TODO(rusty-bends-overhaul): the next request starts at row 0, wherever this one failed.
    pub(super) fn failed(&mut self) {
        self.reading = None;
        self.kept.failed();
    }

    /// The request is cancelled, in its prompt or its reply.
    pub(super) fn cancelled(&mut self) {
        self.kept.cancelled();
    }

    /// Whether an earlier request was.
    pub(super) fn doubt(&self) -> bool {
        self.kept.doubt()
    }

    /// The lane is cleared, as it is before every request: a prompt that was not read to its end goes, and
    /// one that was stays.
    pub(super) fn dropped(&mut self) {
        if self.reading.is_some() {
            self.failed();
        }
    }

    /// Before a step that writes from row `row` on: see [`Snapshots::before_step`].
    pub(super) fn before_step(&mut self, session: &mut DagSession, row: u64, guard: Guard) -> std::result::Result<(), String> {
        self.kept.before_step(session, row, guard).map_err(|e| format!("{}: copy a prompt to host memory: {e}", self.what))
    }

    /// While no request waits: copies kept prompts to host memory or disk only when `may_save` is true.
    pub(super) fn idle_saving(&mut self, session: &mut DagSession, may_save: bool, stop: &mut dyn FnMut() -> bool, guard: Guard) -> std::result::Result<(), String> {
        self.kept.idle(session, may_save, stop, guard).map_err(|e| format!("{}: copy a prompt to host memory or disk: {e}", self.what))
    }

    /// How many of the `rows` rows the request goes on from lay in the caches before it.
    pub(super) fn in_place(&self, rows: u64) -> super::insight::direct::InPlace {
        self.kept.in_place(rows)
    }

    pub(super) fn stats(&self) -> Option<PrefixStats> {
        self.kept.stats()
    }

    pub(super) fn park_last(&self) -> Option<ParkReport> {
        self.kept.park_last()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_host::{Port, PortCopier};
    use crate::prompt_store::{of_test, SaveAt};
    use g2cf_exec::arena::Arena;
    use std::time::Duration;

    /// A request that fails behind its prompt, as one with scores that are not finite does, leaves nothing
    /// to go on from. Clearing the lane between two requests keeps a prompt that was read.
    #[test]
    fn a_request_that_fails_behind_its_prompt_keeps_none_of_it() {
        let prompt: Vec<i32> = (0..1000).collect();
        let half = || {
            let mut kept = Snapshots::of_table(PrefixCache::new(256, 2, 64, true, 0));
            assert_eq!(kept.table().plan(&prompt, &[], true, false).resume, 0);
            Prompts { what: "a test", kept, every: 256, reading: Some((prompt.clone(), vec![], Plan::default())) }
        };
        // the row a later request with this prompt starts at, behind what `ends` the first one
        let starts = |whole: bool, ends: fn(&mut Prompts)| {
            let mut p = half();
            if whole {
                p.whole(1000);
            }
            ends(&mut p);
            assert!(p.reading.is_none());
            p.kept.table().peek(&prompt, &[], true, false).resume
        };
        assert_eq!(starts(true, Prompts::dropped), 768);
        assert_eq!(starts(true, Prompts::failed), 0);
        assert_eq!([starts(false, Prompts::dropped), starts(false, Prompts::failed)], [0; 2]);
        // Distinct steering dose marks isolate kept prompts from unsteered ones and each other.
        let mut kept = Snapshots::of_table(PrefixCache::new(256, 2, 64, true, 0));
        let mark_a = ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [1, 2] };
        let mark_b = ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [3, 4] };
        assert_eq!(kept.table().plan(&prompt, &[mark_a], true, false).resume, 0);
        let mut p = Prompts { what: "a test", kept, every: 256, reading: Some((prompt.clone(), vec![mark_a], Plan::default())) };
        p.whole(1000);
        assert_eq!(p.kept.table().peek(&prompt, &[mark_a], true, false).resume, 768);
        assert_eq!(p.kept.table().peek(&prompt, &[], true, false).resume, 0);
        assert_eq!(p.kept.table().peek(&prompt, &[mark_b], true, false).resume, 0);
    }

    const BASE: u64 = 0x1001_6000_8000_0000;
    /// Rows between two positions of the family below, and of a chunk of its caches.
    const EVERY: u64 = 256;
    const CHUNK: u64 = 1024;
    /// Kept positions of a lane.
    const KEPT: usize = 2;

    /// The card's memory in a test, from [`BASE`] on.
    struct Memory(Vec<u8>);

    impl Memory {
        fn at(&mut self, s: Span) -> &mut [u8] {
            &mut self.0[(s.address() - BASE) as usize..][..s.bytes() as usize]
        }
        /// The `i`-th run of `N` bytes of `s`.
        fn get<const N: usize>(&mut self, s: Span, i: u64) -> [u8; N] {
            self.at(s)[i as usize * N..][..N].try_into().unwrap()
        }
        fn put<const N: usize>(&mut self, s: Span, i: u64, data: [u8; N]) {
            self.at(s)[i as usize * N..][..N].copy_from_slice(&data);
        }
        fn copy(&mut self, pairs: &[(Span, Span)], back: bool) {
            for &(a, b) in pairs {
                let (from, to) = if back { (b, a) } else { (a, b) };
                let data = self.at(from).to_vec();
                self.at(to).copy_from_slice(&data);
            }
        }
    }

    impl Port for &mut Memory {
        fn read(&mut self, dev: u64, bytes: u64, each: &mut dyn FnMut(&[u8])) -> std::result::Result<(), String> {
            each(&self.0[(dev - BASE) as usize..][..bytes as usize]);
            Ok(())
        }
        fn write(&mut self, dev: u64, data: &[u8]) -> std::result::Result<(), String> {
            self.0[(dev - BASE) as usize..][..data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    fn mix(words: &[u64]) -> u64 {
        words.iter().fold(0x9e37_79b9_7f4a_7c15, |h, w| (h ^ w).wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(29) ^ (h >> 31))
    }

    /// A family with a recurrence and sparse attention: K and V with one head, the keys of an indexer with
    /// two and an entry for each block of 64 rows; the recurrence's state and the last three rows of its
    /// convolution; a drafter's state.
    fn family(all: Span, from: &mut u64, rows: u64, whole: bool) -> PromptState {
        let mut span = |bytes: u64| {
            *from += bytes;
            all.subspan(*from - bytes, bytes).unwrap()
        };
        let mut form = |n: u64, heads: u64, row_bytes: u64, block: u64| SavedRows {
            caches: (0..n).map(|_| span(rows * heads * row_bytes)).collect(), chunk_rows: CHUNK, heads, row_bytes, block,
        };
        let forms = vec![form(2, 1, 16, 128), form(1, 2, 8, 128), form(1, 1, 2, 64)];
        let (state, drafter) = if whole { (vec![span(128), span(3 * 128)], vec![span(128)]) } else { (vec![], vec![]) };
        PromptState { what: "a test", rows: forms, chunk_rows: CHUNK, state, drafter, every: EVERY, group: 128, packed: None }
    }

    /// Reads `token` as row `row` on the state `of`, and gives the token it picks. What it picks follows from
    /// every kind of state: an earlier row and an earlier block, both picked by the recurrence, the
    /// convolution's rows and the drafter.
    fn step(m: &mut Memory, of: &PromptState, row: u64, token: i32) -> i32 {
        let ([kv, index, blocks], [recurrence, conv], [draft]) = (&of.rows[..], &of.state[..], &of.drafter[..]) else { panic!() };
        let (k, v, keys, entries) = (kv.caches[0], kv.caches[1], index.caches[0], blocks.caches[0]);
        let (recurrence, conv, draft) = (*recurrence, *conv, *draft);
        // (each head's rows lie together in a chunk)
        let key = |row: u64, head: u64| (row / CHUNK * 2 + head) * CHUNK + row % CHUNK;
        let word = |b: [u8; 8]| u64::from_le_bytes(b);
        let mut seen = vec![word(m.get(recurrence, 0)), token as u64];
        seen.extend((0..3).map(|i| word(m.get(conv, 16 * i))));
        let earlier = if row > 0 { seen[0] % row } else { 0 };
        if row > 0 {
            seen.extend([word(m.get(k, 2 * earlier)), word(m.get(v, 2 * earlier + 1)), word(m.get(keys, key(earlier, 1)))]);
        }
        if let Some(block) = seen[0].checked_rem(row / 64) {
            seen.push(word(m.get(entries, 16 * block + 7)));
        }
        let h = mix(&seen);
        for i in 0..2 {
            m.put(k, 2 * row + i, mix(&[h, i]).to_le_bytes());
            m.put(v, 2 * row + i, mix(&[h, 2 + i]).to_le_bytes());
            m.put(keys, key(row, i), mix(&[h, 4 + i]).to_le_bytes());
        }
        if row % 64 == 63 {
            (0..16).for_each(|i| m.put(entries, row / 64 * 16 + i, mix(&[h, 6 + i]).to_le_bytes()));
        }
        m.put(recurrence, 0, h.to_le_bytes());
        m.put(conv, 16 * (row % 3), mix(&[h, 99]).to_le_bytes());
        let d = mix(&[word(m.get(draft, 0)), h]);
        m.put(draft, 0, d.to_le_bytes());
        (mix(&[h, d]) % 5000) as i32
    }

    /// A load of that family. Its first state is the one prompts are read on; with several lanes each has
    /// its own behind it.
    struct Load {
        memory: Memory,
        all: Span,
        reads: PromptState,
        lanes: Vec<(PromptState, Vec<Span>)>,
        shelf: (PromptState, Span),
        tables: Vec<PrefixCache>,
        hosts: Vec<HostSide>,
        files: Option<Files>,
    }

    impl Load {
        fn new(lanes: usize, rows: u64, host: u64, dir: Option<&Path>) -> Self {
            let bytes = 8 << 20;
            let (all, mut from) = (Arena::hbm(BASE, bytes).unwrap().backing(), 0);
            let reads = family(all, &mut from, rows.next_multiple_of(4096), true);
            reads.check().unwrap();
            let each = reads.each();
            let own = |from: &mut u64| match lanes {
                1 => reads.clone(),
                _ => {
                    let own = family(all, from, rows, true);
                    let caches: Vec<Span> = own.rows.iter().flat_map(|r| r.caches.clone()).collect();
                    reads.at(&caches, &own.parts().copied().collect::<Vec<_>>()).unwrap()
                }
            };
            let place = |from: &mut u64| {
                *from += each;
                all.subspan(*from - each, each).unwrap()
            };
            let lanes: Vec<_> = (0..lanes).map(|_| (own(&mut from), (0..KEPT).map(|_| place(&mut from)).collect::<Vec<_>>())).collect();
            let shelf = (family(all, &mut from, 2 * CHUNK, false), place(&mut from));
            // (what no one wrote is no state of anything)
            let mut memory = Memory((0..bytes).map(|i| (i * 37 >> 3) as u8 | 1).collect());
            let layouts: Vec<LaneRows> = lanes.iter().map(|(lane, slots)| lane.lane_rows(slots).unwrap()).collect();
            let hosts = HostSide::lanes_of(host, &layouts, EVERY, &[], &mut PortCopier(&mut memory)).unwrap();
            let hosts: Vec<_> = hosts.into_iter().map(HostSide::fast_copies).collect();
            let tables = lanes.iter().map(|_| PrefixCache::new(EVERY, KEPT as u64, each, true, 0)).collect();
            let files = dir.and_then(|dir| {
                let (cfg, store) = of_test(dir, Some(SaveAt::Last));
                let of = || lanes[0].0.contents_of(lanes[0].0.lane_rows(&lanes[0].1)?);
                Files::open(Some(&cfg), Some(&hosts), of, EVERY, |_, _| Ok(vec![store.with_drafter("one".into())])).unwrap()
            });
            Self { memory, all, reads, lanes, shelf, tables, hosts, files }
        }

        /// Reads the rows `from ..` of `prompt`, keeping what `keep` says at the end of each tile of `EVERY`,
        /// and writes a reply of 100 tokens, a later one with a state no copy has seen.
        fn read(&mut self, lane: usize, prompt: &[i32], from: u64, plan: &Plan) -> Vec<i32> {
            let mut next = 0;
            let within = [self.all; 2];
            let kept = self.reads.kept_pairs(&self.lanes[lane].1, within).unwrap();
            for row in from..prompt.len() as u64 {
                next = step(&mut self.memory, &self.reads, row, prompt[row as usize]);
                if let Some(slot) = (row + 1).is_multiple_of(EVERY).then(|| plan.capture_at((row + 1) / EVERY)).flatten() {
                    self.memory.copy(&kept[slot], false);
                }
            }
            if self.lanes.len() > 1 {
                let pairs = self.reads.stage_pairs(&self.lanes[lane].0, None, within).unwrap();
                pairs.save.iter().chain(&pairs.chunks).for_each(|p| self.memory.copy(p, false));
            }
            let mut reply = vec![];
            for i in 0..100 {
                reply.push(next);
                next = step(&mut self.memory, &self.lanes[lane].0, prompt.len() as u64 + i, next);
            }
            reply
        }

        /// Puts the rows `.. rows` of a lane, whose state behind them is in its slot `slot`, where prompts are
        /// read, over what another prompt left there.
        fn resume(&mut self, lane: usize, rows: u64, slot: Option<usize>) {
            let within = [self.all; 2];
            let first: Vec<Span> = self.reads.parts().copied().collect();
            first.iter().for_each(|&s| self.memory.at(s).fill(0));
            if self.lanes.len() > 1 {
                self.reads.caches().unwrap().caches.iter().for_each(|&s| self.memory.at(s).fill(0xa5));
                let pairs = self.reads.stage_pairs(&self.lanes[lane].0, None, within).unwrap();
                pairs.chunks.iter().take(rows.div_ceil(CHUNK) as usize).for_each(|p| self.memory.copy(p, true));
            }
            if let Some(slot) = slot {
                first.iter().for_each(|&s| self.memory.at(s).fill(0xa5));
                let kept = self.reads.kept_pairs(&self.lanes[lane].1, within).unwrap();
                self.memory.copy(&kept[slot], true);
            }
        }

        /// A request in `lane`: the rows it did not read, and its reply.
        fn ask(&mut self, lane: usize, prompt: &[i32]) -> (u64, Vec<i32>) {
            let table = &mut self.tables[lane];
            let above = table.peek(prompt, &[], true, false).resume;
            if let Some(file) = self.files.as_ref().and_then(|f| f.fetch(prompt.to_vec(), vec![], above)) {
                assert!(file.done(Duration::from_secs(60)));
            }
            let back = self.hosts[lane].begin_with(&mut PortCopier(&mut self.memory), table, prompt, &[], true, 0).unwrap();
            let plan = table.plan_from(prompt, &[], true, false, back);
            self.hosts[lane].started(plan.resume, false);
            self.resume(lane, plan.resume, plan.resume_slot);
            let reply = self.read(lane, prompt, plan.resume, &plan);
            let (table, rows) = (&mut self.tables[lane], prompt.len() as u64);
            table.tiles_done(prompt, &[], rows / EVERY);
            table.prefill_end(prompt, &[], rows);
            table.request_end(true, rows);
            self.hosts[lane].read(rows);
            self.hosts[lane].ended(true);
            self.hosts[lane].save(&mut PortCopier(&mut self.memory), table, &mut || false).unwrap();
            (plan.resume, reply)
        }
    }

    /// A family with a recurrence, sparse attention, an indexer and a drafter is served by its description
    /// alone: a chat goes on from a kept position, from host memory, from a file of a load with another
    /// context and number of lanes, and from a shelf, with the tokens of a cold read each time.
    #[test]
    fn a_family_with_a_recurrence_and_sparse_attention_goes_on_from_every_place_as_if_read_cold() {
        let ids = |n: i32, salt: i32| (0..n).map(|i| (i * 7 + salt * 131) % 5000).collect::<Vec<i32>>();
        let (first, other) = (ids(1_500, 1), ids(1_700, 2));
        let next = [&first[..], &ids(90, 3)].concat();
        let cold = |prompt: &[i32]| {
            let (rows, reply) = Load::new(1, 4096, 0, None).ask(0, prompt);
            assert_eq!(rows, 0);
            reply
        };
        let (want, want_other) = (cold(&next), cold(&other));
        assert_ne!(want, want_other);
        let kept = first.len() as u64 / EVERY * EVERY;
        let dir = std::env::temp_dir().join(format!("gaudium-prompt-state-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let there = || std::fs::read_dir(&dir).unwrap().flatten().any(|f| f.path().extension().is_some_and(|e| e == "prompt"));

        for lanes in [1, 3] {
            // from the card, with nothing else to go on from
            let mut load = Load::new(lanes, 4096, 0, None);
            let lane = lanes - 1;
            load.ask(lane, &first);
            assert_eq!(load.ask(lane, &next), (kept, want.clone()), "{lanes} lanes, kept on the card");
            // from host memory, behind another chat in the same lane
            let mut load = Load::new(lanes, 4096, 1 << 30, None);
            load.ask(lane, &first);
            assert_eq!(load.ask(lane, &other), (0, want_other.clone()), "{lanes} lanes");
            assert_eq!(load.ask(lane, &next), (kept, want.clone()), "{lanes} lanes, host memory");
            // and in another lane than the one it was read in
            load.ask(lane, &other);
            assert_eq!(load.ask(0, &next).1, want, "{lanes} lanes, host memory, another lane");
        }

        // a file of a load with one lane, for one with three and twice the context
        let mut load = Load::new(1, 4096, 1 << 30, Some(&dir));
        load.ask(0, &first);
        assert!((0..6_000).any(|_| there() || { std::thread::sleep(Duration::from_millis(5)); false }), "no file");
        drop(load);
        let mut load = Load::new(3, 8192, 1 << 30, Some(&dir));
        // (a card that reads far slower than any drive gives)
        load.files.as_ref().unwrap().speed().note(0, 10_000, Duration::from_secs(100));
        assert_eq!(load.ask(2, &next), (kept, want.clone()), "a file");
        drop(load);
        std::fs::remove_dir_all(&dir).unwrap();

        // a shelf: a chat leaves lane 0 and goes on in lane 1, with nothing left of it in the first
        let mut load = Load::new(2, 4096, 0, None);
        load.ask(0, &first);
        let slot = load.tables[0].plan(&next, &[], true, false).resume_slot.unwrap();
        let within = [load.all; 2];
        let (shelf, place) = load.shelf.clone();
        let shelf = load.reads.at(&shelf.caches().unwrap().caches, &[]).unwrap();
        assert_eq!((load.reads.shelves(1).rows, shelf.caches().unwrap().chunks), (4096, 2));
        load.resume(0, kept, Some(slot));
        let (on_shelf, state) = (load.reads.stage_pairs(&shelf, None, within).unwrap(), load.reads.kept_pairs(&[place], within).unwrap());
        assert!(on_shelf.save.is_empty());
        on_shelf.chunks.iter().chain(&state).for_each(|p| load.memory.copy(p, false));
        assert_eq!(load.ask(0, &other).1, want_other);
        load.resume(0, 0, None);
        on_shelf.chunks.iter().chain(&state).for_each(|p| load.memory.copy(p, true));
        assert_eq!(load.read(1, &next, kept, &Plan::default()), want, "a shelf");
    }

    /// What no reader could take is refused before anything is prepared.
    #[test]
    fn a_description_that_names_a_byte_twice_or_rows_no_chunk_holds_is_refused() {
        let (all, mut from) = (Arena::hbm(BASE, 8 << 20).unwrap().backing(), 0);
        let good = family(all, &mut from, 4096, true);
        good.check().unwrap();
        let bad = |change: fn(&mut PromptState)| {
            let mut of = good.clone();
            change(&mut of);
            of.check().unwrap_err()
        };
        assert!(bad(|s| s.state.push(s.drafter[0])).contains("overlap"));
        assert!(bad(|s| s.state[0] = s.rows[0].caches[1]).contains("overlap"));
        assert!(bad(|s| s.every = 384).contains("positions"));
        assert!(bad(|s| s.group = 96).contains("positions"));
        assert!(bad(|s| s.rows[2].chunk_rows = 768).contains("chunk"));
        assert!(bad(|s| s.rows[1].row_bytes = 4).contains("rows"));
        assert!(bad(|s| s.rows.clear()).contains("no K/V rows"));
        // a lane that lacks a cache, or whose state has another size
        let caches = good.caches().unwrap().caches;
        assert!(good.at(&caches[1..], &[]).is_err());
        assert!(good.at(&caches, &good.state).is_err());
    }
}
