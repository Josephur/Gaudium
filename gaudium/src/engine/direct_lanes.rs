//! Lanes that read their prompts with the one-lane prompt programs of their family.
//!
//! A prepared program names fixed addresses, so a family has one set of prompt programs, on one
//! lane's caches: the staging. A lane's prompt is read there tile by tile and copied into the
//! lane's own caches when it is complete. When another lane's tile comes first, the rows read so
//! far move out and that lane's move in ([`LaneStage`]). [`LaneLoop`] gives the card to one prompt
//! tile or one step of the decoding lanes at a time, as the shared slice schedule says.
//!
//! A family supplies its programs through [`LaneEngine`], and what the staging holds as pairs of
//! spans: the caches in chunks of rows, and any state beside them (sliding-window rings, a
//! recurrence), which moves whole.
use crate::{
    core::lanes::LaneTable,
    engine::{
        direct_batch_pick::{pick_alone, HostRows, Lane, Picks},
        direct_batch_worker::{BatchLaneAdmit, BatchLaneStepResult},
        direct_files::{Fetch, Files},
        direct_host::{Copies, HostSide},
        direct_prefix,
        lane_reuse::{Kept, LaneReuse, Shelves},
        lane_slices::{Slice, SliceDriver, SlicedLanes, Turn},
        qwen3::{park_tier::ParkReport, prefix_cache::{ImageId, PrefixStats}, KV_CHUNK},
        EngineConfig, GenParams,
    },
};
use g2cf_exec::{
    arena::Span,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag},
    tpc::Element,
};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type ServerLane = Lane<u32>;

/// The command pool's state, for a refusal at load: a set of lanes whose programs do not fit
/// beside one another says how far it got.
pub(super) fn pool_note(session: &DagSession) -> String {
    let fp = session.command_footprint();
    format!(
        " (command pages: {} in use, {} free of {}; {} kernel windows)",
        fp.command_pages,
        session.free_command_pages(),
        session.total_command_pages(),
        fp.kernel_windows,
    )
}

/// `cfg` for several lanes. Beside the context asked for come one kept prompt position a lane, if any
/// are `asked` for, then the widest prompt tiles (`may`: this model has them), then the other kept
/// positions: without one a follow-up reads its whole chat again. A context the card has no room for
/// is refused with the largest one that fits. `card`: the HBM a load may plan.
// TODO(rusty-bends-overhaul): a context is refused only if its plan without optional programs and
// kept positions does not fit, and the one named instead fits.
pub(super) fn lanes_config(
    cfg: &EngineConfig,
    card: u64,
    asked: u64,
    may: bool,
    plan: impl Fn(&EngineConfig) -> std::result::Result<u64, String>,
) -> std::result::Result<EngineConfig, String> {
    super::direct_files::check_lanes(cfg)?;
    let with = |max_ctx: u64, tall: bool, prefix_slots: u64| EngineConfig {
        max_ctx,
        direct_tall: Some(tall),
        prefix_slots,
        park: None,
        park_told: None,
        prompt_store: None,
        probes_file: None,
        ..cfg.clone()
    };
    let fits = |max_ctx, tall, kept| plan(&with(max_ctx, tall, kept)).is_ok_and(|n| n <= card);
    let some = [true, false].into_iter().flat_map(|tall| (1..=asked).rev().map(move |kept| (tall, kept)));
    for (n, (tall, kept)) in some.chain([(true, 0), (false, 0)]).filter(|c| may || !c.0).enumerate() {
        // (planning takes a while: where the least does not fit, nothing between does)
        if n == 1 && !fits(cfg.max_ctx, false, 0) {
            break;
        }
        if fits(cfg.max_ctx, tall, kept) {
            if kept < asked {
                direct_prefix::note(format!(
                    "[gaudium] Direct lanes prefix cache: {kept} of {asked} kept prompt positions a lane fit beside {} lanes of {} positions{}",
                    cfg.lanes, cfg.max_ctx, if kept == 0 { ", so every request reads its whole prompt" } else { "" },
                ));
            }
            let kept = EngineConfig { park: cfg.park, park_told: cfg.park_told, prompt_store: cfg.prompt_store.clone(), ..with(cfg.max_ctx, tall, kept) };
            return Ok(with_shelves(kept, card, plan));
        }
    }
    let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
    let why = match plan(&with(cfg.max_ctx, false, 0)) {
        Ok(n) => format!("they need {:.2} GiB of HBM and a load may take {:.2}", gib(n), gib(card)),
        Err(e) => e,
    };
    let (mut low, mut high) = (0, cfg.max_ctx / KV_CHUNK);
    while high - low > 1 {
        let mid = (low + high) / 2;
        if fits(mid * KV_CHUNK, false, 0) { low = mid } else { high = mid }
    }
    let least = if low == 0 { "no context fits that many lanes".into() } else {
        let ctx = low * KV_CHUNK;
        format!("the largest context that fits is {ctx} positions a lane ({} in total)", ctx * cfg.lanes)
    };
    Err(format!("{} lanes of {} positions do not fit: {why}; {least}", cfg.lanes, cfg.max_ctx))
}

/// 0: several lanes keep prompts in the lanes alone ([`stores`]).
pub(crate) const STORES: &str = "GAUDIUM_LANE_STORES";

/// Whether a load of `lanes` keeps prompts on shelves (`--prefix-park-gb`), in host memory
/// (`--cache-ram`) and on disk (`--prompt-store`) too. [`STORES`] turns it off for several lanes.
// TODO(rusty-bends-overhaul): several lanes told so hold no prompt outside their own rows.
pub(crate) fn stores(lanes: u64) -> bool {
    lanes <= 1 || stores_told(std::env::var(STORES).ok().as_deref())
}

fn stores_told(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Most shelves of a load.
const MAX_SHELVES: u64 = 64;

/// `cfg`, which `plan` fits, with the shelves for parked prompts it asks for (`--prefix-park-gb`): as
/// many as that size holds and `card` has left. It is told their count and rows as a worker is, which
/// has settled the same tiles and positions as its parent without them and keeps what it was told.
// TODO(rusty-bends-overhaul): the plan with the shelves takes no more than `card`, they take no more
// than was asked, and a load that fits without them is never refused with them.
fn with_shelves(cfg: EngineConfig, card: u64, plan: impl Fn(&EngineConfig) -> std::result::Result<u64, String>) -> EngineConfig {
    if cfg.park_told.is_some() {
        return EngineConfig { park: None, ..cfg };
    }
    let bare = EngineConfig { park: None, ..cfg };
    let Some(ask) = cfg.park else { return bare };
    let told = |n: u64| EngineConfig { park_told: Some((n, ask.rows)), ..bare.clone() };
    let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
    let off = |why: String| direct_prefix::note(format!("[gaudium] Direct lanes prefix park: off: {why}"));
    if !stores(bare.lanes) {
        off(format!("{STORES}=0 keeps the prompts of several lanes in the lanes alone"));
        return bare;
    }
    if bare.prefix_slots == 0 {
        off("it parks the positions prompt reuse keeps, and this load keeps none".into());
        return bare;
    }
    let base = plan(&bare).unwrap_or(card);
    let one = match plan(&told(1)) {
        Ok(n) if n > base => n - base,
        Ok(_) => {
            off("the lanes of this model have no places for parked prompts yet".into());
            return bare;
        }
        Err(e) => {
            off(e);
            return bare;
        }
    };
    let most = (ask.bytes / one).min(MAX_SHELVES);
    let mut n = most.min(card.saturating_sub(base) / one);
    while n > 0 && !plan(&told(n)).is_ok_and(|all| all <= card && all - base <= ask.bytes) {
        n -= 1;
    }
    if n == 0 {
        off(format!("a place for {} rows takes {:.2} GiB, {:.2} are asked for and {:.2} are left", ask.rows, gib(one), gib(ask.bytes), gib(card.saturating_sub(base))));
        return bare;
    }
    direct_prefix::note(format!("[gaudium] Direct lanes prefix park: {n} of {most} places for {} rows beside the lanes, {:.2} GiB each", ask.rows, gib(one)));
    told(n)
}

/// What a load of several lanes keeps of its prompts, as its HBM plan and its layout take it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaneKeep {
    /// Positions of each lane.
    pub slots: u64,
    /// Shelves beside the lanes, each with one position.
    pub shelves: u64,
    /// The rows of a shelf.
    pub rows: u64,
}

impl LaneKeep {
    /// What `cfg` is told to keep. A shelf has whole chunks of `chunk` rows, or the whole context.
    // TODO(rusty-bends-overhaul): a chunk of a shelf is a whole chunk of a lane's cache.
    pub(crate) fn of(cfg: &EngineConfig, chunk: u64) -> Self {
        let (shelves, rows) = cfg.park_told.unwrap_or_default();
        let rows = rows.next_multiple_of(chunk).min(cfg.max_ctx);
        let bare = Self { slots: cfg.prefix_slots, ..Self::default() };
        if shelves == 0 || rows == 0 || bare.slots == 0 { bare } else { Self { shelves, rows, ..bare } }
    }

    /// The places of kept positions: every lane's, then one of each shelf.
    pub(crate) fn places(&self, lanes: u64) -> u64 {
        lanes * self.slots + self.shelves
    }
}

/// Largest single staging copy, and copies per program (as prefix parking runs them).
pub(super) const STAGE_COPY: u64 = 32 << 20;
pub(super) const STAGE_COPIES_PER_PROGRAM: usize = 32;

/// What moves between the staging and one lane, as `(staging, lane)` pairs of equal size.
#[derive(Default)]
pub(super) struct StagePairs {
    /// The state beside the caches, in each of the forms it is copied out in (a recurrence that
    /// swaps two banks has a form per bank) and in each it is copied in.
    pub save: Vec<Vec<(Span, Span)>>,
    pub load: Vec<Vec<(Span, Span)>>,
    /// The caches, a list for every chunk of rows.
    pub chunks: Vec<Vec<(Span, Span)>>,
    /// Rows of the staging's caches that the steps of the other lanes write over in an idle lane's,
    /// with a place for them beside that lane's caches: they come back behind its chunks.
    pub spared: Vec<(Span, Span)>,
    /// The allocations of the two sides, where evenly spaced pairs are to move in one transfer
    /// (`direct_prefix::transfers`); else each pair is copied for itself.
    pub within: Option<[Span; 2]>,
}

impl StagePairs {
    /// Command pages of the programs [`LaneStage::prepare`] makes of these pairs.
    // TODO(rusty-bends-overhaul): never below the pages the copies take, one a transfer.
    pub(super) fn pages(&self) -> Result<usize> {
        let sum = |lists: &[Vec<(Span, Span)>]| lists.iter().map(|list| copy_pages(list, self.within)).sum::<Result<usize>>();
        Ok(sum(&self.save)? + sum(&self.load)? + 2 * (sum(&self.chunks)? + copy_pages(&self.spared, self.within)?))
    }
}

/// Command pages of the copies of `pairs`, one way.
pub(super) fn copy_pages(pairs: &[(Span, Span)], within: Option<[Span; 2]>) -> Result<usize> {
    Ok(match within {
        Some(within) => direct_prefix::transfers(pairs, within)?.len(),
        None => stage_pieces(pairs, true)?.len(),
    })
}

/// Copy programs between the staging and one lane, one way: the state in each form, then one set
/// per chunk. Rows `0..r` take a form of the state, chunks `0..ceil(r / chunk rows)` and the spared
/// rows, in that order.
struct StageCopies {
    state: Vec<Vec<PreparedDag>>,
    chunks: Vec<Vec<PreparedDag>>,
    spared: Vec<PreparedDag>,
}

impl StageCopies {
    /// `form`: that of the state (`None`: the rows alone).
    fn programs(&self, rows: usize, chunk_rows: usize, form: Option<usize>) -> impl Iterator<Item = &PreparedDag> {
        let n = rows.div_ceil(chunk_rows).min(self.chunks.len());
        form.and_then(|f| self.state.get(f)).into_iter().chain(&self.chunks[..n]).flatten().chain(&self.spared)
    }

    fn release(self, session: &mut DagSession) {
        for d in self.state.into_iter().chain(self.chunks).flatten().chain(self.spared) {
            let _ = session.release(d);
        }
    }
}

/// `(src, dst)` pieces of at most [`STAGE_COPY`] bytes, `save`: staging to lane, else back.
// TODO(rusty-bends-overhaul): the pieces of a pair tile it exactly, in order, src and dst alike.
pub(super) fn stage_pieces(pairs: &[(Span, Span)], save: bool) -> Result<Vec<(Span, Span)>> {
    let mut out = Vec::new();
    for &(staging, lane) in pairs {
        let (from, to) = if save { (staging, lane) } else { (lane, staging) };
        let mut off = 0;
        while off < from.bytes() {
            let n = (from.bytes() - off).min(STAGE_COPY);
            out.push((from.subspan(off, n)?, to.subspan(off, n)?));
            off += n;
        }
    }
    Ok(out)
}

fn stage_programs(session: &mut DagSession, pairs: &[(Span, Span)], within: Option<[Span; 2]>, save: bool) -> Result<Vec<PreparedDag>> {
    if let Some(within) = within {
        return direct_prefix::programs(session, &direct_prefix::transfers(pairs, within)?, save);
    }
    direct_prefix::each(
        session,
        stage_pieces(pairs, save)?.chunks(STAGE_COPIES_PER_PROGRAM),
        |session, batch| {
            let nodes = batch
                .iter()
                .map(|&(a, b)| {
                    let op = EdmaTransfer::linear(a, b, u32::try_from(a.bytes())?, Element::U32)?;
                    Ok(Node { op: Operation::Edma(op), after: vec![] })
                })
                .collect::<Result<Vec<_>>>()?;
            let program = session.prepare(|_| Ok(nodes))?;
            session.verify_program(&program)?;
            Ok(program)
        },
        |s, p| direct_prefix::release(s, [p]),
    )
}

/// The staging of one engine: which lane's rows it holds, and per lane the copies out of it
/// (`save`) and into it (`load`).
pub(super) struct LaneStage {
    chunk_rows: usize,
    save: Vec<StageCopies>,
    load: Vec<StageCopies>,
    /// `[save, load]` of the staging's state and each kept position's place.
    kept: Vec<[Vec<PreparedDag>; 2]>,
    held: Staging,
    /// The form of the state held (see [`StagePairs`]).
    form: usize,
}

impl LaneStage {
    /// The copies of every place, the `lanes` and then the `shelves`; `pairs`: what moves for a place. A
    /// chunk holds `chunk_rows` rows. `kept`: the staging's state (in form 0) and its place, of every
    /// position kept with one. Shelves whose copies the command space has no room for are left out
    /// ([`Self::places`]).
    pub(super) fn prepare(
        session: &mut DagSession,
        lanes: usize,
        shelves: usize,
        chunk_rows: usize,
        pairs: impl Fn(usize) -> Result<StagePairs>,
        kept: &[Vec<(Span, Span)>],
    ) -> Result<Self> {
        let mut within = None;
        let (mut save, mut load) = (Vec::new(), Vec::new());
        for lane in 0..lanes {
            let p = pairs(lane)?;
            within = p.within;
            if p.save.iter().chain(&p.load).chain(&p.chunks).flatten().chain(&p.spared).any(|(a, b)| a.bytes() != b.bytes()) {
                return Err("a staging copy changes size".into());
            }
            for (way, state, is_save) in [(&mut save, &p.save, true), (&mut load, &p.load, false)] {
                let mut all = |lists: &[Vec<(Span, Span)>]| lists.iter().map(|pairs| stage_programs(session, pairs, p.within, is_save)).collect::<Result<Vec<_>>>();
                let (state, chunks) = (all(state)?, all(&p.chunks)?);
                way.push(StageCopies { state, chunks, spared: stage_programs(session, &p.spared, p.within, is_save)? });
            }
        }
        let per_shelf = if kept.is_empty() { 0 } else { shelves };
        let (of_lanes, of_shelves) = kept.split_at(kept.len() - per_shelf);
        let mut kept = of_lanes
            .iter()
            .map(|pairs| Ok([stage_programs(session, pairs, within, true)?, stage_programs(session, pairs, within, false)?]))
            .collect::<Result<Vec<_>>>()?;
        let (parked, full) = direct_prefix::as_many(session, shelves as u64, |session, i| {
            let p = pairs(lanes + i)?;
            let mut lists: Vec<(&[(Span, Span)], Option<[Span; 2]>)> = p.chunks.iter().map(|c| (c.as_slice(), p.within)).collect();
            lists.extend(of_shelves.get(i).map(|s| (s.as_slice(), within)));
            let mut done = Vec::new();
            for (list, within) in lists {
                match direct_prefix::both_ways(session, |s, is_save| stage_programs(s, list, within, is_save)) {
                    Ok(both) => done.push(both),
                    Err(e) => {
                        direct_prefix::release(session, done.into_iter().flatten().flatten())?;
                        return Err(e);
                    }
                }
            }
            Ok((done, p.chunks.len()))
        })?;
        if full.is_some() {
            direct_prefix::note(format!("[gaudium] Direct lanes prefix park: {} of {shelves} places: the copies of the next one do not fit{}", parked.len(), pool_note(session)));
        }
        for (mut done, chunks) in parked {
            kept.extend(done.split_off(chunks));
            let (out, back) = done.into_iter().map(|[s, l]| (s, l)).unzip();
            save.push(StageCopies { state: vec![], chunks: out, spared: vec![] });
            load.push(StageCopies { state: vec![], chunks: back, spared: vec![] });
        }
        Ok(Self { chunk_rows, save, load, kept, held: Staging::default(), form: 0 })
    }

    /// The places it has copies of: the lanes and the shelves behind them.
    pub(super) fn places(&self) -> usize {
        self.save.len()
    }

    /// The staging takes lane `lane`'s rows `0..rows` for its next tile, and the lane whose rows it
    /// held gets them back. `form`: the one lane `lane`'s state was saved in. Whether the prompt
    /// starts here (`rows` is 0): the staging then holds what the last one left.
    pub(super) fn stage(&mut self, session: &mut DagSession, lane: usize, rows: usize, form: usize) -> Result<bool> {
        let fresh = rows == 0;
        let moves = self.held.stage(lane, rows)?;
        let out = moves.save.into_iter().flat_map(|(held, r)| self.save[held].programs(r, self.chunk_rows, Some(self.form)));
        let back = moves.load.into_iter().flat_map(|(l, r)| self.load[l].programs(r, self.chunk_rows, Some(form)));
        run_all(session, out.chain(back).collect())?;
        self.form = form;
        Ok(fresh)
    }

    /// The staging takes rows `0..rows` of lane `from`'s caches, and the state kept in `slot`, for
    /// the prompt lane `lane` starts to read; the lane whose rows it held gets them back.
    pub(super) fn resume(&mut self, session: &mut DagSession, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
        let moves = self.held.stage(lane, rows)?;
        let out = moves.save.into_iter().flat_map(|(held, r)| self.save[held].programs(r, self.chunk_rows, Some(self.form)));
        let back = self.load[from].programs(rows, self.chunk_rows, None);
        let state = self.kept.get(slot).into_iter().flat_map(|k| &k[1]);
        run_all(session, out.chain(back).chain(state).collect())?;
        self.form = 0;
        Ok(())
    }

    /// Copies the first `rows` rows of place `from` to place `to`, which no step writes to, and the state
    /// between the slots `state`: through the staging, and the lane whose rows it held gets them back.
    // TODO(rusty-bends-overhaul): the rows lie inside the caches of both places, and the staging holds
    // no lane's rows afterwards.
    pub(super) fn park(&mut self, session: &mut DagSession, from: usize, to: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
        let most = |copies: &[StageCopies], p: usize| copies.get(p).map_or(0, |c| c.chunks.len() * self.chunk_rows);
        if from == to || rows == 0 || rows > most(&self.load, from).min(most(&self.save, to)) {
            return Err(format!("{rows} rows of place {from} do not fit place {to}").into());
        }
        self.resume(session, to, from, rows, state.map_or(usize::MAX, |s| s[0]))?;
        if let Some([_, slot]) = state {
            self.keep(session, slot)?;
        }
        self.stopped(session, to)?;
        Ok(())
    }

    /// Keeps the staging's state, in form 0, in `slot`.
    pub(super) fn keep(&self, session: &mut DagSession, slot: usize) -> Result<()> {
        run_all(session, self.kept.get(slot).into_iter().flat_map(|k| &k[0]).collect())
    }

    /// A tile read lane `lane`'s rows up to `rows` and left the state in `form`.
    pub(super) fn read(&mut self, lane: usize, rows: usize, form: usize) -> Result<()> {
        self.held.read(lane, rows)?;
        self.form = form;
        Ok(())
    }

    /// Lane `lane`'s prompt rows `0..rows` are all read: copies them, and the state in `form`,
    /// into its own caches.
    pub(super) fn done(&mut self, session: &mut DagSession, lane: usize, rows: usize, form: usize) -> Result<()> {
        let (lane, rows) = self.held.done(lane, rows)?;
        run_all(session, self.save[lane].programs(rows, self.chunk_rows, Some(form)).collect())
    }

    /// Lane `lane`'s prompt is read no further. The rows read so far go to its own caches if the
    /// staging holds them, and what it then still holds is the state behind them (`true`).
    pub(super) fn stopped(&mut self, session: &mut DagSession, lane: usize) -> Result<bool> {
        let rows = self.held.0.filter(|h| h.0 == lane).map(|h| h.1);
        self.held.dropped(lane);
        if let Some(rows) = rows.filter(|&r| r > 0) {
            run_all(session, self.save[lane].programs(rows, self.chunk_rows, None).collect())?;
        }
        Ok(rows.is_some())
    }

    /// Lane `lane`'s prompt is given up: the staging holds nothing of it to keep.
    pub(super) fn dropped(&mut self, lane: usize) {
        self.held.dropped(lane);
    }

    pub(super) fn release(self, session: &mut DagSession) {
        for c in self.save.into_iter().chain(self.load) {
            c.release(session);
        }
        for d in self.kept.into_iter().flatten().flatten() {
            let _ = session.release(d);
        }
    }
}

fn run_all(session: &mut DagSession, programs: Vec<&PreparedDag>) -> Result<()> {
    if !programs.is_empty() {
        session.run_sequence(&programs)?;
    }
    Ok(())
}

/// The lane whose prompt rows `0..rows` the staging caches hold.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Staging(Option<(usize, usize)>);

/// The copies that stage a lane: lane `save.0`'s rows `0..save.1` out of the staging caches into
/// that lane's own, then lane `load.0`'s rows `0..load.1` in.
#[derive(Debug, Default, PartialEq, Eq)]
struct StageMoves {
    save: Option<(usize, usize)>,
    load: Option<(usize, usize)>,
}

impl Staging {
    /// The staging caches are to hold lane `lane`'s rows `0..rows` for its next tile.
    // TODO(rusty-bends-overhaul): after `stage(lane, rows)` the staging caches hold exactly lane
    // `lane`'s rows 0..rows, and every lane whose held rows they lost has them in its own caches.
    fn stage(&mut self, lane: usize, rows: usize) -> std::result::Result<StageMoves, String> {
        match self.0 {
            Some((held, r)) if held == lane => {
                if r != rows {
                    return Err(format!("lane {lane} resumes its prompt at row {rows}, staged at {r}"));
                }
                Ok(StageMoves::default())
            }
            held => {
                self.0 = Some((lane, rows));
                Ok(StageMoves { save: held, load: (rows > 0).then_some((lane, rows)) })
            }
        }
    }

    /// A tile of lane `lane` read its rows up to `rows`.
    fn read(&mut self, lane: usize, rows: usize) -> std::result::Result<(), String> {
        match self.0 {
            Some((held, r)) if held == lane && r < rows => {
                self.0 = Some((lane, rows));
                Ok(())
            }
            other => Err(format!("lane {lane} read a tile to row {rows}, staged {other:?}")),
        }
    }

    /// Lane `lane`'s prompt rows `0..rows` are all read: the copy into its own caches.
    fn done(&mut self, lane: usize, rows: usize) -> std::result::Result<(usize, usize), String> {
        if self.0 != Some((lane, rows)) {
            return Err(format!("lane {lane} ends its prompt at row {rows}, staged {:?}", self.0));
        }
        self.0 = None;
        Ok((lane, rows))
    }

    /// Lane `lane`'s prompt was cancelled: the staging caches hold nothing to keep.
    fn dropped(&mut self, lane: usize) {
        if self.0.is_some_and(|(held, _)| held == lane) {
            self.0 = None;
        }
    }
}

/// Tiles left of a prompt with `rows` tiled rows of which `done` are read.
pub(super) fn tiles_left(rows: usize, done: usize, tile: usize) -> u64 {
    rows.saturating_sub(done).div_ceil(tile) as u64
}

/// A lane whose prompt the tiled prompt programs read: rows `0..done` of its `rows` are read.
struct Prefilling {
    lane: ServerLane,
    rows: usize,
    done: usize,
    /// Rows of the widest tile.
    tile: usize,
    /// It has begun: `done` counts from the rows it goes on from.
    begun: bool,
    /// Before that, the rows it would go on from.
    expected: usize,
}

/// How much of a prompt one turn reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stride {
    /// No lane writes, so nobody waits: two tiles may run together.
    Free,
    /// One tile.
    Tile,
    /// Half a tile, where the engine has one: lanes write, and a whole one takes long here.
    Half,
}

/// Bytes of a prompt that go to or from host memory between two steps of other lanes: 20 to 40 ms.
const HOST_SLICE: u64 = 64 << 20;

/// The longest a prompt tile may keep writing lanes waiting before it is halved.
const LONG_TILE: Duration = Duration::from_millis(200);

/// From which row on a whole prompt tile takes longer than [`LONG_TILE`], by the tiles read so far:
/// a tile takes longer the more rows are before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TilePace(Option<usize>);

impl TilePace {
    // TODO(rusty-bends-overhaul): a tile is halved only while lanes write, and only from a row on
    // where a tile was measured to take long.
    fn stride(self, base: usize, writing: bool) -> Stride {
        match self.0 {
            _ if !writing => Stride::Free,
            Some(slow) if base >= slow => Stride::Half,
            _ => Stride::Tile,
        }
    }

    /// The rows `from..to` took `took`; a whole tile has `tile`. Two tiles that ran together, or the
    /// short last one, say nothing about one.
    fn read(&mut self, from: usize, to: usize, tile: usize, took: Duration) {
        let rows = to - from;
        if rows > tile || rows * 2 < tile {
            return;
        }
        if took.mul_f64(tile as f64 / rows as f64) > LONG_TILE {
            self.0 = Some(self.0.map_or(from, |slow| slow.min(from)));
        } else if self.0.is_some_and(|slow| from >= slow) {
            self.0 = Some(to);
        }
    }
}

/// The lanes of an engine that reads tiles: whose prompts are read, and the shared slice schedule that gives
/// the card to one prompt tile or one step of the decoding lanes at a time.
struct Tiles {
    drv: SliceDriver,
    table: LaneTable,
    pre: Vec<Option<Prefilling>>,
    /// The rows the lanes keep between requests (`None`: none).
    reuse: Option<LaneReuse>,
    pace: TilePace,
}

impl Tiles {
    fn new(lanes: usize, reuse: Option<LaneReuse>) -> Self {
        Self { drv: SliceDriver::new(lanes), table: LaneTable::new(lanes), pre: (0..lanes).map(|_| None).collect(), reuse, pace: TilePace::default() }
    }

    /// Where each lane's step row goes when it does not decode: behind the rows read of its prompt,
    /// or those it keeps.
    // TODO(rusty-bends-overhaul): a parked row is none a later request goes on from.
    fn parked(&self) -> Vec<u32> {
        let kept = |lane| self.reuse.as_ref().map_or(0, |r| r.held(lane));
        let at = |(lane, p): (usize, &Option<Prefilling>)| p.as_ref().filter(|p| p.begun).map_or_else(|| kept(lane), |p| p.done) as u32;
        self.pre.iter().enumerate().map(at).collect()
    }
}

/// A lane that is to take a verify step behind its `pos` rows: its last token, and how many more of
/// the step's tokens it uses at most.
#[derive(Clone, Copy)]
pub(super) struct Ask<'a> {
    pub lane: usize,
    pub last: i32,
    pub pos: usize,
    pub left: usize,
    pub params: &'a GenParams,
}

/// A verify step of one lane.
pub(super) struct Verified {
    /// What it read: the last token, then the drafts.
    pub input: Vec<i32>,
    /// The card's greedy token behind each row.
    pub greedy: Vec<i32>,
}

/// What the lane loop asks of a batched engine: a family's card engine, or a host model in tests.
pub(super) trait LaneEngine {
    fn lanes(&self) -> usize;
    fn max_ctx(&self) -> usize;
    fn eos_ids(&self) -> &[u32];
    /// The method a reply names.
    fn method(&self) -> &'static str;
    /// The one a reply to this request names.
    fn method_of(&self, _params: &GenParams) -> &'static str {
        self.method()
    }
    /// Whether every decoding lane takes verify steps of its own ([`Self::verify`]) instead of a row
    /// of a step they share ([`Self::step_parked`]). The tiles then read every prompt to its end.
    fn drafts(&self) -> bool {
        false
    }
    /// A verify step of the first lanes of `asks`, at least one: of each its last token, then the
    /// drafts it has. The result has the lanes of the step. A lane that asks for nothing may write
    /// its rows from `parked` of it on, or from ones its engine puts back.
    fn verify(&mut self, _asks: &[Ask<'_>], _parked: &[u32]) -> Result<Vec<Verified>> {
        Err("this engine drafts nothing".into())
    }
    /// The logits behind row `row` of lane `lane` in the last verify step.
    fn verified_row(&mut self, _lane: usize, _row: usize) -> Result<Vec<u8>> {
        Err("this engine drafts nothing".into())
    }
    /// Lane `lane` keeps the first `picked.len()` rows of its last verify step, whose picks these are,
    /// and goes on: at most `left` more tokens.
    fn verify_done(&mut self, _lane: usize, _picked: &[i32], _left: usize, _params: &GenParams) -> Result<()> {
        Err("this engine drafts nothing".into())
    }
    /// Tokens of a logits row as it is stored, and those of them that are the vocabulary.
    fn vocab(&self) -> [usize; 2];
    /// The sampler's draw position for the token that follows row `row`.
    fn draw_at(&self, row: usize) -> usize {
        row
    }
    /// Rows of the widest prompt tile; `None`: the steps read the prompts, one row each.
    fn tile_rows(&self) -> Option<usize>;
    /// Rows of a prompt of `len` tokens that the tiles read; the steps read the others. An engine
    /// whose tiles read them all leaves the logits of the last one in the lane's row
    /// ([`Self::prompt_done`]).
    fn tiled_rows(&self, len: usize) -> usize;
    /// Lane `lane` takes a request (before any of its rows is read).
    fn lane_starts(&mut self, _lane: usize, _request: &mut ServerLane) -> Result<()> {
        Ok(())
    }
    /// Reads the next tile of a prompt from row `base` on; `prompt` ends with its last tiled row.
    /// Returns the rows read by now. `keep`: the next row whose state is to be kept, which a tile
    /// that ends past it loses.
    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize>;
    /// The tiles have read lane `lane`'s rows `0..rows`.
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()>;
    /// Lane `lane`'s prompt is given up, and nothing of it kept.
    fn prompt_dropped(&mut self, lane: usize);
    /// What the lanes keep between requests; one that keeps nothing is asked none of the following.
    fn kept(&self) -> Option<Kept> {
        None
    }
    /// What the rows of lane `lane`'s request hold besides its tokens.
    fn marks(&self, _lane: usize) -> Vec<ImageId> {
        Vec::new()
    }
    /// The next tile of lane `lane`'s prompt starts at row `rows`: the ones before are in lane
    /// `from`'s caches, and the state behind them in `slot`.
    fn resume(&mut self, _lane: usize, _from: usize, _rows: usize, _slot: usize) -> Result<()> {
        Err("this engine keeps no rows between requests".into())
    }
    /// The places beside the lanes that parked prompts go to. A place has a lane's copies
    /// ([`LaneStage`]), behind the lanes', and no part in any step.
    fn shelves(&self) -> Shelves {
        Shelves::default()
    }
    /// Copies the first `rows` rows of lane `lane`'s caches to those of the place `shelf`, and the
    /// state between the slots `state` ([`LaneStage::park`]).
    fn park(&mut self, _lane: usize, _shelf: usize, _rows: usize, _state: Option<[usize; 2]>) -> Result<()> {
        Err("this engine has no place for parked prompts".into())
    }
    /// Whether the state behind the rows read of lane `lane`'s prompt is one every prompt that
    /// starts like it reaches there.
    fn state_is_whole(&self, _lane: usize) -> bool {
        true
    }
    /// Keeps the state behind the rows read last in `slot`.
    fn keep(&mut self, _slot: usize) -> Result<()> {
        Err("this engine keeps no state between requests".into())
    }
    /// Runs `work` with the copies between the lanes' caches and kept states and host memory: of a
    /// loop with host memory behind its lanes ([`LaneLoop::with_host`]).
    fn copies(&mut self, _work: Copies) -> Result<()> {
        Err("this engine copies nothing to host memory".into())
    }
    /// Lane `lane`'s prompt was cancelled: the rows read so far go to its own caches. Whether the
    /// state behind them can still be kept ([`Self::keep`]).
    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        self.prompt_dropped(lane);
        Ok(false)
    }
    /// One batched step: lane `b` reads `tok_ids[b]` at row `cursors[b]` (`-1`: the lane writes
    /// its row at `parked[b]`, or at one its engine puts back, and its output is ignored).
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()>;
    fn argmax_batch(&mut self) -> Result<Vec<u32>>;
    fn logit_rows(&mut self) -> Result<Vec<u8>>;
    /// Progress reports (the live record of each lane).
    fn lane_admitted(&mut self, lane: usize, prompt_len: usize);
    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration);
    fn lane_retired(&mut self, lane: usize);
    fn lanes_stepped(&mut self);
    fn lanes_cleared(&mut self);
}

/// The card side of the slice driver: the engine and the lane states.
struct LaneCard<'a, E> {
    engine: &'a mut E,
    table: &'a mut LaneTable,
    reuse: &'a mut Option<LaneReuse>,
    pace: &'a mut TilePace,
}

/// A prompt as the tables of kept rows compare it.
fn ids(prompt: &[u32]) -> Vec<i32> {
    prompt.iter().map(|&t| t as i32).collect()
}

/// The prompt that lane `lane` holds goes to a shelf when its next request drops it; `report` tells it.
#[allow(clippy::too_many_arguments)]
fn shelve(engine: &mut impl LaneEngine, reuse: &mut LaneReuse, lane: usize, prompt: &[i32], marks: &[ImageId], wanted: bool, report: &mut Option<ParkReport>) -> Result<()> {
    let shelves = reuse.shelves();
    if shelves.count == 0 {
        return Ok(());
    }
    let report = report.get_or_insert_with(ParkReport::default);
    if let Some(park) = reuse.park(lane, prompt, marks, wanted) {
        let began = Instant::now();
        engine.park(lane, park.shelf, park.rows, park.state)?;
        (report.parked, report.park_bytes, report.park_ms) = (true, park.rows as u64 * shelves.row_bytes, began.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

impl<E: LaneEngine> LaneCard<'_, E> {
    /// Lane `lane`'s prompt begins: at the rows a lane keeps of it.
    /// Whether its rows came back from host memory for it.
    fn begin(&mut self, lane: usize, pre: &mut Prefilling) -> Result<bool> {
        pre.begun = true;
        let Some(reuse) = self.reuse else { return Ok(false) };
        // (of the rows the tiles read, the last is always read again)
        let (prompt, marks, wanted) = (ids(&pre.lane.prompt[..pre.rows]), self.engine.marks(lane), pre.lane.params.cache_prompt);
        shelve(self.engine, reuse, lane, &prompt, &marks, wanted, &mut pre.lane.park)?;
        if reuse.has_host() {
            self.engine.copies(&mut |copier| reuse.bring(lane, &prompt, &marks, wanted, copier))?;
        }
        let brought = reuse.has_brought(lane);
        let start = reuse.begin(lane, &prompt, &marks, wanted)?;
        pre.lane.reused = [start.rows, start.common];
        if start.rows > 0 {
            let began = Instant::now();
            self.engine.resume(lane, start.from, start.rows, start.slot)?;
            if let Some(r) = pre.lane.park.as_mut().filter(|_| reuse.is_shelf(start.from)) {
                (r.restored, r.restore_bytes, r.restore_ms, r.restore_rows) = (true, start.rows as u64 * reuse.shelves().row_bytes, began.elapsed().as_secs_f64() * 1e3, start.rows as u64);
            }
            if let Some(slot) = start.copy {
                self.engine.keep(slot)?;
            }
            pre.done = start.rows;
        }
        Ok(brought)
    }
}

impl<E: LaneEngine> SlicedLanes for LaneCard<'_, E> {
    type Pre = Prefilling;
    type Ready = ();
    type Run = ServerLane;

    fn lane_table(&self) -> &LaneTable {
        self.table
    }

    fn lane_table_mut(&mut self) -> &mut LaneTable {
        self.table
    }

    fn tiles_left(pre: &Prefilling) -> u64 {
        tiles_left(pre.rows, pre.done.max(pre.expected), pre.tile)
    }

    fn prefill_slice(&mut self, lane: usize, pre: &mut Prefilling) -> std::result::Result<Slice<()>, String> {
        if !pre.begun {
            let brought = self.begin(lane, pre).map_err(|e| format!("lane {lane} prompt start: {e}"))?;
            // (that copy was a slice of its own for the lanes that write)
            if brought && !self.table.batch().is_empty() {
                return Ok(Slice::More);
            }
        }
        let base = pre.done;
        let stride = self.pace.stride(base, !self.table.batch().is_empty());
        let keep = self.reuse.as_ref().and_then(|r| r.next(lane, base));
        let began = Instant::now();
        pre.done = self
            .engine
            .prompt_tile(lane, &pre.lane.prompt[..pre.rows], base, stride, keep)
            .map_err(|e| format!("lane {lane} prompt tile at {base}: {e}"))?;
        if pre.done <= base || pre.done > pre.rows {
            return Err(format!("lane {lane} read a tile from row {base} to {} of {}", pre.done, pre.rows));
        }
        self.pace.read(base, pre.done, pre.tile, began.elapsed());
        if let Some(r) = self.reuse.as_mut() {
            r.took(lane, pre.done - base, began.elapsed());
        }
        let whole = self.engine.state_is_whole(lane);
        if let Some(slot) = self.reuse.as_mut().and_then(|r| r.read(lane, base, pre.done, whole)) {
            self.engine.keep(slot).map_err(|e| format!("lane {lane} kept position: {e}"))?;
        }
        if pre.done < pre.lane.prompt.len() {
            self.engine.lane_advanced(lane, pre.done, pre.lane.started.elapsed());
        }
        if pre.done < pre.rows {
            return Ok(Slice::More);
        }
        self.engine.prompt_done(lane, pre.rows).map_err(|e| format!("lane {lane} prompt copy: {e}"))?;
        if let Some(r) = self.reuse {
            r.end(lane, pre.rows, false, false);
        }
        Ok(Slice::Ready(()))
    }

    fn finish_prefill(&mut self, _lane: usize, pre: Prefilling, (): ()) -> std::result::Result<Option<ServerLane>, String> {
        let mut run = pre.lane;
        // (a prompt read to its end waits at its last row for its first token)
        run.pos = pre.rows.min(run.prompt.len() - 1);
        Ok(Some(run))
    }

    fn fail_prefill(&mut self, _lane: usize, _pre: Prefilling, err: String) -> std::result::Result<Option<ServerLane>, String> {
        // (a failed prompt program leaves the card in no known state: the session ends)
        Err(err)
    }

    fn drain_prefill(&mut self) -> std::result::Result<(), String> {
        // (every tile runs to completion inside its slice)
        Ok(())
    }

    fn run_done(_run: &ServerLane) -> bool {
        false
    }
}

/// How long a step without other work waits for a file at most: a cancel comes in between two.
const FETCH_WAIT: Duration = Duration::from_millis(10);

/// The lane loop of one batched engine, shared by the servers and the batch commands: requests
/// enter free lanes; an engine without tiles feeds each prompt one row per step, one with tiles
/// reads it in them between the decoding lanes' steps.
pub(super) struct LaneLoop {
    slots: Vec<Option<ServerLane>>,
    tiles: Option<Tiles>,
    /// Prompts on disk (`--prompt-store`).
    files: Option<Files>,
    /// Requests that have a lane and do not read yet: their prompt may come from a file, or rows go to
    /// or come from host memory while others write.
    waiting: Vec<(usize, ServerLane, Option<Fetch>)>,
    /// Bytes of one slice of such a copy.
    slice: u64,
    eos_ids: Vec<u32>,
    /// Batched steps run and prompt tiles read.
    pub(super) steps: u64,
    pub(super) tiles_read: u64,
}

impl LaneLoop {
    pub(super) fn new(engine: &impl LaneEngine) -> Self {
        let b = engine.lanes();
        Self {
            slots: (0..b).map(|_| None).collect(),
            tiles: engine.tile_rows().map(|_| Tiles::new(b, engine.kept().and_then(|k| LaneReuse::new(b, k)).map(|r| r.with_shelves(engine.shelves())))),
            eos_ids: engine.eos_ids().to_vec(),
            files: None,
            waiting: Vec::new(),
            slice: HOST_SLICE,
            steps: 0,
            tiles_read: 0,
        }
    }

    /// Puts prompts on disk behind that host memory.
    pub(super) fn with_files(self, files: Option<Files>) -> Self {
        let kept = self.tiles.as_ref().and_then(|t| t.reuse.as_ref()).is_some_and(LaneReuse::has_host);
        Self { files: files.filter(|_| kept), ..self }
    }

    /// Puts host memory behind the rows the lanes keep: a side for each lane (`None`: there is none).
    pub(super) fn with_host(mut self, hosts: Option<Vec<HostSide>>) -> Self {
        if let (Some(t), Some(hosts)) = (&mut self.tiles, hosts) {
            t.reuse = t.reuse.take().map(|r| r.with_hosts(hosts));
        }
        self
    }

    /// While no request waits and no lane has work: saves what host memory lacks of the prompts the
    /// lanes hold, until `stop` says that a request has come.
    pub(super) fn idle(&mut self, engine: &mut impl LaneEngine, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        let busy = !self.waiting.is_empty() || self.slots.iter().any(Option::is_some) || self.tiles.as_ref().is_some_and(|t| t.pre.iter().any(Option::is_some));
        match self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
            Some(reuse) if !busy && reuse.has_unsaved() => engine.copies(&mut |copier| reuse.save(copier, stop)),
            _ => Ok(()),
        }
    }

    /// What the lanes kept and requests went on from (`None`: they keep nothing).
    pub(super) fn prefix_stats(&self) -> Option<PrefixStats> {
        Some(self.tiles.as_ref()?.reuse.as_ref()?.stats())
    }

    /// The same with what lane `lane`'s own last request went on from.
    pub(super) fn prefix_stats_of(&self, lane: usize) -> Option<PrefixStats> {
        Some(self.tiles.as_ref()?.reuse.as_ref()?.stats_of(lane))
    }

    pub(super) fn clear(&mut self, engine: &mut impl LaneEngine) {
        engine.lanes_cleared();
        self.waiting.clear();
        for s in &mut self.slots {
            *s = None;
        }
        if let Some(t) = &mut self.tiles {
            for lane in 0..t.pre.len() {
                if t.pre[lane].take().is_some_and(|p| p.begun) {
                    engine.prompt_dropped(lane);
                    if let Some(r) = &mut t.reuse {
                        r.forget(lane);
                    }
                }
            }
            *t = Tiles { pace: t.pace, ..Tiles::new(self.slots.len(), t.reuse.take()) };
        }
    }

    /// Lanes that hold a request.
    #[cfg(test)]
    fn busy(&self) -> usize {
        let pre = self.tiles.as_ref().map_or(0, |t| t.pre.iter().flatten().count());
        self.slots.iter().flatten().count() + pre + self.waiting.len()
    }

    /// Looks on disk for a prompt that lane `lane`'s request starts like and that saves more of it than
    /// the lanes and host memory hold (`None`: nothing is to be waited for).
    fn fetch(&self, engine: &impl LaneEngine, lane: usize, st: &ServerLane) -> Option<Fetch> {
        let (files, reuse) = (self.files.as_ref()?, self.tiles.as_ref()?.reuse.as_ref()?);
        let rows = engine.tiled_rows(st.prompt.len());
        if rows == 0 || !st.params.cache_prompt {
            return None;
        }
        let (prompt, marks) = (ids(&st.prompt[..rows]), engine.marks(lane));
        let above = reuse.expected(lane, &prompt, &marks, true) as u64;
        files.fetch(prompt, marks, above)
    }

    /// Whether rows go to host memory or come from it before the first tile of lane `lane`'s request
    /// `st`, more than belongs into one step's time; with `run`, one slice of them is copied. What the
    /// lane holds goes first: its rows are written over.
    fn moves_first(&mut self, engine: &mut impl LaneEngine, lane: usize, st: &mut ServerLane, run: bool) -> Result<bool> {
        let Some(reuse) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()).filter(|r| r.has_host()) else { return Ok(false) };
        let rows = engine.tiled_rows(st.prompt.len());
        if rows == 0 {
            return Ok(false);
        }
        let (prompt, marks, wanted, bytes) = (ids(&st.prompt[..rows]), engine.marks(lane), st.params.cache_prompt, self.slice);
        let saves = reuse.saves_first(lane, &prompt, &marks, wanted);
        if !saves && !reuse.restores_first(lane, &prompt, &marks, wanted, bytes) {
            return Ok(false);
        }
        if run {
            if !saves {
                // TODO(rusty-bends-overhaul): a lane's old prompt is on its shelf before the first byte of
                // another one is written over it.
                shelve(engine, reuse, lane, &prompt, &marks, wanted, &mut st.park)?;
            }
            engine.copies(&mut |copier| if saves { reuse.save_slice(lane, copier, bytes) } else { reuse.restore_slice(lane, &prompt, &marks, wanted, copier, bytes) })?;
        }
        Ok(true)
    }

    /// Lane `lane`, which has none, gets its request.
    fn enter(&mut self, engine: &mut impl LaneEngine, lane: usize, st: ServerLane) -> Result<()> {
        let lanes_err = |e: crate::core::lanes::LaneError| format!("lanes: {e}");
        let Some(t) = &mut self.tiles else {
            self.slots[lane] = Some(st);
            return Ok(());
        };
        t.drv.settle(&mut LaneCard { engine, table: &mut t.table, reuse: &mut t.reuse, pace: &mut t.pace }, None, &t.pre)?;
        t.table.admit(lane, false).map_err(lanes_err)?;
        let rows = engine.tiled_rows(st.prompt.len());
        let tile = engine.tile_rows().ok_or("an engine without tiles was given one")?;
        if rows == 0 {
            // The steps write this prompt over the rows the lane keeps.
            if let Some(r) = &mut t.reuse {
                r.forget(lane);
            }
            t.table.prefilled(lane).map_err(lanes_err)?;
            self.slots[lane] = Some(st);
        } else {
            let expected = t.reuse.as_ref().map_or(0, |r| r.expected(lane, &ids(&st.prompt[..rows]), &engine.marks(lane), st.params.cache_prompt));
            t.pre[lane] = Some(Prefilling { lane: st, rows, done: 0, tile, begun: false, expected });
            t.drv.admitted(lane);
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): a lane holds at most one request: waiting for a file (in `waiting`),
    // decoding (in `slots`) or having its prompt read (in `tiles.pre`), and the lane table agrees with
    // which.
    pub(super) fn step<E: LaneEngine>(
        &mut self,
        engine: &mut E,
        admits: Vec<BatchLaneAdmit>,
        cancels: &[usize],
        mut host: HostRows<'_>,
    ) -> Result<BatchLaneStepResult> {
        let b = self.slots.len();
        let mut dones = Vec::new();
        let lanes_err = |e: crate::core::lanes::LaneError| format!("lanes: {e}");

        for &lane in cancels {
            if let Some(i) = self.waiting.iter().position(|w| w.0 == lane) {
                let (_, st, _) = self.waiting.swap_remove(i);
                engine.lane_retired(lane);
                let method = engine.method_of(&st.params);
                dones.push((lane, st.finish(method, false, true)));
            } else if let Some(st) = self.slots.get_mut(lane).and_then(|s| s.take()) {
                engine.lane_retired(lane);
                if let Some(t) = &mut self.tiles {
                    t.table.finish(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                }
                let method = engine.method_of(&st.params);
                dones.push((lane, st.finish(method, false, true)));
            } else if let Some(t) = &mut self.tiles {
                if let Some(mut p) = t.pre.get_mut(lane).and_then(Option::take) {
                    // (every tile ran to completion: nothing of it is in flight)
                    let mut card = LaneCard { engine, table: &mut t.table, reuse: &mut t.reuse, pace: &mut t.pace };
                    t.drv.settle(&mut card, None, &t.pre)?;
                    if p.begun {
                        // It is read up to the next row its state can be kept at.
                        let stop = card.reuse.as_ref().map_or(p.done, |r| r.stop(p.done));
                        while p.done < stop && stop < p.rows {
                            card.prefill_slice(lane, &mut p)?;
                            self.tiles_read += 1;
                        }
                        let state = engine.prompt_stopped(lane)? && engine.state_is_whole(lane);
                        if let Some(slot) = t.reuse.as_mut().and_then(|r| r.end(lane, p.done, true, state)) {
                            engine.keep(slot)?;
                        }
                    }
                    engine.lane_retired(lane);
                    t.table.fail(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                    let method = engine.method_of(&p.lane.params);
                    dones.push((lane, p.lane.finish(method, false, true)));
                }
            }
        }
        for admit in admits {
            if admit.lane >= b || self.slots[admit.lane].is_some()
                || self.tiles.as_ref().is_some_and(|t| t.pre[admit.lane].is_some())
                || self.waiting.iter().any(|w| w.0 == admit.lane)
            {
                return Err(format!("batched admission to busy or missing lane {}", admit.lane).into());
            }
            engine.lane_admitted(admit.lane, admit.prompt.len());
            let prompt: Vec<u32> = admit.prompt.into_iter().map(|t| t as u32).collect();
            let mut st = ServerLane::new(prompt, admit.params, ());
            engine.lane_starts(admit.lane, &mut st)?;
            let fetch = self.fetch(engine, admit.lane, &st);
            self.waiting.push((admit.lane, st, fetch));
        }
        // A request waits for its file, and while other lanes write for the lane's old prompt to go to
        // host memory and for its own to come from there: a slice of it between two of their steps.
        // TODO(rusty-bends-overhaul): a call copies one slice at most while a lane writes, and a request
        // waits only while its file comes in or a slice of its lane is left.
        let mut slice = self.slots.iter().any(Option::is_some);
        for (lane, mut st, fetch) in std::mem::take(&mut self.waiting) {
            let ready = fetch.as_ref().is_none_or(|f| f.done(Duration::ZERO));
            if ready && !(self.slots.iter().any(Option::is_some) && self.moves_first(engine, lane, &mut st, slice)?) {
                self.enter(engine, lane, st)?;
                continue;
            }
            slice &= !ready;
            self.waiting.push((lane, st, fetch.filter(|_| !ready)));
        }

        // An engine with tiles gives this call to one prompt tile or to one step of the decoding lanes.
        let mut parked = Vec::new();
        if let Some(t) = &mut self.tiles {
            let decoding = self.slots.iter().any(Option::is_some);
            let mut card = LaneCard { engine, table: &mut t.table, reuse: &mut t.reuse, pace: &mut t.pace };
            match t.drv.turn(&mut card, &t.pre, decoding, false)? {
                Turn::Idle => {
                    // (no lane has work but what a file is to bring)
                    if let Some(fetch) = self.waiting.iter().find_map(|w| w.2.as_ref()) {
                        fetch.done(FETCH_WAIT);
                    }
                    engine.lanes_stepped();
                    return Ok(BatchLaneStepResult { tokens: Vec::new(), dones, ..Default::default() });
                }
                Turn::Prefill(lane) => {
                    let landed = t.drv.prefill(&mut card, &mut self.slots, &mut t.pre, lane)?;
                    self.tiles_read += 1;
                    // A prompt whose tiles read it to its end has its logits: its first token.
                    let first = |st: &ServerLane| engine.tiled_rows(st.prompt.len()) == st.prompt.len();
                    let mut tokens = Vec::new();
                    if landed && self.slots[lane].as_ref().is_some_and(first) {
                        let st = self.slots[lane].as_ref().ok_or("a landed lane holds no request")?;
                        let mut picks = Picks::default();
                        picks.add(lane, st, engine.draw_at(st.pos), &host)?;
                        tokens = self.commit(engine, &[lane], picks, &mut host, &mut dones)?;
                    }
                    engine.lanes_stepped();
                    return Ok(BatchLaneStepResult { tokens, dones, ..Default::default() });
                }
                Turn::Decode => parked = t.parked(),
            }
        }
        let t_step = Instant::now();
        if engine.drafts() {
            let done = self.verify_lanes(engine, &mut host, dones, &parked)?;
            if let Some(t) = &mut self.tiles {
                t.drv.step_ended(t_step);
            }
            engine.lanes_stepped();
            return Ok(done);
        }

        let mut tok_ids = vec![0u32; b];
        let mut cursors = vec![-1i32; b];
        let mut picks = Picks::default();
        let mut producing_lanes = Vec::new();

        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(st) = slot {
                cursors[i] = st.pos as i32;
                st.stepped();
                if st.pos < st.prompt.len() {
                    tok_ids[i] = st.prompt[st.pos];
                    if st.pos + 1 == st.prompt.len() {
                        producing_lanes.push(i);
                    }
                } else {
                    tok_ids[i] = *st.generated.last().unwrap() as u32;
                    producing_lanes.push(i);
                }
            }
        }

        if producing_lanes.is_empty() && cursors.iter().all(|&c| c < 0) {
            engine.lanes_stepped();
            return Ok(BatchLaneStepResult { tokens: Vec::new(), dones, ..Default::default() });
        }

        for i in producing_lanes {
            let st = self.slots[i].as_ref().unwrap();
            picks.add(i, st, engine.draw_at(st.pos), &host)?;
        }

        let need_logits = !picks.greedy.is_empty() || picks.needs_rows();
        engine.step_parked(&tok_ids, &cursors, &parked, need_logits)?;
        self.steps += 1;
        let stepped: Vec<usize> = (0..b).filter(|&i| self.slots[i].is_some()).collect();
        let tokens = self.commit(engine, &stepped, picks, &mut host, &mut dones)?;
        if let Some(t) = &mut self.tiles {
            t.drv.step_ended(t_step);
        }
        engine.lanes_stepped();
        Ok(BatchLaneStepResult { tokens, dones, ..Default::default() })
    }

    /// One verify step of every decoding lane, one lane after the other.
    // TODO(rusty-bends-overhaul): the tokens of a lane are those of its request at one row a step:
    // row i + 1 of a step is used only if the pick behind row i is what the step read there.
    fn verify_lanes(
        &mut self,
        engine: &mut impl LaneEngine,
        host: &mut HostRows<'_>,
        mut dones: Vec<(usize, crate::engine::GenReport)>,
        parked: &[u32],
    ) -> Result<BatchLaneStepResult> {
        let max_ctx = engine.max_ctx();
        let (mut tokens, mut drafted) = (Vec::new(), Vec::new());
        let left = |st: &ServerLane| st.params.max_new.saturating_sub(st.generated.len() as u64).min((max_ctx - st.pos) as u64) as usize;
        let mut steps = std::collections::VecDeque::new();
        for lane in 0..self.slots.len() {
            if self.slots[lane].is_none() {
                continue;
            }
            if steps.is_empty() {
                let mut asks = Vec::new();
                for (lane, st) in self.slots.iter().enumerate().skip(lane).filter_map(|(lane, st)| Some((lane, st.as_ref()?))) {
                    let last = *st.generated.last().ok_or("a lane decodes before its first token")?;
                    asks.push(Ask { lane, last, pos: st.pos, left: left(st), params: &st.params });
                }
                steps.extend(engine.verify(&asks, parked).map_err(|e| format!("lane {lane} verify step at {}: {e}", asks[0].pos))?);
                if steps.is_empty() || steps.len() > asks.len() {
                    return Err("a verify step of other lanes".into());
                }
            }
            // TODO(rusty-bends-overhaul): the steps come in the order of the lanes that asked, and a lane
            // only ends behind its own.
            let (Some(st), Some(step)) = (self.slots[lane].as_mut(), steps.pop_front()) else { return Err("a verify step without its lane".into()) };
            let last = *st.generated.last().ok_or("a lane decodes before its first token")?;
            if step.input.first() != Some(&last) || step.greedy.len() != step.input.len() {
                return Err(format!("lane {lane} verified other rows").into());
            }
            let (from, mut finished) = (st.generated.len(), None);
            while finished.is_none() {
                let row = st.generated.len() - from;
                let (Some(&greedy), at) = (step.greedy.get(row), engine.draw_at(st.pos)) else { break };
                let vocab = engine.vocab();
                let Some(token) = pick_alone(lane, st, at, greedy, vocab, host, || engine.verified_row(lane, row).map_err(|e| e.to_string()))? else {
                    finished = Some((false, true));
                    break;
                };
                st.generated.push(token);
                st.pos += 1;
                tokens.push((lane, token));
                let eos = st.params.stop_on_eos && (self.eos_ids.contains(&(token as u32)) || st.params.extra_eos_ids.contains(&token));
                if eos || left(st) == 0 {
                    finished = Some((eos, false));
                } else if step.input.get(row + 1) != Some(&token) {
                    break;
                }
            }
            let n = st.generated.len() - from;
            st.stepped();
            st.drafts.step(step.input.len() - 1, n.saturating_sub(1));
            drafted.push((lane, step.input.len() as u64 - 1));
            engine.lane_advanced(lane, st.pos, st.started.elapsed());
            if let Some((eos, cancelled)) = finished {
                let st = self.slots[lane].take().ok_or("an ended lane holds no request")?;
                let method = engine.method_of(&st.params);
                engine.lane_retired(lane);
                dones.push((lane, st.finish(method, eos, cancelled)));
                if let Some(t) = &mut self.tiles {
                    t.table.finish(lane).and_then(|()| t.table.release(lane)).map_err(|e| format!("lanes: {e}"))?;
                }
            } else {
                engine.verify_done(lane, &st.generated[from..], left(st), &st.params).map_err(|e| format!("lane {lane} drafts: {e}"))?;
            }
        }
        self.steps += 1;
        Ok(BatchLaneStepResult { tokens, dones, drafted })
    }

    /// Each of `lanes` has read the row at its position: picks its next token where its prompt is
    /// at an end, and ends the requests that are finished with it.
    // TODO(rusty-bends-overhaul): a lane that ends leaves its slot, its live record and the lane
    // table together.
    fn commit(
        &mut self,
        engine: &mut impl LaneEngine,
        lanes: &[usize],
        picks: Picks,
        host: &mut HostRows<'_>,
        dones: &mut Vec<(usize, crate::engine::GenReport)>,
    ) -> Result<Vec<(usize, i32)>> {
        let max_ctx = engine.max_ctx();
        let mut picked = vec![0i32; self.slots.len()];
        if !picks.greedy.is_empty() {
            let argmax = engine.argmax_batch()?;
            for &i in &picks.greedy {
                picked[i] = argmax[i] as i32;
            }
        }
        let mut ended = Vec::new();
        if picks.needs_rows() {
            let raw = engine.logit_rows()?;
            let [stride, vocab] = engine.vocab();
            for lane in picks.resolve(&raw, stride, vocab, host, &mut picked)? {
                let st = self.slots[lane].take().ok_or("inactive host lane")?;
                let method = engine.method_of(&st.params);
                engine.lane_retired(lane);
                ended.push(lane);
                dones.push((lane, st.finish(method, false, true)));
            }
        }

        let now = Instant::now();
        let mut tokens = Vec::new();
        for &i in lanes {
            let slot = &mut self.slots[i];
            let mut finished: Option<(bool, bool)> = None;
            if let Some(st) = slot {
                let produced = st.pos + 1 >= st.prompt.len();
                st.pos += 1;
                engine.lane_advanced(i, st.pos, now.duration_since(st.started));
                if produced {
                    let gen_idx = st.generated.len();
                    let tok = if let Some(forced) = st.params.force_tokens.as_ref().and_then(|f| f.get(gen_idx)) {
                        *forced
                    } else {
                        picked[i]
                    };
                    if st.first_tok_at.is_none() {
                        st.first_tok_at = Some(now);
                    }
                    st.generated.push(tok);
                    tokens.push((i, tok));
                    let is_eos = st.params.stop_on_eos
                        && (self.eos_ids.contains(&(tok as u32))
                            || st.params.extra_eos_ids.contains(&tok));
                    if is_eos {
                        finished = Some((true, false));
                    } else if st.generated.len() as u64 >= st.params.max_new || st.pos >= max_ctx {
                        finished = Some((false, false));
                    }
                }
            }
            if let Some((eos, cancelled)) = finished {
                let st = slot.take().unwrap();
                let method = engine.method_of(&st.params);
                engine.lane_retired(i);
                ended.push(i);
                dones.push((i, st.finish(method, eos, cancelled)));
            }
        }
        if let Some(t) = &mut self.tiles {
            for lane in ended {
                t.table.finish(lane).and_then(|()| t.table.release(lane)).map_err(|e| format!("lanes: {e}"))?;
            }
        }
        Ok(tokens)
    }
}

#[derive(Clone)]
pub struct BatchPrompt {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub max_new: usize,
}

pub struct BatchResult {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub generated_ids: Vec<u32>,
    pub stopped_by_eos: bool,
}

pub struct BatchStats {
    pub completed: usize,
    pub total_prompt_tokens: u64,
    pub total_gen_tokens: u64,
    /// Batched decode steps.
    pub steps: u64,
    /// Prompt tiles read between them (a paged engine).
    pub prompt_tiles: u64,
    pub wall_ms: f64,
}

/// Runs `prompts` on the lanes of `engine`, each lane taking the next one as it becomes free.
pub(super) fn run_with_params<E: LaneEngine>(
    engine: &mut E,
    prompts: Vec<BatchPrompt>,
    params: &GenParams,
    mut on_done: impl FnMut(&BatchResult) -> Result<()>,
) -> Result<BatchStats> {
    let b = engine.lanes();
    let max_ctx = engine.max_ctx();
    let mut lanes = LaneLoop::new(engine);
    let mut queue = prompts
        .into_iter()
        .enumerate()
        .filter(|(_, p)| !p.prompt_ids.is_empty() && p.prompt_ids.len() < max_ctx);
    // (the ID and prompt of the request each lane holds)
    let mut held: Vec<Option<(String, Vec<u32>)>> = (0..b).map(|_| None).collect();
    let mut completed = 0usize;
    let mut total_prompt_tokens = 0u64;
    let mut total_gen_tokens = 0u64;
    let t0 = Instant::now();

    loop {
        if crate::signals::term_requested() {
            lanes.clear(engine);
            return Err("stop requested during Direct batch".into());
        }
        let mut admits = Vec::new();
        for (lane, h) in held.iter_mut().enumerate() {
            if h.is_none() {
                if let Some((req_idx, prompt)) = queue.next() {
                    admits.push(BatchLaneAdmit {
                        lane,
                        prompt: prompt.prompt_ids.iter().map(|&t| t as i32).collect(),
                        // JSONL streams follow input order even when a lane is reused.
                        params: GenParams {
                            seed: params.seed ^ ((req_idx as u64) << 16),
                            max_new: prompt.max_new as u64,
                            ..params.clone()
                        },
                    });
                    *h = Some((prompt.id, prompt.prompt_ids));
                }
            }
        }
        if held.iter().all(Option::is_none) {
            break;
        }
        let step = lanes.step(engine, admits, &[], Default::default())?;
        for (lane, report) in step.dones {
            let (id, prompt_ids) = held[lane].take().ok_or("a finished lane held no request")?;
            total_prompt_tokens += prompt_ids.len() as u64;
            total_gen_tokens += report.generated_tokens.len() as u64;
            completed += 1;
            on_done(&BatchResult {
                id,
                prompt_ids,
                generated_ids: report.generated_tokens.iter().map(|&t| t as u32).collect(),
                stopped_by_eos: report.stopped_by_eos,
            })?;
        }
    }

    Ok(BatchStats {
        completed,
        total_prompt_tokens,
        total_gen_tokens,
        steps: lanes.steps,
        prompt_tiles: lanes.tiles_read,
        wall_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_host::{LaneRows, Port, PortCopier, SavedRows};
    use g2cf_exec::arena::Arena;

    /// Rows of a tile and of a cache chunk of the host model.
    const TILE: usize = 512;
    const CHUNK: usize = 16_384;

    #[test]
    fn several_lanes_keep_prompts_elsewhere_unless_told_not_to() {
        assert!([None, Some(""), Some("1")].into_iter().all(stores_told));
        assert!(!stores_told(Some("0")) && !stores_told(Some(" 0 ")));
        assert!(stores(0) && stores(1));
    }

    #[test]
    fn staging_holds_one_lane_and_saves_it_before_another() {
        let mut st = Staging::default();
        // A fresh lane loads nothing; a later tile of it moves nothing.
        assert_eq!(st.stage(0, 0).unwrap(), StageMoves::default());
        st.read(0, 512).unwrap();
        assert_eq!(st.stage(0, 512).unwrap(), StageMoves::default());
        assert!(st.stage(0, 1024).is_err(), "a lane resumes where its rows end");
        st.read(0, 1024).unwrap();
        // Another lane saves lane 0's rows first, then loads its own.
        assert_eq!(st.stage(1, 512).unwrap(), StageMoves { save: Some((0, 1024)), load: Some((1, 512)) });
        assert!(st.read(0, 1536).is_err(), "only the staged lane reads a tile");
        assert!(st.read(1, 512).is_err(), "a tile moves its lane forward");
        st.read(1, 1000).unwrap();
        assert!(st.done(0, 1024).is_err());
        assert_eq!(st.done(1, 1000).unwrap(), (1, 1000));
        assert_eq!(st, Staging::default());
        // Back to lane 0: nothing held to save, its rows to load.
        assert_eq!(st.stage(0, 1024).unwrap(), StageMoves { save: None, load: Some((0, 1024)) });
        // A cancelled lane drops what it held; another lane's drop changes nothing.
        st.dropped(1);
        assert_eq!(st, Staging(Some((0, 1024))));
        st.dropped(0);
        assert_eq!(st.stage(2, 0).unwrap(), StageMoves::default());
    }

    #[test]
    fn a_tile_is_halved_where_a_whole_one_takes_long() {
        let ms = std::time::Duration::from_millis;
        let mut pace = TilePace::default();
        pace.read(0, 512, 512, ms(90));
        assert_eq!(pace.stride(1 << 20, true), Stride::Tile, "no tile took long yet");
        // Two tiles together and a short last one say nothing.
        pace.read(4096, 5120, 512, ms(390));
        pace.read(5120, 5220, 512, ms(190));
        assert_eq!(pace, TilePace::default());
        pace.read(40_960, 41_472, 512, ms(220));
        assert_eq!([40_448, 40_960, 90_112].map(|b| pace.stride(b, true)), [Stride::Tile, Stride::Half, Stride::Half]);
        assert_eq!(pace.stride(90_112, false), Stride::Free, "nobody waits");
        // Half a tile counts twice: it keeps the row, moves it down, or shows that it was too low.
        pace.read(41_472, 41_728, 512, ms(120));
        assert_eq!(pace.stride(40_960, true), Stride::Half);
        pace.read(38_912, 39_424, 512, ms(205));
        assert_eq!(pace.stride(38_912, true), Stride::Half);
        pace.read(39_424, 39_680, 512, ms(95));
        assert_eq!([39_424, 39_680].map(|b| pace.stride(b, true)), [Stride::Tile, Stride::Half]);
    }

    #[test]
    fn long_tiles_are_halved_only_while_a_lane_writes() {
        let mut card = MockCard::new(2, 16_384, true);
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, vec![admit(0, 1, 1, 200)], &[], Default::default()).unwrap();
        card.pace = std::time::Duration::from_millis(210);
        lanes.step(&mut card, vec![admit(1, 8000, 2, 4)], &[], Default::default()).unwrap();
        let read = |lanes: &mut LaneLoop, card: &mut MockCard, n: usize| {
            while card.strides.len() < n {
                lanes.step(card, vec![], &[], Default::default()).unwrap();
            }
        };
        read(&mut lanes, &mut card, 3);
        assert_eq!(card.strides, [(0, Stride::Tile), (512, Stride::Half), (1024, Stride::Half)]);
        lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
        card.pace = std::time::Duration::ZERO;
        read(&mut lanes, &mut card, 5);
        assert!(card.strides[4..].iter().all(|s| s.1 == Stride::Free), "{:?}", card.strides);
    }

    /// A host model of a batched card: each lane's cache rows hold the token written there; a
    /// read of a row that was never written, or that a parked step overwrote, is caught. A
    /// lane's pick hashes the rows it reads, so it depends on its own cache only.
    struct MockCard {
        lanes: usize,
        max_ctx: usize,
        tiles: bool,
        /// The tiles read a prompt to its end (else its last row is left to a step).
        whole: bool,
        /// What each tile was asked for, by its first row.
        strides: Vec<(usize, Stride)>,
        caches: Vec<Vec<u32>>,
        staging: Vec<u32>,
        staged: Staging,
        picks: Vec<u32>,
        /// What ran, in order: `T(lane)` a prompt tile, `S` a step.
        log: Vec<char>,
        tiles_of: Vec<usize>,
        moves: usize,
        step_no: u32,
        /// Positions each lane keeps, and the state behind them: the token rows that lead to it.
        kept: u64,
        /// Tiles between two of them.
        apart: usize,
        /// (each the number of the rows and the rows)
        placed: std::collections::BTreeMap<usize, Vec<u32>>,
        /// The rows behind the staging's state.
        state: Vec<u32>,
        /// Lanes rows were taken from, and how many.
        resumed: Vec<(usize, usize, usize)>,
        /// How long a step and a tile take (zero: as fast as the host runs them).
        pace: std::time::Duration,
        /// Drafts of a verify step, where the lanes take steps of their own (0: none).
        drafts: usize,
        /// Places for parked prompts behind the lanes, and the rows of one.
        shelves: (usize, usize),
        /// The rows each lane's last verify step read.
        verified: Vec<Vec<i32>>,
        /// Lanes one verify step takes together (0: one).
        together: usize,
    }

    const UNWRITTEN: u32 = u32::MAX;
    const PARKED: u32 = 0xDEAD_0000;
    const PAD: u32 = 0xFFFF_0000;

    impl MockCard {
        fn new(lanes: usize, max_ctx: usize, tiles: bool) -> Self {
            Self {
                lanes,
                max_ctx,
                tiles,
                whole: false,
                strides: Vec::new(),
                caches: vec![vec![UNWRITTEN; max_ctx]; lanes],
                staging: vec![UNWRITTEN; max_ctx],
                staged: Staging::default(),
                picks: vec![0; lanes],
                log: Vec::new(),
                tiles_of: vec![0; lanes],
                moves: 0,
                step_no: 0,
                kept: 0,
                apart: 1,
                placed: Default::default(),
                state: Vec::new(),
                resumed: Vec::new(),
                pace: std::time::Duration::ZERO,
                drafts: 0,
                shelves: (0, 0),
                verified: vec![Vec::new(); lanes],
                together: 0,
            }
        }

        /// One lane of [`LaneEngine::verify`].
        fn verify_lane(&mut self, &Ask { lane, last, pos, left, params }: &Ask<'_>) -> Verified {
            let k = if params.spec_k == Some(0) || left == 1 { 0 } else { self.drafts.min(self.max_ctx - pos - 1) };
            let (mut input, mut greedy) = (vec![last], Vec::new());
            for row in 0..=k {
                self.caches[lane][pos + row] = input[row] as u32;
                greedy.push(Self::read(&self.caches[lane][..=pos + row]) as i32);
                if row < k {
                    input.push(greedy[row] + i32::from((pos + row).is_multiple_of(5)));
                }
            }
            self.verified[lane].clone_from(&input);
            Verified { input, greedy }
        }

        /// Rows a copy of `rows` moves: whole 16,384-key chunks.
        fn copied(&self, rows: usize) -> usize {
            (rows.div_ceil(CHUNK) * CHUNK).min(self.max_ctx)
        }

        fn read(rows: &[u32]) -> u32 {
            assert!(rows.iter().all(|&r| r != UNWRITTEN && r & 0xFFFF_0000 != PARKED), "a read met an unwritten or parked row");
            let h = rows.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &r| (h ^ u64::from(r)).wrapping_mul(0x100_0000_01b3));
            10 + (h % 1000) as u32
        }
    }

    impl LaneEngine for MockCard {
        fn lanes(&self) -> usize {
            self.lanes
        }
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }
        fn eos_ids(&self) -> &[u32] {
            &[1]
        }
        fn method(&self) -> &'static str {
            "host"
        }
        fn vocab(&self) -> [usize; 2] {
            [0; 2]
        }
        fn tile_rows(&self) -> Option<usize> {
            self.tiles.then_some(TILE)
        }
        fn tiled_rows(&self, len: usize) -> usize {
            len - usize::from(!self.whole)
        }
        fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
            let rows = &prompt[base..];
            self.strides.push((base, stride));
            let moves = self.staged.stage(lane, base)?;
            if let Some((held, r)) = moves.save {
                let n = self.copied(r);
                self.caches[held][..n].copy_from_slice(&self.staging[..n]);
                self.moves += 1;
            }
            if let Some((l, r)) = moves.load {
                let n = self.copied(r);
                self.staging[..n].copy_from_slice(&self.caches[l][..n]);
                self.moves += 1;
            }
            let tile = TILE;
            assert!(base + tile <= self.max_ctx, "a tile past the context");
            let n = rows.len().min(tile);
            assert!(keep.is_none_or(|at| at >= base + n), "a tile past a row to keep");
            if self.kept > 0 {
                // (the model moves no state for a lane that takes the staging back)
                if base == 0 || moves.load.is_some() {
                    self.state = prompt[..base].to_vec();
                }
                assert_eq!(self.state, prompt[..base], "the state behind other rows");
                self.state.extend(&rows[..n]);
            }
            for i in 0..tile {
                self.staging[base + i] = if i < n { rows[i] } else { PAD };
            }
            // (causal: the tile's rows read every row up to them, all written by now)
            Self::read(&self.staging[..base + tile]);
            std::thread::sleep(self.pace);
            self.staged.read(lane, base + n)?;
            self.log.push('T');
            self.tiles_of[lane] += 1;
            Ok(base + n)
        }
        fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
            let (l, r) = self.staged.done(lane, rows)?;
            let n = self.copied(r);
            self.caches[l][..n].copy_from_slice(&self.staging[..n]);
            if self.whole {
                self.picks[l] = Self::read(&self.caches[l][..r]);
            }
            Ok(())
        }
        fn prompt_dropped(&mut self, lane: usize) {
            self.staged.dropped(lane);
        }
        fn kept(&self) -> Option<Kept> {
            Some(Kept { tile: (TILE * self.apart) as u64, wide: 1, slots: self.kept, state: 1 })
        }
        fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
            let moves = self.staged.stage(lane, rows)?;
            if let Some((held, r)) = moves.save {
                let n = self.copied(r);
                self.caches[held][..n].copy_from_slice(&self.staging[..n]);
            }
            let n = self.copied(rows);
            self.staging[..n].copy_from_slice(&self.caches[from][..n]);
            let place = &self.placed[&slot];
            self.state = place[1..1 + place[0] as usize].to_vec();
            assert_eq!(self.state.len(), rows, "the state of another position");
            self.resumed.push((lane, from, rows));
            Ok(())
        }
        fn keep(&mut self, slot: usize) -> Result<()> {
            let mut place = vec![0; 1 + self.max_ctx];
            place[0] = self.state.len() as u32;
            place[1..1 + self.state.len()].copy_from_slice(&self.state);
            self.placed.insert(slot, place);
            Ok(())
        }
        fn shelves(&self) -> Shelves {
            Shelves { count: self.shelves.0, rows: self.shelves.1 as u64, row_bytes: 4 }
        }
        fn park(&mut self, lane: usize, shelf: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
            assert!(lane < self.lanes && (self.lanes..self.lanes + self.shelves.0).contains(&shelf) && rows <= self.shelves.1);
            self.caches.resize(self.lanes + self.shelves.0, vec![UNWRITTEN; self.max_ctx]);
            let resumed = self.resumed.len();
            let [from, to] = state.unwrap();
            self.resume(shelf, lane, rows, from)?;
            self.resumed.truncate(resumed);
            self.keep(to)?;
            assert!(self.prompt_stopped(shelf)?);
            self.caches[shelf][self.shelves.1..].fill(UNWRITTEN);
            Ok(())
        }
        fn copies(&mut self, work: Copies) -> Result<()> {
            work(&mut PortCopier(self))
        }
        fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
            let rows = self.staged.0.filter(|h| h.0 == lane).map(|h| h.1);
            self.staged.dropped(lane);
            if let Some(r) = rows {
                let n = self.copied(r);
                self.caches[lane][..n].copy_from_slice(&self.staging[..n]);
            }
            Ok(rows.is_some())
        }
        fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], _need_logits: bool) -> Result<()> {
            self.step_no += 1;
            for b in 0..self.lanes {
                if cursors[b] >= 0 {
                    let c = cursors[b] as usize;
                    self.caches[b][c] = tok_ids[b];
                    self.picks[b] = Self::read(&self.caches[b][..=c]);
                } else {
                    let p = parked.get(b).map_or(0, |&p| p as usize);
                    self.caches[b][p] = PARKED | (self.step_no & 0xFFFF);
                }
            }
            std::thread::sleep(self.pace);
            self.log.push('S');
            Ok(())
        }
        fn argmax_batch(&mut self) -> Result<Vec<u32>> {
            Ok(self.picks.clone())
        }
        fn drafts(&self) -> bool {
            self.drafts > 0
        }
        // (its drafter knows the target, and is wrong behind every fifth row)
        fn verify(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
            self.log.push('S');
            let group = &asks[..asks.len().min(self.together.max(1))];
            // a step of all lanes writes as many rows of one that has nothing to verify
            for lane in (0..self.lanes).filter(|&lane| self.together == self.lanes && asks.iter().all(|ask| ask.lane != lane)) {
                let from = (parked[lane] as usize).min(self.max_ctx - self.drafts - 1);
                self.caches[lane][from..=from + self.drafts].fill(PARKED);
            }
            Ok(group.iter().map(|ask| self.verify_lane(ask)).collect())
        }
        fn verify_done(&mut self, lane: usize, picked: &[i32], left: usize, _params: &GenParams) -> Result<()> {
            assert!(left > 0 && picked[..picked.len() - 1] == self.verified[lane][1..picked.len()]);
            Ok(())
        }
        fn logit_rows(&mut self) -> Result<Vec<u8>> {
            Err("the host card has no logits".into())
        }
        fn lane_admitted(&mut self, _lane: usize, _prompt_len: usize) {}
        fn lane_advanced(&mut self, _lane: usize, _pos: usize, _elapsed: std::time::Duration) {}
        fn lane_retired(&mut self, _lane: usize) {}
        fn lanes_stepped(&mut self) {}
        fn lanes_cleared(&mut self) {}
    }

    /// Where the mock card's memory is: the lanes' rows one after another, then the slots, each its
    /// rows' number and the rows.
    const BASE: u64 = 0x1001_6000_8000_0000;

    impl MockCard {
        /// Sides of host memory for its lanes, `bytes` in all.
        fn hosts(&mut self, bytes: u64) -> Option<Vec<HostSide>> {
            let (lane, slot) = (4 * self.max_ctx as u64, 4 * (1 + self.max_ctx as u64));
            let all = Arena::hbm(BASE, self.lanes as u64 * (lane + self.kept * slot)).unwrap().backing();
            let places = self.lanes as u64 * lane;
            let rows = |l: u64| LaneRows {
                rows: vec![SavedRows { caches: vec![all.subspan(l * lane, lane).unwrap()], chunk_rows: 4096, heads: 1, row_bytes: 4, block: 128 }],
                first: vec![],
                slots: (0..self.kept).map(|s| vec![all.subspan(places + (l * self.kept + s) * slot, slot).unwrap()]).collect(),
            };
            let lanes: Vec<_> = (0..self.lanes as u64).map(rows).collect();
            let tile = (TILE * self.apart) as u64;
            let sides = HostSide::lanes_of(bytes, &lanes, tile, &[], &mut PortCopier(self)).unwrap();
            Some(sides.into_iter().map(HostSide::fast_copies).collect())
        }
    }

    impl MockCard {
        /// The words of the lane or slot that holds the range from `dev` on, and where in them it starts.
        fn words(&mut self, dev: u64) -> (&mut Vec<u32>, usize) {
            let (at, lane) = ((dev - BASE) as usize / 4, self.max_ctx);
            if at < self.lanes * lane {
                return (&mut self.caches[at / lane], at % lane);
            }
            let (at, slot) = (at - self.lanes * lane, 1 + lane);
            (self.placed.entry(at / slot).or_insert_with(|| vec![0; slot]), at % slot)
        }
    }

    impl Port for &mut MockCard {
        fn read(&mut self, dev: u64, bytes: u64, out: &mut Vec<u8>) -> std::result::Result<(), String> {
            while (out.len() as u64) < bytes {
                let left = (bytes as usize - out.len()) / 4;
                let (words, at) = self.words(dev + out.len() as u64);
                out.extend(words[at..].iter().take(left).flat_map(|w| w.to_le_bytes()));
            }
            Ok(())
        }

        fn write(&mut self, dev: u64, data: &[u8]) -> std::result::Result<(), String> {
            let mut data = data.as_chunks::<4>().0;
            let mut dev = dev;
            while !data.is_empty() {
                let (words, at) = self.words(dev);
                let n = data.len().min(words.len() - at);
                words[at..at + n].iter_mut().zip(data).for_each(|(w, d)| *w = u32::from_le_bytes(*d));
                (dev, data) = (dev + 4 * n as u64, &data[n..]);
            }
            Ok(())
        }
    }

    fn prompt_of(len: usize, salt: u32) -> Vec<u32> {
        (0..len as u32).map(|i| 2 + (i * 7 + salt * 13) % 5000).collect()
    }

    fn batch_of(prompts: &[(usize, u32, usize)]) -> Vec<BatchPrompt> {
        prompts
            .iter()
            .enumerate()
            .map(|(i, &(len, salt, max_new))| BatchPrompt { id: format!("r{i}"), prompt_ids: prompt_of(len, salt), max_new })
            .collect()
    }

    fn replies(card: &mut MockCard, prompts: Vec<BatchPrompt>) -> Vec<(String, Vec<u32>)> {
        let params = GenParams { stop_on_eos: true, ..Default::default() };
        let mut out = Vec::new();
        let stats = run_with_params(card, prompts, &params, |r| {
            out.push((r.id.clone(), r.generated_ids.clone()));
            Ok(())
        })
        .unwrap();
        assert_eq!(stats.completed, out.len());
        out.sort();
        out
    }

    #[test]
    fn a_tiled_lane_replies_as_the_same_request_alone() {
        // Prompts of one row, one tile, a tile and a row, several tiles, two chunks; more requests
        // than lanes, so lanes are reused, and two long prompts that take turns on the staging caches.
        let reqs = [(1, 1, 6), (512, 2, 9), (513, 3, 4), (1500, 4, 12), (20_000, 5, 5), (18_000, 6, 7), (7, 7, 3), (2048, 8, 8)];
        let ctx = 40_960;
        let mut batched = MockCard::new(3, ctx, true);
        let together = replies(&mut batched, batch_of(&reqs));
        assert_eq!(together.len(), reqs.len());
        assert!(batched.moves > 0, "two prompts took turns on the staging caches");
        for (i, &r) in reqs.iter().enumerate() {
            let mut alone = MockCard::new(1, ctx, true);
            let mut one = batch_of(&[r]);
            one[0].id = format!("r{i}");
            assert_eq!(replies(&mut alone, one), vec![together[i].clone()], "request {i}");
            assert_eq!(together[i].1.len(), r.2, "request {i} replies in full");
        }
        // So does an engine whose tiles read a prompt to its end and give its first token.
        let mut whole = MockCard { whole: true, ..MockCard::new(3, ctx, true) };
        assert_eq!(replies(&mut whole, batch_of(&reqs)), together);
        assert_eq!(whole.log.iter().filter(|&&c| c == 'T').count(), reqs.iter().map(|r| r.0.div_ceil(TILE)).sum::<usize>());
        // A single-shot engine (prompts one row per step) gives the same replies.
        let mut single = MockCard::new(3, ctx, false);
        assert_eq!(replies(&mut single, batch_of(&reqs)), together);
        assert!(single.log.iter().all(|&c| c == 'S'));
    }

    fn admit(lane: usize, len: usize, salt: u32, max_new: u64) -> BatchLaneAdmit {
        BatchLaneAdmit {
            lane,
            prompt: prompt_of(len, salt).into_iter().map(|t| t as i32).collect(),
            params: GenParams { max_new, stop_on_eos: true, ..Default::default() },
        }
    }

    #[test]
    fn decoding_lanes_wait_at_most_one_tile_and_a_cancelled_prompt_frees_its_lane() {
        let mut card = MockCard::new(2, 16_384, true);
        card.pace = std::time::Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card);
        // Lane 0 decodes; lane 1 is given an 8,000-row prompt (16 tiles).
        let mut tokens0 = Vec::new();
        let r = lanes.step(&mut card, vec![admit(0, 1, 1, 200)], &[], Default::default()).unwrap();
        tokens0.extend(r.tokens);
        let mut tiles_seen = 0;
        let mut since_step = 0;
        let mut worst = 0;
        let r = lanes.step(&mut card, vec![admit(1, 8000, 2, 50)], &[], Default::default()).unwrap();
        tokens0.extend(r.tokens);
        for _ in 0..200 {
            if tiles_seen == 4 {
                break;
            }
            let before = card.log.len();
            let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            assert!(r.dones.is_empty());
            tokens0.extend(r.tokens);
            match card.log[before..] {
                ['T'] => {
                    tiles_seen += 1;
                    since_step += 1;
                    worst = worst.max(since_step);
                }
                ['S'] => since_step = 0,
                ref other => panic!("one turn ran {other:?}"),
            }
        }
        // (a tile always leaves the decoding lanes owed a step: never two tiles in a row)
        assert!(tiles_seen == 4 && worst == 1, "{tiles_seen} tiles, {worst} in a row");
        assert!(card.strides.iter().all(|s| s.1 == Stride::Tile), "lane 0 waits for every tile");
        card.pace = std::time::Duration::ZERO;
        assert_eq!(lanes.busy(), 2);
        // Cancel lane 1 mid-prompt: it ends cancelled with no reply, the staging caches drop it.
        assert!(card.staged.0.is_some_and(|(l, _)| l == 1));
        let r = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
        tokens0.extend(r.tokens);
        let (lane, report) = r.dones.into_iter().next().unwrap();
        assert!(lane == 1 && report.stopped_by_cancel && report.generated_tokens.is_empty());
        assert_eq!(card.staged, Staging::default());
        assert_eq!(lanes.busy(), 1);
        assert!(lanes.tiles.as_ref().unwrap().pre.iter().all(Option::is_none));
        // The lane takes a new request, which replies as it would alone.
        let r = lanes.step(&mut card, vec![admit(1, 1200, 3, 6)], &[], Default::default()).unwrap();
        tokens0.extend(r.tokens);
        let mut reply = Vec::new();
        while reply.len() < 6 {
            let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            reply.extend(r.tokens.iter().filter(|t| t.0 == 1).map(|t| t.1));
            tokens0.extend(r.tokens.into_iter().filter(|t| t.0 == 0));
            if let Some((_, d)) = r.dones.iter().find(|d| d.0 == 1) {
                assert_eq!(d.generated_tokens, reply);
            }
        }
        let mut alone = MockCard::new(1, 16_384, true);
        let want = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1200, 3), max_new: 6 }]);
        assert_eq!(reply.iter().map(|&t| t as u32).collect::<Vec<_>>(), want[0].1);
        // Lane 0 kept decoding throughout, as it would alone.
        let mut alone = MockCard::new(1, 16_384, true);
        let want0 = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1, 1), max_new: tokens0.len() }]);
        assert_eq!(tokens0.iter().map(|t| t.1 as u32).collect::<Vec<_>>(), want0[0].1);
        // Cancelling a prompt that does not hold the staging caches leaves them to their lane.
        lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
        lanes.step(&mut card, vec![admit(0, 3000, 4, 5), admit(1, 2000, 5, 5)], &[], Default::default()).unwrap();
        while card.staged.0.is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let (held, _) = card.staged.0.unwrap();
        let other = 1 - held;
        let r = lanes.step(&mut card, vec![], &[other], Default::default()).unwrap();
        assert!(r.dones.iter().any(|d| d.0 == other && d.1.stopped_by_cancel));
        assert!(card.staged.0.is_some_and(|(l, _)| l == held));
        // Clearing every lane leaves nothing staged or held.
        lanes.clear(&mut card);
        assert_eq!((lanes.busy(), card.staged), (0, Staging::default()));
        lanes.step(&mut card, vec![admit(0, 600, 6, 2), admit(1, 600, 6, 2)], &[], Default::default()).unwrap();
    }

    /// Runs `lanes` until lane `lane` ends; its report.
    fn finish(lanes: &mut LaneLoop, card: &mut MockCard, lane: usize) -> crate::engine::GenReport {
        for _ in 0..10_000 {
            let r = lanes.step(card, vec![], &[], Default::default()).unwrap();
            if let Some((_, d)) = r.dones.into_iter().find(|d| d.0 == lane) {
                return d;
            }
        }
        panic!("lane {lane} does not end");
    }

    /// Lanes that draft write what a step of a row a lane writes, whatever their drafts, one or many
    /// at a time, up to a length, an end token or the end of the context.
    #[test]
    fn drafting_lanes_reply_as_lanes_without_drafts() {
        let prompts = || batch_of(&[(700, 1, 90), (40, 2, 300), (1300, 3, 1), (513, 4, 2), (4000, 5, 500), (90, 6, 64)]);
        let card = |lanes, drafts| MockCard { whole: true, drafts, ..MockCard::new(lanes, 4096, true) };
        let want = replies(&mut card(1, 0), prompts());
        assert!(want.iter().any(|r| r.1.len() == 97), "one reply ends with the context");
        for (lanes, drafts, together) in [(1, 7, 1), (2, 1, 1), (2, 3, 2), (3, 7, 1), (3, 3, 2), (4, 3, 4)] {
            let mut card = MockCard { together, ..card(lanes, drafts) };
            let mut got = replies(&mut card, prompts());
            got.sort();
            assert_eq!(got, want, "{lanes} lanes, {drafts} drafts, {together} together");
        }
        // what a report says of the drafts, and a request without any beside one that has them
        let mut card = card(2, 3);
        let mut lanes = LaneLoop::new(&card);
        let mut plain = admit(1, 40, 2, 60);
        plain.params.spec_k = Some(0);
        let r = lanes.step(&mut card, vec![admit(0, 40, 2, 60), plain], &[], Default::default()).unwrap();
        assert!(r.drafted.is_empty() && r.dones.is_empty());
        let (mut reports, mut drafted) = (Vec::new(), [0; 2]);
        while reports.len() < 2 {
            let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            r.drafted.iter().for_each(|&(lane, n)| drafted[lane] += n);
            reports.extend(r.dones);
        }
        reports.sort_by_key(|r| r.0);
        let [(_, a), (_, b)] = &reports[..] else { panic!("two reports") };
        assert_eq!(a.generated_tokens, b.generated_tokens);
        assert_eq!((b.drafted, b.launches as usize, drafted), (0, b.generated_tokens.len() - 1, [a.drafted, 0]));
        assert_eq!(a.launches + a.draft_accepted + 1, a.generated_tokens.len() as u64);
        assert!(a.draft_accepted > 0 && a.draft_accepted < a.drafted && a.accept_per_pos.len() == 3);
        assert_eq!(lanes.busy(), 0);
    }

    fn ask(lane: usize, prompt: &[i32], max_new: u64, cache_prompt: bool) -> BatchLaneAdmit {
        BatchLaneAdmit { lane, prompt: prompt.to_vec(), params: GenParams { max_new, stop_on_eos: true, cache_prompt, ..Default::default() } }
    }

    /// A follow-up reads only what is new, in its own lane or another one, and replies as a request
    /// that reads everything.
    #[test]
    fn a_follow_up_goes_on_from_the_rows_a_lane_keeps() {
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(3, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        let cold = |prompt: &[i32], n: u64| {
            let mut card = MockCard { whole: true, ..MockCard::new(1, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.step(&mut card, vec![ask(0, prompt, n, false)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 0).generated_tokens
        };
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        // Lane 2 decodes all along, so every idle lane's parked rows are written over and over.
        lanes.step(&mut card, vec![ask(2, &ids(40, 9), 30_000, true)], &[], Default::default()).unwrap();
        let first = ids(20_000, 1);
        lanes.step(&mut card, vec![ask(0, &first, 40, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 0);
        assert_eq!((reply.reused_tokens, &reply.generated_tokens), (0, &cold(&first, 40)));
        let mut second = first.clone();
        second.extend(&reply.generated_tokens);
        second.extend(ids(300, 2));
        // The rows up to the last kept position of the first prompt: 39 tiles of 512.
        let tiles = card.tiles_of[0];
        lanes.step(&mut card, vec![ask(0, &second, 30, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 0);
        assert_eq!((reply.reused_tokens, reply.prefix_common), (39 * 512, first.len() as u64));
        assert_eq!((card.tiles_of[0] - tiles, &reply.generated_tokens), (1, &cold(&second, 30)));
        // The third turn starts while the second's lane is taken: another lane takes its rows.
        let mut third = second.clone();
        third.extend(ids(700, 3));
        lanes.step(&mut card, vec![ask(0, &second, 5000, true), ask(1, &third, 20, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 1);
        assert_eq!(reply.generated_tokens, cold(&third, 20));
        assert_eq!(card.resumed.iter().filter(|r| r.0 == 1).map(|r| (r.1, r.2)).collect::<Vec<_>>(), [(0, 39 * 512)]);
        assert_eq!(reply.reused_tokens, 39 * 512);
        // It is that lane's own from then on, and one that may not reuse reads everything.
        for (wanted, rows) in [(true, 41 * 512), (false, 0), (true, 41 * 512)] {
            let mut next = third.clone();
            next.extend(ids(30, 4));
            lanes.step(&mut card, vec![ask(1, &next, 3, wanted)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, 1);
            assert_eq!((reply.reused_tokens, reply.generated_tokens), (rows, cold(&next, 3)));
        }
        let stats = lanes.prefix_stats().unwrap();
        assert_eq!((stats.slots, stats.requests, stats.hits, stats.last_reused_rows), (9, 8, 5, 41 * 512));
        // The session ends: idle lanes keep their rows for the next one.
        lanes.clear(&mut card);
        lanes.step(&mut card, vec![ask(1, &third, 3, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 1).reused_tokens, 41 * 512);
    }

    /// Chats that the lanes no longer hold come back from host memory, into whichever lane the next
    /// turn runs in, and reply as one that reads everything; several lanes at once, with cancels.
    #[test]
    fn chats_the_lanes_have_lost_come_back_into_any_lane() {
        const LANES: usize = 3;
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(LANES, 40_960, true) };
        let hosts = card.hosts(4 << 30);
        card.pace = Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        let cold = |prompt: &[i32], n: u64| {
            let mut card = MockCard { whole: true, ..MockCard::new(1, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.step(&mut card, vec![ask(0, prompt, n, false)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 0).generated_tokens
        };
        let mut chats: Vec<Vec<i32>> = (0..6).map(|c| ids(9_000 + 1_700 * c, c as u32 + 1)).collect();
        let restores = |lanes: &LaneLoop| lanes.prefix_stats().unwrap().host.unwrap().get().0.restores;
        // Each chat once, two lanes' worth of others between its turns: all of them are saved.
        for c in 0..6 {
            lanes.step(&mut card, vec![ask(c % LANES, &chats[c], 2, true)], &[], Default::default()).unwrap();
            assert_eq!(finish(&mut lanes, &mut card, c % LANES).reused_tokens, 0);
            lanes.idle(&mut card, &mut || false).unwrap();
        }
        assert_eq!(restores(&lanes), 0);
        // Three lost chats at once, each in another lane than before.
        let next = |chat: &[i32], salt| [chat, &ids(300, salt)].concat();
        let turn: Vec<_> = (0..3).map(|c| next(&chats[c], 40 + c as u32)).collect();
        lanes.step(&mut card, (0..3).map(|c| ask((c + 1) % LANES, &turn[c], 5, true)).collect(), &[], Default::default()).unwrap();
        let mut replies = vec![None; LANES];
        while replies.iter().any(Option::is_none) {
            for (lane, reply) in lanes.step(&mut card, vec![], &[], Default::default()).unwrap().dones {
                replies[lane] = Some(reply);
            }
        }
        for c in 0..3 {
            let r = replies[(c + 1) % LANES].as_ref().unwrap();
            assert_eq!((r.reused_tokens, &r.generated_tokens), ((chats[c].len() as u64 - 1) / 512 * 512, &cold(&turn[c], 5)), "chat {c}");
            chats[c] = turn[c].clone();
        }
        assert_eq!(restores(&lanes), 3);
        // Turns, cancels and pauses in any order, and saves in slices of three tiles.
        lanes.slice = 3 * 512 * 4;
        let mut dice = 7u64;
        let mut roll = |n: u64| {
            dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (dice >> 33) % n
        };
        let mut running: Vec<Option<(usize, Vec<i32>, u64)>> = vec![None; LANES];
        let (mut finished, mut reused, mut salt) = (0, 0, 100);
        while finished < 60 {
            let mut admits = Vec::new();
            let mut cancels = Vec::new();
            for lane in 0..LANES {
                match &running[lane] {
                    None if roll(6) == 0 => {
                        let c = roll(6) as usize;
                        if running.iter().flatten().any(|r| r.0 == c) {
                            continue;
                        }
                        salt += 1;
                        // (one turn in three takes back a part of the chat)
                        let keep = if roll(3) == 0 { chats[c].len().saturating_sub(roll(3_000) as usize).max(1) } else { chats[c].len() };
                        let mut prompt = next(&chats[c][..keep], salt);
                        prompt.truncate(30_000);
                        admits.push(ask(lane, &prompt, 1 + roll(12), true));
                        running[lane] = Some((c, prompt, admits.last().unwrap().params.max_new));
                    }
                    Some(_) if roll(40) == 0 => cancels.push(lane),
                    _ => {}
                }
            }
            for (lane, reply) in lanes.step(&mut card, admits, &cancels, Default::default()).unwrap().dones {
                let (c, prompt, n) = running[lane].take().unwrap();
                if !reply.stopped_by_cancel {
                    assert_eq!(reply.generated_tokens, cold(&prompt, n), "after {finished} replies");
                    chats[c] = prompt;
                    finished += 1;
                    reused += u64::from(reply.reused_tokens > 0);
                }
            }
            if running.iter().all(Option::is_none) {
                let mut polls = roll(400);
                lanes.idle(&mut card, &mut || { polls = polls.saturating_sub(1); polls == 0 }).unwrap();
            }
        }
        let came_back = restores(&lanes);
        assert!(reused > 40 && came_back > 8, "{reused} of 60 went on, {came_back} from host memory");
    }

    /// While a saved chat comes back into a lane in slices, the steps of other lanes write a row of that
    /// lane behind the slices: it is none that the chat before counts as its own if the request is
    /// cancelled and that chat goes on.
    #[test]
    fn a_restore_that_is_cancelled_spoils_no_other_chat() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let cold = |prompt: &[i32]| {
            let mut card = MockCard { whole: true, ..MockCard::new(1, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.step(&mut card, vec![ask(0, prompt, 3, false)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 0).generated_tokens
        };
        // (the two chats start with the same rows: none, or up to the last ones of a tile)
        for (shared, drafts, slices) in [(0, 0, 1), (0, 0, 4), (4_000, 0, 1), (4_094, 7, 1), (0, 7, 2)] {
            let start = ids(shared, 9);
            let (gone, held) = ([&start[..], &ids(9_500, 2)].concat(), [&start[..], &ids(9_000, 1)].concat());
            let mut card = MockCard { kept: 3, whole: true, drafts, together: 2 * usize::from(drafts > 0), ..MockCard::new(2, 40_960, true) };
            let hosts = card.hosts(1 << 30);
            let mut lanes = LaneLoop::new(&card).with_host(hosts);
            lanes.slice = 3 * 512 * 4;
            for chat in [&gone, &held] {
                lanes.step(&mut card, vec![ask(1, chat, 2, true)], &[], Default::default()).unwrap();
                finish(&mut lanes, &mut card, 1);
                lanes.idle(&mut card, &mut || false).unwrap();
            }
            // Lane 0 writes on until the end of all this.
            let read = card.tiles_of[1];
            lanes.step(&mut card, vec![admit(0, 1, 5, 20_000)], &[], Default::default()).unwrap();
            lanes.step(&mut card, vec![ask(1, &[&gone[..], &ids(300, 3)].concat(), 3, true)], &[], Default::default()).unwrap();
            for _ in 1..slices {
                lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            }
            assert_eq!((lanes.waiting.len(), card.tiles_of[1]), (1, read), "it is on its way");
            assert!(lanes.step(&mut card, vec![], &[1], Default::default()).unwrap().dones[0].1.stopped_by_cancel);
            let turn = [&held[..], &ids(300, 4)].concat();
            lanes.step(&mut card, vec![ask(1, &turn, 3, true)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, 1);
            assert_eq!((reply.reused_tokens, reply.generated_tokens), ((held.len() as u64 - 1) / 512 * 512, cold(&turn)), "{shared} shared rows, {drafts} drafts, {slices} slices");
        }
    }

    /// More chats than lanes stay on the card, whatever lane their next turn runs in, and reply as one
    /// that reads everything: turns, cancels and other lengths in any order, with and without host memory.
    #[test]
    fn parked_chats_come_back_from_the_shelves() {
        const LANES: usize = 2;
        const CHATS: usize = 4;
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let cold = |prompt: &[i32], n: u64| {
            let mut card = MockCard { whole: true, ..MockCard::new(1, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            // (a prompt of one tile and a reply of one token end in this very call)
            let first = lanes.step(&mut card, vec![ask(0, prompt, n, false)], &[], Default::default()).unwrap().dones.pop();
            first.map_or_else(|| finish(&mut lanes, &mut card, 0), |d| d.1).generated_tokens
        };
        for host in [false, true] {
            let mut card = MockCard { kept: 2, whole: true, shelves: (3, 32_768), ..MockCard::new(LANES, 40_960, true) };
            let hosts = if host { card.hosts(1 << 30) } else { None };
            let mut lanes = LaneLoop::new(&card).with_host(hosts);
            lanes.slice = 4 * 512 * 4;
            let mut chats: Vec<Vec<i32>> = (0..CHATS).map(|c| ids(6_000 + 1_700 * c, c as u32 + 1)).collect();
            // Every chat in turn, always in the lane of another one: read once, and never again.
            for turn in 0..3 {
                for c in 0..CHATS {
                    // (far enough for a kept position the shelf does not have)
                    chats[c].extend(ids(1100, 50 + turn * 7 + c as u32));
                    let lane = (c + turn as usize) % LANES;
                    lanes.step(&mut card, vec![ask(lane, &chats[c], 3, true)], &[], Default::default()).unwrap();
                    let reply = finish(&mut lanes, &mut card, lane);
                    assert_eq!(reply.generated_tokens, cold(&chats[c], 3), "chat {c} turn {turn}");
                    let park = reply.park.unwrap();
                    assert_eq!(reply.reused_tokens > 0, turn > 0, "chat {c} turn {turn}");
                    assert_eq!((park.restored, park.restore_rows), (turn > 0, reply.reused_tokens), "chat {c} turn {turn}");
                    assert_eq!(park.parked, turn > 0 || c >= LANES, "chat {c} turn {turn}");
                }
            }
            let mut dice = 11u64;
            let mut roll = |n: u64| {
                dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (dice >> 33) % n
            };
            let mut running: Vec<Option<(usize, Vec<i32>, u64)>> = vec![None; LANES];
            let (mut finished, mut came_back, mut reused) = (0, 0, 0);
            while finished < 80 {
                let (mut admits, mut cancels) = (Vec::new(), Vec::new());
                for lane in 0..LANES {
                    match &running[lane] {
                        None if roll(4) == 0 => {
                            let c = roll(CHATS as u64 + 1) as usize;
                            if c < CHATS && running.iter().flatten().any(|r| r.0 == c) {
                                continue;
                            }
                            // (one in five is a chat of its own, one in three takes back a part of its chat)
                            let mut prompt = chats.get(c).cloned().unwrap_or_else(|| ids(3_000 + 11 * finished, 900 + finished as u32));
                            if roll(3) == 0 {
                                prompt.truncate(prompt.len().saturating_sub(roll(3_000) as usize).max(1));
                            }
                            prompt.extend(ids(150, 100 + finished as u32));
                            prompt.truncate(36_000);
                            admits.push(ask(lane, &prompt, 1 + roll(9), roll(12) > 0));
                            running[lane] = Some((c, prompt, admits.last().unwrap().params.max_new));
                        }
                        Some(_) if roll(50) == 0 => cancels.push(lane),
                        _ => {}
                    }
                }
                for (lane, reply) in lanes.step(&mut card, admits, &cancels, Default::default()).unwrap().dones {
                    let (c, prompt, n) = running[lane].take().unwrap();
                    if !reply.stopped_by_cancel {
                        assert_eq!(reply.generated_tokens, cold(&prompt, n), "after {finished} replies");
                        if let Some(chat) = chats.get_mut(c) {
                            *chat = prompt;
                        }
                        finished += 1;
                        came_back += u64::from(reply.park.unwrap().restored);
                        reused += u64::from(reply.reused_tokens > 0);
                    }
                }
            }
            // (a third of the turns take back rows, some of them in front of the one position a shelf has)
            assert!(came_back > 15 && reused > 30, "of 80 {reused} went on, {came_back} from a shelf (host memory: {host})");
        }
    }

    /// A lane that writes gets a step between any two slices of the save another lane's new request
    /// waits for, and what was saved comes back.
    #[test]
    fn a_reply_goes_on_while_another_lane_s_chat_is_saved() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 40_960, true) };
        let hosts = card.hosts(1 << 30);
        card.pace = Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.slice = 4 * 512 * 4;
        let (chat, other) = (ids(20_000, 1), ids(3_000, 2));
        // (a chat of two turns: one that was read once is saved only where copies are quick)
        for turn in [&chat[..], &[&chat[..], &ids(300, 4)].concat()] {
            lanes.step(&mut card, vec![ask(1, turn, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1);
        }
        lanes.step(&mut card, vec![ask(0, &ids(700, 3), 400, true)], &[], Default::default()).unwrap();
        while lanes.slots[0].is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        // 39 tiles in slices of four, then the states, and a step of lane 0 with each.
        let before = lanes.steps;
        lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
        let mut calls = 1;
        while !lanes.waiting.is_empty() {
            assert_eq!(lanes.steps, before + calls);
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            calls += 1;
        }
        assert!((10..=16).contains(&calls), "{calls}");
        finish(&mut lanes, &mut card, 1);
        let restores = |lanes: &LaneLoop| lanes.prefix_stats().unwrap().host.unwrap().get().0.restores;
        assert_eq!((lanes.prefix_stats().unwrap().host.unwrap().get().0.saves > 0, restores(&lanes)), (true, 0));
        let reply = {
            lanes.step(&mut card, vec![ask(1, &[&chat[..], &ids(300, 4)].concat(), 4, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1)
        };
        assert_eq!((reply.reused_tokens, restores(&lanes)), (39 * 512, 1));
        assert!(lanes.slots[0].is_some());
        // `other` was read once: the time its reading took decides whether it was saved whole, and only then
        // it comes back.
        lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 1);
        let before_last = restores(&lanes);
        assert!([(0, 1), (5 * 512, 2)].contains(&(reply.reused_tokens, before_last)), "{} rows, {before_last} restores", reply.reused_tokens);
        // The chat comes back in slices too: 39 tiles, then the state, then its first tile.
        let (before, mut calls) = (lanes.steps, 1);
        lanes.step(&mut card, vec![ask(1, &[&chat[..], &ids(300, 4)].concat(), 2, true)], &[], Default::default()).unwrap();
        while !lanes.waiting.is_empty() {
            assert_eq!(lanes.steps, before + calls);
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            calls += 1;
        }
        // (first `other` is saved, which was read once: quick here)
        assert!((11..=15).contains(&calls), "{calls}");
        let reply = finish(&mut lanes, &mut card, 1);
        assert_eq!((reply.reused_tokens, restores(&lanes)), (39 * 512, before_last + 1));
        // A request that goes on from what its lane holds waits for nothing.
        lanes.step(&mut card, vec![ask(1, &[&chat[..], &ids(300, 4), &ids(50, 5)].concat(), 2, true)], &[], Default::default()).unwrap();
        assert!(lanes.waiting.is_empty() && lanes.slots[0].is_some());
    }

    /// A chat that comes back from host memory in slices is written over the one its lane holds, which is on
    /// a shelf by then.
    #[test]
    fn a_chat_is_on_its_shelf_before_a_slice_is_written_over_it() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let mut card = MockCard { kept: 2, whole: true, shelves: (1, 32_768), ..MockCard::new(2, 40_960, true) };
        let hosts = card.hosts(1 << 30);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.slice = 4 * 512 * 4;
        let next = |p: &[i32], salt| [p, &ids(700, salt)].concat();
        let (long, other, last) = (ids(20_000, 1), ids(9_000, 2), ids(8_000, 3));
        // Two turns of each: the long chat leaves the one shelf when `last` drops `other`.
        for prompt in [&long, &next(&long, 4), &other, &next(&other, 5), &last, &next(&last, 6)] {
            lanes.step(&mut card, vec![ask(1, prompt, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1);
        }
        lanes.step(&mut card, vec![ask(0, &ids(700, 7), 30_000, true)], &[], Default::default()).unwrap();
        while lanes.slots[0].is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        // (no prompt goes to the one shelf that the request itself goes on from)
        for (prompt, reused, restored, waits) in [(next(&long, 4), 40, false, true), (next(&last, 6), 16, true, false)] {
            lanes.step(&mut card, vec![ask(1, &next(&prompt, 8), 2, true)], &[], Default::default()).unwrap();
            assert!(lanes.waiting.len() <= 1 && (!waits || lanes.waiting.len() == 1));
            let reply = finish(&mut lanes, &mut card, 1);
            let park = reply.park.unwrap();
            assert_eq!((reply.reused_tokens, park.parked, park.restored), (reused * 512, !restored, restored), "{waits}");
            assert!(lanes.slots[0].is_some());
        }
    }

    /// Prompts on disk behind the lanes of a fresh `card` with `lanes` lanes, in `dir`.
    fn on_disk(lanes: usize, dir: &std::path::Path) -> (MockCard, LaneLoop) {
        use crate::{engine::direct_files::Contents, prompt_store::{of_test, SaveAt}};
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(lanes, 40_960, true) };
        let hosts = card.hosts(1 << 30);
        let (cfg, store) = of_test(dir, Some(SaveAt::Last));
        let (lane, slot) = (4 * card.max_ctx as u64, 4 * (1 + card.max_ctx as u64));
        let all = Arena::hbm(BASE, lane + slot).unwrap().backing();
        let contents = Contents {
            rows: vec![SavedRows { caches: vec![all.subspan(0, lane).unwrap()], chunk_rows: 4096, heads: 1, row_bytes: 4, block: 128 }],
            group: 256,
            state: vec![all.subspan(lane, slot).unwrap()],
            drafter: vec![],
        };
        let files = Files::open(Some(&cfg), hosts.as_deref(), || Ok(contents), 512, |_, _| Ok(vec![store])).unwrap();
        let lanes = LaneLoop::new(&card).with_host(hosts).with_files(files);
        (card, lanes)
    }

    /// Chats come back from disk into a load with another number of lanes, reply as one that reads
    /// everything, and no other lane waits for them.
    #[test]
    fn chats_on_disk_come_back_into_another_load() {
        let dir = std::env::temp_dir().join(format!("gaudium-lane-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let cold = |prompt: &[i32], n: u64| {
            let mut card = MockCard { whole: true, ..MockCard::new(1, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.step(&mut card, vec![ask(0, prompt, n, false)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 0).generated_tokens
        };
        let files = |n: usize| {
            let there = || std::fs::read_dir(&dir).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "prompt")).count();
            for _ in 0..2_000 {
                if there() == n {
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("{} files, not {n}: {:?}", there(), std::fs::read_dir(&dir).unwrap().flatten().map(|f| f.path()).collect::<Vec<_>>());
        };
        let chats = [ids(9_000, 1), ids(12_345, 2)];
        let next = |c: usize| [&chats[c][..], &ids(300, 40 + c as u32)].concat();
        let (mut card, mut lanes) = on_disk(2, &dir);
        lanes.step(&mut card, (0..2).map(|c| ask(c, &chats[c], 2, true)).collect(), &[], Default::default()).unwrap();
        while lanes.busy() > 0 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        lanes.idle(&mut card, &mut || false).unwrap();
        files(2);
        drop(lanes);

        // Another load: a reply in lane 0 goes on while lane 2 waits for its file.
        let (mut card, mut lanes) = on_disk(3, &dir);
        lanes.step(&mut card, vec![ask(0, &ids(40, 9), 30_000, true)], &[], Default::default()).unwrap();
        // (it looks for a file of its own first, which may take a busy machine more than one call)
        while lanes.slots[0].is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let steps = |card: &MockCard| card.log.iter().filter(|c| **c == 'S').count();
        let held = lanes.files.as_ref().unwrap().hold();
        let before = steps(&card);
        lanes.step(&mut card, vec![ask(2, &next(0), 5, true)], &[], Default::default()).unwrap();
        for _ in 0..20 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        assert_eq!((lanes.waiting.len(), steps(&card) >= before + 20, card.tiles_of[2]), (1, true, 0));
        drop(held);
        let reply = finish(&mut lanes, &mut card, 2);
        assert_eq!((reply.reused_tokens, reply.generated_tokens), ((9_000 - 1) / 512 * 512, cold(&next(0), 5)));
        assert_eq!(lanes.busy(), 1);
        lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();

        // One lane, a damaged file: the request reads its whole prompt, and saves it again.
        drop(lanes);
        for f in std::fs::read_dir(&dir).unwrap().flatten() {
            let mut bytes = std::fs::read(f.path()).unwrap();
            let at = bytes.len() - 9;
            bytes[at] ^= 4;
            std::fs::write(f.path(), bytes).unwrap();
        }
        let (mut card, mut lanes) = on_disk(1, &dir);
        for (rows, turn) in [(0, 0), (0, 1)] {
            lanes.step(&mut card, vec![ask(0, &next(turn), 5, true)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, 0);
            assert_eq!((reply.reused_tokens, reply.generated_tokens), (rows, cold(&next(turn), 5)), "chat {turn}");
            lanes.idle(&mut card, &mut || false).unwrap();
        }
        drop(lanes);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A lane's chat is saved in slices while the file of another comes in, and both start alike: each
    /// goes on as one that reads everything.
    #[test]
    fn a_file_comes_in_beside_the_save_of_a_chat_that_starts_like_it() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let cold = |prompt: &[i32], n: u64| {
            let mut card = MockCard { whole: true, ..MockCard::new(1, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.step(&mut card, vec![ask(0, prompt, n, false)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 0).generated_tokens
        };
        for round in 0..6 {
            let dir = std::env::temp_dir().join(format!("gaudium-lane-beside-{}-{round}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let common = ids(5 * 512 + 40, 1);
            let (a, b) = ([&common[..], &ids(12_000, 2)].concat(), [&common[..], &ids(9_000 + 700 * round, 3)].concat());
            let (mut card, mut lanes) = on_disk(1, &dir);
            lanes.step(&mut card, vec![ask(0, &a, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 0);
            lanes.idle(&mut card, &mut || false).unwrap();
            while !std::fs::read_dir(&dir).unwrap().flatten().any(|f| f.path().extension().is_some_and(|e| e == "prompt")) {
                std::thread::sleep(Duration::from_millis(5));
            }
            drop(lanes);

            let (mut card, mut lanes) = on_disk(3, &dir);
            lanes.slice = 512 * 4;
            for salt in [4, 5] {
                lanes.step(&mut card, vec![ask(1, &[&b[..], &ids(300, salt)].concat(), 2, true)], &[], Default::default()).unwrap();
                finish(&mut lanes, &mut card, 1);
            }
            lanes.step(&mut card, vec![ask(0, &ids(40, 9), 30_000, true)], &[], Default::default()).unwrap();
            // lane 1 gives up its chat, and lane 2 asks for the one on disk
            let (next_a, next_b) = ([&a[..], &ids(200, 6)].concat(), [&b[..], &ids(300, 5), &ids(100, 7)].concat());
            lanes.step(&mut card, vec![ask(1, &ids(3_000, 8), 2, true), ask(2, &next_a, 5, true)], &[], Default::default()).unwrap();
            let mut replies = [None, None, None];
            while replies[1..].iter().any(Option::is_none) {
                for (lane, reply) in lanes.step(&mut card, vec![], &[], Default::default()).unwrap().dones {
                    replies[lane] = Some(reply);
                }
            }
            let reply = replies[2].take().unwrap();
            assert_eq!((reply.reused_tokens, reply.generated_tokens), ((a.len() as u64 - 1) / 512 * 512, cold(&next_a, 5)), "{round}");
            lanes.step(&mut card, vec![ask(1, &next_b, 5, true)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, 1);
            assert_eq!(reply.generated_tokens, cold(&next_b, 5), "{round}");
            assert!(reply.reused_tokens > 9_000, "{round}: {}", reply.reused_tokens);
            drop(lanes);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// A request that waits for its file is cancelled like any other, and its lane is free.
    #[test]
    fn a_request_that_waits_for_its_file_can_be_cancelled() {
        let dir = std::env::temp_dir().join(format!("gaudium-lane-wait-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (mut card, mut lanes) = on_disk(2, &dir);
        let prompt = prompt_of(2_000, 1).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let held = lanes.files.as_ref().unwrap().hold();
        lanes.step(&mut card, vec![ask(1, &prompt, 4, true)], &[], Default::default()).unwrap();
        assert_eq!((lanes.waiting.len(), lanes.busy(), card.log.len()), (1, 1, 0));
        assert!(lanes.step(&mut card, vec![ask(1, &prompt, 4, true)], &[], Default::default()).is_err());
        lanes.step(&mut card, vec![ask(0, &prompt[..700], 4, false)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 0).generated_tokens.len(), 4);
        let r = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
        assert!(r.dones[0].0 == 1 && r.dones[0].1.stopped_by_cancel && lanes.busy() == 0);
        drop(held);
        lanes.step(&mut card, vec![ask(1, &prompt, 4, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 1).generated_tokens.len(), 4);
        drop(lanes);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Asks `lane` for the first `len` tokens of one prompt, checks the reply against a cold read and
    /// returns the rows it went on from.
    fn reused(lanes: &mut LaneLoop, card: &mut MockCard, lane: usize, len: usize) -> u64 {
        let ids = prompt_of(len, 1).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        lanes.step(card, vec![ask(lane, &ids, 3, true)], &[], Default::default()).unwrap();
        let reply = finish(lanes, card, lane);
        let cold = vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(len, 1), max_new: 3 }];
        let want = replies(&mut MockCard::new(1, 40_960, true), cold);
        assert_eq!(reply.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), want[0].1, "{len}");
        reply.reused_tokens
    }

    /// Where a step reads a prompt's last row, a position kept exactly where the tiles end is not gone on
    /// from: the tiles always have a row left to read.
    #[test]
    fn a_position_at_the_end_of_the_tiles_leaves_them_a_row_to_read() {
        let mut card = MockCard { kept: 3, ..MockCard::new(2, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        // 2,600 tokens keep rows 1,024 and 2,048. The tiles of 2,049 tokens read 2,048 rows: they go on
        // from the first, and write the rows of the second again.
        assert_eq!([2600, 2049, 2600].map(|len| reused(&mut lanes, &mut card, 0, len)), [0, 1024, 1536]);
    }

    /// A prompt without a tile writes over its lane's rows, so the lane keeps none to go on from.
    #[test]
    fn a_prompt_without_a_tile_leaves_its_lane_no_rows() {
        let mut card = MockCard { kept: 3, ..MockCard::new(2, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        assert_eq!([2500, 1, 2500, 2500].map(|len| reused(&mut lanes, &mut card, 0, len)), [0, 0, 0, 2048]);
        assert_eq!(reused(&mut lanes, &mut card, 1, 2500), 2048);
    }

    /// A long prompt cancelled in the middle goes on there when it is asked again, whether or not the
    /// staging had passed to another lane.
    #[test]
    fn a_cancelled_prompt_goes_on_where_it_stopped() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        for other in [false, true] {
            let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            let long = ids(20_000, 1);
            lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
            for _ in 0..9 {
                lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            }
            assert_eq!(card.tiles_of[0], 10);
            if other {
                lanes.step(&mut card, vec![ask(1, &ids(900, 2), 1, true)], &[], Default::default()).unwrap();
                finish(&mut lanes, &mut card, 1);
            }
            let read = card.tiles_of[0];
            assert!(read < 39);
            let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
            assert!(r.dones[0].1.stopped_by_cancel);
            lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, 0);
            let staged = card.resumed.iter().any(|r| r.2 == read * 512);
            assert_eq!(reply.reused_tokens, if staged { read as u64 * 512 } else { 0 });
            assert!(staged || other, "the staging held the rows and their state");
            let mut alone = MockCard { whole: true, ..MockCard::new(1, 40_960, true) };
            let want = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(20_000, 1), max_new: 4 }]);
            assert_eq!(reply.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), want[0].1);
        }
    }

    #[test]
    fn a_prompt_cancelled_between_two_positions_stops_at_the_next() {
        let long: Vec<i32> = prompt_of(20_000, 1).into_iter().map(|t| t as i32).collect();
        // (prompt tiles read when the cancel comes, and those the next request goes on from)
        for (tiles, stops) in [(9, 10), (10, 10), (38, 38)] {
            let mut card = MockCard { kept: 3, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
            while card.tiles_of[0] < tiles {
                lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            }
            let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
            assert!(r.dones[0].1.stopped_by_cancel && card.tiles_of[0] == stops);
            lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
            assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, stops as u64 * 512);
        }
        // Too near its end to reach another one, it stops where it is.
        let mut card = MockCard { kept: 3, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, vec![ask(0, &long[..900], 4, true)], &[], Default::default()).unwrap();
        lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
        assert_eq!(card.tiles_of[0], 1);
    }

    #[test]
    fn a_lane_admitted_while_busy_is_refused() {
        let mut card = MockCard::new(2, 4096, true);
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, vec![admit(0, 900, 1, 5)], &[], Default::default()).unwrap();
        assert!(lanes.step(&mut card, vec![admit(0, 10, 2, 5)], &[], Default::default()).is_err());
        let mut card = MockCard::new(2, 4096, true);
        let mut lanes = LaneLoop::new(&card);
        assert!(lanes.step(&mut card, vec![admit(2, 10, 2, 5)], &[], Default::default()).is_err());
    }
}
