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
        direct_batch_pick::{pick_alone, HostRows, Lane, Picks, Stopped, NOT_FINITE, NO_PICK},
        direct_batch_worker::{BatchLaneAdmit, BatchLaneStepResult},
        direct_close::{located, reading, Failed},
        direct_files::{Fetch, Files},
        direct_hbm::{is_no_room, no_room},
        direct_host::{Copies, HostSide},
        direct_prefix::{self, position_at, stop_row},
        insight::direct::lanes::{LaneEvent, Stepped},
        lane_reuse::{Kept, LaneReuse, Shelves},
        lane_slices::{micros_since, Slice, SliceDriver, SlicedLanes, Turn},
        qwen3::{host_tier::Share, park_tier::ParkReport, prefix_cache::{ImageId, PrefixStats, Reuse}, KV_CHUNK},
        EngineConfig, GenParams,
    },
    live_profile::{part, Phase},
};
use g2cf_exec::{
    arena::Span,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag},
    tpc::Element,
};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(super) type ServerLane = Lane<u32>;

/// Why a request cannot be served although the card is well: it ends with this, and the other lanes
/// go on. Any other error of a [`LaneEngine`] ends the session.
#[derive(Debug)]
pub(super) struct Refused(pub String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// Why no model of `vocab` tokens reads `prompt`: a token that names no row of its embedding.
// TODO(rusty-bends-overhaul): a prompt that reaches the card names only rows of the embedding.
pub(super) fn outside(prompt: &[i32], vocab: usize) -> Option<String> {
    let id = prompt.iter().find(|&&t| usize::try_from(t).map_or(true, |t| t >= vocab))?;
    Some(format!("token {id} is outside the vocabulary of {vocab} tokens"))
}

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
// kept positions does not fit, and the one named instead fits. A plan that fails at every context for
// one reason that is not the card's memory is refused with that reason alone.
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
    let (sized, why) = match plan(&with(cfg.max_ctx, false, 0)) {
        Ok(n) => (true, format!("they need {:.2} GiB of HBM and a load may take {:.2}", gib(n), gib(card))),
        // (a wrong option, which no smaller load would cure)
        Err(e) if !is_no_room(&e) && plan(&with(KV_CHUNK, false, 0)).is_err_and(|least| least == e) => return Err(e),
        Err(e) => (false, e),
    };
    let (mut low, mut high) = (0, cfg.max_ctx / KV_CHUNK);
    while high - low > 1 {
        let mid = (low + high) / 2;
        if fits(mid * KV_CHUNK, false, 0) { low = mid } else { high = mid }
    }
    let least = if low == 0 {
        // TODO(rusty-bends-overhaul): the smallest context is one that does not fit, and what is missing is
        // what its plan takes beyond the card.
        let missing = match plan(&with(KV_CHUNK, false, 0)) {
            Ok(n) => format!("they need {:.2} GiB, {:.2} more than a load may take", gib(n), gib(n.saturating_sub(card))),
            Err(e) => e,
        };
        format!("no context fits that many lanes: at the smallest, {KV_CHUNK} positions, {missing}")
    } else {
        let ctx = low * KV_CHUNK;
        format!("the largest context that fits is {ctx} positions a lane ({} in total)", ctx * cfg.lanes)
    };
    let refusal = format!("{} lanes of {} positions do not fit: {why}; {least}", cfg.lanes, cfg.max_ctx);
    // (lanes that fit with a smaller context have no wrong option)
    Err(if sized || low > 0 { no_room(refusal) } else { refusal })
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

/// The copies of `pairs`, one way (`save`: from the first of each to the second).
pub(super) fn stage_programs(session: &mut DagSession, pairs: &[(Span, Span)], within: Option<[Span; 2]>, save: bool) -> Result<Vec<PreparedDag>> {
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
    /// chunk holds `chunk_rows` rows. `kept`: the staging's state (in form 0, or in the one its caller
    /// asks a slot for) and its place, of every position kept with one; the shelves' are the last, `forms`
    /// of each. Shelves whose copies the command space has no room for are left out ([`Self::places`]).
    pub(super) fn prepare(
        session: &mut DagSession,
        lanes: usize,
        (shelves, forms): (usize, usize),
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
        let forms = if kept.is_empty() { 0 } else { forms };
        let (of_lanes, of_shelves) = kept.split_at(kept.len().checked_sub(shelves * forms).ok_or("shelves without places for a state")?);
        let mut kept = of_lanes
            .iter()
            .map(|pairs| Ok([stage_programs(session, pairs, within, true)?, stage_programs(session, pairs, within, false)?]))
            .collect::<Result<Vec<_>>>()?;
        let (parked, full) = direct_prefix::as_many(session, shelves as u64, |session, i| {
            let p = pairs(lanes + i)?;
            let mut lists: Vec<(&[(Span, Span)], Option<[Span; 2]>)> = p.chunks.iter().map(|c| (c.as_slice(), p.within)).collect();
            lists.extend(of_shelves[i * forms..][..forms].iter().map(|s| (s.as_slice(), within)));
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

    /// Rows it writes to a lane at once.
    pub(super) fn chunk_rows(&self) -> u64 {
        self.chunk_rows as u64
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

    /// The staging takes rows `0..rows` of lane `from`'s caches, and the state kept in `slot`, which
    /// comes in form `form`, for the prompt lane `lane` starts to read; the lane whose rows it held
    /// gets them back.
    pub(super) fn resume(&mut self, session: &mut DagSession, lane: usize, from: usize, rows: usize, slot: usize, form: usize) -> Result<()> {
        let moves = self.held.stage(lane, rows)?;
        let out = moves.save.into_iter().flat_map(|(held, r)| self.save[held].programs(r, self.chunk_rows, Some(self.form)));
        let back = self.load[from].programs(rows, self.chunk_rows, None);
        let state = self.kept.get(slot).into_iter().flat_map(|k| &k[1]);
        run_all(session, out.chain(back).chain(state).collect())?;
        self.form = form;
        Ok(())
    }

    /// The form of the state held.
    pub(super) fn form(&self) -> usize {
        self.form
    }

    /// Copies the first `rows` rows of place `from` to place `to`, which no step writes to, and the state
    /// (in form 0) between the slots `state`: through the staging, and the lane whose rows it held gets them back.
    // TODO(rusty-bends-overhaul): the rows lie inside the caches of both places, and the staging holds
    // no lane's rows afterwards.
    pub(super) fn park(&mut self, session: &mut DagSession, from: usize, to: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
        let most = |copies: &[StageCopies], p: usize| copies.get(p).map_or(0, |c| c.chunks.len() * self.chunk_rows);
        if from == to || rows == 0 || rows > most(&self.load, from).min(most(&self.save, to)) {
            return Err(format!("{rows} rows of place {from} do not fit place {to}").into());
        }
        self.resume(session, to, from, rows, state.map_or(usize::MAX, |s| s[0]), 0)?;
        if let Some([_, slot]) = state {
            self.keep(session, slot)?;
        }
        self.stopped(session, to)?;
        Ok(())
    }

    /// Keeps the staging's state, in the form that `slot` was prepared for, in `slot`.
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

    /// Whether the staging holds the rows of lane `lane`'s prompt.
    pub(super) fn holds(&self, lane: usize) -> bool {
        self.held.0.is_some_and(|(held, _)| held == lane)
    }

    /// The lane whose rows the staging holds gets them back, and it holds none.
    // TODO(rusty-bends-overhaul): afterwards nothing reads the staging's rows before a stage loads them.
    pub(super) fn leave(&mut self, session: &mut DagSession) -> Result<()> {
        let held = self.held.0.take();
        run_all(session, held.into_iter().flat_map(|(lane, rows)| self.save[lane].programs(rows, self.chunk_rows, Some(self.form))).collect())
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
        crate::engine::direct_trace::run_drained(session, &programs)?;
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
    /// Its lane cannot serve it.
    refused: bool,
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

/// Tiles one call for a prompt tile reads at most ([`Stride::Free`]).
const TILES_AT_ONCE: usize = 2;

/// Rows one step of the lanes writes to one of them at most, behind its position or where it is parked.
const STEP_ROWS: usize = 256;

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
    /// Deferred `reuse.end` row count per lane when Case-B `Mode::Auto` probes wait for
    /// `step_parked` (0 = none), so a live cancel/Off still closes or drops the run cleanly.
    deferred_end: Vec<usize>,
    pace: TilePace,
}

impl Tiles {
    fn new(lanes: usize, reuse: Option<LaneReuse>) -> Self {
        Self {
            drv: SliceDriver::new(lanes),
            table: LaneTable::new(lanes),
            pre: (0..lanes).map(|_| None).collect(),
            reuse,
            deferred_end: vec![0; lanes],
            pace: TilePace::default(),
        }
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

/// How the lanes that decode take their next steps. All write the same tokens, so the clock may decide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Way {
    /// One row of every lane in one step.
    Step,
    /// Each lane a step of its own, with or without drafts.
    Own,
    /// One step that verifies the drafts of every lane.
    Round,
}

/// What the drafts of a request brought in its first steps.
#[derive(Clone, Copy, Default)]
struct Begun {
    /// The most tokens a step of it can bring (one or none: it drafts nothing).
    most: f64,
    tokens: f64,
    steps: u32,
}

/// Which way has taken less time for a token of every lane.
pub(super) struct LanePace {
    /// Milliseconds of a step and of a drafted one the lanes share.
    step: Option<f64>,
    round: Option<f64>,
    /// Whether that is the time of the first drafted step alone, which finds nothing at hand yet.
    first: bool,
    /// Milliseconds of each lane's own step, and the tokens a lane's drafts bring in one.
    each: Vec<[Option<f64>; 2]>,
    /// The first drafted steps of each lane's request.
    begun: Vec<Begun>,
    /// Milliseconds such steps may still lose where drafts are not known to pay (below zero: owed).
    purse: f64,
    /// What the pace of lanes that run alone still gets of the time passed here, where there is one ([`Self::pair`]).
    given: Option<f64>,
    /// The same as `each` over the last steps of all lanes and requests, and how many were timed. A request
    /// starts from it: its first drafts alone say little.
    usual: [(f64, u32); 2],
    /// Milliseconds of steps since each way was last tried while another one was faster (a clock each:
    /// with one for all, the cheapest trial would always come first and the others never).
    spent: [f64; 3],
    /// How much longer than at first each way waits for its next trial, and the milliseconds of a step (a
    /// lane's own, for those) that its last one began with.
    waits: [(f64, f64); 3],
    /// Whether requests have looked for themselves what a way brings since its last trial.
    looked: [bool; 3],
    /// Steps left of such a trial, its way, and the lanes that began it.
    trial: (u32, Way, usize),
    /// The way whose trial is not judged yet.
    tried: Option<Way>,
}

impl LanePace {
    /// Steps of a trial, and how many times what it is to lose must have been spent before it.
    pub(super) const TRIAL: u32 = 8;
    pub(super) const PAYS: f64 = 50.0;
    /// Steps of a trial without drafts: each brings one token, so it only looks at their time again.
    const PLAIN: u32 = 3;
    /// The longest wait for a trial of a way whose time stays the same, in first waits.
    const PATIENCE: f64 = 8.0;
    /// The wait for a trial of a way that the first steps of requests take now and then, in first waits: both
    /// together are to lose less than 4 %.
    const LOOKED: f64 = 5.5;
    /// Steps in which a request's drafts may still turn out to be good, whatever those of the requests
    /// before it were. (There are texts whose first five are refused and whose later ones pay.)
    const FIRST: u32 = 7;
    /// What those steps may lose, in milliseconds: at once, and for each one that passes. (Of short replies
    /// they are a large part.)
    const PURSE: (f64, f64) = (85.0, 0.0225);
    /// What they may owe beyond that, in milliseconds: the first `LOOK` steps of a request that runs alone, and its
    /// later ones. The difference is kept for requests to come, so that each may show its first drafts, whatever
    /// the ones before it lost.
    const OWED: [f64; 2] = [60.0, 15.0];
    const LOOK: u32 = 2;
    /// The part of the second number of `PURSE` that shared steps leave to lanes alone ([`Self::pair`]).
    const ALONE: f64 = 0.0075;
    /// How many steps of a request count as much as the hope that its drafts are all right, while half of the
    /// purse is there and below that. (With one, short replies whose drafts gain little use the purse up, and
    /// nothing is left for a good one behind them; with less, a good one whose first draft is refused is lost.)
    const HOPE: [f64; 2] = [1.0, 1.0 / 3.0];
    /// Steps the usual time of a lane's own step is taken over.
    const USUAL: u32 = 32;

    pub(super) fn new(lanes: usize) -> Self {
        Self { step: None, round: None, first: false, each: vec![[None; 2]; lanes], begun: vec![Begun::default(); lanes], purse: Self::PURSE.0, given: None, usual: [(0.0, 0), (1.0, 0)], spent: [0.0; 3], looked: [false; 3], waits: [(1.0, 0.0); 3], trial: (0, Way::Step, 0), tried: None }
    }

    /// Two of them, for an engine that times the steps of a lane alone apart: of shared steps, and of those.
    /// Chats that start one after the other each run alone at first, for so short a time that it alone would never
    /// pay for the drafts they look at in it.
    pub(super) fn pair(lanes: usize) -> [Self; 2] {
        [Self { given: Some(0.0), ..Self::new(lanes) }, Self::new(lanes)]
    }

    /// The time passed in shared steps counts for lanes alone too.
    // TODO(rusty-bends-overhaul): what both get for a millisecond is no more than the second number of `PURSE`.
    pub(super) fn share([shared, alone]: &mut [Self; 2]) {
        let given = shared.given.as_mut().map_or(0.0, std::mem::take);
        alone.purse = (alone.purse + given).min(Self::PURSE.0);
    }

    /// Lane `lane` takes another request, which drafts with one of `widths` (none: it does not).
    pub(super) fn begins(&mut self, lane: usize, widths: &[u64]) {
        self.each[lane] = [None; 2];
        self.begun[lane] = Begun { most: widths.iter().max().map_or(1.0, |&k| k as f64 + 1.0), ..Begun::default() };
    }

    /// Whether the request of `lane` is still to show what its drafts bring.
    fn young(&self, lane: usize) -> bool {
        self.begun[lane].most > 1.0 && self.begun[lane].steps < Self::FIRST
    }

    /// The tokens a drafted step of `lane` is taken to bring: by its request's own first steps, as far as they
    /// were better than those of the requests before it. (Were they worse, a few of them say little.)
    // TODO(rusty-bends-overhaul): one at least, and no more than its request can have or those before it had.
    fn tokens(&self, lane: usize) -> f64 {
        let (known, b) = (self.each[lane][1].unwrap_or(self.usual[1].0), self.begun[lane]);
        if (1..Self::TRIAL).contains(&b.steps) { known.max(b.tokens / f64::from(b.steps)) } else { known }
    }

    /// The same where its request starts: it may be one whose drafts are all right, which each of its first
    /// steps confirms or not.
    fn hoped(&self, lane: usize) -> f64 {
        let (b, hope) = (self.begun[lane], Self::HOPE[usize::from(self.purse < Self::PURSE.0 / 2.0)]);
        if self.young(lane) { self.tokens(lane).max((b.most * hope + b.tokens) / (hope + f64::from(b.steps))) } else { self.tokens(lane) }
    }

    /// How `lanes` take their next steps, as far as they can (`own`, `round`): each way until it was
    /// timed, then the fastest, and now and then another one.
    // TODO(rusty-bends-overhaul): the way returned is one the lanes can take.
    pub(super) fn way(&mut self, lanes: impl ExactSizeIterator<Item = usize>, own: bool, round: bool) -> Way {
        let n = lanes.len();
        // (a lane alone has no reason to share a step, unless only that one drafts)
        if n == 0 || n == 1 && (own || !round) {
            return if own { Way::Own } else { Way::Step };
        }
        let can = |way| match way {
            Way::Step => true,
            Way::Own => own,
            Way::Round => round,
        };
        if self.step.is_none() {
            return Way::Step;
        }
        let lanes: Vec<usize> = lanes.collect();
        let young = lanes.iter().any(|&lane| self.young(lane));
        // (the first steps of a request are no trial of steps without drafts, and a trial of a few lanes'
        // own steps costs many times as much once all of them write)
        if self.trial.0 > 0 && (young && self.trial.1 == Way::Step || self.trial.1 == Way::Own && n > self.trial.2) {
            (self.trial.0, self.tried) = (0, None);
        }
        if let (left @ 1.., way, _) = self.trial {
            self.trial.0 = left - 1;
            if can(way) {
                return way;
            }
            (self.trial.0, self.tried) = (0, None);
        }
        if own && self.usual[0].1 < Self::TRIAL {
            return Way::Own;
        }
        // (a few drafts say what drafts bring)
        if round && (self.round.is_none() || self.first || self.usual[1].1 < Self::TRIAL) {
            return Way::Round;
        }
        // the time all lanes take for a step each, and for a token each, by the tokens a step of each brings
        let ms_of = |lane: usize| self.each[lane][0].unwrap_or(self.usual[0].0);
        let turn: f64 = lanes.iter().map(|&lane| ms_of(lane)).sum();
        let times = |tokens: &dyn Fn(usize) -> f64| {
            let apart: f64 = lanes.iter().map(|&lane| ms_of(lane) / tokens(lane)).sum();
            let rows: f64 = lanes.iter().map(|&lane| 1.0 / tokens(lane)).sum();
            [[self.step.unwrap_or(0.0); 2], [turn, apart], self.round.map_or([0.0; 2], |ms| [ms, ms * rows / n as f64])]
        };
        let ways = || [Way::Own, Way::Round, Way::Step].into_iter().filter(|&w| can(w));
        let fastest = |times: &[[f64; 2]; 3]| ways().min_by(|&a, &b| times[a as usize][1].total_cmp(&times[b as usize][1])).unwrap_or(Way::Step);
        let known = times(&|lane| self.tokens(lane));
        let best = fastest(&known);
        let time = |way: Way| known[way as usize];
        // the time of a step of all lanes, and the share of it the fastest way would not need
        let lost = |w: Way| time(w)[0] * (1.0 - time(best)[1] / time(w)[1]);
        // the first steps of a request are the trial of its drafts, where those could pay
        // (one that has begun and still looks good goes on, on credit: half of it would be lost for nothing)
        // TODO(rusty-bends-overhaul): a request takes FIRST steps at most for what its drafts might bring alone,
        // and all of them lose no more than the purse has held and that much credit.
        // (a lane alone: its first drafts from what is kept for them, and less credit for the later ones)
        let begun = lanes.iter().any(|&lane| self.young(lane) && self.begun[lane].steps > 0);
        let credit = match lanes[..] {
            [lane] if self.young(lane) => Self::OWED[usize::from(self.begun[lane].steps >= Self::LOOK)],
            _ if begun => Self::PURSE.0,
            _ => 0.0,
        };
        let hoped = young.then(|| fastest(&times(&|lane| self.hoped(lane))));
        if let Some(way) = hoped.filter(|&w| w != Way::Step && (w == best || lost(w) <= self.purse + credit)) {
            // (they put off the next trial, but do not begin its wait anew: behind short requests none would ever come)
            self.purse -= lost(way);
            (self.looked[way as usize], self.tried) = (true, None);
            return way;
        }
        // (a lane's own step, for those)
        let ms = |way| time(way)[0] / if way == Way::Own { n as f64 } else { 1.0 };
        // each trial that found the time it began with makes the next wait twice as long; one that did not
        // makes it the first again
        // TODO(rusty-bends-overhaul): a way the lanes can take is tried again after PATIENCE first waits
        // at most, and after one while no lane drafts (LOOKED where the first steps of requests did) or once a
        // trial has found another time.
        if let Some(way) = self.tried.take() {
            let (wait, was) = self.waits[way as usize];
            let same = (ms(way) - was).abs() <= 0.1 * was;
            self.waits[way as usize].0 = if same { (wait * 2.0).min(Self::PATIENCE) } else { 1.0 };
        }
        // (while no lane drafts, a trial also finds what drafts would bring now: that one waits longer only where
        // requests look for themselves)
        let wait = |w: Way| if best == Way::Step { if self.looked[w as usize] { Self::LOOKED } else { 1.0 } } else { self.waits[w as usize].0 };
        let due = |&w: &Way| w != best && self.spent[w as usize] >= lost(w) * f64::from(Self::TRIAL) * Self::PAYS * wait(w);
        let next = ways().find(due);
        self.waits[best as usize].0 = 1.0;
        if best == Way::Step {
            // (it needs no trial soon after the drafts of another request take over)
            self.spent[Way::Step as usize] = 0.0;
        }
        let Some(next) = next else { return best };
        (self.spent[next as usize], self.looked[next as usize]) = (0.0, false);
        (self.waits[next as usize].1, self.tried) = (ms(next), Some(next));
        self.trial = (if next == Way::Step { Self::PLAIN } else { Self::TRIAL } - 1, next, n);
        next
    }

    /// Lane `lane` wrote `tokens` in a verify step, its own if that took `ms`.
    pub(super) fn took(&mut self, lane: usize, ms: Option<f64>, tokens: usize) {
        for (i, new) in [ms, Some(tokens.max(1) as f64)].into_iter().enumerate() {
            let Some(new) = new else { continue };
            let (usual, steps) = &mut self.usual[i];
            *steps = (*steps + 1).min(Self::USUAL);
            *usual += (new - *usual) / f64::from(*steps);
            let known = *steps > Self::TRIAL;
            let m = self.each[lane][i].filter(|_| known).unwrap_or(*usual);
            self.each[lane][i] = Some(if known { Self::toward(m, new) } else { m });
        }
        let b = &mut self.begun[lane];
        (b.tokens, b.steps) = (b.tokens + tokens.max(1) as f64, b.steps.saturating_add(1));
        if b.steps == Self::TRIAL {
            let own = b.tokens / f64::from(b.steps);
            self.each[lane][1] = self.each[lane][1].map(|m| m.max(own));
        }
        self.passed(ms.unwrap_or(0.0));
    }

    pub(super) fn shared(&mut self, ms: f64) {
        self.step = Some(self.step.map_or(ms, |m| Self::toward(m, ms)));
        self.passed(ms);
    }

    /// All lanes took a drafted step together.
    pub(super) fn round(&mut self, ms: f64) {
        let first = self.round.is_none();
        self.round = Some(self.round.filter(|_| !self.first).map_or(ms, |m| Self::toward(m, ms)));
        self.first = first;
        self.passed(ms);
    }

    fn passed(&mut self, ms: f64) {
        self.spent.iter_mut().for_each(|spent| *spent += ms);
        let given = self.given.as_mut().map_or(0.0, |given| {
            *given += ms * Self::ALONE;
            Self::ALONE
        });
        self.purse = (self.purse + ms * (Self::PURSE.1 - given)).min(Self::PURSE.0);
    }

    fn toward(mean: f64, x: f64) -> f64 {
        mean + (x - mean) / 8.0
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
    previews: &'a Previews<'a>,
}

impl Ask<'_> {
    /// Shows the request what its lane verifies, if it asked (`input`: the last token, then the drafts).
    /// An engine that has the drafts before it launches the step says so then. For one whose card drafts
    /// and verifies in one go the loop does, ahead of the tokens. Only the first word on a step counts.
    // TODO(rusty-bends-overhaul): a request is shown the drafts of a step once, and none if it did not ask.
    pub fn preview(&self, input: &[i32]) -> Result<()> {
        let (told, lane) = (self.previews.told.get(), 1u64 << self.lane);
        if self.params.ghost.is_none() || told & lane != 0 {
            return Ok(());
        }
        self.previews.told.set(told | lane);
        match input.get(1..) {
            None | Some([]) => Ok(()),
            Some(drafts) => (self.previews.show.borrow_mut())(self.lane, drafts).map_err(|e| format!("lane {} previews: {e}", self.lane).into()),
        }
    }
}

/// Where the drafts of a step go, and the lanes that had their word.
struct Previews<'a> {
    show: std::cell::RefCell<&'a mut dyn FnMut(usize, &[i32]) -> std::io::Result<()>>,
    told: std::cell::Cell<u64>,
}

impl<'a> Previews<'a> {
    fn to(show: &'a mut dyn FnMut(usize, &[i32]) -> std::io::Result<()>) -> Self {
        Self { show: show.into(), told: 0.into() }
    }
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
    /// of a step they share ([`Self::step_parked`]). Where the tiles leave a prompt's last row, a shared step
    /// reads it.
    fn drafts(&self) -> bool {
        false
    }
    /// Whether the lanes that decode now, each at its position, take their next steps that way: an
    /// engine that can do several, with drafts or without, takes the fastest way ([`LanePace`]).
    fn apart(&mut self, _at: &[(usize, usize)]) -> bool {
        self.drafts()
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
    /// The list of the best scores of that row ([`direct_row_list`]), from which most draws take their token
    /// without the row. `None`: the card makes none in such a step.
    fn verified_list(&mut self, _lane: usize, _row: usize) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
    /// Lane `lane` keeps the first `picked.len()` rows of its last verify step, whose picks these are,
    /// and goes on: at most `left` more tokens.
    fn verify_done(&mut self, _lane: usize, _picked: &[i32], _left: usize, _params: &GenParams) -> Result<()> {
        Err("this engine drafts nothing".into())
    }
    /// Every lane of the last verify step is done: those that go on may draft together.
    fn round_done(&mut self) -> Result<()> {
        Ok(())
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
    /// Lane `lane` takes a request (before any of its rows is read), or refuses it ([`Refused`]).
    fn lane_starts(&mut self, _lane: usize, _request: &mut ServerLane) -> Result<()> {
        Ok(())
    }
    /// Does one piece of what lane `lane`'s prompt needs before a tile reads it from row `from` on:
    /// an image or a clip it holds is encoded. Returns whether there was one, so that the other
    /// lanes have their turn between two. One that is encoded beside the card is only begun, and the
    /// lane waits for it ([`Self::waits`]). It may write over what the last step or tile left: the loop
    /// has read all it takes from it ([`Self::lanes_stepped`]).
    fn prepare_rows(&mut self, _lane: usize, _from: usize) -> Result<bool> {
        Ok(false)
    }
    /// Whether lane `lane` waits for work beside the card, behind at most `up_to` more.
    fn waits(&mut self, _lane: usize, _up_to: Duration) -> bool {
        false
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
    /// The images of lane `lane`'s request that no tile ends inside, each its first row and its rows: a
    /// tile holds one whole, so a kept position inside one has the state in front of it ([`stop_row`]).
    fn uncut(&self, _lane: usize) -> &[(usize, usize)] {
        &[]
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
    /// The largest token of each lane's row of the last step or prompt.
    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        Err("this engine names no largest tokens".into())
    }
    /// Whether [`Self::argmax_batch`] has the largest tokens; else they come from the lists.
    fn names_largest(&self) -> bool {
        true
    }
    /// The lists of the best scores of those rows, one a lane ([`direct_row_list`]), for the draws and the
    /// parent's picks, and for the largest tokens where the card does not name them. `None`: the card makes none.
    fn row_lists(&mut self) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
    fn logit_rows(&mut self) -> Result<Vec<u8>>;
    /// What happens to the lanes, for an engine whose requests may ask for readouts of their steps
    /// ([`LaneEvent`]). Nothing here can fail a request.
    fn tell(&mut self, _event: LaneEvent<'_>) {}
    /// Lane `lane` is done with its request: nothing reads its rows any more.
    fn lane_ended(&mut self, lane: usize) {
        self.tell(LaneEvent::Ends { lane });
        self.lane_retired(lane);
    }
    /// Progress reports (the live record of each lane).
    fn lane_admitted(&mut self, lane: usize, prompt_len: usize);
    fn lane_drafted(&mut self, drafts: usize);
    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration);
    /// The time a prompt tile took, which was `measured` (a card of a test has its own clock).
    fn tile_time(&self, measured: Duration) -> Duration {
        measured
    }
    fn lane_retired(&mut self, lane: usize);
    /// Device or state error recorded by a non-fallible hook (e.g. a failed steering dose reset
    /// in `lane_retired`). Checked immediately after retirement before any other lane submits
    /// device work.
    fn lane_fault(&self) -> Result<()> {
        Ok(())
    }
    /// If `lane` is running a Phase-1 unsteered `Mode::Auto` probe, returns `Some(verdict_row)`
    /// (the prompt row whose unsteered residual decides whether steering arms). Default: `None`.
    fn auto_probe_row(&self, _lane: usize) -> Option<usize> {
        None
    }
    /// Evaluates the `Mode::Auto` prompt-boundary verdict on `lane` after either a prompt tile
    /// (`from_tile = Some((base, end))`) or a single-row decode step (`from_tile = None`) computed
    /// `verdict_row` unsteered. If armed (`Ok(true)`), the engine has switched `lane` to its armed
    /// dose and `fixed_dose_mark`, and the caller drops the probe state and restarts `lane` from
    /// row 0. If unarmed (`Ok(false)`), `lane` stays at `0.0` and continues without re-prefilling.
    fn resolve_auto_verdict(&mut self, _lane: usize, _from_tile: Option<(usize, usize)>) -> Result<bool> {
        Ok(false)
    }
    /// The call is at its end: nothing the last step or tile left on the card is read any more.
    fn lanes_stepped(&mut self);
    fn lanes_cleared(&mut self);
    /// The lanes that since the last call got a row whose scores are not finite, in a step or a prompt tile
    /// and whoever asked for the row.
    fn spoiled(&mut self) -> Vec<usize> {
        Vec::new()
    }
    /// Whether the scores of row `row` of lane `lane` are not finite in what the lanes ran last: a verify
    /// step, or (row 0) a step or prompt tile that gave the lane one row. An engine that does not look says no.
    fn unread(&self, _lane: usize, _row: usize) -> bool {
        false
    }
    /// Whether it clears what holds a value that is not finite before another request can read it
    /// ([`Self::spoiled`], [`Self::clear_lane`]). Behind such scores any other engine closes, and the next
    /// request loads the model again ([`Failed::not_finite`]).
    fn clears(&self) -> bool {
        false
    }
    /// Clears what lane `lane`, which has no request that began, holds on the card.
    fn clear_lane(&mut self, _lane: usize) -> Result<()> {
        Ok(())
    }
}

/// The card side of the slice driver: the engine and the lane states.
struct LaneCard<'a, E> {
    engine: &'a mut E,
    table: &'a mut LaneTable,
    reuse: &'a mut Option<LaneReuse>,
    pace: &'a mut TilePace,
    tainted: &'a [bool],
    /// The requests that end because their lane cannot serve them.
    refused: &'a mut Vec<(usize, String)>,
    /// `Mode::Auto` prompt-boundary verdicts resolved during prefill tiles in this step.
    verdicts: &'a mut Vec<(usize, bool)>,
    /// Deferred Case-B `reuse.end` row counts per lane (0 = none).
    deferred_end: &'a mut [usize],
    /// The error that ended the last tile: the driver passes only its text on ([`kind_of`]).
    failed: &'a mut Option<Failed>,
}

impl<E> LaneCard<'_, E> {
    /// The text of the engine's error `e` with the place it arose in, for the driver.
    fn told(&mut self, place: std::fmt::Arguments<'_>, e: Box<dyn std::error::Error>) -> String {
        let failed = Failed::from(e).at(place);
        let text = failed.to_string();
        *self.failed = Some(failed);
        text
    }
}

/// The error whose text the driver gave back.
// TODO(rusty-bends-overhaul): an error is of the kind of the engine's only if it is that one.
fn kind_of(text: String, failed: Option<Failed>) -> Box<dyn std::error::Error> {
    failed.filter(|f| f.to_string() == text).map_or_else(|| text.into(), Into::into)
}

/// A prompt as the tables of kept rows compare it.
fn ids(prompt: &[u32]) -> Vec<i32> {
    prompt.iter().map(|&t| t as i32).collect()
}

/// Lane `lane` begins the request `st`: `kept` rows of its prompt lie in the lane, and `reused` anywhere.
fn begins(lane: usize, st: &ServerLane, kept: usize, reused: usize) -> LaneEvent<'_> {
    LaneEvent::Begins { lane, tap: st.params.insight.as_ref(), kept, prompt: st.prompt.len(), reused }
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
        engine.tell(LaneEvent::Stages { lane: None });
        engine.park(lane, park.shelf, park.rows, park.state)?;
        (report.parked, report.park_bytes, report.park_ms) = (true, park.rows as u64 * shelves.row_bytes, began.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

impl<E: LaneEngine> LaneCard<'_, E> {
    /// The kept position whose state lane `lane`'s prompt has when it is read up to `row`, or `row`.
    fn position(&self, lane: usize, row: usize) -> usize {
        self.reuse.as_ref().map_or(row, |r| position_at(row, self.engine.uncut(lane), r.tile()))
    }

    /// [`LaneReuse::before`] with the engine's copies.
    fn before(&mut self, lane: usize, rows: usize, slot: Option<usize>) -> Result<()> {
        match self.reuse.as_mut().filter(|r| r.has_behind()) {
            Some(reuse) => self.engine.copies(&mut |copier| reuse.before(lane, rows, slot, copier)),
            None => Ok(()),
        }
    }

    /// Lane `lane`'s prompt begins: at the rows a lane keeps of it.
    /// Whether its rows came back from host memory for it.
    fn begin(&mut self, lane: usize, pre: &mut Prefilling) -> Result<bool> {
        pre.begun = true;
        let Some(reuse) = self.reuse else {
            self.engine.tell(begins(lane, &pre.lane, 0, 0));
            return Ok(false);
        };
        if self.tainted.get(lane).copied().unwrap_or(false) {
            reuse.forget(lane);
            self.engine.tell(begins(lane, &pre.lane, 0, 0));
            return Ok(false);
        }
        // (of the rows the tiles read, the last is always read again)
        let (prompt, marks) = (ids(&pre.lane.prompt[..pre.rows]), self.engine.marks(lane));
        // Under a Phase-1 Mode::Auto probe, `verdict_row` MUST execute fresh in a prompt tile
        // (never skipped by prefix reuse) so we can read its unsteered residual row.
        // Gate `wanted` BEFORE `bring`/`begin` so a cached prefix past `vrow` (e.g. `back > 0`)
        // never triggers a wasted host restore or stale reuse stats.
        let kind = pre.lane.params.reuse().only_if(
            self.engine
                .auto_probe_row(lane)
                .is_none_or(|vrow| reuse.expected(lane, &prompt, &marks, true) <= vrow),
        );
        // TODO(rusty-bends-overhaul): a prompt that is read ahead moves no lane's prompt to a shelf, and
        // goes on from nothing but what a lane or a shelf holds.
        let wanted = kind.keeps();
        if kind != Reuse::Ahead {
            shelve(self.engine, reuse, lane, &prompt, &marks, wanted, &mut pre.lane.park)?;
        }
        if reuse.has_host() {
            self.engine.copies(&mut |copier| reuse.bring(lane, &prompt, &marks, wanted, copier))?;
        }
        let brought = reuse.has_brought(lane);
        let start = reuse.begin(lane, &prompt, &marks, kind)?;
        if self.engine.auto_probe_row(lane).is_some_and(|vrow| start.rows > vrow) {
            reuse.forget(lane);
            self.engine.tell(begins(lane, &pre.lane, 0, 0));
            pre.lane.reused = [0, 0];
            return Ok(brought);
        }
        // TODO(rusty-bends-overhaul): the first tile starts at the row the kept state is behind.
        let rows = stop_row(start.rows, self.engine.uncut(lane));
        // TODO(rusty-bends-overhaul): rows count as kept only where they lay in this lane before.
        let kept = if start.from == lane && !brought { rows } else { 0 };
        self.engine.tell(begins(lane, &pre.lane, kept, rows));
        pre.lane.reused = [rows, start.common];
        if start.rows > 0 {
            if reuse.has_behind() && start.from != lane {
                self.engine.copies(&mut |copier| reuse.before(lane, start.rows, start.copy, copier))?;
            }
            let began = Instant::now();
            self.engine.tell(LaneEvent::Stages { lane: Some(lane) });
            self.engine.resume(lane, start.from, rows, start.slot)?;
            self.engine.tell(LaneEvent::Staged { lane, rows });
            if let Some(r) = pre.lane.park.as_mut().filter(|_| reuse.is_shelf(start.from)) {
                (r.restored, r.restore_bytes, r.restore_ms, r.restore_rows) = (true, start.rows as u64 * reuse.shelves().row_bytes, began.elapsed().as_secs_f64() * 1e3, start.rows as u64);
            }
            if let Some(slot) = start.copy {
                self.engine.keep(slot)?;
            }
            pre.done = rows;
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
            let brought = self.begin(lane, pre).map_err(|e| self.told(format_args!("lane {lane} prompt start"), e))?;
            // (that copy was a slice of its own for the lanes that write)
            if brought && !self.table.batch().is_empty() {
                return Ok(Slice::More);
            }
        }
        match self.engine.prepare_rows(lane, pre.done) {
            Ok(false) => {}
            Ok(true) => return Ok(Slice::More),
            Err(e) => {
                pre.refused = e.is::<Refused>();
                return Err(e.to_string());
            }
        }
        let base = pre.done;
        self.engine.tell(LaneEvent::Runs);
        self.engine.tell(LaneEvent::Stages { lane: Some(lane) });
        // (a prompt that is read ahead gives way behind every tile)
        let stride = self.pace.stride(base, pre.lane.params.read_ahead || !self.table.batch().is_empty());
        let reach = base + TILES_AT_ONCE * pre.tile;
        self.before(lane, reach, None).map_err(|e| self.told(format_args!("lane {lane} old prompt"), e))?;
        let from = self.position(lane, base);
        let keep = self.reuse.as_ref().and_then(|r| r.next(lane, from)).map(|at| stop_row(at, self.engine.uncut(lane)));
        let began = Instant::now();
        pre.done = self
            .engine
            .prompt_tile(lane, &pre.lane.prompt[..pre.rows], base, stride, keep)
            .map_err(|e| self.told(format_args!("lane {lane} prompt tile at {base}"), reading(pre.rows.min(reach), e)))?;
        if pre.done <= base || pre.done > pre.rows.min(reach) {
            return Err(format!("lane {lane} read a tile from row {base} to {} of {}", pre.done, pre.rows));
        }
        if let Some(vrow) = self.engine.auto_probe_row(lane) {
            if base <= vrow && vrow < pre.done {
                let armed = self
                    .engine
                    .resolve_auto_verdict(lane, Some((base, pre.done)))
                    .map_err(|e| self.told(format_args!("lane {lane} auto steering verdict"), e))?;
                self.verdicts.push((lane, armed));
                if armed {
                    // Armed: drop the unsteered probe, notify radar/mind-reader/observatory so
                    // they discard unsteered probe rows, and restart this lane from row 0 at the
                    // armed dose + fixed_dose_mark (sibling lanes decode uninterrupted).
                    self.engine.prompt_dropped(lane);
                    if let Some(r) = self.reuse.as_mut() {
                        r.forget(lane);
                    }
                    self.engine.tell(LaneEvent::Ends { lane });
                    self.engine.tell(LaneEvent::Lost { lane });
                    pre.begun = false;
                    pre.done = 0;
                    pre.expected = 0;
                    pre.lane.reused = [0, 0];
                    return Ok(Slice::More);
                }
            }
        }
        self.engine.tell(LaneEvent::Staged { lane, rows: pre.done });
        let took = self.engine.tile_time(began.elapsed());
        self.pace.read(base, pre.done, pre.tile, took);
        if let Some(r) = self.reuse.as_mut() {
            r.took(lane, pre.done - base, took);
        }
        let (to, whole) = (self.position(lane, pre.done), self.engine.state_is_whole(lane));
        if let Some(slot) = self.reuse.as_mut().and_then(|r| r.read(lane, from, to, whole)) {
            self.before(lane, 0, Some(slot)).map_err(|e| self.told(format_args!("lane {lane} old position"), e))?;
            self.engine.keep(slot).map_err(|e| self.told(format_args!("lane {lane} kept position"), e))?;
        }
        if pre.done < pre.lane.prompt.len() {
            self.engine.lane_advanced(lane, pre.done, pre.lane.started.elapsed());
        }
        if pre.done < pre.rows {
            return Ok(Slice::More);
        }
        self.engine.prompt_done(lane, pre.rows).map_err(|e| self.told(format_args!("lane {lane} prompt copy"), e))?;
        self.engine.tell(LaneEvent::Read { lane, rows: pre.rows });
        // Defer `r.end` if a Case-B Mode::Auto probe is still pending for `step_parked`, so a
        // probe pass that arms on the next step is never offered to other lanes or `save_behind`.
        if self.engine.auto_probe_row(lane).is_none() {
            self.deferred_end[lane] = 0;
            if let Some(r) = self.reuse {
                r.end(lane, pre.rows, false, false);
            }
        } else {
            self.deferred_end[lane] = pre.rows;
        }
        Ok(Slice::Ready(()))
    }

    fn finish_prefill(&mut self, _lane: usize, pre: Prefilling, (): ()) -> std::result::Result<Option<ServerLane>, String> {
        let mut run = pre.lane;
        // (a prompt read to its end waits at its last row for its first token)
        run.pos = pre.rows.min(run.prompt.len() - 1);
        Ok(Some(run))
    }

    // TODO(rusty-bends-overhaul): only a request that was refused before a tile of it failed ends
    // alone, and its lane is free and holds nothing of it.
    fn fail_prefill(&mut self, lane: usize, pre: Prefilling, err: String) -> std::result::Result<Option<ServerLane>, String> {
        if !pre.refused {
            // (a failed prompt program leaves the card in no known state: the session ends)
            return Err(err);
        }
        self.engine.prompt_dropped(lane);
        self.deferred_end[lane] = 0;
        if let Some(r) = self.reuse {
            r.forget(lane);
        }
        self.engine.lane_ended(lane);
        self.engine.lane_fault().map_err(|e| e.to_string())?;
        self.refused.push((lane, err));
        Ok(None)
    }

    fn waits(&mut self, lane: usize) -> bool {
        self.engine.waits(lane, Duration::ZERO)
    }

    fn drain_prefill(&mut self) -> std::result::Result<(), String> {
        // (every tile runs to completion inside its slice)
        Ok(())
    }

    fn run_done(_run: &ServerLane) -> bool {
        false
    }
}

/// How long a step without other work waits at most for a file or an encoder on the host: a cancel comes
/// in between two.
const BESIDE_WAIT: Duration = Duration::from_millis(10);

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
    /// The part of the lanes' time that a save behind a request takes.
    share: Share,
    /// Per-lane taint set when live steering changes a lane's dose mid-request: prevents mixed-dose
    /// rows from entering or staying in that lane's table, shelves, host RAM, or disk.
    tainted: Vec<bool>,
    /// A request since the load ended before its reply was whole: nobody may have seen the scores of its
    /// last step.
    doubt: bool,
    /// `Mode::Auto` prompt-boundary verdicts accumulated across settles/steps until returned.
    verdicts: Vec<(usize, bool)>,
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
            share: Share::default(),
            tainted: vec![false; b],
            doubt: false,
            verdicts: Vec::new(),
            steps: 0,
            tiles_read: 0,
        }
    }

    /// Drops what the lanes keep whose rows the last work of the engine left with values that are not finite
    /// ([`LaneEngine::spoiled`]). One without a request gets them cleared, the others when their next starts.
    // TODO(rusty-bends-overhaul): behind the call that ran such a step or tile no other lane, shelf, host
    // memory or file takes a row or a state of that lane, and every other lane keeps its own.
    fn drop_spoiled(&mut self, engine: &mut impl LaneEngine) -> Result<()> {
        for lane in engine.spoiled() {
            self.steer_taint(lane);
            let begun = self.tiles.as_ref().and_then(|t| t.pre.get(lane)?.as_ref()).is_some_and(|p| p.begun);
            if !begun && self.slots.get(lane).is_some_and(Option::is_none) {
                engine.clear_lane(lane)?;
            }
        }
        Ok(())
    }

    /// Taints `lane` after a live steering dose change mid-request, or a row that is not finite, so its
    /// rows are dropped from its table and never enter shelves, host RAM, or disk.
    // TODO(rusty-bends-overhaul): tainting `lane` drops only `lane`'s pending fetch, active run,
    // held table and unsaved host state; every other lane, every shelf and every other host/disk
    // entry stays intact.
    pub(super) fn steer_taint(&mut self, lane: usize) {
        if lane >= self.tainted.len() {
            return;
        }
        self.tainted[lane] = true;
        if let Some((_, st, fetch)) = self.waiting.iter_mut().find(|w| w.0 == lane) {
            *fetch = None;
            st.params.cache_prompt = false;
        }
        if let Some(t) = &mut self.tiles {
            if let Some(p) = t.pre.get_mut(lane).and_then(Option::as_mut) {
                p.lane.params.cache_prompt = false;
            }
            if let Some(r) = &mut t.reuse {
                r.forget(lane);
            }
            t.deferred_end[lane] = 0;
        }
    }

    /// Puts prompts on disk behind that host memory.
    pub(super) fn with_files(mut self, files: Option<Files>) -> Self {
        let reuse = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()).filter(|r| r.has_host());
        if let (Some(files), Some(reuse)) = (files, reuse) {
            reuse.measure(files.speed());
            self.files = Some(files);
        }
        self
    }

    /// Puts host memory behind the rows the lanes keep: a side for each lane (`None`: there is none).
    pub(super) fn with_host(mut self, hosts: Option<Vec<HostSide>>) -> Self {
        if let (Some(t), Some(hosts)) = (&mut self.tiles, hosts) {
            // (this loop asks before every write: a prompt a request drops is saved behind it)
            let hosts = hosts.into_iter().map(HostSide::saving_behind).collect();
            t.reuse = t.reuse.take().map(|r| r.with_hosts(hosts));
        }
        self
    }

    /// While no request waits and no lane has work: saves what host memory lacks of the prompts the
    /// lanes hold, until `stop` says that a request has come.
    pub(super) fn idle(&mut self, engine: &mut impl LaneEngine, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        let busy = !self.waiting.is_empty() || self.slots.iter().any(Option::is_some) || self.tiles.as_ref().is_some_and(|t| t.pre.iter().any(Option::is_some));
        if let Some(files) = self.files.as_ref().filter(|_| !busy) {
            files.idle();
        }
        match self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
            Some(reuse) if !busy && reuse.has_unsaved() => engine.copies(&mut |copier| reuse.save(copier, stop)),
            _ => Ok(()),
        }
    }

    /// What the lanes kept and requests went on from (`None`: they keep nothing).
    pub(super) fn prefix_stats(&self) -> Option<PrefixStats> {
        Some(self.with_file_stats(self.tiles.as_ref()?.reuse.as_ref()?.stats()))
    }

    /// The same with what lane `lane`'s own last request went on from.
    pub(super) fn prefix_stats_of(&self, lane: usize) -> Option<PrefixStats> {
        Some(self.with_file_stats(self.tiles.as_ref()?.reuse.as_ref()?.stats_of(lane)))
    }

    fn with_file_stats(&self, stats: PrefixStats) -> PrefixStats {
        PrefixStats { files: self.files.as_ref().and_then(Files::stats), ..stats }
    }

    pub(super) fn clear(&mut self, engine: &mut impl LaneEngine) {
        (0..self.slots.len()).for_each(|lane| engine.tell(LaneEvent::Ends { lane }));
        engine.lanes_cleared();
        self.waiting.clear();
        self.tainted.fill(false);
        self.verdicts.clear();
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
        if rows == 0 || !st.params.reuse().keeps() {
            return None;
        }
        let (prompt, marks) = (ids(&st.prompt[..rows]), engine.marks(lane));
        if engine.auto_probe_row(lane).is_some_and(|vrow| reuse.expected(lane, &prompt, &marks, true) > vrow) {
            return None;
        }
        let above = reuse.expected(lane, &prompt, &marks, true) as u64;
        files.fetch(prompt, marks, above)
    }

    /// Whether rows go to host memory or come from it before the first tile of lane `lane`'s request
    /// `st`, more than belongs into one step's time; with `run`, one slice of them is copied. What the
    /// lane holds goes first: its rows are written over.
    fn moves_first(&mut self, engine: &mut impl LaneEngine, lane: usize, st: &mut ServerLane, run: bool) -> Result<bool> {
        if self.tainted.get(lane).copied().unwrap_or(false) {
            return Ok(false);
        }
        let Some(reuse) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()).filter(|r| r.has_host()) else { return Ok(false) };
        let rows = engine.tiled_rows(st.prompt.len());
        if rows == 0 {
            return Ok(false);
        }
        let (prompt, marks, bytes) = (ids(&st.prompt[..rows]), engine.marks(lane), self.slice);
        let wanted = st.params.reuse().keeps()
            && engine
                .auto_probe_row(lane)
                .is_none_or(|vrow| reuse.expected(lane, &prompt, &marks, true) <= vrow);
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
            if !saves {
                engine.tell(LaneEvent::Lost { lane });
            }
        }
        Ok(true)
    }

    /// Lane `lane`, which has none, gets its request.
    fn enter(&mut self, engine: &mut impl LaneEngine, lane: usize, st: ServerLane) -> Result<()> {
        let lanes_err = |e: crate::core::lanes::LaneError| format!("lanes: {e}");
        let Some(t) = &mut self.tiles else {
            engine.tell(begins(lane, &st, 0, 0));
            self.slots[lane] = Some(st);
            return Ok(());
        };
        t.drv.settle(&mut LaneCard { engine, table: &mut t.table, reuse: &mut t.reuse, pace: &mut t.pace, tainted: &self.tainted, refused: &mut Vec::new(), verdicts: &mut self.verdicts, deferred_end: &mut t.deferred_end, failed: &mut None }, None, &t.pre)?;
        t.table.admit(lane, false).map_err(lanes_err)?;
        let rows = engine.tiled_rows(st.prompt.len());
        let tile = engine.tile_rows().ok_or("an engine without tiles was given one")?;
        if rows == 0 {
            // The steps write this prompt over the rows the lane keeps.
            if let Some(r) = &mut t.reuse {
                r.forget(lane);
            }
            t.table.prefilled(lane).map_err(lanes_err)?;
            engine.tell(begins(lane, &st, 0, 0));
            self.slots[lane] = Some(st);
        } else {
            let expected = t.reuse.as_ref().map_or(0, |r| {
                let p = ids(&st.prompt[..rows]);
                let m = engine.marks(lane);
                let exp = r.expected(lane, &p, &m, st.params.cache_prompt);
                if engine.auto_probe_row(lane).is_some_and(|vrow| exp > vrow) { 0 } else { exp }
            });
            t.pre[lane] = Some(Prefilling { lane: st, rows, done: 0, tile, begun: false, refused: false, expected });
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
        let (mut dones, mut refused, mut failed) = (Vec::new(), Vec::new(), None);
        let lanes_err = |e: crate::core::lanes::LaneError| format!("lanes: {e}");

        for &lane in cancels {
            if let Some(i) = self.waiting.iter().position(|w| w.0 == lane) {
                let (_, st, _) = self.waiting.swap_remove(i);
                self.tainted[lane] = false;
                engine.lane_ended(lane);
                engine.lane_fault()?;
                let method = engine.method_of(&st.params);
                dones.push((lane, st.finish(method, false, true)));
            } else if let Some(st) = self.slots.get_mut(lane).and_then(|s| s.take()) {
                self.doubt = true;
                self.tainted[lane] = false;
                engine.lane_ended(lane);
                engine.lane_fault()?;
                if let Some(t) = &mut self.tiles {
                    let deferred = std::mem::take(&mut t.deferred_end[lane]) > 0;
                    if let Some(r) = &mut t.reuse {
                        if deferred {
                            r.forget(lane);
                        } else if st.generated.is_empty() {
                            r.unscored(lane);
                        }
                    }
                    t.table.finish(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                }
                let method = engine.method_of(&st.params);
                dones.push((lane, st.finish(method, false, true)));
            } else if let Some(t) = &mut self.tiles {
                if let Some(mut p) = t.pre.get_mut(lane).and_then(Option::take) {
                    // (every tile ran to completion: nothing of it is in flight)
                    let tainted = self.tainted[lane] || engine.auto_probe_row(lane).is_some();
                    let mut card = LaneCard { engine, table: &mut t.table, reuse: &mut t.reuse, pace: &mut t.pace, tainted: &self.tainted, refused: &mut refused, verdicts: &mut self.verdicts, deferred_end: &mut t.deferred_end, failed: &mut failed };
                    t.drv.settle(&mut card, None, &t.pre)?;
                    if p.begun {
                        self.doubt = true;
                        if !tainted && card.reuse.as_ref().is_none_or(|r| r.has_run(lane)) {
                            // It is read up to the next row its state can be kept at, unless it
                            // waits for work beside the card.
                            let at = card.position(lane, p.done);
                            let stop = card.reuse.as_ref().map_or(at, |r| r.stop(at));
                            while card.position(lane, p.done) < stop && stop < p.rows && !card.waits(lane) {
                                match card.prefill_slice(lane, &mut p) {
                                    Err(_) if p.refused => break,
                                    read => read.map_err(|e| kind_of(e, card.failed.take()))?,
                                };
                                // TODO(rusty-bends-overhaul): between two tiles of one call nothing the
                                // first left is still to be read, so an image can be encoded there.
                                card.engine.lanes_stepped();
                                self.tiles_read += 1;
                            }
                            let state = engine.prompt_stopped(lane)? && engine.state_is_whole(lane);
                            if let Some(slot) = t.reuse.as_mut().and_then(|r| r.end(lane, p.done, true, state)) {
                                if let Some(reuse) = t.reuse.as_mut().filter(|r| r.has_behind()) {
                                    engine.copies(&mut |copier| reuse.before(lane, 0, Some(slot), copier))?;
                                }
                                engine.keep(slot)?;
                            }
                        } else {
                            engine.prompt_dropped(lane);
                        }
                    }
                    self.tainted[lane] = false;
                    engine.lane_ended(lane);
                    engine.lane_fault()?;
                    t.table.fail(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                    let method = engine.method_of(&p.lane.params);
                    dones.push((lane, p.lane.finish(method, false, true)));
                }
            }
        }
        // (a cancelled prompt may have been read on)
        self.drop_spoiled(engine)?;
        for admit in admits {
            if admit.lane >= b || self.slots[admit.lane].is_some()
                || self.tiles.as_ref().is_some_and(|t| t.pre[admit.lane].is_some())
                || self.waiting.iter().any(|w| w.0 == admit.lane)
            {
                return Err(format!("batched admission to busy or missing lane {}", admit.lane).into());
            }
            self.tainted[admit.lane] = false;
            engine.lane_admitted(admit.lane, admit.prompt.len());
            if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                r.admitted(admit.lane);
            }
            // (the parent refuses these before it takes a lane, too; a batch command has none)
            let wrong = outside(&admit.prompt, engine.vocab()[1]).or_else(|| super::qwen4::direct::validate_sampler(&admit.params).err());
            let prompt: Vec<u32> = admit.prompt.into_iter().map(|t| t as u32).collect();
            let mut st = ServerLane::new(prompt, admit.params, ());
            // (the parent refuses a pinned draft width before it takes a lane; a batch command has none)
            let taken = match super::option_support::lane_pin(&st.params) {
                Some(why) => Err(Refused(why.into()).into()),
                None if wrong.is_some() => Err(Refused(wrong.unwrap_or_default()).into()),
                None => engine.lane_starts(admit.lane, &mut st),
            };
            if let Err(e) = taken {
                let Refused(why) = *e.downcast::<Refused>()?;
                engine.lane_ended(admit.lane);
                engine.lane_fault()?;
                refused.push((admit.lane, why));
                continue;
            }
            if st.params.reuse() == Reuse::Asked {
                if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                    r.drop_ahead(&ids(&st.prompt));
                }
            }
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
            let mut card = LaneCard { engine, table: &mut t.table, reuse: &mut t.reuse, pace: &mut t.pace, tainted: &self.tainted, refused: &mut refused, verdicts: &mut self.verdicts, deferred_end: &mut t.deferred_end, failed: &mut failed };
            match t.drv.turn(&mut card, &t.pre, decoding, false)? {
                Turn::Idle => {
                    // (no lane has work but what a file or an encoder on the host is to bring)
                    if let Some(fetch) = self.waiting.iter().find_map(|w| w.2.as_ref()) {
                        fetch.done(BESIDE_WAIT);
                    } else if let Some(lane) = t.pre.iter().position(Option::is_some) {
                        engine.waits(lane, BESIDE_WAIT);
                    }
                    engine.lanes_stepped();
                    let steer_verdicts = std::mem::take(&mut self.verdicts);
                    return Ok(BatchLaneStepResult { dones, refused, steer_verdicts, ..Default::default() });
                }
                Turn::Prefill(lane) => {
                    let was = t.pre[lane].as_ref().map_or(0, |p| p.done);
                    let landed = t.drv.prefill(&mut card, &mut self.slots, &mut t.pre, lane).map_err(|e| kind_of(e, failed.take()))?;
                    self.tiles_read += 1;
                    // TODO(rusty-bends-overhaul): kept rows <= rows in the context <= the prompt, and a
                    // turn that read no row tells none.
                    let now = match (&t.pre[lane], &self.slots[lane]) {
                        (Some(p), _) => Some((p.done, p.lane.reused[0])),
                        (None, Some(st)) if landed => Some((engine.tiled_rows(st.prompt.len()), st.reused[0])),
                        _ => None,
                    };
                    let read = now.filter(|n| n.0 > was).map(|(rows, kept)| (lane, [rows as u64, kept.min(rows) as u64]));
                    // A prompt whose tiles read it to its end has its logits: its first token.
                    let first = |st: &ServerLane| engine.tiled_rows(st.prompt.len()) == st.prompt.len();
                    let mut tokens = Vec::new();
                    if landed && self.slots[lane].as_ref().is_some_and(first) {
                        let st = self.slots[lane].as_ref().ok_or("a landed lane holds no request")?;
                        let mut picks = Picks::default();
                        picks.add(lane, st, engine.draw_at(st.pos), &host)?;
                        tokens = self.commit(engine, &[lane], picks, &mut host, &mut dones, &mut refused)?;
                    }
                    self.drop_spoiled(engine)?;
                    engine.lanes_stepped();
                    let steer_verdicts = std::mem::take(&mut self.verdicts);
                    return Ok(BatchLaneStepResult { tokens, dones, refused, steer_verdicts, read, ..Default::default() });
                }
                Turn::Decode => parked = t.parked(),
            }
        }
        self.before_step(engine, &parked)?;
        let t_step = Instant::now();
        let at: Vec<(usize, usize)> = self.slots.iter().enumerate().filter_map(|(i, s)| Some((i, s.as_ref()?.pos))).collect();
        // (a prompt whose last row the tiles left to a step has no token yet that drafts could follow)
        // TODO(rusty-bends-overhaul): a verify step has only lanes with a token of their reply.
        let begun = self.slots.iter().flatten().all(|st| !st.generated.is_empty());
        if begun && engine.apart(&at) {
            let mut done = self.verify_lanes(engine, &mut host, dones, &mut refused, &parked)?;
            self.drop_spoiled(engine)?;
            if !self.verdicts.is_empty() {
                done.steer_verdicts.extend(std::mem::take(&mut self.verdicts));
            }
            if let Some(t) = &mut self.tiles {
                t.drv.step_ended(t_step);
            }
            self.save_behind(engine, Duration::from_micros(micros_since(t_step)))?;
            engine.lanes_stepped();
            return Ok(BatchLaneStepResult { refused, ..done });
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
            let steer_verdicts = std::mem::take(&mut self.verdicts);
            return Ok(BatchLaneStepResult { dones, refused, steer_verdicts, ..Default::default() });
        }

        for i in producing_lanes {
            let st = self.slots[i].as_ref().unwrap();
            picks.add(i, st, engine.draw_at(st.pos), &host)?;
        }

        let need_logits = !picks.greedy.is_empty() || picks.needs_rows();
        let row = |(lane, st): (usize, &Option<ServerLane>)| st.as_ref().map(|st| Stepped { lane, pos: st.pos, rows: 1, reply: st.pos >= st.prompt.len() });
        let wrote: Vec<Stepped> = self.slots.iter().enumerate().filter_map(row).collect();
        part(Phase::Verify);
        engine.tell(LaneEvent::Runs);
        engine.step_parked(&tok_ids, &cursors, &parked, need_logits)?;
        part(Phase::Readout);
        self.steps += 1;
        // Phase-1 Mode::Auto probes whose verdict_row ran in this step (e.g. Muse Glimmer back==0
        // where tiled_rows == len - 1, or non-tiled batch engines): evaluate before emitting token 0.
        let mut restart_lanes = Vec::new();
        for i in 0..b {
            if let Some(st) = &self.slots[i] {
                if engine.auto_probe_row(i) == Some(st.pos) {
                    let armed = engine.resolve_auto_verdict(i, None)?;
                    self.verdicts.push((i, armed));
                    let deferred = self.tiles.as_mut().map_or(0, |t| std::mem::take(&mut t.deferred_end[i]));
                    if armed {
                        restart_lanes.push(i);
                        picks.drop_lane(i);
                    } else if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                        let rows = if deferred > 0 { deferred } else { engine.tiled_rows(st.prompt.len()) };
                        if rows > 0 && !self.tainted[i] {
                            r.end(i, rows, false, false);
                        }
                    }
                } else if engine.auto_probe_row(i).is_none() {
                    let deferred = self.tiles.as_mut().map_or(0, |t| std::mem::take(&mut t.deferred_end[i]));
                    if deferred > 0 && !self.tainted[i] {
                        if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                            r.end(i, deferred, false, false);
                        }
                    }
                }
            }
        }
        let wrote: Vec<Stepped> = wrote
            .into_iter()
            .filter(|s| !restart_lanes.contains(&s.lane))
            .collect();
        if !wrote.is_empty() {
            engine.tell(LaneEvent::Wrote(&wrote));
        }
        let stepped: Vec<usize> = (0..b)
            .filter(|&i| self.slots[i].is_some() && !restart_lanes.contains(&i))
            .collect();
        let tokens = if stepped.is_empty() {
            Vec::new()
        } else {
            self.commit(engine, &stepped, picks, &mut host, &mut dones, &mut refused)?
        };
        self.drop_spoiled(engine)?;
        for lane in restart_lanes {
            if let Some(mut st) = self.slots[lane].take() {
                engine.tell(LaneEvent::Ends { lane });
                engine.tell(LaneEvent::Lost { lane });
                st.pos = 0;
                st.reused = [0, 0];
                if let Some(t) = &mut self.tiles {
                    t.table.finish(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                    if let Some(r) = &mut t.reuse {
                        r.forget(lane);
                    }
                    self.enter(engine, lane, st)?;
                } else {
                    engine.tell(begins(lane, &st, 0, 0));
                    self.slots[lane] = Some(st);
                }
            }
        }
        part(Phase::Other);
        if let Some(t) = &mut self.tiles {
            t.drv.step_ended(t_step);
        }
        self.save_behind(engine, Duration::from_micros(micros_since(t_step)))?;
        engine.lanes_stepped();
        let steer_verdicts = std::mem::take(&mut self.verdicts);
        Ok(BatchLaneStepResult { tokens, dones, refused, steer_verdicts, ..Default::default() })
    }

    /// Before a step: the rows it writes to each lane, behind its position or where it is `parked`, are
    /// in host memory if a prompt behind a request still needs them.
    fn before_step(&mut self, engine: &mut impl LaneEngine, parked: &[u32]) -> Result<()> {
        let Some(reuse) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()).filter(|r| r.has_behind()) else { return Ok(()) };
        for (lane, slot) in self.slots.iter().enumerate() {
            let at = slot.as_ref().map_or_else(|| parked.get(lane).map_or(0, |&row| row as usize), |st| st.pos);
            engine.copies(&mut |copier| reuse.before(lane, at + STEP_ROWS, None, copier))?;
        }
        Ok(())
    }

    /// Behind a step that took `step`: a slice of what is left of such a prompt, when it is due.
    fn save_behind(&mut self, engine: &mut impl LaneEngine, step: Duration) -> Result<()> {
        let Some(reuse) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()).filter(|r| r.has_behind()) else { return Ok(()) };
        if let Some(bytes) = self.share.due(step) {
            let began = Instant::now();
            engine.copies(&mut |copier| reuse.save_behind(copier, bytes))?;
            self.share.took(Duration::from_micros(micros_since(began)));
        }
        Ok(())
    }

    /// One verify step of every decoding lane, one lane after the other.
    // TODO(rusty-bends-overhaul): the tokens of a lane are those of its request at one row a step:
    // row i + 1 of a step is used only if the pick behind row i is what the step read there.
    fn verify_lanes(
        &mut self,
        engine: &mut impl LaneEngine,
        host: &mut HostRows<'_>,
        mut dones: Vec<(usize, crate::engine::GenReport)>,
        refused: &mut Vec<(usize, String)>,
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
                let mut show = |lane: usize, drafts: &[i32]| host.show_drafts(lane, drafts);
                let previews = Previews::to(&mut show);
                let mut asks = Vec::new();
                for (lane, st) in self.slots.iter().enumerate().skip(lane).filter_map(|(lane, st)| Some((lane, st.as_ref()?))) {
                    let last = *st.generated.last().ok_or("a lane decodes before its first token")?;
                    asks.push(Ask { lane, last, pos: st.pos, left: left(st), params: &st.params, previews: &previews });
                }
                part(Phase::Draft);
                engine.round_done().map_err(|e| located("drafts", e))?;
                part(Phase::Verify);
                engine.tell(LaneEvent::Runs);
                steps.extend(engine.verify(&asks, parked).map_err(|e| located(format_args!("lane {lane} verify step at {}", asks[0].pos), e))?);
                if steps.is_empty() || steps.len() > asks.len() {
                    return Err("a verify step of other lanes".into());
                }
                asks.iter().zip(&steps).try_for_each(|(ask, step)| ask.preview(&step.input))?;
            }
            // TODO(rusty-bends-overhaul): the steps come in the order of the lanes that asked, and a lane
            // only ends behind its own.
            let (Some(st), Some(step)) = (self.slots[lane].as_mut(), steps.pop_front()) else { return Err("a verify step without its lane".into()) };
            let last = *st.generated.last().ok_or("a lane decodes before its first token")?;
            if step.input.first() != Some(&last) || step.greedy.len() != step.input.len() {
                return Err(format!("lane {lane} verified other rows").into());
            }
            let (from, pos, mut finished, mut stopped) = (st.generated.len(), st.pos, None, None);
            part(Phase::Readout);
            while finished.is_none() && stopped.is_none() {
                let row = st.generated.len() - from;
                let (Some(&greedy), at) = (step.greedy.get(row), engine.draw_at(st.pos)) else { break };
                if engine.unread(lane, row) {
                    stopped = Some(Stopped::Refused(NOT_FINITE));
                    break;
                }
                let (vocab, card) = (engine.vocab(), std::cell::RefCell::new(&mut *engine));
                let token = match pick_alone(lane, st, at, greedy, vocab, host, || card.borrow_mut().verified_list(lane, row).map_err(|e| e.to_string()), || card.borrow_mut().verified_row(lane, row).map_err(|e| e.to_string()))? {
                    Ok(token) => token,
                    Err(why) => {
                        stopped = Some(why);
                        break;
                    }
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
            if n > 0 {
                engine.tell(LaneEvent::Wrote(&[Stepped { lane, pos, rows: n, reply: true }]));
            }
            st.stepped();
            st.drafts.step(step.input.len() - 1, n.saturating_sub(1));
            drafted.push((lane, step.input.len() as u64 - 1));
            engine.lane_drafted(step.input.len() - 1);
            engine.lane_advanced(lane, st.pos, st.started.elapsed());
            if let Some(why) = stopped {
                self.stop_lane(engine, lane, why, &mut dones, refused)?;
            } else if let Some((eos, cancelled)) = finished {
                let st = self.slots[lane].take().ok_or("an ended lane holds no request")?;
                let method = engine.method_of(&st.params);
                self.tainted[lane] = false;
                engine.lane_ended(lane);
                engine.lane_fault()?;
                dones.push((lane, st.finish(method, eos, cancelled)));
                if let Some(t) = &mut self.tiles {
                    t.table.finish(lane).and_then(|()| t.table.release(lane)).map_err(|e| format!("lanes: {e}"))?;
                }
            } else {
                part(Phase::Draft);
                engine.verify_done(lane, &st.generated[from..], left(st), &st.params).map_err(|e| located(format_args!("lane {lane} drafts"), e))?;
            }
        }
        part(Phase::Draft);
        engine.round_done().map_err(|e| located("drafts", e))?;
        part(Phase::Other);
        self.steps += 1;
        Ok(BatchLaneStepResult { tokens, dones, drafted, ..Default::default() })
    }

    /// Whether the request of a lane other than `lane` has rows on the card and no token yet: its prompt goes
    /// through the area where that of `lane` was read, and nobody has seen scores of it.
    // TODO(rusty-bends-overhaul): a request whose scores are not finite is named as the cause only when every
    // other one on the card has a token, and every earlier one ended with its reply whole.
    fn unseen_beside(&self, lane: usize) -> bool {
        let reads = |l: usize| self.tiles.as_ref().and_then(|t| t.pre.get(l)?.as_ref()).is_some_and(|p| p.begun);
        (0..self.slots.len()).any(|l| l != lane && (reads(l) || self.slots[l].as_ref().is_some_and(|st| st.generated.is_empty())))
    }

    /// The request of lane `lane` ends without its next token.
    // TODO(rusty-bends-overhaul): behind scores that are not finite the lane keeps no row, no position and
    // no copy of the request, and the other lanes do not notice, or no lane goes on at all: no request ever
    // runs on a card where such a value may lie and nobody clears it.
    fn stop_lane(
        &mut self,
        engine: &mut impl LaneEngine,
        lane: usize,
        why: Stopped,
        dones: &mut Vec<(usize, crate::engine::GenReport)>,
        refused: &mut Vec<(usize, String)>,
    ) -> Result<()> {
        if matches!(why, Stopped::Refused(_)) && !engine.clears() {
            return Err(Failed::not_finite_on(lane, self.doubt || !refused.is_empty() || self.unseen_beside(lane)).into());
        }
        self.doubt = true;
        let st = self.slots[lane].take().ok_or("a stopped lane holds no request")?;
        let method = engine.method_of(&st.params);
        self.tainted[lane] = false;
        engine.lane_ended(lane);
        engine.lane_fault()?;
        if let Some(t) = &mut self.tiles {
            let had_deferred = std::mem::take(&mut t.deferred_end[lane]) > 0;
            if let Some(reuse) = &mut t.reuse {
                if had_deferred || matches!(&why, Stopped::Refused(_)) {
                    reuse.forget(lane);
                }
            }
            t.table.finish(lane).and_then(|()| t.table.release(lane)).map_err(|e| format!("lanes: {e}"))?;
        }
        match why {
            Stopped::ByParent => dones.push((lane, st.finish(method, false, true))),
            Stopped::Refused(why) => refused.push((lane, why.into())),
        }
        Ok(())
    }

    /// Each of `lanes` has read the row at its position: picks its next token where its prompt is
    /// at an end, and ends the requests that are finished with it.
    // TODO(rusty-bends-overhaul): a lane that ends leaves its slot, its live record and the lane
    // table together.
    fn commit(
        &mut self,
        engine: &mut impl LaneEngine,
        lanes: &[usize],
        mut picks: Picks,
        host: &mut HostRows<'_>,
        dones: &mut Vec<(usize, crate::engine::GenReport)>,
        refused: &mut Vec<(usize, String)>,
    ) -> Result<Vec<(usize, i32)>> {
        let max_ctx = engine.max_ctx();
        let [stride, vocab] = engine.vocab();
        let mut picked = vec![0i32; self.slots.len()];
        let named = engine.names_largest();
        let lists = if picks.lists(named) { engine.row_lists()? } else { None };
        let from_lists = lists.map(|lists| picks.listed(&lists, vocab, named, host, &mut picked)).transpose()?.unwrap_or_default();
        // TODO(rusty-bends-overhaul): every token the host takes from a row is counted once, by how it came.
        let listed = from_lists.decided.into_iter().map(|lane| (lane, 0));
        for (lane, way) in listed.chain(picks.rows().map(|lane| (lane, 1))) {
            if let Some(st) = &mut self.slots[lane] {
                st.rows[way] += 1;
            }
        }
        for (lane, why) in from_lists.stopped {
            self.stop_lane(engine, lane, why, dones, refused)?;
        }
        if !picks.greedy.is_empty() {
            let argmax = engine.argmax_batch()?;
            for &i in &picks.greedy {
                picked[i] = argmax[i] as i32;
            }
        }
        let mut ended = Vec::new();
        // TODO(rusty-bends-overhaul): no lane takes the card's own pick from scores the engine found not finite.
        for lane in picks.greedy.iter().copied().filter(|&lane| engine.unread(lane, 0)).collect::<Vec<_>>() {
            self.stop_lane(engine, lane, Stopped::Refused(NOT_FINITE), dones, refused)?;
        }
        // TODO(rusty-bends-overhaul): and none takes the token the card names where no score is finite.
        let doubted: Vec<usize> = picks.greedy.iter().copied().filter(|&lane| picked[lane] == NO_PICK && self.slots[lane].is_some()).collect();
        if picks.needs_rows() || !doubted.is_empty() {
            let raw = engine.logit_rows()?;
            for lane in doubted {
                let row = raw.get(lane * stride * 2..).and_then(|r| r.get(..vocab * 2)).ok_or("a lane without its row of scores")?;
                if !crate::logit_row::finite_bytes(row) {
                    self.stop_lane(engine, lane, Stopped::Refused(NOT_FINITE), dones, refused)?;
                }
            }
            for (lane, why) in picks.resolve(&raw, stride, vocab, host, &mut picked)? {
                self.stop_lane(engine, lane, why, dones, refused)?;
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
                        if let Some(r) = self.tiles.as_mut().and_then(|t| t.reuse.as_mut()) {
                            r.scored(i);
                        }
                        engine.tell(LaneEvent::First { lane: i });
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
                self.tainted[i] = false;
                engine.lane_ended(i);
                engine.lane_fault()?;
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
        /// What ran, in order: `T` a prompt tile, `S` a step, `E` an image's encoder; `B` an encoder that
        /// began beside the card, `W` a wait for it.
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
        /// The lanes the last step or tile left with a row that is not finite, and those that were cleared.
        spoiled: Vec<usize>,
        cleared: Vec<usize>,
        /// How long a step and a tile take (zero: as fast as the host runs them).
        pace: std::time::Duration,
        /// Drafts of a verify step, where the lanes take steps of their own (0: none), and how many
        /// steps they take apart before one together (0: all).
        drafts: usize,
        /// Places for parked prompts behind the lanes, and the rows of one.
        shelves: (usize, usize),
        mixed: usize,
        turn: usize,
        /// The rows each lane's last verify step read.
        verified: Vec<Vec<i32>>,
        /// Lanes whose drafter has not run behind their last step.
        behind: usize,
        /// The picks of the last step, or of the last tile of a prompt, may still be read.
        unread: bool,
        /// Lanes one verify step takes together (0: one).
        together: usize,
        /// The prompt rows at which each lane still has an image to encode. One at an odd row is
        /// broken; one at [`NOWHERE`] has no placeholder.
        images: Vec<Vec<usize>>,
        /// Images are encoded beside the card, and whether what the lanes asked for is ready (`None`: on
        /// it); the lanes that have asked for one and not taken it yet.
        beside: Option<bool>,
        asked: Vec<bool>,
        /// The images of each lane's prompt that no tile may end inside.
        uncut: Vec<Vec<(usize, usize)>>,
        readers: Readers,
        /// Bytes copied to host memory, and how many more reads succeed (`None`: all).
        copied_out: u64,
        copies_left: Option<u64>,
        /// The rows of scores: how many entries (0: the card has its picks alone), made from the lane's pick
        /// (or all for token 5), whether the card lists the best of each, and the lanes whose are not finite
        /// from a row on.
        scores: usize,
        varied: bool,
        lists: bool,
        broken: Vec<Option<usize>>,
        /// It does not look at its scores: its arg-max names [`NO_PICK`] for a lane whose are not finite.
        blind: bool,
        /// Its caches keep a value that is not finite, as those of a card that is never cleared between two
        /// requests: once lane `i` has read up to such a row (`stuck[i]`), every later request there finds it.
        /// Behind a tile with one (`spilt`) the staging has it for every prompt that is read there.
        keeps: bool,
        stuck: Vec<bool>,
        spilt: bool,
        /// The last program was a verify step.
        verifies: bool,
        /// The lanes that have yet to take their step of this turn, of those with output when it began.
        owed: Vec<usize>,
    }

    /// What the readers of the lanes' steps know ([`LaneEvent`]).
    #[derive(Default)]
    struct Readers {
        /// By lane, the prompt of its request, and whether the readers know of it.
        prompts: Vec<Vec<u32>>,
        reading: Vec<bool>,
        /// By lane, whether they know that the first token of the reply is chosen.
        first: Vec<bool>,
        /// By lane, the rows they were told of, which the lane's caches still hold.
        rows: Vec<Vec<u32>>,
        /// Whether they know that a program is about to write, and whose rows go to the staging.
        warned: bool,
        stages: Option<Option<usize>>,
        /// Rows a request had without reading them.
        kept: usize,
    }

    /// From this value on a token stands for the rows of an image that no tile may end inside.
    const IMAGE: u32 = 1 << 20;
    const NOWHERE: usize = usize::MAX;
    const UNWRITTEN: u32 = u32::MAX;
    const PARKED: u32 = 0xDEAD_0000;
    const PAD: u32 = 0xFFFF_0000;

    impl MockCard {
        /// The scores behind the first `rows` rows of lane `lane`, padded. Of the varied ones every fourth
        /// row has more equal largest scores in one place than a list holds.
        fn row_of(&self, lane: usize, rows: usize) -> Vec<u16> {
            let of = crate::fp8::f32_to_bf16_rne;
            let [stride, vocab] = self.vocab();
            let mut h = self.picks[lane];
            let mut next = || {
                h = crate::sampler::fmix32(h ^ 0x9E37);
                of((h % 4096) as f32 / 128.0 - 20.0)
            };
            let mut row: Vec<u16> = (0..vocab).map(|t| if self.varied { next() } else { of(f32::from(t == 5) * 1024.0) }).collect();
            if self.varied && self.picks[lane].is_multiple_of(4) {
                (0..10).for_each(|i| row[5 + 128 * i] = of(30.0));
            }
            if self.broken[lane].is_some_and(|from| rows >= from) {
                row[vocab / 2] = 0x7FC0;
            }
            row.resize(stride, of(-1000.0));
            row
        }

        /// The card's own choice `pick` behind the first `rows` rows of lane `lane`.
        fn own(&self, lane: usize, rows: usize, pick: u32) -> u32 {
            if self.blind && self.broken[lane].is_some_and(|from| rows >= from) { NO_PICK as u32 } else { pick }
        }

        /// The rows behind the last step, one a lane.
        fn score_rows(&self) -> impl Iterator<Item = Vec<u16>> + '_ {
            (0..self.lanes).map(|lane| self.row_of(lane, self.readers.rows[lane].len()))
        }

        /// The scheduler takes this card's time for that of each step and tile, so that what runs next
        /// does not depend on the machine.
        fn tell_time(&self) {
            crate::engine::lane_slices::TOLD.set(Some(self.pace.as_micros() as u64));
        }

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
                spoiled: Vec::new(),
                cleared: Vec::new(),
                pace: std::time::Duration::ZERO,
                drafts: 0,
                shelves: (0, 0),
                mixed: 0,
                turn: 0,
                verified: vec![Vec::new(); lanes],
                behind: 0,
                unread: false,
                together: 0,
                images: vec![Vec::new(); lanes],
                beside: None,
                asked: vec![false; lanes],
                uncut: vec![Vec::new(); lanes],
                readers: Readers { prompts: vec![vec![]; lanes], reading: vec![false; lanes], first: vec![false; lanes], rows: vec![vec![]; lanes], ..Readers::default() },
                copied_out: 0,
                copies_left: None,
                scores: 0,
                varied: false,
                lists: false,
                broken: vec![None; lanes],
                blind: false,
                keeps: false,
                stuck: vec![false; lanes],
                spilt: false,
                verifies: false,
                owed: vec![],
            }
        }

        /// A program writes its rows.
        fn runs(&mut self, what: char) {
            assert!(std::mem::take(&mut self.readers.warned), "a program nobody was told of: {what} behind {:?}", self.log);
            self.log.push(what);
            self.verifies = false;
        }

        /// The end of the tile at row `base` of lane `lane`'s prompt of `len` rows: one that images could end
        /// inside stops at every kept position too.
        fn tile_end(&self, lane: usize, base: usize, len: usize) -> usize {
            let (end, images) = ((base + TILE).min(len), &self.uncut[lane]);
            if images.is_empty() {
                return end;
            }
            let grid = TILE * self.apart;
            let end = end.min((base / grid + 1) * grid);
            match images.iter().find(|&&(first, n)| first < end && end < first + n) {
                Some(&(first, _)) if first > base => first,
                Some(&(first, n)) => {
                    assert!(first == base && n <= TILE, "a tile starts inside an image");
                    first + n
                }
                None => end,
            }
        }

        /// One lane of [`LaneEngine::verify`].
        fn verify_lane(&mut self, &Ask { lane, last, pos, left, params, .. }: &Ask<'_>) -> Verified {
            let k = if params.spec_k == Some(0) || left == 1 { 0 } else { self.drafts.min(self.max_ctx - pos - 1) };
            let (mut input, mut greedy) = (vec![last], Vec::new());
            for row in 0..=k {
                self.caches[lane][pos + row] = input[row] as u32;
                greedy.push(self.own(lane, pos + row + 1, Self::read(&self.caches[lane][..=pos + row])) as i32);
                if row < k {
                    input.push(greedy[row] + i32::from((pos + row).is_multiple_of(5)));
                }
            }
            self.verified[lane].clone_from(&input);
            Verified { input, greedy }
        }

        /// The rows of place `from` and the state in `slot` go to the staging, which is lane `lane`'s then.
        fn take(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
            assert_eq!(self.readers.stages.take(), Some(Some(lane).filter(|&l| l < self.lanes)), "the staging changes hands unseen");
            let moves = self.staged.stage(lane, rows)?;
            if let Some((held, r)) = moves.save {
                let n = self.copied(r);
                self.caches[held][..n].copy_from_slice(&self.staging[..n]);
            }
            let n = self.copied(rows);
            self.staging[..n].copy_from_slice(&self.caches[from][..n]);
            let place = &self.placed[&slot];
            self.state = place[1..1 + place[0] as usize].to_vec();
            Ok(())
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
            if self.scores == 0 { [i32::MAX as usize; 2] } else { [self.scores.next_multiple_of(128), self.scores] }
        }
        fn tile_rows(&self) -> Option<usize> {
            self.tiles.then_some(TILE)
        }
        fn tiled_rows(&self, len: usize) -> usize {
            len - usize::from(!self.whole)
        }
        fn lane_starts(&mut self, lane: usize, request: &mut ServerLane) -> Result<()> {
            let mut images: Vec<(usize, usize)> = Vec::new();
            for (row, token) in request.prompt.iter().enumerate().filter(|x| *x.1 >= IMAGE) {
                match images.last_mut() {
                    Some((first, n)) if *first + *n == row && request.prompt[*first] == *token => *n += 1,
                    _ => images.push((row, 1)),
                }
            }
            self.uncut[lane] = images;
            if self.keeps && self.stuck[lane] {
                self.broken[lane] = Some(0);
            }
            self.readers.prompts[lane].clone_from(&request.prompt);
            if self.images[lane].contains(&NOWHERE) { Err(Refused("no placeholder".into()).into()) } else { Ok(()) }
        }
        fn uncut(&self, lane: usize) -> &[(usize, usize)] {
            &self.uncut[lane]
        }
        fn marks(&self, lane: usize) -> Vec<ImageId> {
            self.uncut[lane].iter().map(|&(start, len)| ImageId { start: start as u64, len: len as u64, rows: 1, cols: 1, pixels: [0; 2] }).collect()
        }
        fn prepare_rows(&mut self, lane: usize, from: usize) -> Result<bool> {
            let Some(i) = self.images[lane].iter().position(|&row| row < from + TILE) else { return Ok(false) };
            if let Some(ready) = self.beside {
                if !std::mem::replace(&mut self.asked[lane], true) {
                    self.log.push('B');
                    return Ok(true);
                }
                assert!(ready, "a lane that waits had a turn");
                self.asked[lane] = false;
                self.images[lane].remove(i);
                return self.prepare_rows(lane, from);
            }
            // (it works where the steps do)
            assert!(!self.unread && self.behind == 0, "an encoder between a step and what is read of it");
            self.picks.fill(UNWRITTEN);
            self.verified.iter_mut().for_each(Vec::clear);
            self.tell_time();
            self.log.push('E');
            let row = self.images[lane].remove(i);
            if row % 2 == 1 { Err(Refused(format!("broken at {row}")).into()) } else { Ok(true) }
        }
        fn waits(&mut self, lane: usize, up_to: Duration) -> bool {
            let waits = self.asked[lane] && self.beside == Some(false);
            if waits && !up_to.is_zero() {
                self.log.push('W');
            }
            waits
        }
        fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
            assert_eq!(self.behind, 0, "a tile before the drafters of the last step");
            assert!(self.images[lane].iter().all(|&row| row >= base + TILE), "a tile without its images");
            let rows = &prompt[base..];
            self.strides.push((base, stride));
            assert_eq!(self.readers.stages.take(), Some(Some(lane)), "the staging changes hands unseen");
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
            let n = self.tile_end(lane, base, prompt.len()) - base;
            assert!(keep.is_none_or(|at| at >= base + n), "a tile past a row to keep");
            if self.kept > 0 {
                // (the model moves no state for a lane that takes the staging back)
                if base == 0 || moves.load.is_some() {
                    self.state = prompt[..base].to_vec();
                }
                assert_eq!(self.state, prompt[..base], "the state behind other rows");
                self.state.extend(&rows[..n]);
            }
            if self.spilt {
                self.broken[lane] = Some(0);
            }
            self.spilt |= self.keeps && self.broken[lane].is_some_and(|from| base + n >= from);
            for i in 0..tile {
                self.staging[base + i] = if i < n { rows[i] } else { PAD };
            }
            // (causal: the tile's rows read every row up to them, all written by now)
            Self::read(&self.staging[..base + tile]);
            self.tell_time();
            self.staged.read(lane, base + n)?;
            self.unread = true;
            self.runs('T');
            self.tiles_of[lane] += 1;
            Ok(base + n)
        }
        fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
            let (l, r) = self.staged.done(lane, rows)?;
            let n = self.copied(r);
            self.caches[l][..n].copy_from_slice(&self.staging[..n]);
            if self.whole {
                self.picks[l] = Self::read(&self.caches[l][..r]);
                self.unread = true;
            }
            Ok(())
        }
        fn prompt_dropped(&mut self, lane: usize) {
            self.staged.dropped(lane);
        }
        fn kept(&self) -> Option<Kept> {
            Some(Kept { tile: (TILE * self.apart) as u64, wide: 1, slots: self.kept, state: 1, chunk: CHUNK as u64 })
        }
        fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
            self.take(lane, from, rows, slot)?;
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
            let [from, to] = state.unwrap();
            self.take(shelf, lane, rows, from)?;
            // (that of a position inside an image is the one in front of the image)
            assert!((self.state.len()..self.state.len() + TILE).contains(&rows), "the state of another position");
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
            self.tell_time();
            self.runs('S');
            self.unread = true;
            Ok(())
        }
        // TODO(rusty-bends-overhaul): every row a reader is told of is one of the lane's request, in order
        // and once, and nothing writes over it while the reader may still use it.
        fn tell(&mut self, event: LaneEvent<'_>) {
            for lane in 0..self.lanes {
                let rows = match &event {
                    LaneEvent::Read { lane: of, rows } if *of == lane => *rows,
                    LaneEvent::Wrote(steps) => steps.iter().filter(|s| s.lane == lane).map(|s| s.pos + s.rows).max().unwrap_or(0),
                    _ => 0,
                };
                self.stuck[lane] |= self.broken[lane].is_some_and(|from| rows > 0 && rows >= from);
            }
            let (caches, r) = (&self.caches, &mut self.readers);
            match event {
                LaneEvent::Stages { lane } => r.stages = Some(lane),
                LaneEvent::Staged { lane, rows } => {
                    assert!(r.reading[lane] && self.staged.0 == Some((lane, rows)), "another prompt in the staging");
                    assert_eq!(self.staging[..rows], r.prompts[lane][..rows], "a prompt staged wrong");
                }
                LaneEvent::Begins { lane, kept, prompt, reused, .. } => {
                    assert!(prompt == r.prompts[lane].len() && kept <= reused && reused < prompt, "{kept} rows kept, {reused} reused of {prompt}");
                    assert_eq!(caches[lane][..kept], r.prompts[lane][..kept], "kept rows of another prompt");
                    let same = kept.min(r.rows[lane].len());
                    assert_eq!(r.rows[lane][..same], r.prompts[lane][..same], "the readers know other rows");
                    r.rows[lane].truncate(kept);
                    (r.reading[lane], r.first[lane], r.kept) = (true, false, r.kept + kept);
                }
                LaneEvent::First { lane } => {
                    assert!(r.reading[lane] && !std::mem::replace(&mut r.first[lane], true), "a second first token");
                    assert_eq!(r.rows[lane], r.prompts[lane], "a token behind an unread prompt");
                }
                LaneEvent::Lost { lane } => {
                    assert!(!r.reading[lane], "a request lost its rows");
                    r.rows[lane].clear();
                }
                LaneEvent::Read { lane, rows } => {
                    assert!(r.reading[lane] && r.rows[lane].len() <= rows);
                    assert_eq!(caches[lane][..rows], r.prompts[lane][..rows], "a prompt read wrong");
                    r.rows[lane] = caches[lane][..rows].to_vec();
                }
                LaneEvent::Runs => r.warned = true,
                LaneEvent::Wrote(steps) => {
                    assert!(!r.warned, "rows of no program");
                    for s in steps {
                        assert!(r.reading[s.lane] && s.rows > 0 && r.rows[s.lane].len() == s.pos, "{s:?} behind {} rows", r.rows[s.lane].len());
                        assert_eq!((s.reply, s.reply), (s.pos >= r.prompts[s.lane].len(), r.first[s.lane]), "{s:?}");
                        r.rows[s.lane].extend(&caches[s.lane][s.pos..s.pos + s.rows]);
                    }
                }
                // (a lane without a request may have lost its rows by the time all are told to end)
                LaneEvent::Ends { lane } => {
                    if std::mem::take(&mut r.reading[lane]) {
                        let held = &r.rows[lane];
                        assert_eq!(caches[lane][..held.len()], held[..], "rows changed under a reader");
                    }
                }
            }
        }
        fn argmax_batch(&mut self) -> Result<Vec<u32>> {
            if self.lists {
                return Err("a card that lists the best scores".into());
            }
            let n = self.scores;
            Ok(if n == 0 || self.blind { (0..self.lanes).map(|lane| self.own(lane, self.readers.rows[lane].len(), self.picks[lane])).collect() } else { self.score_rows().map(|row| crate::logit_row::largest(&row[..n])).collect() })
        }
        fn names_largest(&self) -> bool {
            !self.lists
        }
        fn row_lists(&mut self) -> Result<Option<Vec<u8>>> {
            Ok(self.lists.then(|| self.score_rows().flat_map(|row| crate::engine::direct_row_list::list_of(&row)).collect()))
        }
        fn drafts(&self) -> bool {
            self.drafts > 0
        }
        fn apart(&mut self, at: &[(usize, usize)]) -> bool {
            assert!(at.iter().all(|&(lane, pos)| lane < self.lanes && pos < self.max_ctx));
            assert!(self.owed.is_empty(), "lanes {:?} without their step", self.owed);
            self.turn += 1;
            self.drafts > 0 && (self.mixed == 0 || !self.turn.is_multiple_of(self.mixed + 1))
        }
        // (its drafter knows the target, and is wrong behind every fifth row)
        fn verify(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
            assert_eq!(self.behind, 0, "a step before the drafters of the last one");
            self.tell_time();
            self.runs('S');
            self.unread = true;
            self.verifies = true;
            let group = &asks[..asks.len().min(self.together.max(1))];
            // TODO(rusty-bends-overhaul): in a turn each lane with output steps once, and the last call of it
            // asks for no lane behind that step.
            let asked: Vec<usize> = asks.iter().map(|ask| ask.lane).collect();
            assert!(self.owed.is_empty() || self.owed == asked, "{:?} are owed a step, {asked:?} ask", self.owed);
            self.owed = asked[group.len()..].to_vec();
            // a step of all lanes writes as many rows of one that has nothing to verify
            for lane in (0..self.lanes).filter(|&lane| self.together == self.lanes && asks.iter().all(|ask| ask.lane != lane)) {
                let from = (parked[lane] as usize).min(self.max_ctx - self.drafts - 1);
                self.caches[lane][from..=from + self.drafts].fill(PARKED);
            }
            Ok(group.iter().map(|ask| self.verify_lane(ask)).collect())
        }
        fn verify_done(&mut self, lane: usize, picked: &[i32], left: usize, _params: &GenParams) -> Result<()> {
            assert!(left > 0 && picked[..picked.len() - 1] == self.verified[lane][1..picked.len()]);
            self.behind += 1;
            Ok(())
        }
        // TODO(rusty-bends-overhaul): the drafters of a step run once, before the next one or a tile
        // writes over what they read.
        fn round_done(&mut self) -> Result<()> {
            self.behind = 0;
            Ok(())
        }
        fn unread(&self, lane: usize, row: usize) -> bool {
            let rows = self.readers.rows[lane].len() + if self.verifies { row + 1 } else { 0 };
            !self.blind && self.broken[lane].is_some_and(|from| rows >= from)
        }
        fn logit_rows(&mut self) -> Result<Vec<u8>> {
            if self.scores == 0 {
                return Err("the host card has no logits".into());
            }
            Ok(self.score_rows().flatten().flat_map(u16::to_le_bytes).collect())
        }
        fn verified_row(&mut self, lane: usize, row: usize) -> Result<Vec<u8>> {
            Ok(self.row_of(lane, self.readers.rows[lane].len() + row + 1).into_iter().flat_map(u16::to_le_bytes).collect())
        }
        fn verified_list(&mut self, lane: usize, row: usize) -> Result<Option<Vec<u8>>> {
            Ok(self.lists.then(|| crate::engine::direct_row_list::list_of(&self.row_of(lane, self.readers.rows[lane].len() + row + 1))))
        }
        fn lane_admitted(&mut self, _lane: usize, _prompt_len: usize) {}
        fn lane_drafted(&mut self, _drafts: usize) {}
        fn lane_advanced(&mut self, _lane: usize, _pos: usize, _elapsed: std::time::Duration) {}
        fn tile_time(&self, _measured: Duration) -> Duration {
            self.pace
        }
        fn lane_retired(&mut self, _lane: usize) {}
        fn lanes_stepped(&mut self) {
            self.unread = false;
        }
        fn lanes_cleared(&mut self) {}
        fn spoiled(&mut self) -> Vec<usize> {
            std::mem::take(&mut self.spoiled)
        }
        fn clears(&self) -> bool {
            !self.keeps
        }
        fn clear_lane(&mut self, lane: usize) -> Result<()> {
            self.caches[lane].fill(UNWRITTEN);
            self.cleared.push(lane);
            Ok(())
        }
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
                slots: (0..self.kept).map(|s| in_two(all.subspan(places + (l * self.kept + s) * slot, slot).unwrap()).into()).collect(),
            };
            let lanes: Vec<_> = (0..self.lanes as u64).map(rows).collect();
            let tile = (TILE * self.apart) as u64;
            let sides = HostSide::lanes_of(bytes, &lanes, tile, &[], &mut PortCopier(self)).unwrap();
            Some(sides.into_iter().map(HostSide::fast_copies).collect())
        }
    }

    /// The two parts of a kept position, as a lane that drafts has them: the target's, and the drafter's.
    fn in_two(slot: Span) -> [Span; 2] {
        const FIRST: u64 = 4 * 960;
        [slot.subspan(0, FIRST).unwrap(), slot.subspan(FIRST, slot.bytes() - FIRST).unwrap()]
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
        fn read(&mut self, dev: u64, bytes: u64, each: &mut dyn FnMut(&[u8])) -> std::result::Result<(), String> {
            if let Some(left) = &mut self.copies_left {
                *left = left.checked_sub(1).ok_or("the copy failed")?;
            }
            self.copied_out += bytes;
            let mut out: Vec<u8> = Vec::new();
            while (out.len() as u64) < bytes {
                let left = (bytes as usize - out.len()) / 4;
                let (words, at) = self.words(dev + out.len() as u64);
                out.extend(words[at..].iter().take(left).flat_map(|w| w.to_le_bytes()));
            }
            each(&out);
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

    /// What a test waits for at most that comes whatever the machine does.
    const PATIENCE: Duration = Duration::from_secs(600);

    /// Waits until the files that requests wait for have come in: the card's steps take no time, a file
    /// does.
    fn arrived(lanes: &LaneLoop) {
        let fetches = || lanes.waiting.iter().filter_map(|w| w.2.as_ref());
        assert!(fetches().all(|f| f.done(PATIENCE)), "a file does not come in");
    }

    /// Each image of a prompt is encoded just before the tile that holds it, and a lane that writes
    /// has its steps between two.
    #[test]
    fn images_take_turns_with_the_lanes_that_write() {
        let mut card = MockCard { pace: std::time::Duration::from_millis(2), ..MockCard::new(2, 16_384, true) };
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, vec![admit(0, 1, 1, 400)], &[], Default::default()).unwrap();
        card.images[1] = vec![10, 200, 700, 600];
        lanes.step(&mut card, vec![admit(1, 1500, 2, 4)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 1).generated_tokens;
        let work: String = card.log.iter().filter(|&&c| c != 'S').collect();
        assert_eq!(work, "EETEETT");
        assert!(card.log.windows(2).all(|w| w.contains(&'S')), "{:?}", card.log);
        let mut alone = MockCard::new(1, 16_384, true);
        let want = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1500, 2), max_new: 4 }]);
        assert_eq!(reply.iter().map(|&t| t as u32).collect::<Vec<_>>(), want[0].1);
    }

    /// The encoder may work where the steps do: it writes over what they leave. Three lanes that write with
    /// drafts, in steps of their own or shared ones, reply as alone while a fourth reads images.
    #[test]
    fn an_encoder_never_works_between_a_step_and_what_is_read_of_it() {
        let alone = |rows, seed, max_new| {
            let ask = BatchPrompt { id: "x".into(), prompt_ids: prompt_of(rows, seed), max_new };
            replies(&mut MockCard { whole: true, ..MockCard::new(1, 16_384, true) }, vec![ask])[0].1.clone()
        };
        for (drafts, together, mixed) in [(0, 0, 0), (3, 0, 0), (3, 4, 0), (7, 4, 2)] {
            let pace = std::time::Duration::from_millis(2);
            let mut card = MockCard { whole: true, drafts, together, mixed, pace, ..MockCard::new(4, 16_384, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.step(&mut card, (0..3).map(|lane| admit(lane, 40 + lane, lane as u32, 300)).collect(), &[], Default::default()).unwrap();
            card.images[3] = vec![10, 200, 600, 700];
            lanes.step(&mut card, vec![admit(3, 1500, 9, 20)], &[], Default::default()).unwrap();
            let ended = ends(&mut lanes, &mut card, 4);
            let first = card.log.iter().position(|&c| c == 'E').unwrap();
            assert!(card.log.iter().filter(|&&c| c == 'E').count() == 4 && card.log[..first].contains(&'S') && card.log[first..].contains(&'S'));
            for (lane, report) in ended {
                let want = if lane == 3 { alone(1500, 9, 20) } else { alone(40 + lane, lane as u32, 300) };
                assert_eq!(report.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), want, "lane {lane}, {drafts} drafts, {together} together");
            }
        }
    }

    /// A cancelled prompt reads on to a position to keep, and behind that its call goes on to another
    /// lane's prompt, or to a second one that is cancelled. Each of them has images in what it reads.
    #[test]
    fn a_cancelled_prompt_leaves_the_room_to_the_next_images() {
        // (the shorter prompt goes first, also where the longer one has begun)
        let ask_of = |lane: usize| ask(lane, &prompt_of(4000 * lane, lane as u32).into_iter().map(|t| t as i32).collect::<Vec<_>>(), 4, true);
        for gone in [&[1][..], &[1, 2]] {
            let mut card = MockCard { kept: 6, apart: 4, whole: true, ..MockCard::new(3, 16_384, true) };
            let mut lanes = LaneLoop::new(&card);
            for lane in [2, 1] {
                card.images[lane] = (0..4).map(|i| 10 + i * TILE).collect();
                lanes.step(&mut card, vec![ask_of(lane)], &[], Default::default()).unwrap();
                while card.tiles_of[lane] == 0 {
                    lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
                }
            }
            assert_eq!(card.tiles_of[1..], [1, 1]);
            card.log.clear();
            let r = lanes.step(&mut card, vec![], gone, Default::default()).unwrap();
            assert!(r.dones.len() == gone.len() && r.dones.iter().all(|d| d.1.stopped_by_cancel));
            // an image before each of the three tiles to the position, then the other lane's next one
            assert_eq!(card.log.iter().collect::<String>(), if gone.len() == 1 { "ETETETE" } else { "ETETETETETET" });
            for lane in [1, 2] {
                card.images[lane].clear();
                if gone.contains(&lane) {
                    lanes.step(&mut card, vec![ask_of(lane)], &[], Default::default()).unwrap();
                }
                let reply = finish(&mut lanes, &mut card, lane);
                let alone = BatchPrompt { id: "x".into(), prompt_ids: prompt_of(4000 * lane, lane as u32), max_new: 4 };
                let alone = replies(&mut MockCard { whole: true, ..MockCard::new(1, 16_384, true) }, vec![alone]);
                assert_eq!(reply.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), alone[0].1, "lane {lane}");
                assert_eq!(reply.reused_tokens, if gone.contains(&lane) { 4 * TILE as u64 } else { 0 }, "lane {lane}");
            }
        }
    }

    /// While the host encodes a lane's image, the lanes that write step on and other prompts are read; an
    /// idle card waits, and a cancelled request ends at once.
    #[test]
    fn a_lane_that_waits_for_the_host_keeps_nobody_waiting() {
        let prompt = |seed: u32| prompt_of(1500, seed).into_iter().map(|t| t as i32).collect::<Vec<_>>();
        let alone = |seed: u32| {
            let ask = BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1500, seed), max_new: 4 };
            replies(&mut MockCard { whole: true, ..MockCard::new(1, 16_384, true) }, vec![ask])[0].1.clone()
        };
        let told = |r: crate::engine::GenReport| r.generated_tokens.iter().map(|&t| t as u32).collect::<Vec<_>>();
        let mut card = MockCard { whole: true, beside: Some(false), ..MockCard::new(3, 16_384, true) };
        let mut lanes = LaneLoop::new(&card);
        card.images[1] = vec![10, 700];
        lanes.step(&mut card, vec![ask(1, &prompt(2), 4, true), ask(2, &prompt(3), 4, true), admit(0, 1, 1, 60)], &[], Default::default()).unwrap();
        let ended = ends(&mut lanes, &mut card, 2);
        assert_eq!((ended[0].0, ended[0].1.generated_tokens.len(), ended[1].0), (0, 60, 2));
        assert_eq!(told(ended[1].1.clone()), alone(3));
        assert_eq!((card.tiles_of[1], lanes.busy()), (0, 1));
        assert!(!card.log.contains(&'W'), "a lane had work: {:?}", card.log);
        // nothing else to do: the loop waits instead of asking again and again
        card.log.clear();
        for _ in 0..9 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        assert_eq!(card.log, ['W'; 9]);
        card.beside = Some(true);
        assert_eq!(told(finish(&mut lanes, &mut card, 1)), alone(2));
        assert_eq!(card.log[9..].iter().filter(|&&c| c == 'B').count(), 1, "the second image: {:?}", card.log);
        // cancelled while it waits, on the way to a position to keep
        let mut card = MockCard { kept: 3, apart: 4, whole: true, beside: Some(false), ..MockCard::new(2, 16_384, true) };
        let mut lanes = LaneLoop::new(&card);
        card.images[1] = vec![1201];
        let long: Vec<i32> = prompt_of(3000, 5).into_iter().map(|t| t as i32).collect();
        lanes.step(&mut card, vec![ask(1, &long, 4, true)], &[], Default::default()).unwrap();
        while !card.log.contains(&'W') {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let r = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
        assert!(r.dones[0].1.stopped_by_cancel && r.refused.is_empty());
        assert_eq!((card.tiles_of[1], lanes.busy()), (2, 0));
    }

    /// A request its lane cannot serve ends alone, before its first tile or behind some: the other lane
    /// writes on, and the lane takes the next request with nothing of it left.
    #[test]
    fn a_refused_request_ends_alone() {
        for (images, tiles, why) in [(vec![NOWHERE], 0, "no placeholder"), (vec![11], 0, "broken at 11"), (vec![10, 1201], 2, "broken at 1201")] {
            let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 16_384, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.step(&mut card, vec![admit(0, 1, 1, 400)], &[], Default::default()).unwrap();
            let before = card.tiles_of[1];
            card.images[1] = images;
            let long: Vec<i32> = prompt_of(3000, 2).into_iter().map(|t| t as i32).collect();
            let mut r = lanes.step(&mut card, vec![ask(1, &long, 4, true)], &[], Default::default()).unwrap();
            // (on a busy host the other lane may be at its end before)
            let mut ended = Vec::new();
            while r.refused.is_empty() {
                ended.extend(r.dones);
                r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            }
            ended.extend(r.dones);
            assert!(matches!(&r.refused[..], [(1, w)] if w.contains(why)), "{:?}", r.refused);
            assert_eq!((card.tiles_of[1] - before, lanes.busy() + ended.len(), card.staged), (tiles, 1, Staging::default()));
            // The same prompt again reads every row: the lane keeps none of the refused one's.
            card.images[1].clear();
            ended.extend(lanes.step(&mut card, vec![ask(1, &long, 4, true)], &[], Default::default()).unwrap().dones);
            let left = 2 - ended.len();
            ended.extend(ends(&mut lanes, &mut card, left));
            ended.sort_by_key(|d| d.0);
            assert_eq!((ended[0].0, ended[0].1.generated_tokens.len()), (0, 400));
            assert_eq!((ended[1].0, ended[1].1.reused_tokens, ended[1].1.generated_tokens.len()), (1, 0, 4));
        }
        // Cancelled on the way to a position to keep, behind an image that is broken: it stops there.
        let mut card = MockCard { kept: 3, apart: 4, whole: true, ..MockCard::new(2, 16_384, true) };
        let mut lanes = LaneLoop::new(&card);
        card.images[1] = vec![1201];
        let long: Vec<i32> = prompt_of(3000, 2).into_iter().map(|t| t as i32).collect();
        lanes.step(&mut card, vec![ask(1, &long, 4, true)], &[], Default::default()).unwrap();
        let r = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
        assert!(r.dones[0].1.stopped_by_cancel && r.refused.is_empty());
        assert_eq!((card.tiles_of[1], lanes.busy()), (2, 0));
    }

    /// Scores that are not finite end the request they are of, at its first token or later, with one row a
    /// step, with drafts and with lists of the best scores: the other lane replies as before, and the lane
    /// keeps nothing of the request.
    #[test]
    fn scores_that_are_not_finite_end_their_request_alone() {
        const READ: usize = 3000;
        let plain = [(0, 0, READ), (0, 0, READ + 7), (3, 0, READ), (3, 0, READ + 7), (3, 2, READ + 7)].map(|(d, t, b)| (d, t, b, false, 0.7));
        // (greedy lanes notice such scores where their tokens come from lists)
        let listed = [(READ, 0.7), (READ + 7, 0.7), (READ, 0.0), (READ + 7, 0.0)].map(|(b, temperature)| (0, 0, b, true, temperature));
        for (drafts, together, broken, lists, temperature) in plain.into_iter().chain(listed) {
            let mut card = MockCard { kept: 3, whole: true, drafts, together, scores: 64, lists, ..MockCard::new(2, 16_384, true) };
            let mut lanes = LaneLoop::new(&card);
            let small = |len: usize| (0..len as i32).map(|i| 2 + (i * 7) % 60).collect::<Vec<i32>>();
            let sampled = |lane, prompt: &[i32], max_new| {
                let mut a = ask(lane, prompt, max_new, true);
                (a.params.temperature, a.params.top_p, a.params.stop_on_eos) = (temperature, 0.9, false);
                a
            };
            let long = small(READ);
            card.broken[1] = Some(broken);
            let mut r = lanes.step(&mut card, vec![sampled(0, &small(5), 900), sampled(1, &long, 40)], &[], Default::default()).unwrap();
            let mut written = 0;
            for _ in 0..10_000 {
                written += r.tokens.iter().filter(|t| t.0 == 1).count();
                if !r.refused.is_empty() {
                    break;
                }
                assert!(r.dones.is_empty(), "the other lane is not at its end before");
                r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            }
            assert_eq!(r.refused, [(1, crate::engine::direct_batch_pick::NOT_FINITE.to_string())]);
            assert_eq!((written, lanes.busy()), (broken - READ, 1), "{drafts} drafts, broken at {broken}");
            // The same prompt again reads every row, and is served.
            card.broken[1] = None;
            lanes.step(&mut card, vec![sampled(1, &long, 40)], &[], Default::default()).unwrap();
            let ended = ends(&mut lanes, &mut card, 2);
            assert_eq!((ended[0].1.generated_tokens.clone(), ended[1].1.generated_tokens.clone()), (vec![5; 900], vec![5; 40]));
            assert_eq!(ended[1].1.reused_tokens, 0, "rows behind which the scores were not finite");
        }
    }

    /// The same where the card picks, of an engine that looks at the scores: in place of the token it
    /// picked from them the request ends, with those before it.
    #[test]
    fn the_cards_own_pick_from_scores_that_are_not_finite_ends_its_request() {
        const READ: usize = 3000;
        // (an engine that looks at its scores, and one whose arg-max alone says that it found none)
        for (drafts, together, blind) in [(0, 0, false), (3, 0, false), (3, 2, false), (0, 0, true), (3, 0, true), (3, 2, true)] {
            let run = |broken: Option<usize>| {
                let scores = if blind { 1 << 16 } else { 0 };
                let mut card = MockCard { kept: 3, whole: true, drafts, together, blind, scores, ..MockCard::new(2, 16_384, true) };
                let mut lanes = LaneLoop::new(&card);
                let long: Vec<i32> = prompt_of(READ, 2).into_iter().map(|t| t as i32).collect();
                card.broken[1] = broken;
                let (mut wrote, mut refused, mut ended) = ([vec![], vec![]], vec![], 0);
                let mut asks = vec![ask(0, &[5, 6, 7], 900, true), ask(1, &long, 40, true)];
                asks.iter_mut().for_each(|a| a.params.stop_on_eos = false);
                while ended < 2 {
                    let r = lanes.step(&mut card, std::mem::take(&mut asks), &[], Default::default()).unwrap();
                    r.tokens.iter().for_each(|t| wrote[t.0].push(t.1));
                    ended += r.dones.len() + r.refused.len();
                    refused.extend(r.refused);
                }
                (wrote, refused)
            };
            let (whole, none) = run(None);
            assert!(none.is_empty() && whole[1].len() == 40);
            for more in [0, 1, 7] {
                let (wrote, refused) = run(Some(READ + more));
                assert_eq!(refused, [(1, NOT_FINITE.to_string())]);
                assert_eq!((&wrote[0], &wrote[1][..]), (&whole[0], &whole[1][..more]), "{drafts} drafts, {more} tokens before it");
            }
        }
    }

    /// What a server gives for `asks`, one after another, each with a request beside it on the other lane, on
    /// a card whose caches keep what is not finite: a model that closed is loaded again for the next one.
    /// The reply or error of each, with those of its neighbour, and how often the model was loaded.
    #[allow(clippy::type_complexity)]
    fn served(drafts: usize, together: usize, blind: bool, asks: &[(usize, Vec<i32>, Option<usize>)]) -> (Vec<[std::result::Result<Vec<i32>, String>; 2]>, usize) {
        use crate::engine::direct_close::{told_to, Failed};
        let load = || {
            let card = MockCard { kept: 3, whole: true, keeps: true, drafts, together, blind, scores: if blind { 1 << 16 } else { 0 }, ..MockCard::new(2, 16_384, true) };
            let lanes = LaneLoop::new(&card);
            (card, lanes)
        };
        let ((mut card, mut lanes), mut loads, mut all) = (load(), 1, Vec::new());
        for (lane, prompt, broken) in asks {
            let (lane, beside) = (*lane, 1 - *lane);
            if broken.is_some() {
                card.broken[lane] = *broken;
            }
            let mut admits = vec![ask(beside, &[5, 6, 7], 60, true), ask(lane, prompt, 20, true)];
            admits.iter_mut().for_each(|a| a.params.stop_on_eos = false);
            let mut got: [Option<std::result::Result<Vec<i32>, String>>; 2] = [None, None];
            while got.iter().any(Option::is_none) {
                match lanes.step(&mut card, std::mem::take(&mut admits), &[], Default::default()) {
                    Ok(r) => {
                        r.dones.into_iter().for_each(|(l, r)| got[l] = Some(Ok(r.generated_tokens)));
                        r.refused.into_iter().for_each(|(l, why)| got[l] = Some(Err(why)));
                    }
                    Err(e) => {
                        let failed = Failed::from(e);
                        let why = failed.to_string();
                        assert!(failed.closed_as_usual().is_ok(), "the card stays closed: {why}");
                        got.iter_mut().enumerate().filter(|g| g.1.is_none()).for_each(|(l, g)| *g = Some(Err(told_to(l, &why))));
                        ((card, lanes), loads) = (load(), loads + 1);
                    }
                }
            }
            let [a, b] = got.map(Option::unwrap);
            all.push(if lane == 0 { [a, b] } else { [b, a] });
        }
        (all, loads)
    }

    /// Of an engine that does not clear its caches: behind a request whose scores are not finite every healthy
    /// one, on the same lane or the other, replies as on a card that was just loaded, however the scores
    /// came to light. The request itself is told so, and its neighbour that it may come again.
    #[test]
    fn a_healthy_request_behind_broken_scores_replies_as_on_a_new_load() {
        use crate::engine::direct_close::{costs_a_load, tells_broken_scores, tells_of_another, tells_of_doubt};
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let (bad, short, other) = (ids(3000, 2), ids(40, 3), ids(5000, 4));
        for (drafts, together, blind) in [(0, 0, false), (3, 0, false), (3, 2, false), (0, 0, true), (3, 0, true), (3, 2, true)] {
            let alone = |lane, prompt: &Vec<i32>| served(drafts, together, blind, &[(lane, prompt.clone(), None)]).0.remove(0);
            for more in [0, 7] {
                let asks = [(1, bad.clone(), Some(bad.len() + more)), (1, short.clone(), None), (0, other.clone(), None), (1, other.clone(), None), (1, bad.clone(), None)];
                let (got, loads) = served(drafts, together, blind, &asks);
                for (i, (lane, prompt, _)) in asks.iter().enumerate().skip(1) {
                    assert_eq!(got[i], alone(*lane, prompt), "request {i}, {drafts} drafts, {more} tokens");
                }
                let [own, beside] = &got[0];
                let own = own.as_ref().unwrap_err();
                assert!(tells_broken_scores(own) && costs_a_load(own) && !tells_of_another(own) && !tells_of_doubt(own), "{own}");
                let beside = beside.as_ref().unwrap_err();
                assert!(tells_broken_scores(beside) && tells_of_another(beside) && !costs_a_load(beside), "{beside}");
                assert_eq!(loads, 2);
            }
        }
    }

    /// A request whose scores are not finite is not named as the sure cause where another one may be: one whose
    /// prompt is read beside it, or one that was cancelled in its prompt or its reply.
    #[test]
    fn a_request_is_not_the_sure_cause_beside_or_behind_one_nobody_saw_scores_of() {
        use crate::engine::direct_close::{costs_a_load, tells_of_another, tells_of_doubt, tells_own_scores, told_to};
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let (long, short) = (ids(8000, 1), ids(900, 2));
        let load = || {
            let card = MockCard { kept: 3, whole: true, keeps: true, ..MockCard::new(2, 16_384, true) };
            let lanes = LaneLoop::new(&card);
            (card, lanes)
        };
        let ends = |lanes: &mut LaneLoop, card: &mut MockCard, admits| match lanes.step(card, admits, &[], Default::default()) {
            Err(e) => e.to_string(),
            Ok(_) => loop {
                if let Err(e) = lanes.step(card, vec![], &[], Default::default()) {
                    break e.to_string();
                }
            },
        };
        // the short prompt goes first through the staging the long one broke
        let (mut card, mut lanes) = load();
        card.broken[0] = Some(300);
        lanes.step(&mut card, vec![ask(0, &long, 2, true)], &[], Default::default()).unwrap();
        while card.tiles_of[0] < 2 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let why = ends(&mut lanes, &mut card, vec![ask(1, &short, 2, true)]);
        assert!(card.tiles_of[0] < 15 && tells_own_scores(&told_to(1, &why)) && tells_of_doubt(&told_to(1, &why)), "{why}");
        assert!(tells_of_another(&told_to(0, &why)) && !costs_a_load(&told_to(0, &why)));
        // alone, on the next load, the long one is the cause
        let (mut card, mut lanes) = load();
        card.broken[0] = Some(300);
        let why = ends(&mut lanes, &mut card, vec![ask(0, &long, 2, true)]);
        assert!(tells_own_scores(&told_to(0, &why)) && !tells_of_doubt(&why), "{why}");
        // behind one that ended whole, or was cancelled in its prompt or its reply
        for (at, doubt) in [(None, false), (Some(0), true), (Some(2), true)] {
            let (mut card, mut lanes) = load();
            let mut first = ask(0, &long, 4, true);
            first.params.stop_on_eos = false;
            let mut dones = lanes.step(&mut card, vec![first], &[], Default::default()).unwrap().dones;
            while dones.is_empty() {
                let written = lanes.slots[0].as_ref().map(|st| st.generated.len());
                let now = at.is_some() && (written == at && at > Some(0) || at == Some(0) && card.tiles_of[0] > 2);
                dones = lanes.step(&mut card, vec![], if now { &[0] } else { &[] }, Default::default()).unwrap().dones;
            }
            let (_, done) = dones.remove(0);
            assert_eq!((done.stopped_by_cancel, done.generated_tokens.len()), (at.is_some(), at.unwrap_or(4)));
            card.broken[1] = Some(700);
            let why = ends(&mut lanes, &mut card, vec![ask(1, &short, 2, true)]);
            assert!(tells_own_scores(&told_to(1, &why)) && tells_of_doubt(&why) == doubt, "{at:?}: {why}");
        }
    }

    /// The rows of a prompt that is cancelled before its first token go to no host memory until a request that
    /// goes on from them has a token.
    #[test]
    fn a_prompt_nobody_saw_scores_of_goes_to_no_host_memory() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let long = ids(8000, 1);
        for cancelled in [true, false] {
            let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 16_384, true) };
            let hosts = card.hosts(64 << 20);
            let mut lanes = LaneLoop::new(&card).with_host(hosts);
            lanes.step(&mut card, vec![ask(0, &long, 2, true)], &[], Default::default()).unwrap();
            if cancelled {
                while card.tiles_of[0] < 6 {
                    lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
                }
                let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
                assert!(r.dones[0].1.stopped_by_cancel);
            } else {
                finish(&mut lanes, &mut card, 0);
            }
            let entries = |lanes: &LaneLoop| lanes.prefix_stats().unwrap().host.unwrap().get().0.entries;
            lanes.idle(&mut card, &mut || false).unwrap();
            assert_eq!(entries(&lanes) == 0, cancelled);
            lanes.step(&mut card, vec![ask(0, &long, 2, true)], &[], Default::default()).unwrap();
            assert!(finish(&mut lanes, &mut card, 0).reused_tokens > 0, "they stay on the card");
            lanes.idle(&mut card, &mut || false).unwrap();
            assert!(entries(&lanes) > 0);
        }
    }

    /// Runs `lanes` until `n` more requests end; their reports in the order of the lanes.
    fn ends(lanes: &mut LaneLoop, card: &mut MockCard, n: usize) -> Vec<(usize, crate::engine::GenReport)> {
        let mut ended = Vec::new();
        for _ in 0..10_000 {
            if ended.len() >= n {
                break;
            }
            ended.extend(lanes.step(card, vec![], &[], Default::default()).unwrap().dones);
        }
        assert_eq!(ended.len(), n, "requests that ended");
        ended.sort_by_key(|d| d.0);
        ended
    }

    /// The readers are told of every row of a request, its prompt and the reply up to its last token, however
    /// the lanes step, and of no other row. (The mock card checks each event.)
    #[test]
    fn the_readers_are_told_every_row_of_a_request_once() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let told = |card: &MockCard, lane: usize, prompt: &[i32], reply: &[i32]| {
            let want: Vec<u32> = prompt.iter().chain(&reply[..reply.len() - 1]).map(|&t| t as u32).collect();
            assert_eq!(card.readers.rows[lane], want, "lane {lane}");
        };
        // steps of all lanes, of each lane apart, of all with drafts, now one and now the other; without tiles
        for (drafts, together, mixed, tiles) in [(0, 0, 0, true), (3, 0, 0, true), (3, 3, 0, true), (3, 3, 2, true), (0, 0, 0, false)] {
            // (tiles of the whole prompt, or of all but its last row, which no lane that drafts leaves)
            for whole in [false, true].into_iter().filter(|&whole| whole == tiles || drafts == 0 && tiles) {
                let kept = if whole { 3 } else { 0 };
                let mut card = MockCard { drafts, together, mixed, whole, kept, ..MockCard::new(3, 16_384, tiles) };
                let mut lanes = LaneLoop::new(&card);
                let first = [ids(1, 1), ids(700, 2), ids(1500, 3)];
                let asks = first.iter().enumerate().map(|(lane, p)| ask(lane, p, 9 + lane as u64, true)).collect();
                let mut ended = lanes.step(&mut card, asks, &[], Default::default()).unwrap().dones;
                ended.extend(ends(&mut lanes, &mut card, 3 - ended.len()));
                for (lane, report) in &ended {
                    told(&card, *lane, &first[*lane], &report.generated_tokens);
                }
                // a follow-up in the lane that keeps most of it, beside another request
                let chat: Vec<i32> = first[2].iter().chain(&ended.iter().find(|e| e.0 == 2).unwrap().1.generated_tokens).copied().chain(ids(300, 4)).collect();
                lanes.step(&mut card, vec![ask(2, &chat, 5, true), admit(0, 40, 5, 9000)], &[], Default::default()).unwrap();
                let reply = finish(&mut lanes, &mut card, 2).generated_tokens;
                told(&card, 2, &chat, &reply);
                assert_eq!(card.readers.kept > 0, kept > 0, "{} rows kept", card.readers.kept);
                // one that is cancelled has ended for them, and so has every lane once all are cleared
                assert!(card.readers.reading[0]);
                lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
                assert_eq!(card.readers.reading, [false; 3]);
                lanes.step(&mut card, vec![admit(1, 900, 6, 50)], &[], Default::default()).unwrap();
                assert!(tiles || card.readers.reading[1]);
                lanes.clear(&mut card);
                assert_eq!(card.readers.reading, [false; 3]);
            }
        }
    }

    /// Runs `lanes` until lane `lane` ends; its report. Steps in which a request waits for a file do not
    /// count: how many of them fit into that time is up to the machine.
    fn finish(lanes: &mut LaneLoop, card: &mut MockCard, lane: usize) -> crate::engine::GenReport {
        let (began, mut steps) = (Instant::now(), 0);
        while steps < 10_000 && began.elapsed() < PATIENCE {
            let r = lanes.step(card, vec![], &[], Default::default()).unwrap();
            if let Some((_, d)) = r.dones.into_iter().find(|d| d.0 == lane) {
                return d;
            }
            steps += usize::from(lanes.waiting.is_empty());
        }
        panic!("lane {lane} does not end");
    }

    /// The `n` tokens that a card with one lane, which keeps nothing, replies to `prompt`; `apart`: tiles
    /// between two kept positions.
    fn alone(apart: usize, prompt: &[i32], n: u64) -> Vec<i32> {
        let mut card = MockCard { apart, whole: true, ..MockCard::new(1, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        // (a short one may end in the call that brings it)
        let ended = lanes.step(&mut card, vec![ask(0, prompt, n, false)], &[], Default::default()).unwrap().dones.pop();
        ended.map_or_else(|| finish(&mut lanes, &mut card, 0), |d| d.1).generated_tokens
    }

    #[test]
    fn lanes_step_apart_while_that_takes_less_time_a_token() {
        let mut pace = LanePace::new(3);
        let apart = |pace: &mut LanePace, lanes: std::ops::Range<usize>| pace.way(lanes, true, false) == Way::Own;
        assert!(apart(&mut pace, 1..2), "a lane alone shares nothing");
        assert!(!apart(&mut pace, 0..2), "the shared step is timed first");
        pace.shared(10.0);
        assert!(apart(&mut pace, 0..2), "then the lanes' own");
        for _ in 0..40 {
            [(0, 12.0, 3), (1, 5.0, 1), (2, 8.0, 4)].map(|(lane, ms, n)| pace.took(lane, Some(ms), n));
        }
        pace.spent = [0.0; 3];
        assert!(apart(&mut pace, 0..2), "4 + 5 ms against 10");
        assert!(!apart(&mut pace, 0..3), "4 + 5 + 2 ms against 10");
        // the way not taken has its turn, and costs a fiftieth at most
        let mut spent = [0.0; 2];
        for _ in 0..4000 {
            let apart = apart(&mut pace, 0..3);
            spent[usize::from(apart)] += if apart { 25.0 } else { 10.0 };
            if apart {
                [(0, 12.0, 3), (1, 5.0, 1), (2, 8.0, 4)].map(|(lane, ms, n)| pace.took(lane, Some(ms), n));
            } else {
                pace.shared(10.0);
            }
        }
        let lost = spent[1] * (1.0 - 10.0 / 11.0);
        assert!(lost > 0.0 && lost < 0.025 * (spent[0] + spent[1]), "{spent:?}");
        // where its time has changed, a trial finds it
        let mut n = 0;
        while pace.each[1][0].unwrap() / pace.each[1][1].unwrap() > 2.0 {
            n += 1;
            assert!(n < 1000);
            if apart(&mut pace, 0..3) {
                [(0, 12.0, 3), (1, 5.0, 5), (2, 8.0, 4)].map(|(lane, ms, n)| pace.took(lane, Some(ms), n));
            } else {
                pace.shared(10.0);
            }
        }
        assert!((0..20).filter(|_| apart(&mut pace, 0..3)).count() > 10, "4 + 2 + 2 ms against 10");
    }

    /// The first trials of a way that stays slower cost a fiftieth of the time, the later ones an eighth
    /// of that; and a shared step that became the faster one is still found.
    #[test]
    fn a_way_that_stays_slower_is_tried_less_and_less() {
        let mut pace = LanePace::new(2);
        let run = |pace: &mut LanePace, shared: f64, steps: usize| {
            let (mut lost, mut ms, mut last) = (0.0, 0.0, Way::Own);
            for _ in 0..steps {
                last = pace.way(0..2, true, false);
                if last == Way::Own {
                    // (4 tokens a lane in 32 ms)
                    [0, 1].map(|lane| pace.took(lane, Some(16.0), 4));
                    ms += 32.0;
                } else {
                    pace.shared(shared);
                    (lost, ms) = (lost + shared - 8.0, ms + shared);
                }
            }
            (lost / ms, last)
        };
        let (first, _) = run(&mut pace, 16.0, 400);
        let (later, _) = run(&mut pace, 16.0, 20_000);
        assert!(first < 0.03 && later > 0.0 && later < 0.004, "{first} {later}");
        // the longest wait: 8 x 8 steps x 50 x 8 ms = 26 s, and a few trials until the mean follows
        run(&mut pace, 4.0, 6000);
        assert_eq!(run(&mut pace, 4.0, 50).1, Way::Step);
    }

    /// A trial that finds another time makes the wait right after it the short one, not the one after
    /// the next trial.
    #[test]
    fn a_trial_that_finds_another_time_is_soon_followed_by_the_next() {
        let mut pace = LanePace::new(2);
        // the milliseconds before the next trial, which measures `shared`
        let trial = |pace: &mut LanePace, shared: f64| {
            let mut ms = 0.0;
            while pace.way(0..2, true, false) == Way::Own {
                [0, 1].map(|lane| pace.took(lane, Some(16.0), 4));
                ms += 32.0;
            }
            pace.shared(shared);
            for _ in 1..LanePace::PLAIN {
                assert_eq!(pace.way(0..2, true, false), Way::Step);
                pace.shared(shared);
            }
            ms
        };
        pace.shared(16.0);
        let waits: Vec<f64> = (0..8).map(|_| trial(&mut pace, 16.0)).collect();
        let first = 8.0 * 50.0 * (16.0 - 8.0);
        assert!(waits[7] > 7.5 * first && waits[7] < 8.5 * first, "{waits:?}");
        // (still the slower way after one trial: its mean has not come down to the new time yet)
        trial(&mut pace, 7.8);
        assert!(pace.step.unwrap() > 10.0);
        assert!(trial(&mut pace, 7.8) < first);
    }

    /// Two requests whose first drafts are all refused, on a load where lanes gain by drafting: that
    /// must not send them to the shared step for seconds.
    #[test]
    fn the_first_drafts_of_a_request_do_not_decide_its_steps() {
        let mut pace = LanePace::new(2);
        let apart = |pace: &mut LanePace, lanes: std::ops::Range<usize>| pace.way(lanes, true, false) == Way::Own;
        pace.shared(11.8);
        // the first steps of the load are not judged one by one either
        for i in 0..40 {
            assert!(apart(&mut pace, 0..2), "step {i}");
            let n = if i < 2 { 1 } else { 3 + i % 2 };
            [0, 1].map(|lane| pace.took(lane, Some(11.0), n));
        }
        for _ in 0..3 {
            pace.begins(0, &[7]);
            pace.begins(1, &[7]);
            pace.spent = [0.0; 3]; // no trial of the shared step is due
            for i in 0..40 {
                assert!(apart(&mut pace, 0..2), "step {i}");
                let n = if i < 2 { 1 } else { 3 + i % 2 };
                [0, 1].map(|lane| pace.took(lane, Some(11.0), n));
            }
        }
        // drafts that go on failing do
        for _ in 0..40 {
            [0, 1].map(|lane| pace.took(lane, Some(11.0), 1));
        }
        assert!((0..20).filter(|_| apart(&mut pace, 0..2)).count() <= LanePace::TRIAL as usize);
    }

    /// A request that pins its draft width or names no token of the model ends with the reason before it takes its lane; the other lane
    /// and the next request of that lane go on. K=0 is served.
    #[test]
    fn a_request_that_asks_for_what_no_lane_has_ends_alone() {
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 16_384, true) };
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, vec![admit(0, 1, 1, 400)], &[], Default::default()).unwrap();
        let with = |spec_k, force_draft_k| {
            let mut a = admit(1, 2, 2, 4);
            (a.params.spec_k, a.params.force_draft_k) = (spec_k, force_draft_k);
            a
        };
        for (s, f) in [(Some(4), None), (None, Some(4))] {
            let r = lanes.step(&mut card, vec![with(s, f)], &[], Default::default()).unwrap();
            assert!(matches!(&r.refused[..], [(1, why)] if why.contains("pinned draft width")), "{:?}", r.refused);
            assert_eq!((lanes.busy(), card.tiles_of[1]), (1, 0));
        }
        // (so does a prompt with a token the model does not have)
        for id in [-1, i32::MAX] {
            let r = lanes.step(&mut card, vec![ask(1, &[1, id], 4, true)], &[], Default::default()).unwrap();
            assert!(matches!(&r.refused[..], [(1, why)] if why.contains("outside the vocabulary")), "{:?}", r.refused);
            assert_eq!((lanes.busy(), card.tiles_of[1]), (1, 0));
        }
        // (and settings no sampler draws with, which would fail a step of both lanes)
        for (temperature, top_p) in [(0.7, 1.5), (0.7, -0.1), (1e-40, 0.9)] {
            let mut a = admit(1, 2, 2, 4);
            (a.params.temperature, a.params.top_p) = (temperature, top_p);
            let r = lanes.step(&mut card, vec![a], &[], Default::default()).unwrap();
            assert!(matches!(&r.refused[..], [(1, why)] if why.contains("sampler")), "{:?}", r.refused);
            assert_eq!((lanes.busy(), card.tiles_of[1]), (1, 0));
        }
        let r = lanes.step(&mut card, vec![with(Some(0), None)], &[], Default::default()).unwrap();
        assert!(r.refused.is_empty());
        assert_eq!(finish(&mut lanes, &mut card, 1).generated_tokens.len(), 4);
    }

    /// A drafted step of all lanes counts by the tokens the lanes' drafts bring, is tried first where the
    /// lanes can take it, and never taken where they cannot.
    #[test]
    fn a_lane_alone_drafts_in_the_shared_step_where_it_has_no_own() {
        let mut pace = LanePace::new(4);
        assert_eq!(pace.way(2..3, false, false), Way::Step);
        assert_eq!(pace.way(2..3, true, true), Way::Own);
        assert_eq!(pace.way(2..3, false, true), Way::Step, "not timed yet");
        pace.shared(15.0);
        assert_eq!(pace.way(2..3, false, true), Way::Round);
        for _ in 0..40 {
            pace.round(19.0);
            pace.took(2, None, 4);
        }
        assert_eq!(pace.way(2..3, false, true), Way::Round);
        // drafts that are always wrong
        for _ in 0..80 {
            pace.round(19.0);
            pace.took(2, None, 1);
        }
        let ways: Vec<Way> = (0..100).map(|_| pace.way(2..3, false, true)).collect();
        assert!(ways.iter().filter(|&&w| w == Way::Step).count() > 80, "{ways:?}");
        assert_eq!(pace.way(0..0, false, true), Way::Step);
    }

    /// The first drafted step of a load is a slow one, and one step's drafts say little.
    #[test]
    fn drafts_are_judged_by_more_than_the_first_step() {
        let mut pace = LanePace::new(2);
        pace.shared(15.0);
        for (i, tokens) in [1, 1, 2, 9, 4, 5, 6, 8].into_iter().enumerate() {
            assert_eq!(pace.way(0..1, false, true), Way::Round, "step {i}");
            pace.round(if i == 0 { 400.0 } else { 22.0 });
            pace.took(0, None, tokens);
        }
        assert_eq!((pace.round, pace.way(0..1, false, true)), (Some(22.0), Way::Round));
        // drafts that never help
        let mut pace = LanePace::new(2);
        pace.shared(15.0);
        (0..8).for_each(|_| {
            pace.round(22.0);
            pace.took(0, None, 1);
        });
        assert_eq!(pace.way(0..1, false, true), Way::Step);
    }

    /// `chats`, each the tokens of its drafted steps and when it comes, one a lane, over and over: the
    /// milliseconds they take, those of the same steps without drafts, and the first steps of the last chat.
    fn chats(pace: &mut LanePace, [step, own, round]: [f64; 3], chats: &[(&[usize], usize)], tokens: usize) -> (f64, f64, Vec<Way>) {
        let n = chats.len();
        let (mut at, mut steps, mut ms, mut plain, mut seen) = (vec![0; n], vec![0; n], 0.0, 0.0, vec![]);
        for clock in 0.. {
            chats.iter().enumerate().filter(|(_, c)| c.1 == clock).for_each(|(lane, _)| pace.begins(lane, &[7]));
            let live: Vec<usize> = (0..n).filter(|&lane| chats[lane].1 <= clock && at[lane] < tokens).collect();
            if live.is_empty() && chats.iter().all(|c| c.1 <= clock) {
                break;
            }
            let way = pace.way(live.iter().copied(), live.len() > 1, round > 0.0);
            if live.contains(&(n - 1)) {
                seen.push(way);
            }
            for &lane in &live {
                let got = if way == Way::Step { 1 } else { chats[lane].0[steps[lane] % chats[lane].0.len()] };
                (at[lane], steps[lane], plain) = (at[lane] + got, steps[lane] + usize::from(way != Way::Step), plain + step * got as f64 / live.len().max(1) as f64);
                if way != Way::Step {
                    pace.took(lane, (way == Way::Own).then_some(own), got);
                }
            }
            match way {
                _ if live.is_empty() => (),
                Way::Step => (ms += step, pace.shared(step)).1,
                Way::Own => ms += own * live.len() as f64,
                Way::Round => (ms += round, pace.round(round)).1,
            }
        }
        (ms, plain, seen)
    }

    const POOR: &[usize] = &[1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1];

    /// `n` drafted steps of a text whose drafts gain little: 1.27 tokens each, in no order.
    fn poor(n: usize) -> Vec<usize> {
        let mut seed = 20_261_224u64;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            1 + usize::from((seed >> 33) % 100 < 27)
        };
        (0..n).map(|_| next()).collect()
    }

    const GOOD: &[usize] = &[2, 3, 8, 8, 8, 3, 8, 8, 5, 8, 8, 5, 8, 8, 5];
    /// The same behind a draft that is refused.
    const LATE: &[usize] = &[1, 2, 3, 8, 8, 8, 3, 8, 8, 5, 8, 8, 5, 8, 8, 5];

    /// A request whose drafts are good drafts from its first step on behind any number whose drafts were not:
    /// alone in the step of all lanes (13.8 and 30.7 ms, as measured), and on lanes that take turns.
    #[test]
    fn a_request_finds_out_by_itself_what_its_drafts_bring() {
        for before in [1, 3, 20] {
            let (mut pace, ms) = (LanePace::new(4), [13.8, 0.0, 30.7]);
            (0..before).for_each(|_| drop(chats(&mut pace, ms, &[(POOR, 0)], 300)));
            for _ in 0..3 {
                let (took, plain, ways) = chats(&mut pace, ms, &[(GOOD, 0)], 96);
                assert!(ways.iter().all(|&w| w == Way::Round) && took < 0.4 * plain, "behind {before}: {took} ms of {plain}, {ways:?}");
            }
            let (mut pace, ms) = (LanePace::new(2), [6.9, 11.0, 0.0]);
            (0..before).for_each(|_| drop(chats(&mut pace, ms, &[(POOR, 0), (POOR, 0)], 300)));
            for good in [LATE, GOOD] {
                let (.., ways) = chats(&mut pace, ms, &[(good, 0), (good, 0)], 96);
                assert!(ways.iter().all(|&w| w == Way::Own), "behind {before}, 2 lanes: {ways:?}");
            }
        }
        // behind chats of 96 tokens too; behind a row of very short ones, whose first steps have used up what
        // such steps may lose, a good text may have to wait, the ones after it less and less
        let drafts = poor(1 << 12);
        for (lanes, ms) in [(1, [5.94, 0.0, 11.05]), (1, [13.8, 0.0, 30.7]), (2, [6.9, 11.0, 0.0])] {
            for tokens in [32, 96] {
                let (mut steps, mut most) = ([0; 3], [0; 3]);
                for before in 1..=60 {
                    let mut pace = LanePace::new(4);
                    (0..before).for_each(|i| drop(chats(&mut pace, ms, &vec![(&drafts[i * 61..][..100], 0); lanes], tokens)));
                    for i in 0..3 {
                        let n = chats(&mut pace, ms, &vec![(GOOD, 0); lanes], 96).2.len();
                        (steps[i], most[i]) = (steps[i] + n, n.max(most[i]));
                    }
                }
                let mean = steps.map(|n| n as f64 / 60.0);
                eprintln!("{lanes} lanes, good texts behind some of {tokens} tokens: {mean:.1?} steps, {most:?} at most");
                let limit = if tokens == 32 { [60.0, 45.0, 30.0] } else { [35.0, 28.0, 28.0] };
                assert!((0..3).all(|i| mean[i] <= limit[i]), "{lanes} lanes, {tokens} tokens: {mean:?} {most:?}");
            }
        }
    }

    /// Chats whose drafts are worth little take at most 4 % longer than on lanes that never draft, however
    /// short, whether they start together or one after the other (the milliseconds of 2, 4 and 8 lanes, as
    /// measured); and so do those of a lone user, in a step of its own or in that of four lanes.
    // (A load's first chats measure the ways.)
    #[test]
    fn chats_that_gain_nothing_by_drafts_lose_little_by_them() {
        let drafts = poor(1 << 16);
        let mut worst = 0.0f64;
        for (lanes, ms) in [(1, [5.94, 0.0, 11.05]), (1, [13.8, 0.0, 30.7]), (2, [6.9, 11.0, 0.0]), (4, [8.9, 11.0, 0.0]), (8, [13.8, 11.0, 0.0])] {
            for tokens in [32, 96, 200, 400] {
                for apart in [0, 1, 2, 5, 37].into_iter().take(if lanes == 1 { 1 } else { 5 }) {
                    let mut pace = LanePace::new(lanes);
                    let mut at = 0;
                    let mut run = |chats_of: usize| {
                        let (mut took, mut plain) = (0.0, 0.0);
                        for _ in 0..chats_of {
                            let of: Vec<(&[usize], usize)> = (0..lanes).map(|lane| (&drafts[at + lane * 61..][..401], lane * apart)).collect();
                            at = (at + 509) % 60_000;
                            let (a, b, _) = chats(&mut pace, ms, &of, tokens);
                            (took, plain) = (took + a, plain + b);
                        }
                        took / plain - 1.0
                    };
                    run(1 + 400 / tokens);
                    let lost = run(4800 / tokens);
                    worst = worst.max(lost);
                    eprintln!("{lanes} lanes, {ms:?} ms, {tokens} tokens, {apart} steps apart: {:+.2} %", lost * 100.0);
                }
            }
        }
        assert!(worst < 0.04, "{worst}");
    }

    /// A burst of chats of 96 tokens behind longer ones, where all that the first steps may lose at once is
    /// still there, stays within that too.
    #[test]
    fn a_burst_of_short_chats_loses_little_by_drafts() {
        let drafts = poor(1 << 16);
        for (lanes, ms) in [(1, [5.94, 0.0, 11.05]), (1, [13.8, 0.0, 30.7]), (2, [6.95, 11.0, 0.0]), (4, [8.9, 11.0, 0.0]), (8, [13.8, 11.0, 0.0])] {
            let (mut took, mut plain) = (0.0, 0.0);
            for start in 0..40 {
                let mut pace = LanePace::new(lanes);
                for i in 0..14 {
                    let of: Vec<(&[usize], usize)> = (0..lanes).map(|lane| (&drafts[start * 1511 + i * 97 + lane * 61..][..401], 0)).collect();
                    let (a, b, _) = chats(&mut pace, ms, &of, if i < 2 { 400 } else { 96 });
                    if i >= 2 {
                        (took, plain) = (took + a, plain + b);
                    }
                }
            }
            let lost = took / plain - 1.0;
            eprintln!("{lanes} lanes, {ms:?} ms, 12 chats of 96 tokens: {:+.2} %", lost * 100.0);
            assert!(lost < 0.04, "{lanes} lanes, {ms:?}: {lost}");
        }
    }

    /// Requests of about a second, one after the other, whose drafts are refused at first and good from then on. None
    /// is long enough for a trial of its own, but one comes before long, also where all first steps are refused.
    /// Where four are and drafts pay, most of the later requests draft. (With more they mostly do not.)
    #[test]
    fn short_requests_get_a_second_try() {
        let drafts = poor(1 << 14);
        for (lanes, ms, pays) in [(1, [13.8, 0.0, 30.7], true), (2, [6.95, 11.0, 0.0], true), (4, [8.9, 11.0, 0.0], false), (8, [13.8, 11.0, 0.0], false)] {
            for refused in [4, LanePace::FIRST as usize] {
                let late = [vec![1; refused], vec![8; 60]].concat();
                let (tokens, mut share) = ((1000.0 / ms[0]) as usize, 0.0);
                for before in [0, 5, 40] {
                    let mut pace = LanePace::new(lanes);
                    (0..before).for_each(|i| drop(chats(&mut pace, ms, &vec![(&drafts[i * 61..][..401], 0); lanes], tokens)));
                    let ran: Vec<_> = (0..120).map(|_| chats(&mut pace, ms, &vec![(&late[..], 0); lanes], tokens)).collect();
                    let tried = ran.iter().position(|(.., ways)| ways[LanePace::FIRST as usize..].iter().any(|&w| w != Way::Step));
                    let last = ran[100..].iter().map(|(took, plain, _)| took / plain).sum::<f64>() / 20.0;
                    eprintln!("{lanes} lanes, {ms:?} ms, {refused} refused, behind {before}: tried again in request {tried:?}, the last ones take {last:.2}");
                    assert!(tried.is_some_and(|n| n < 100), "{lanes} lanes behind {before}: {tried:?}");
                    share += last / 3.0;
                }
                assert!(share < if pays && refused == 4 { 0.6 } else { 1.05 }, "{lanes} lanes, {refused} refused: {share}");
            }
        }
    }

    /// `chats` on an engine that times the steps of a lane alone apart (the milliseconds of each way as measured with
    /// four users and with one): what they take, what they would take without drafts, and the ways of the last one.
    fn chats_apart(pace: &mut [LanePace; 2], chats: &[(&[usize], usize)], tokens: usize) -> (f64, f64, Vec<Way>) {
        const SHARED: [f64; 2] = [9.6, 11.0];
        const ALONE: [f64; 2] = [5.94, 11.05];
        let (mut at, mut steps, mut ms, mut plain, mut seen) = (vec![0; chats.len()], vec![0; chats.len()], 0.0, 0.0, vec![]);
        for clock in 0.. {
            chats.iter().enumerate().filter(|(_, c)| c.1 == clock).for_each(|(lane, _)| pace.iter_mut().for_each(|p| p.begins(lane, &[7])));
            let live: Vec<usize> = (0..chats.len()).filter(|&lane| chats[lane].1 <= clock && at[lane] < tokens).collect();
            if live.is_empty() && chats.iter().all(|c| c.1 <= clock) {
                break;
            }
            if live.is_empty() {
                continue;
            }
            let alone = live.len() == 1;
            LanePace::share(pace);
            let (of, step) = (usize::from(alone), if alone { ALONE[0] } else { SHARED[0] });
            let way = pace[of].way(live.iter().copied(), !alone, alone);
            if live.contains(&(chats.len() - 1)) {
                seen.push(way);
            }
            for &lane in &live {
                let got = if way == Way::Step { 1 } else { chats[lane].0[steps[lane] % chats[lane].0.len()] };
                (at[lane], steps[lane], plain) = (at[lane] + got, steps[lane] + usize::from(way != Way::Step), plain + step * got as f64 / live.len() as f64);
                if way != Way::Step {
                    pace[of].took(lane, (way == Way::Own).then_some(SHARED[1]), got);
                    pace[1 - of].took(lane, None, got);
                }
            }
            match way {
                Way::Step => (ms += step, pace[of].shared(step)).1,
                Way::Own => ms += SHARED[1] * live.len() as f64,
                Way::Round => (ms += ALONE[1], pace[of].round(ALONE[1])).1,
            }
        }
        (ms, plain, seen)
    }

    /// Rounds of four chats that start a few steps after each other, as those of several users do, leave a lone user
    /// behind them the first drafts: the first of each round runs alone for a moment and looks at its own there.
    #[test]
    fn a_lone_text_drafts_behind_rounds_of_chats_that_start_apart() {
        let drafts = poor(1 << 16);
        for (tokens, most) in [(96, 17.0), (32, 30.0)] {
            for apart in [0, 1, 2, 3, 5] {
                let (mut steps, mut longest, mut took, mut plain) = (0, 0, 0.0, 0.0);
                for seed in 0..60 {
                    let mut pace = LanePace::pair(4);
                    for i in 0..14 {
                        let at = (seed * 7919 + i * 509) % 60_000;
                        let of: Vec<(&[usize], usize)> = (0..4).map(|lane| (&drafts[at + lane * 61..][..401], lane * apart)).collect();
                        let (a, b, _) = chats_apart(&mut pace, &of, if i < 2 { 400 } else { tokens });
                        (took, plain) = (took + a, plain + b);
                    }
                    let n = chats_apart(&mut pace, &[(GOOD, 0)], 96).2.len();
                    (steps, longest) = (steps + n, n.max(longest));
                }
                let (mean, lost) = (steps as f64 / 60.0, took / plain - 1.0);
                eprintln!("4 chats of {tokens} tokens {apart} steps apart: a good text behind 12 rounds takes {mean:.1} steps, {longest} at most; they and two long rounds {:+.2} %", lost * 100.0);
                assert!(mean <= most && lost < 0.05, "{tokens} tokens, {apart} apart: {mean} steps, {lost}");
            }
        }
        // (and for long)
        for (tokens, apart) in [(96, 0), (96, 2), (96, 5), (32, 2), (32, 5), (400, 3)] {
            let (mut pace, mut took, mut plain) = (LanePace::pair(4), 0.0, 0.0);
            for i in 0..400 {
                let of: Vec<(&[usize], usize)> = (0..4).map(|lane| (&drafts[i * 509 % 60_000 + lane * 61..][..401], lane * apart)).collect();
                let (a, b, _) = chats_apart(&mut pace, &of, tokens);
                (took, plain) = if i > 3 { (took + a, plain + b) } else { (0.0, 0.0) };
            }
            let lost = took / plain - 1.0;
            eprintln!("4 chats of {tokens} tokens {apart} steps apart, for long: {:+.2} %", lost * 100.0);
            assert!(lost < 0.04, "{tokens} tokens, {apart} apart: {lost}");
        }
    }

    /// A text whose first five drafts are refused and whose later ones bring 24 tokens in 19 steps, alone on four
    /// lanes (the milliseconds of a step and what each way takes for a token are measured): behind requests whose
    /// drafts gain little it goes on drafting. (Behind nothing but very short ones, whose first steps have used up
    /// what such steps may lose, it may have to go without, and then loses little.)
    #[test]
    fn a_text_whose_first_five_drafts_are_refused_goes_on_drafting() {
        const STORY: &[usize] = &[1, 1, 1, 1, 1, 4, 5, 1, 2, 3, 1, 2, 4, 1, 1, 2, 3, 1, 2, 1, 3, 2, 1, 4];
        let (ms, drafts) = ([17.5, 0.0, 27.0], poor(1 << 14));
        for tokens in [48, 96, 300] {
            let (mut kept, mut share) = (0, 0.0);
            for before in 1..=60 {
                let mut pace = LanePace::new(4);
                (0..before).for_each(|i| drop(chats(&mut pace, ms, &[(&drafts[i * 61..][..401], 0)], tokens)));
                let (took, plain, ways) = chats(&mut pace, ms, &[(STORY, 0)], 48);
                (kept, share) = (kept + usize::from(ways.iter().all(|&w| w == Way::Round)), share + took / plain / 60.0);
            }
            eprintln!("story behind some of {tokens} tokens: {kept} of 60 draft to their end, {share:.2} of the time without drafts");
            let limit = if tokens == 48 { (0, 1.06) } else { (55, 0.8) };
            assert!(kept >= limit.0 && share <= limit.1, "behind {tokens} tokens: {kept}, {share}");
        }
    }

    /// Drafts that are always refused stop behind the first steps of their request, be it the first of its
    /// load or behind some whose drafts were good, and long texts lose next to nothing by them.
    #[test]
    fn drafts_that_never_pay_stop() {
        for (lanes, ms) in [(1, [5.94, 0.0, 11.05]), (1, [17.5, 0.0, 27.0]), (2, [6.95, 11.0, 0.0]), (4, [8.9, 11.0, 0.0])] {
            for good in [0, 10] {
                let mut pace = LanePace::new(lanes);
                (0..good).for_each(|_| drop(chats(&mut pace, ms, &vec![(GOOD, 0); lanes], 300)));
                let (took, plain, ways) = chats(&mut pace, ms, &vec![(&[1][..], 0); lanes], 2000);
                let first = ways.iter().skip_while(|&&w| w == Way::Step).take_while(|&&w| w != Way::Step).count();
                eprintln!("{lanes} lanes, {ms:?} ms, never pay behind {good} good: {first} drafted steps at first, {:+.2} %", (took / plain - 1.0) * 100.0);
                assert!(first <= 3 * LanePace::TRIAL as usize && took < 1.04 * plain, "{lanes} lanes behind {good}: {first}, {took} of {plain}");
            }
        }
    }

    /// Good drafts are left for three steps at a time to look at those without.
    #[test]
    fn a_trial_without_drafts_is_short() {
        let mut pace = LanePace::new(1);
        let (.., ways) = chats(&mut pace, [5.94, 0.0, 11.05], &[(GOOD, 0)], 30_000);
        let trials: Vec<usize> = ways[1..].chunk_by(|a, b| a == b).filter(|w| w[0] == Way::Step).map(<[Way]>::len).collect();
        assert!(trials.len() > 2 && trials.iter().all(|&n| n == LanePace::PLAIN as usize), "{trials:?}");
    }

    #[test]
    fn lanes_verify_together_while_that_takes_less_time_a_token() {
        let mut pace = LanePace::new(4);
        assert_eq!(pace.way(0..4, false, true), Way::Step);
        pace.shared(12.0);
        assert_eq!(pace.way(0..4, false, true), Way::Round, "not timed yet");
        for _ in 0..8 {
            assert_eq!(pace.way(0..4, true, true), Way::Own);
            pace.took(0, Some(11.0), 3);
        }
        assert_eq!(pace.way(0..4, true, true), Way::Round);
        // the steps of each way, and the share of their time the fastest way would not have needed
        let run = |pace: &mut LanePace, round: f64, tokens: usize, best: f64| {
            let (mut took, mut ms, mut made) = ([0; 3], 0.0, 0);
            for _ in 0..4000 {
                let way = pace.way(0..4, true, true);
                took[way as usize] += 1;
                let (time, n) = match way {
                    Way::Step => (12.0, 1),
                    Way::Own => (44.0, tokens),
                    Way::Round => (round, tokens),
                };
                (ms, made) = (ms + time, made + n);
                match way {
                    Way::Step => pace.shared(12.0),
                    Way::Own => (0..4).for_each(|lane| pace.took(lane, Some(11.0), tokens)),
                    Way::Round => {
                        pace.round(round);
                        (0..4).for_each(|lane| pace.took(lane, None, tokens));
                    }
                }
            }
            assert!(took.iter().all(|&n| n > 0), "a way never tried again: {took:?}");
            (took, 1.0 - made as f64 * best / ms)
        };
        // a token of every lane: 12 ms, 44 / 3, or 20 / 3
        let ([.., round], lost) = run(&mut pace, 20.0, 3, 20.0 / 3.0);
        assert!(round > 3600 && lost < 0.05, "{round} {lost}");
        // drafts that fail: 12 ms against 44 and 20
        let ([step, ..], lost) = run(&mut pace, 20.0, 1, 12.0);
        assert!(step > 3500 && lost < 0.06, "{step} {lost}");
        // a step together that is slower than its lanes one by one: 12 ms, 44 / 4, or 60 / 4
        let (took, lost) = run(&mut pace, 60.0, 4, 11.0);
        assert!(lost < 0.06, "{took:?} {lost}");
    }

    /// Lanes that draft write what a step of a row a lane writes, whatever their drafts, one or many
    /// at a time, up to a length, an end token or the end of the context.
    #[test]
    fn drafting_lanes_reply_as_lanes_without_drafts() {
        let prompts = || batch_of(&[(700, 1, 90), (40, 2, 300), (1300, 3, 1), (513, 4, 2), (4000, 5, 500), (90, 6, 64)]);
        let card = |lanes, drafts| MockCard { whole: true, drafts, ..MockCard::new(lanes, 4096, true) };
        let want = replies(&mut card(1, 0), prompts());
        assert!(want.iter().any(|r| r.1.len() == 97), "one reply ends with the context");
        for (lanes, drafts, together, mixed) in
            [(1, 7, 1, 0), (2, 1, 1, 0), (2, 3, 2, 0), (3, 7, 1, 0), (3, 3, 2, 0), (4, 3, 4, 0), (3, 3, 1, 1), (2, 7, 1, 4), (4, 3, 2, 3)]
        {
            let mut card = MockCard { together, mixed, ..card(lanes, drafts) };
            let mut got = replies(&mut card, prompts());
            got.sort();
            assert_eq!(got, want, "{lanes} lanes, {drafts} drafts, {together} together, a shared step after {mixed}");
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

    /// The same end ID in two requests sharing a step only stops the one that opted in.
    #[test]
    fn ignore_eos_is_per_lane_even_inside_a_verified_block() {
        let prompt = admit(0, 41, 2, 24).prompt;
        let want = alone(1, &prompt, 24);
        for end in [0, 2] {
            let stop = want[end];
            let first = want.iter().position(|&t| t == stop).unwrap();
            for drafts in [0, 3] {
                let mut card = MockCard { drafts, whole: true, together: 2, ..MockCard::new(2, 4096, true) };
                let mut lanes = LaneLoop::new(&card);
                lanes.eos_ids = vec![stop as u32];
                let mut long = ask(0, &prompt, 24, false);
                long.params.stop_on_eos = false;
                let short = ask(1, &prompt, 24, false);
                let mut reports = lanes.step(&mut card, vec![long, short], &[], Default::default()).unwrap().dones;
                for _ in 0..64 {
                    if reports.len() == 2 {
                        break;
                    }
                    reports.extend(lanes.step(&mut card, vec![], &[], Default::default()).unwrap().dones);
                }
                reports.sort_by_key(|r| r.0);
                let [(0, a), (1, b)] = &reports[..] else { panic!("two completed lanes") };
                assert_eq!(a.generated_tokens, want);
                assert_eq!(b.generated_tokens, want[..=first]);
                assert!(!a.stopped_by_eos && b.stopped_by_eos);
                assert_eq!(a.draft_accepted > 0, drafts > 0);
            }
        }
    }

    /// A step's drafts are shown once to a request that asks: when the engine says so, or else behind the
    /// step. An engine that has none yet keeps the loop from showing what the step read instead.
    #[test]
    fn a_request_that_asks_is_shown_the_drafts_of_a_step_once() {
        let asking = GenParams { ghost: Some(crate::ghost::GhostTap::new(|_| ())), ..Default::default() };
        let quiet = GenParams::default();
        let mut shown = Vec::new();
        let mut show = |lane: usize, drafts: &[i32]| {
            shown.push((lane, drafts.to_vec()));
            Ok(())
        };
        let previews = Previews::to(&mut show);
        let say = |lane, params, input: &[i32]| Ask { lane, last: 5, pos: 9, left: 9, params, previews: &previews }.preview(input).unwrap();
        say(0, &asking, &[5, 6, 7]);
        say(2, &asking, &[]);
        for (lane, params) in [(0, &asking), (1, &quiet), (2, &asking), (63, &asking)] {
            say(lane, params, &[5, 8]);
        }
        say(4, &asking, &[5]);
        assert_eq!(shown, [(0, vec![6, 7]), (63, vec![8])]);
    }

    /// The parent has the drafts of every step of a lane that asked before the step's result, and they are
    /// those the step verified.
    #[test]
    fn a_lane_that_asks_sends_its_parent_the_drafts_of_every_step() {
        use crate::engine::{direct_batch_pick::LANE_DRAFTS, direct_wire::Link};
        let (parent, child) = std::os::unix::net::UnixStream::pair().unwrap();
        let (mut parent, mut child) = (Link::new(parent).unwrap(), Link::new(child).unwrap());
        let mut card = MockCard { whole: true, drafts: 3, together: 2, ..MockCard::new(2, 4096, true) };
        let mut lanes = LaneLoop::new(&card);
        let mut asking = admit(1, 40, 2, 60);
        asking.params.ghost = Some(crate::ghost::GhostTap::new(|_| ()));
        lanes.step(&mut card, vec![admit(0, 40, 2, 60), asking], &[], Default::default()).unwrap();
        let (mut done, mut right) = (false, 0);
        while !done {
            let r = lanes.step(&mut card, vec![], &[], HostRows { link: Some(&mut child), ..HostRows::default() }).unwrap();
            let tokens: Vec<i32> = r.tokens.iter().filter(|t| t.0 == 1).map(|t| t.1).collect();
            if let Some(&(_, n)) = r.drafted.iter().find(|&&(lane, n)| lane == 1 && n > 0) {
                assert_eq!((parent.code().unwrap(), parent.recv_u64().unwrap()), (LANE_DRAFTS, 1));
                let drafts = parent.recv_drafts().unwrap();
                assert_eq!(drafts.len() as u64, n);
                assert_eq!(drafts[..tokens.len() - 1], tokens[..tokens.len() - 1]);
                right += tokens.len() - 1;
            }
            done = r.dones.iter().any(|d| d.0 == 1);
        }
        assert!(right > 0);
        child.tag(77).and_then(|()| child.flush()).unwrap();
        assert_eq!(parent.code().unwrap(), 77, "nothing of the lane that did not ask");
    }

    fn ask(lane: usize, prompt: &[i32], max_new: u64, cache_prompt: bool) -> BatchLaneAdmit {
        BatchLaneAdmit { lane, prompt: prompt.to_vec(), params: GenParams { max_new, stop_on_eos: true, cache_prompt, ..Default::default() } }
    }

    /// Lanes whose engine lists the best scores of their rows reply as lanes that read whole rows.
    #[test]
    fn lanes_take_the_tokens_of_whole_rows_from_lists() {
        // greedy, two samplers a list serves, and one whose top-k is wider than a list
        let settings = [(0.0, 0), (1.0, 64), (0.8, 20), (1.0, 300)];
        let run = |lists| {
            let mut card = MockCard { scores: 3_000, varied: true, lists, ..MockCard::new(settings.len(), 4096, false) };
            let mut lanes = LaneLoop::new(&card);
            let asks = settings.iter().enumerate().map(|(lane, &(temperature, top_k))| {
                let mut ask = admit(lane, 5 + lane, lane as u32, 60);
                ask.params = GenParams { temperature, top_k, top_p: 0.95, seed: 7, stop_on_eos: false, ..ask.params };
                ask
            });
            let first = lanes.step(&mut card, asks.collect(), &[], Default::default()).unwrap();
            assert!(first.dones.is_empty());
            let mut ended = ends(&mut lanes, &mut card, settings.len());
            ended.sort_by_key(|e| e.0);
            ended.into_iter().map(|(_, r)| (r.generated_tokens, r.shortlist_rows, r.full_rows)).collect::<Vec<_>>()
        };
        let (whole, listed) = (run(false), run(true));
        for (lane, (a, b)) in whole.iter().zip(&listed).enumerate() {
            assert_eq!((a.0.len(), &a.0), (60, &b.0), "lane {lane}");
            assert_eq!((a.1, a.2), (0, if lane == 0 { 0 } else { 60 }), "lane {lane}");
            assert_eq!(b.1 + b.2, 60, "lane {lane}");
        }
        assert!(listed[..3].iter().all(|r| r.1 > 30) && listed[0].2 > 0, "{listed:?}");
        assert_eq!(listed[3].1, 0);
    }

    /// A follow-up reads only what is new, in its own lane or another one, and replies as a request
    /// that reads everything.
    #[test]
    fn a_follow_up_goes_on_from_the_rows_a_lane_keeps() {
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(3, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        let cold = |prompt: &[i32], n| alone(1, prompt, n);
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

    /// Every tile of a prompt tells the rows its lane has and how many of them an earlier request left,
    /// also beside a lane that writes: they only rise, to the last row a tile reads.
    #[test]
    fn a_step_tells_how_far_a_prompt_is_read() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        for whole in [true, false] {
            let mut card = MockCard { kept: 3, whole, ..MockCard::new(2, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            lanes.step(&mut card, vec![ask(1, &ids(40, 9), 30_000, true)], &[], Default::default()).unwrap();
            let first = ids(20_000, 1);
            let second = [&first[..], &ids(3_000, 2)].concat();
            for (prompt, reused) in [(&first, 0), (&second, 39 * 512)] {
                let (mut read, mut admits) = (vec![], vec![ask(0, prompt, 3, true)]);
                let done = loop {
                    let r = lanes.step(&mut card, std::mem::take(&mut admits), &[], Default::default()).unwrap();
                    read.extend(r.read.filter(|r| r.0 == 0).map(|r| r.1));
                    if let Some((_, done)) = r.dones.into_iter().find(|d| d.0 == 0) {
                        break done;
                    }
                };
                assert_eq!(done.reused_tokens, reused);
                assert!(read.len() > 1 && read.iter().all(|r| r[1] == reused && r[0] > reused), "{read:?}");
                assert!(read.is_sorted_by(|a, b| a[0] < b[0]), "{read:?}");
                assert_eq!(read.last().unwrap()[0], card.tiled_rows(prompt.len()) as u64);
            }
        }
    }

    /// A request that ends before its prompt begins reports no reuse, and one that a step reads reports
    /// its own: neither shows the numbers of its lane's request before it.
    #[test]
    fn a_request_that_never_began_reports_no_reuse() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 40_960, true) };
        let hosts = card.hosts(4 << 30);
        card.pace = Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        let own = |lanes: &LaneLoop| {
            let s = lanes.prefix_stats_of(1).unwrap();
            [s.last_prompt_rows, s.last_reused_rows, s.last_lcp, s.host.unwrap().get().1.last.restore_rows]
        };
        let (chat, other) = (ids(9_000, 1), ids(12_000, 2));
        for never_began in [true, false] {
            // The lane's request before it: a chat that comes back from host memory.
            for prompt in [&chat, &other, &chat] {
                lanes.step(&mut card, vec![ask(1, prompt, 2, true)], &[], Default::default()).unwrap();
                finish(&mut lanes, &mut card, 1);
                lanes.idle(&mut card, &mut || false).unwrap();
            }
            assert!(own(&lanes).iter().all(|&n| n > 0), "{:?}", own(&lanes));
            if never_began {
                // (lane 0 has fewer tiles to read, so the first turn)
                lanes.step(&mut card, vec![ask(0, &ids(3_000, 3), 2, true), ask(1, &ids(12_000, 4), 2, true)], &[], Default::default()).unwrap();
                let ended = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
                assert!(ended.dones.iter().any(|d| d.0 == 1 && d.1.stopped_by_cancel));
                assert_eq!(own(&lanes), [0; 4]);
                finish(&mut lanes, &mut card, 0);
            } else {
                let ended = lanes.step(&mut card, vec![ask(1, &chat[..1], 1, true)], &[], Default::default()).unwrap();
                assert!(ended.dones.iter().any(|d| d.0 == 1 && d.1.generated_tokens.len() == 1));
                assert_eq!(own(&lanes), [1, 0, 1, 0]);
            }
        }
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
        let cold = |prompt: &[i32], n| alone(1, prompt, n);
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
        let cold = |prompt: &[i32]| alone(1, prompt, 3);
        // (the two chats start with the same rows: none, or up to the last ones of a tile)
        for (shared, drafts, slices) in [(0, 0, 1), (0, 0, 4), (4_000, 0, 1), (4_094, 7, 1), (0, 7, 2)] {
            let start = ids(shared, 9);
            let (gone, held) = ([&start[..], &ids(9_500, 2)].concat(), [&start[..], &ids(9_000, 1)].concat());
            let mut card = MockCard { kept: 3, whole: true, drafts, together: 2 * usize::from(drafts > 0), ..MockCard::new(2, 40_960, true) };
            let hosts = card.hosts(1 << 30);
            card.pace = Duration::from_millis(2);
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

    /// `prompt` with images at these rows, each with a value of its own.
    fn pictured(mut prompt: Vec<i32>, images: &[(usize, usize)], salt: u32) -> Vec<i32> {
        for (value, &(first, n)) in (IMAGE + 100 * salt..).zip(images) {
            prompt[first..first + n].fill(value as i32);
        }
        prompt
    }

    /// The state of a kept position inside an image is the one in front of the image: a follow-up reads
    /// the whole of it again, in its own lane and in another one.
    #[test]
    fn a_follow_up_goes_on_in_front_of_an_image_around_a_kept_position() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let cold = |prompt: &[i32]| alone(2, prompt, 3);
        // (around the last position, up to it, from it on, and one image behind another)
        for (images, row) in [
            (&[(1000, 100), (2000, 300), (3060, 200)][..], 3060),
            (&[(100, 512), (2972, 100)], 3072),
            (&[(3072, 400)], 3072),
            (&[(2500, 500), (3000, 512)], 3000),
        ] {
            let mut card = MockCard { kept: 2, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
            let mut lanes = LaneLoop::new(&card);
            let first = pictured(ids(4_000, 1), images, 1);
            lanes.step(&mut card, vec![ask(0, &first, 3, true)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, 0);
            assert_eq!((reply.reused_tokens, reply.generated_tokens), (0, cold(&first)), "{images:?}");
            for lane in [0, 1] {
                let next = [&first[..], &ids(300, 2 + lane as u32)].concat();
                lanes.step(&mut card, vec![ask(lane, &next, 3, true)], &[], Default::default()).unwrap();
                let reply = finish(&mut lanes, &mut card, lane);
                assert_eq!((reply.reused_tokens, reply.generated_tokens), (row, cold(&next)), "{images:?} in lane {lane}");
            }
        }
    }

    /// A prompt that is cancelled in front of an image has not read the rows up to the position whose
    /// state it has just kept, and nothing says it has: not its lane, and not host memory.
    #[test]
    fn a_prompt_cancelled_in_front_of_an_image_leaves_the_rows_it_read_alone() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let mut card = MockCard { kept: 2, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
        let hosts = card.hosts(1 << 30);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        // (it keeps rows 1024 and 2048)
        let prompt = pictured(ids(2_600, 1), &[(1000, 100)], 1);
        lanes.step(&mut card, vec![ask(0, &prompt, 3, true)], &[], Default::default()).unwrap();
        while card.tiles_of[0] < 2 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
        assert!(r.dones[0].1.stopped_by_cancel && card.tiles_of[0] == 2, "it stops at row 1000");
        let mut turn = |prompt: &[i32]| {
            lanes.idle(&mut card, &mut || false).unwrap();
            lanes.step(&mut card, vec![ask(0, prompt, 3, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 0)
        };
        turn(&prompt);
        // (two others in between: the lane has lost it, and host memory has it)
        turn(&ids(9_000, 2));
        turn(&ids(9_000, 3));
        let next = [&prompt[..], &ids(300, 4)].concat();
        let reply = turn(&next);
        assert_eq!((reply.reused_tokens, reply.generated_tokens), (2048, alone(2, &next, 3)));
        assert!(lanes.prefix_stats().unwrap().host.unwrap().get().0.restores > 0);
    }

    /// Chats with images, more than there are lanes: turns, cancels and shorter prompts in any order, with
    /// host memory and places on the card behind the lanes, and each replies as one that reads everything.
    #[test]
    fn chats_with_images_no_tile_ends_inside_reply_as_cold_ones() {
        const LANES: usize = 2;
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let cold = |prompt: &[i32], n| alone(2, prompt, n);
        for (host, shelves) in [(false, 0), (true, 0), (true, 2)] {
            let mut card = MockCard { kept: 2, apart: 2, whole: true, shelves: (shelves, 32_768), ..MockCard::new(LANES, 40_960, true) };
            let hosts = if host { card.hosts(1 << 30) } else { None };
            let mut lanes = LaneLoop::new(&card).with_host(hosts);
            lanes.slice = 4 * 512 * 4;
            let mut dice = 5u64;
            let mut roll = |n: u64| {
                dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (dice >> 33) % n
            };
            let mut chats: Vec<Vec<i32>> = vec![Vec::new(); 4];
            let mut running: Vec<Option<(usize, Vec<i32>, u64)>> = vec![None; LANES];
            let (mut finished, mut reused, mut salt) = (0, 0, 10);
            while finished < 60 {
                let (mut admits, mut cancels) = (Vec::new(), Vec::new());
                for lane in 0..LANES {
                    match &running[lane] {
                        None if roll(4) == 0 => {
                            let c = roll(4) as usize;
                            if running.iter().flatten().any(|r| r.0 == c) {
                                continue;
                            }
                            let mut prompt = chats[c].clone();
                            if roll(4) == 0 {
                                prompt.truncate(prompt.len().saturating_sub(roll(3_000) as usize));
                            }
                            for _ in 0..1 + roll(6) {
                                salt += 1;
                                let (text, image) = (1 + roll(700) as usize, roll(513) as usize);
                                prompt.extend(pictured(ids(text + image, salt), &[(text, image)], salt));
                            }
                            prompt.extend(ids(1 + roll(40) as usize, salt));
                            if prompt.len() > 30_000 {
                                chats[c].clear();
                                continue;
                            }
                            admits.push(ask(lane, &prompt, 1 + roll(9), roll(12) > 0));
                            running[lane] = Some((c, prompt, admits.last().unwrap().params.max_new));
                        }
                        Some(_) if roll(30) == 0 => cancels.push(lane),
                        _ => {}
                    }
                }
                for (lane, reply) in lanes.step(&mut card, admits, &cancels, Default::default()).unwrap().dones {
                    let (c, prompt, n) = running[lane].take().unwrap();
                    if !reply.stopped_by_cancel {
                        assert_eq!(reply.generated_tokens, cold(&prompt, n), "after {finished} replies (host memory: {host}, {shelves} places)");
                        chats[c] = prompt;
                        finished += 1;
                        reused += u64::from(reply.reused_tokens > 0);
                    }
                }
                if host && running.iter().all(Option::is_none) {
                    let mut polls = roll(400);
                    lanes.idle(&mut card, &mut || { polls = polls.saturating_sub(1); polls == 0 }).unwrap();
                }
            }
            assert!(reused > 12, "of 60 {reused} went on (host memory: {host}, {shelves} places)");
        }
    }

    /// More chats than lanes stay on the card, whatever lane their next turn runs in, and reply as one
    /// that reads everything: turns, cancels and other lengths in any order, with and without host memory.
    #[test]
    fn parked_chats_come_back_from_the_shelves() {
        const LANES: usize = 2;
        const CHATS: usize = 4;
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let cold = |prompt: &[i32], n| alone(1, prompt, n);
        for host in [false, true] {
            let mut card = MockCard { kept: 2, whole: true, shelves: (3, 32_768), ..MockCard::new(LANES, 40_960, true) };
            let hosts = if host { card.hosts(1 << 30) } else { None };
            card.pace = Duration::from_millis(2);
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
            // (a third of the turns take back rows, some of them in front of the one position a shelf has, and
            // no turn goes on from what one in twelve read without allowing it)
            assert!(came_back > 15 && reused > 25, "of 80 {reused} went on, {came_back} from a shelf (host memory: {host})");
        }
    }

    /// Turns of several chats in one order, each once as they are and once with every next turn read ahead,
    /// to its end or until a request comes: the replies are those of a lone cold request both times. A read
    /// leaves every other chat the rows it had to go on from, and its own no fewer; and where no chat is
    /// edited (one that went on from more rows has more to lose then) no turn goes on from fewer. A turn that
    /// may not go on from rows read ahead, as one that is steered now, goes on from nothing no request brought.
    #[test]
    fn a_turn_read_ahead_changes_no_reply_and_costs_no_chat_its_rows() {
        const LANES: usize = 2;
        const CHATS: usize = 5;
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let turns = |seed: u64, read_ahead: bool, edited: bool, steered: bool, host: bool, shelves| {
            let mut card = MockCard { kept: 3, whole: true, shelves, ..MockCard::new(LANES, 40_960, true) };
            let hosts = if host { card.hosts(1 << 30) } else { None };
            card.pace = Duration::from_millis(2);
            let mut lanes = LaneLoop::new(&card).with_host(hosts);
            let mut dice = seed;
            let mut roll = |n: u64| {
                dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (dice >> 33) % n
            };
            let mut openings: Vec<Vec<i32>> = (0..CHATS).map(|c| ids(3_000 + 1_300 * c, c as u32 + 1)).collect();
            let (mut said, mut blocks): (Vec<(u64, Vec<i32>, Vec<i32>)>, _) = (Vec::new(), 0);
            for turn in 0..70u32 {
                let [c, lane] = [CHATS, LANES].map(|n| roll(n as u64) as usize);
                let [edits, back, more, n, reply, stop, saves] = [8, 3_000, 400, 6, 1_500, 12, 3].map(&mut roll);
                let mut prompt = openings[c].clone();
                if edited && edits == 0 {
                    prompt.truncate(prompt.len().saturating_sub(back as usize).max(1));
                }
                prompt.extend(ids(20 + more as usize, 100 + turn));
                // (a short one may end in the call that brings it)
                let mut a = ask(lane, &prompt, 1 + n, true);
                a.params.asked_only = steered && more % 4 == 0;
                let asked_only = a.params.asked_only;
                let ended = lanes.step(&mut card, vec![a], &[], Default::default()).unwrap().dones.pop();
                let got = ended.map_or_else(|| finish(&mut lanes, &mut card, lane), |d| d.1);
                if asked_only {
                    let brought = said.iter().map(|(_, _, p)| p.iter().zip(&prompt).take_while(|(a, b)| a == b).count() as u64).max();
                    assert!(got.reused_tokens <= brought.unwrap_or(0), "turn {turn}: {} rows, and requests brought {brought:?}", got.reused_tokens);
                }
                said.push((got.reused_tokens, got.generated_tokens.clone(), prompt.clone()));
                // (once for each lane, so that nothing is left to save)
                for _ in 0..if saves > 0 { LANES } else { 0 } {
                    lanes.idle(&mut card, &mut || false).unwrap();
                }
                // (the template sends the end of the prompt back in another form)
                prompt.truncate(prompt.len() - 7);
                prompt.extend(ids(60 + reply as usize, 300 + turn));
                prompt.truncate(30_000);
                if read_ahead {
                    let facts = |lanes: &LaneLoop| {
                        let s = lanes.prefix_stats().unwrap();
                        (s.requests, s.hits, s.host.map(|h| { let c = h.get().0; (c.entries, c.held_bytes, c.saves, c.restores, c.evictions) }))
                    };
                    openings[c] = prompt.clone();
                    // (rows each chat's next turn has in either lane)
                    let offers = |lanes: &LaneLoop| {
                        let reuse = lanes.tiles.as_ref().unwrap().reuse.as_ref().unwrap();
                        openings.iter().map(|o| [0, 1].map(|lane| reuse.expected(lane, o, &[], true))).collect::<Vec<_>>()
                    };
                    let (before, had) = (facts(&lanes), offers(&lanes));
                    let mut a = ask(lane, &prompt, 1, true);
                    a.params.read_ahead = true;
                    let (mut admits, mut at) = (vec![a], 0);
                    for step in 0.. {
                        let cancels = [lane];
                        let r = lanes.step(&mut card, std::mem::take(&mut admits), if step == stop { &cancels } else { &[] }, Default::default()).unwrap();
                        if let Some((_, [rows, reused])) = r.read {
                            assert!(rows - at.max(reused) <= 512, "a block of {} rows", rows - at.max(reused));
                            (at, blocks) = (rows, blocks + 1);
                        }
                        if !r.dones.is_empty() {
                            break;
                        }
                    }
                    if saves > 1 {
                        lanes.idle(&mut card, &mut || false).unwrap();
                    }
                    // (more, where a save of another chat came to its end meanwhile)
                    for (chat, (has, had)) in offers(&lanes).into_iter().zip(had).enumerate() {
                        assert!(has[0] >= had[0] && has[1] >= had[1] && (has == had || host || chat == c), "turn {turn}: chat {chat} has {has:?} rows, not {had:?}, behind a read for {c}");
                    }
                    if saves > 0 {
                        assert_eq!(facts(&lanes), before, "turn {turn}");
                    }
                }
                openings[c] = prompt;
            }
            (said, blocks)
        };
        // (the last two orders once lost a chat to the shelf an old turn of another one took)
        for (seed, i) in (0..8).map(|i| (5, i)).chain([(11, 2), (13, 2), (5, 8), (7, 11), (9, 15)]) {
            let (host, shelves, edited, steered) = (i & 1 > 0, if i & 2 > 0 { (2, 32_768) } else { (0, 0) }, i & 4 > 0, i & 8 > 0);
            let ((plain, _), (ahead, blocks)) = (turns(seed, false, edited, steered, host, shelves), turns(seed, true, edited, steered, host, shelves));
            let mut more = 0;
            for (i, (p, a)) in plain.iter().zip(&ahead).enumerate() {
                assert!(p.2 == a.2 && p.1 == a.1 && p.1 == alone(1, &p.2, p.1.len() as u64), "turn {i}");
                assert!(a.0 >= p.0 || edited || steered, "seed {seed}, turn {i}: {} rows instead of {} (host memory: {host}, {shelves:?})", a.0, p.0);
                more += a.0.saturating_sub(p.0);
            }
            assert!(blocks > 60 && more > 8_000, "{blocks} blocks read ahead, {more} rows more to go on from");
        }
    }

    /// A request waits only for what it writes over of the chat its lane held: the first chunk of rows. One
    /// position the chat can do without makes room for the request's own. The rest is saved behind its first token, between the steps of the lanes, and the chat
    /// comes back whole, with a step of the others between two slices.
    #[test]
    fn a_request_waits_only_for_what_it_writes_over() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 40_960, true) };
        let hosts = card.hosts(1 << 30);
        card.pace = Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);
        lanes.slice = 4 * 512 * 4;
        let (chat, other) = (ids(20_000, 1), ids(900, 2));
        for turn in [&chat[..], &[&chat[..], &ids(300, 4)].concat()] {
            lanes.step(&mut card, vec![ask(1, turn, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1);
        }
        lanes.step(&mut card, vec![ask(0, &ids(700, 3), 30_000, true)], &[], Default::default()).unwrap();
        while lanes.slots[0].is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let stats = |lanes: &LaneLoop| lanes.prefix_stats().unwrap().host.unwrap().get().0;
        assert_eq!(stats(&lanes).saves, 0);
        card.copied_out = 0;
        // (nothing of the rest is due yet)
        lanes.share.took(Duration::from_secs(1_000));
        lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
        assert!(lanes.waiting.is_empty());
        while lanes.slots[1].is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let (chunk, state) = (4 * CHUNK as u64, 4 * (1 + card.max_ctx as u64));
        assert_eq!((stats(&lanes).saves, stats(&lanes).dropped_states, card.copied_out), (0, 1, chunk), "before the first token");
        assert_eq!(finish(&mut lanes, &mut card, 1).generated_tokens, alone(1, &other, 2));
        lanes.share = Share::default();
        let settle = |lanes: &mut LaneLoop, card: &mut MockCard| {
            while lanes.tiles.as_ref().unwrap().reuse.as_ref().unwrap().has_behind() {
                lanes.step(card, vec![], &[], Default::default()).unwrap();
            }
        };
        settle(&mut lanes, &mut card);
        assert_eq!((stats(&lanes).saves, card.copied_out), (1, 39 * 512 * 4 + 2 * state), "each byte once");
        assert!(lanes.slots[0].is_some());
        // It comes back in slices: 39 tiles, then the state, then its first tile.
        let turn = [&chat[..], &ids(300, 4)].concat();
        let (before, mut calls) = (lanes.steps, 1);
        lanes.step(&mut card, vec![ask(1, &turn, 4, true)], &[], Default::default()).unwrap();
        while !lanes.waiting.is_empty() {
            assert_eq!(lanes.steps, before + calls);
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            calls += 1;
        }
        assert!((10..=15).contains(&calls), "{calls}");
        let reply = finish(&mut lanes, &mut card, 1);
        assert_eq!((reply.reused_tokens, stats(&lanes).restores), (39 * 512, 1));
        assert_eq!(reply.generated_tokens, alone(1, &turn, 4));
        // (`other`, read once, was saved too: copies are quick here)
        settle(&mut lanes, &mut card);
        lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
        let reply = finish(&mut lanes, &mut card, 1);
        assert_eq!((reply.reused_tokens, stats(&lanes).restores), (512, 2));
        assert_eq!(reply.generated_tokens, alone(1, &other, 2));
        // A request that goes on from what its lane holds waits for nothing.
        let read = card.copied_out;
        lanes.step(&mut card, vec![ask(1, &[&other[..], &ids(50, 5)].concat(), 2, true)], &[], Default::default()).unwrap();
        assert!(lanes.waiting.is_empty() && lanes.slots[0].is_some() && card.copied_out >= read);
    }

    /// While the rest of a chat is on its way to host memory, its own next turn, another request in the
    /// same lane, a cancel, or a failed copy leaves all of it there or a part that counts for no more than
    /// it is: whatever comes back replies as one that reads everything.
    #[test]
    fn a_chat_on_its_way_to_host_memory_is_whole_or_counts_for_what_it_is() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let (chat, other, third) = (ids(30_000, 1), ids(3_000, 2), ids(2_000, 6));
        let turn = [&chat[..], &ids(300, 4)].concat();
        for case in ["its next turn", "in the other lane", "another request", "a cancel", "idle", "a failed copy"] {
            let mut card = MockCard { kept: 3, whole: true, ..MockCard::new(2, 40_960, true) };
            let hosts = card.hosts(1 << 30);
            card.pace = Duration::from_millis(2);
            let mut lanes = LaneLoop::new(&card).with_host(hosts);
            lanes.step(&mut card, vec![ask(1, &chat, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1);
            lanes.step(&mut card, vec![ask(1, &other, 30_000, true)], &[], Default::default()).unwrap();
            let behind = |lanes: &LaneLoop| lanes.tiles.as_ref().unwrap().reuse.as_ref().unwrap().has_behind();
            assert!(behind(&lanes), "{case}");
            let stop = |lanes: &mut LaneLoop, card: &mut MockCard| lanes.step(card, vec![], &[1], Default::default()).unwrap();
            let (mut lane, mut whole) = (1, true);
            match case {
                "in the other lane" => lane = 0,
                "another request" => {
                    stop(&mut lanes, &mut card);
                    lanes.step(&mut card, vec![ask(1, &third, 2, true)], &[], Default::default()).unwrap();
                    finish(&mut lanes, &mut card, 1);
                }
                "idle" => {
                    stop(&mut lanes, &mut card);
                    lanes.idle(&mut card, &mut || false).unwrap();
                    assert!(!behind(&lanes));
                }
                "a failed copy" => {
                    card.copies_left = Some(1);
                    let failed = (0..5_000).any(|_| lanes.step(&mut card, vec![], &[], Default::default()).is_err());
                    assert!(failed && !behind(&lanes));
                    card.copies_left = None;
                    whole = false;
                    // (the session ends with it; host memory is the next one's)
                    let store = lanes.prefix_stats().unwrap().host.unwrap();
                    assert_eq!(store.get().0.saves, 0);
                    continue;
                }
                _ => drop(stop(&mut lanes, &mut card)),
            }
            lanes.step(&mut card, vec![ask(lane, &turn, 3, true)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, lane);
            assert_eq!((reply.reused_tokens == 58 * 512, whole), (true, true), "{case}: {}", reply.reused_tokens);
            assert_eq!(reply.generated_tokens, alone(1, &turn, 3), "{case}");
        }
    }

    /// Chats in more number than lanes, turns, cancels and other lengths in any order, with room in host
    /// memory for all of them or for one or two: every reply is that of a card that reads everything.
    #[test]
    fn replies_stay_the_same_whatever_is_saved_behind_them() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        for (n_lanes, room, slots) in [(2, 1 << 30, 3), (2, 900 << 10, 2), (2, 400 << 10, 1), (1, 1 << 30, 3), (1, 900 << 10, 2)] {
            let mut card = MockCard { kept: slots, whole: true, ..MockCard::new(n_lanes, 40_960, true) };
            let hosts = card.hosts(room);
            card.pace = Duration::from_millis(2);
            let mut lanes = LaneLoop::new(&card).with_host(hosts);
            lanes.slice = 4 * 512 * 4;
            let mut chats: Vec<Vec<i32>> = (0..4).map(|c| ids(6_000 + 5_700 * c, c as u32 + 1)).collect();
            let mut dice = 11u64;
            let mut roll = |n: u64| {
                dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (dice >> 33) % n
            };
            let mut running: Vec<Option<(usize, Vec<i32>, u64)>> = vec![None; n_lanes];
            let (mut finished, mut reused) = (0, 0);
            while finished < 60 {
                let (mut admits, mut cancels) = (Vec::new(), Vec::new());
                if running.iter().all(Option::is_none) && roll(2) == 0 {
                    // (a request comes at any time of the copy)
                    let mut polls = roll(12);
                    lanes.idle(&mut card, &mut || { polls = polls.saturating_sub(1); polls == 0 }).unwrap();
                }
                for lane in 0..n_lanes {
                    match &running[lane] {
                        None if roll(4) == 0 => {
                            let c = roll(4) as usize;
                            if running.iter().flatten().any(|r| r.0 == c) {
                                continue;
                            }
                            let mut prompt = chats[c].clone();
                            if roll(3) == 0 {
                                prompt.truncate(prompt.len().saturating_sub(roll(3_000) as usize).max(1));
                            }
                            prompt.extend(ids(150, 100 + finished as u32));
                            prompt.truncate(36_000);
                            admits.push(ask(lane, &prompt, 1 + roll(40), roll(12) > 0));
                            running[lane] = Some((c, prompt, admits.last().unwrap().params.max_new));
                        }
                        Some(_) if roll(50) == 0 => cancels.push(lane),
                        _ => {}
                    }
                }
                for (lane, reply) in lanes.step(&mut card, admits, &cancels, Default::default()).unwrap().dones {
                    let (c, prompt, n) = running[lane].take().unwrap();
                    if !reply.stopped_by_cancel {
                        assert_eq!(reply.generated_tokens, alone(1, &prompt, n), "{n_lanes} lanes, {room} bytes, after {finished} replies");
                        chats[c] = prompt;
                        finished += 1;
                        reused += u64::from(reply.reused_tokens > 0);
                    }
                }
            }
            let host = lanes.prefix_stats().unwrap().host.unwrap().get().0;
            eprintln!("{n_lanes} lanes, {room} bytes: {reused} of {finished} reused, {} saves, {} restores", host.saves, host.restores);
            assert!(room < 1 << 30 || (reused > 25 && host.restores > 10), "{reused} {}", host.restores);
        }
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
        on_disk_with(lanes, dir, None)
    }

    /// [`on_disk`] of lanes that draft with `drafter`, whose state is the second part of a kept position.
    fn on_disk_with(lanes: usize, dir: &std::path::Path, drafter: Option<&str>) -> (MockCard, LaneLoop) {
        use crate::{engine::direct_files::Contents, prompt_store::{of_test, SaveAt}};
        // (a card that reads far slower than any drive gives)
        let mut card = MockCard { kept: 3, whole: true, pace: Duration::from_secs(10), ..MockCard::new(lanes, 40_960, true) };
        let hosts = card.hosts(1 << 30);
        let (cfg, store) = of_test(dir, Some(SaveAt::Last));
        let (lane, slot) = (4 * card.max_ctx as u64, 4 * (1 + card.max_ctx as u64));
        let all = Arena::hbm(BASE, lane + slot).unwrap().backing();
        let mut state = in_two(all.subspan(lane, slot).unwrap()).to_vec();
        let own = state.split_off(if drafter.is_some() { 1 } else { 2 });
        let store = store.with_drafter(drafter.unwrap_or_default().into());
        let contents = Contents {
            rows: vec![SavedRows { caches: vec![all.subspan(0, lane).unwrap()], chunk_rows: 4096, heads: 1, row_bytes: 4, block: 128 }],
            group: 256,
            state,
            drafter: own,
        };
        let files = Files::open(Some(&cfg), hosts.as_deref(), || Ok(contents), 512, |_, _| Ok(vec![store])).unwrap();
        let lanes = LaneLoop::new(&card).with_host(hosts).with_files(files);
        (card, lanes)
    }

    /// A prompt sent with `cache_prompt: false` leaves nothing in host memory and no file, with one lane
    /// and with several. Once a request with the same prompt allows its reuse, it is saved.
    #[test]
    fn a_prompt_that_allows_no_reuse_leaves_nothing_in_host_memory_or_on_disk() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        for n in [1, 3] {
            let dir = std::env::temp_dir().join(format!("gaudium-lane-private-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let files = || std::fs::read_dir(&dir).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "prompt")).count() as u64;
            let (mut card, mut lanes) = on_disk(n, &dir);
            // What is left behind the reply, once `want` files are there: files, prompts and rows.
            let mut run = |lane: usize, prompt: &[i32], cache_prompt, want: u64| {
                lanes.step(&mut card, vec![ask(lane % n, prompt, 2, cache_prompt)], &[], Default::default()).unwrap();
                let reply = finish(&mut lanes, &mut card, lane % n);
                assert_eq!(reply.generated_tokens, alone(1, prompt, 2), "{n} lanes");
                lanes.idle(&mut card, &mut || false).unwrap();
                let began = Instant::now();
                while files() < want && began.elapsed() < PATIENCE || files() == want && began.elapsed() < Duration::from_millis(100) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                let host = lanes.prefix_stats().unwrap().host.unwrap().get().0;
                (files(), host.entries, host.held_rows, reply.reused_tokens)
            };
            let (secret, chat) = (ids(9_000, 1), ids(12_345, 2));
            assert_eq!(run(0, &secret, false, 0), (0, 0, 0, 0), "{n} lanes");
            assert_eq!(run(1, &secret, false, 0), (0, 0, 0, 0), "{n} lanes");
            let one = run(2, &chat, true, 1);
            assert_eq!((one.0, one.1, one.3), (1, 1, 0), "{n} lanes");
            // the chat goes on without reuse: nothing more of it is kept, and nothing less
            assert_eq!(run(2, &[&chat[..], &ids(3_000, 3)].concat(), false, 1), one, "{n} lanes");
            let next = run(2, &[&chat[..], &ids(300, 4)].concat(), true, 1);
            assert_eq!((next.0, next.1, next.3 > 12_000), (1, 1, true), "{n} lanes");
            let two = run(0, &secret, true, 2);
            assert_eq!((two.0, two.1), (2, 2), "{n} lanes");
            drop(lanes);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A chat of a lane that drafts comes back from disk with both parts of its state (the card compares
    /// every word of them with the rows below), into loads of any lanes with that drafter alone.
    #[test]
    fn a_chat_on_disk_comes_back_with_the_state_of_its_own_drafter() {
        let dir = std::env::temp_dir().join(format!("gaudium-lane-drafter-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let chat = ids(9_000, 1);
        let there = || std::fs::read_dir(&dir).unwrap().flatten().any(|f| f.path().extension().is_some_and(|e| e == "prompt"));
        let (mut card, mut lanes) = on_disk_with(2, &dir, Some("one"));
        lanes.step(&mut card, vec![ask(1, &chat, 2, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 1);
        lanes.idle(&mut card, &mut || false).unwrap();
        assert!((0..PATIENCE.as_millis() / 5).any(|_| there() || { std::thread::sleep(Duration::from_millis(5)); false }), "no file");
        drop(lanes);
        let next = [&chat[..], &ids(300, 5)].concat();
        // (each load is a new one, and saves nothing that another could take for this chat's file)
        for (n, drafter, rows) in [(3, "other", 0), (3, "one", 8_999 / 512 * 512), (1, "one", 8_999 / 512 * 512)] {
            let (mut card, mut lanes) = on_disk_with(n, &dir, Some(drafter));
            lanes.step(&mut card, vec![ask(n - 1, &next, 5, true)], &[], Default::default()).unwrap();
            let reply = finish(&mut lanes, &mut card, n - 1);
            assert_eq!((reply.reused_tokens, reply.generated_tokens), (rows, alone(1, &next, 5)), "{n} lanes, drafter {drafter}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Chats come back from disk into a load with another number of lanes, reply as one that reads
    /// everything, and no other lane waits for them.
    #[test]
    fn chats_on_disk_come_back_into_another_load() {
        let dir = std::env::temp_dir().join(format!("gaudium-lane-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let cold = |prompt: &[i32], n| alone(1, prompt, n);
        let files = |n: usize| {
            let there = || std::fs::read_dir(&dir).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "prompt")).count();
            for _ in 0..PATIENCE.as_millis() / 5 {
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
        // (it looks for a file of its own first, which ends whatever comes in for another)
        let held = lanes.files.as_ref().unwrap().hold();
        lanes.step(&mut card, vec![ask(0, &ids(40, 9), 30_000, true)], &[], Default::default()).unwrap();
        arrived(&lanes);
        while lanes.slots[0].is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let steps = |card: &MockCard| card.log.iter().filter(|c| **c == 'S').count();
        let before = steps(&card);
        lanes.step(&mut card, vec![ask(2, &next(0), 5, true)], &[], Default::default()).unwrap();
        for _ in 0..20 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        assert_eq!((lanes.waiting.len(), steps(&card) >= before + 20, card.tiles_of[2]), (1, true, 0));
        drop(held);
        arrived(&lanes);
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

    /// The drive hangs before a file, in its middle or at its last block: the request reads its prompt with
    /// the reply of one that never had a file, nothing of the file is used, and the next request goes on
    /// from what this one read. One that has no file waits for nothing.
    #[test]
    fn a_drive_that_hangs_never_shows_in_a_reply() {
        use crate::prompt_store::{Stall, BLOCK};
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        for n in [1, 3] {
            let dir = std::env::temp_dir().join(format!("gaudium-lane-hangs-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let there = || std::fs::read_dir(&dir).unwrap().flatten().find(|f| f.path().extension().is_some_and(|e| e == "prompt"));
            let chat = ids(12_345, 2);
            let (mut card, mut lanes) = on_disk(n, &dir);
            lanes.step(&mut card, vec![ask(0, &chat, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 0);
            lanes.idle(&mut card, &mut || false).unwrap();
            while there().is_none() {
                std::thread::sleep(Duration::from_millis(5));
            }
            // (24 tiles of rows and a state)
            let last = (4 * (12_288 + 1 + card.max_ctx as u64) - 1) / BLOCK as u64;
            assert!(last > 5, "{last}");
            drop(lanes);
            for from in [0, 1, last / 2, last] {
                let (mut card, mut lanes) = on_disk(n, &dir);
                let files = lanes.files.as_ref().unwrap();
                // (24 tiles of this card take 1.2 s, and a moment is an eighth of it)
                card.pace = Duration::from_millis(50);
                files.speed().forget();
                files.speed().note(0, 12_345, Duration::from_millis(1_200));
                files.stall(Stall { from, each: Stall::HANGS });
                for (salt, back) in [(5, false), (6, true)] {
                    let prompt = [&chat[..], &ids(300, salt)].concat();
                    let lane = salt as usize % n;
                    lanes.step(&mut card, vec![ask(lane, &prompt, 5, true)], &[], Default::default()).unwrap();
                    let reply = finish(&mut lanes, &mut card, lane);
                    assert_eq!(reply.generated_tokens, alone(1, &prompt, 5), "{n} lanes, block {from}");
                    assert_eq!(reply.reused_tokens > 0, back, "{n} lanes, block {from}, {back}");
                    // (nothing of the file is in host memory; the next one goes on from what this one read)
                    if !back {
                        let host = lanes.prefix_stats().unwrap().host.unwrap().get().0;
                        assert_eq!(host.restores, 0, "{n} lanes, block {from}");
                    }
                }
                // (a moment is longer now than the test)
                let speed = lanes.files.as_ref().unwrap().speed();
                speed.forget();
                speed.note(0, 12_345, Duration::from_secs(1 << 40));
                let prompt = ids(9_000, 7);
                lanes.step(&mut card, vec![ask(0, &prompt, 5, true)], &[], Default::default()).unwrap();
                assert_eq!(finish(&mut lanes, &mut card, 0).generated_tokens, alone(1, &prompt, 5), "{n} lanes, block {from}");
                lanes.files.as_ref().unwrap().stall(Stall::default());
                drop(lanes);
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// The drive hangs while a chat is saved from host memory: the end of the lanes waits a moment for it.
    #[test]
    fn a_drive_that_hangs_does_not_hold_up_the_end_of_the_lanes() {
        use crate::prompt_store::{at_once, Stall};
        for n in [1, 3] {
            let dir = std::env::temp_dir().join(format!("gaudium-lane-end-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let there = |saving: bool| std::fs::read_dir(&dir).unwrap().flatten().any(|f| {
                let name = f.file_name().into_string().unwrap();
                if saving { name.starts_with(".saving") && !name.ends_with("speed") && f.metadata().is_ok_and(|m| m.len() > 0) } else { name.ends_with(".prompt") }
            });
            let (mut card, mut lanes) = on_disk(n, &dir);
            let stall = lanes.files.as_mut().unwrap().stall_saves(Duration::from_millis(50));
            *stall.lock().unwrap() = Stall { from: 1, each: Stall::HANGS };
            let chat: Vec<i32> = prompt_of(12_345, 2).into_iter().map(|t| t as i32).collect();
            lanes.step(&mut card, vec![ask(0, &chat, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 0);
            lanes.idle(&mut card, &mut || false).unwrap();
            while !there(true) {
                std::thread::sleep(Duration::from_millis(5));
            }
            let files = lanes.files.take();
            at_once(move || drop(files));
            assert!(!there(false), "{n} lanes");
            // (the thread ends when the drive goes on, with a whole file or none)
            *stall.lock().unwrap() = Stall::default();
            while there(true) {
                std::thread::sleep(Duration::from_millis(5));
            }
            drop(lanes);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A lane's chat is saved in slices while the file of another comes in, and both start alike: each
    /// goes on as one that reads everything.
    #[test]
    fn a_file_comes_in_beside_the_save_of_a_chat_that_starts_like_it() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let cold = |prompt: &[i32], n| alone(1, prompt, n);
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
        lanes.step(&mut card, vec![ask(0, &prompt[..1_900], 2, true)], &[], Default::default()).unwrap();
        finish(&mut lanes, &mut card, 0);
        lanes.idle(&mut card, &mut || false).unwrap();
        let there = || std::fs::read_dir(&dir).unwrap().flatten().any(|f| f.path().extension().is_some_and(|e| e == "prompt"));
        assert!((0..PATIENCE.as_millis() / 5).any(|_| there() || { std::thread::sleep(Duration::from_millis(5)); false }), "no file");
        // Another load, which holds nothing of it.
        drop(lanes);
        let (mut card, mut lanes) = on_disk(2, &dir);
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

    /// Tainting a lane mid-prompt (then cancelling or finishing) or mid-decode drops only that
    /// lane's kept rows while leaving every other lane's kept rows intact.
    #[test]
    fn steer_taint_drops_only_the_tainted_lane_across_prefill_cancel_and_decode() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let long_a = ids(10_000, 1);
        let long_b = ids(8_000, 2);

        // 1) Mid-prompt taint + cancel on lane 0 while lane 1 already holds kept rows.
        let mut card = MockCard { kept: 3, apart: 2, whole: true, ..MockCard::new(2, 40_960, true) };
        let mut lanes = LaneLoop::new(&card);
        // Lane 1 finishes long_b so its kept rows are stored.
        lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 1).reused_tokens, 0);
        // Lane 0 starts reading long_a, reads 5 tiles, then live steering flips its dose.
        lanes.step(&mut card, vec![ask(0, &long_a, 4, true)], &[], Default::default()).unwrap();
        while card.tiles_of[0] < 5 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        lanes.steer_taint(0);
        // Cancel lane 0: must drop immediately without reading extra stop tiles and store 0 rows.
        let before = card.tiles_of[0];
        let r = lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
        assert!(r.dones[0].1.stopped_by_cancel);
        assert_eq!(card.tiles_of[0], before, "tainted cancel must not read extra stop tiles");
        // Re-asking long_a on lane 0 reuses 0 rows.
        lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);
        // Re-asking long_b on lane 1 still reuses all of lane 1's kept rows!
        lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
        assert!(finish(&mut lanes, &mut card, 1).reused_tokens > 0, "lane 1 kept rows must survive lane 0 taint");

        // 2) Mid-prompt taint + normal finish on lane 0 also stores 0 rows.
        lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
        lanes.steer_taint(0);
        finish(&mut lanes, &mut card, 0);
        lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);

        // 3) Mid-decode taint on lane 0 clears lane 0's held rows while lane 1 stays intact.
        lanes.step(&mut card, vec![ask(0, &long_a, 4, true)], &[], Default::default()).unwrap();
        while lanes.slots[0].is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        lanes.steer_taint(0);
        finish(&mut lanes, &mut card, 0);
        lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);
        lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
        assert!(finish(&mut lanes, &mut card, 1).reused_tokens > 0);
    }

    /// On drafting lanes with kept states (where target KV and drafter state share each kept slot),
    /// shelves, and host RAM:
    /// 1) A live dose change mid-prompt (including changing away and back to dose 0 so no mark
    ///    remains) must never publish any prompt or drafter state to the lane table, shelves, or
    ///    host RAM — whether the prompt finishes normally or is cancelled — while sibling lanes
    ///    keep their own states intact.
    /// 2) A live dose change mid-decode clears the tainted lane's published prompt & drafter state
    ///    while preserving sibling lanes.
    /// 3) Prompts saved under different dose marks never reuse each other across lanes, shelves,
    ///    or host RAM, while identical marks reuse cleanly.
    #[test]
    fn drafting_lanes_never_publish_or_reuse_mixed_or_mismatched_dose_states() {
        use crate::engine::direct_steer::LaneSteerState;

        struct DoseDraftCard {
            inner: MockCard,
            steer: LaneSteerState,
        }
        impl DoseDraftCard {
            fn start_fixed(&mut self, lane: usize, dose: f32, mark: Option<ImageId>) {
                self.steer.set_started(lane, dose, mark);
            }
            fn live_dose(&mut self, lanes: &mut LaneLoop, lane: usize, dose: f32) -> bool {
                let changed = self.steer.note_live_dose(lane, dose);
                if changed {
                    lanes.steer_taint(lane);
                }
                changed
            }
        }
        impl LaneEngine for DoseDraftCard {
            fn lanes(&self) -> usize { self.inner.lanes() }
            fn max_ctx(&self) -> usize { self.inner.max_ctx() }
            fn eos_ids(&self) -> &[u32] { self.inner.eos_ids() }
            fn method(&self) -> &'static str { self.inner.method() }
            fn drafts(&self) -> bool { self.inner.drafts() }
            fn verify(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> { self.inner.verify(asks, parked) }
            fn verified_row(&mut self, lane: usize, row: usize) -> Result<Vec<u8>> { self.inner.verified_row(lane, row) }
            fn verify_done(&mut self, lane: usize, picked: &[i32], left: usize, params: &GenParams) -> Result<()> { self.inner.verify_done(lane, picked, left, params) }
            fn round_done(&mut self) -> Result<()> { self.inner.round_done() }
            fn tile_rows(&self) -> Option<usize> { self.inner.tile_rows() }
            fn tiled_rows(&self, len: usize) -> usize { self.inner.tiled_rows(len) }
            fn kept(&self) -> Option<Kept> { self.inner.kept() }
            fn shelves(&self) -> Shelves { self.inner.shelves() }
            fn park(&mut self, lane: usize, shelf: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> { self.inner.park(lane, shelf, rows, state) }
            fn copies(&mut self, work: Copies) -> Result<()> { self.inner.copies(work) }
            fn marks(&self, lane: usize) -> Vec<ImageId> { self.steer.mark(lane).into_iter().collect() }
            fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> { self.inner.prompt_tile(lane, prompt, base, stride, keep) }
            fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> { self.inner.prompt_done(lane, rows) }
            fn prompt_dropped(&mut self, lane: usize) { self.inner.prompt_dropped(lane); }
            fn prompt_stopped(&mut self, lane: usize) -> Result<bool> { self.inner.prompt_stopped(lane) }
            fn keep(&mut self, slot: usize) -> Result<()> { self.inner.keep(slot) }
            fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> { self.inner.resume(lane, from, rows, slot) }
            fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> { self.inner.step_parked(tok_ids, cursors, parked, need_logits) }
            fn argmax_batch(&mut self) -> Result<Vec<u32>> { self.inner.argmax_batch() }
            fn logit_rows(&mut self) -> Result<Vec<u8>> { self.inner.logit_rows() }
            fn vocab(&self) -> [usize; 2] { self.inner.vocab() }
            fn lane_admitted(&mut self, lane: usize, prompt_len: usize) { self.inner.lane_admitted(lane, prompt_len); }
            fn lane_drafted(&mut self, drafts: usize) { self.inner.lane_drafted(drafts); }
            fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) { self.inner.lane_advanced(lane, pos, elapsed); }
            fn lanes_stepped(&mut self) { self.inner.lanes_stepped(); }
            fn lanes_cleared(&mut self) { self.steer.reset_all(|_| Ok(())); self.inner.lanes_cleared(); }
            fn lane_starts(&mut self, lane: usize, request: &mut ServerLane) -> Result<()> { self.inner.lane_starts(lane, request) }
            fn lane_retired(&mut self, lane: usize) { self.steer.retire_lane(lane, || Ok(())); self.inner.lane_retired(lane); }
            fn tell(&mut self, event: LaneEvent<'_>) { self.inner.tell(event); }
        }

        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let long_a = ids(10_000, 11);
        let long_b = ids(8_000, 22);
        let dose_35 = ImageId { start: 0, len: 1, rows: 1, cols: 1, pixels: [0x35, 1] };
        let dose_m2 = ImageId { start: 0, len: 1, rows: 1, cols: 1, pixels: [0x20, 2] };

        // 3 drafting lanes (whole=true, like Qwen4 Direct multi-lane) with kept state slots, 1 shelf, and host RAM.
        let mut inner = MockCard { kept: 3, apart: 2, whole: true, drafts: 3, shelves: (1, 16_384), ..MockCard::new(3, 40_960, true) };
        let hosts = inner.hosts(64 << 20);
        let mut card = DoseDraftCard { inner, steer: LaneSteerState::new(3) };
        let mut lanes = LaneLoop::new(&card).with_host(hosts);

        let finish_any = |lanes: &mut LaneLoop, card: &mut DoseDraftCard, lane: usize| -> crate::engine::GenReport {
            for _ in 0..4000 {
                let r = lanes.step(card, vec![], &[], Default::default()).unwrap();
                if let Some((_, rep)) = r.dones.into_iter().find(|(l, _)| *l == lane) {
                    return rep;
                }
            }
            panic!("lane {lane} did not finish");
        };

        // Lane 1 finishes long_b cleanly at dose_35 -> stored in lane 1's table + host RAM.
        card.start_fixed(1, 3.5, Some(dose_35));
        lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish_any(&mut lanes, &mut card, 1).reused_tokens, 0);

        // (a) Mid-prompt dose flip on lane 0 through real `LaneSteerState::note_live_dose`:
        // 0 -> 3.5 -> back to 0 (unmarked!), finishing normally.
        // Neither lane 0 nor lane 2 (nor host/shelves) may reuse any row of that mixed-dose prompt.
        card.start_fixed(0, 0.0, None);
        lanes.step(&mut card, vec![ask(0, &long_a, 4, true)], &[], Default::default()).unwrap();
        while card.inner.tiles_of[0] < 4 {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        // Flip away to 3.5 via note_live_dose (taints lane 0 and clears its mark), then flip back to 0.
        assert!(card.live_dose(&mut lanes, 0, 3.5));
        assert_eq!((card.steer.active_dose(0), card.steer.mark(0)), (3.5, None));
        assert!(!card.live_dose(&mut lanes, 0, 3.5), "same dose must be a no-op");
        assert!(card.live_dose(&mut lanes, 0, 0.0));
        assert_eq!((card.steer.active_dose(0), card.steer.mark(0)), (0.0, None));
        finish_any(&mut lanes, &mut card, 0);
        for check_lane in [0usize, 2usize] {
            for (d, mark) in [(0.0, None), (3.5, Some(dose_35))] {
                card.start_fixed(check_lane, d, mark);
                lanes.step(&mut card, vec![ask(check_lane, &long_a, 2, true)], &[], Default::default()).unwrap();
                assert_eq!(
                    finish_any(&mut lanes, &mut card, check_lane).reused_tokens,
                    0,
                    "mixed-dose prompt leaked into lane {check_lane} with mark {mark:?}"
                );
                // Clear newly published clean long_a from check_lane before the next probe.
                lanes.steer_taint(check_lane);
            }
        }

        // Verify note_live_dose cancels a pending Phase-1 Auto probe even on a 0 -> 0 live disable.
        card.steer.set_auto_probe(0, None, 100);
        assert_eq!(card.steer.auto_probe_row(0), Some(100));
        assert!(!card.live_dose(&mut lanes, 0, 0.0));
        assert_eq!(card.steer.auto_probe_row(0), None);

        // (b) Sibling lane 1's clean dose_35 state survived lane 0's taint and is reused ONLY under dose_35!
        card.start_fixed(2, 0.0, None);
        lanes.step(&mut card, vec![ask(2, &long_b, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish_any(&mut lanes, &mut card, 2).reused_tokens, 0, "unsteered lane 2 reused dose_35 state");
        card.start_fixed(2, -2.0, Some(dose_m2));
        lanes.step(&mut card, vec![ask(2, &long_b, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish_any(&mut lanes, &mut card, 2).reused_tokens, 0, "dose_m2 lane 2 reused dose_35 state");
        card.start_fixed(2, 3.5, Some(dose_35));
        lanes.step(&mut card, vec![ask(2, &long_b, 2, true)], &[], Default::default()).unwrap();
        assert!(finish_any(&mut lanes, &mut card, 2).reused_tokens > 0, "matching dose_35 must reuse kept target+drafter state");

        // (c) Mid-decode live dose flip on lane 0 via note_live_dose drops lane 0's published state so
        // a later request on lane 0 (or lane 2) cannot reuse it, while lane 1's dose_35 state remains intact.
        let long_c = ids(9_000, 33);
        card.start_fixed(0, 0.0, None);
        lanes.step(&mut card, vec![ask(0, &long_c, 6, true)], &[], Default::default()).unwrap();
        while lanes.slots[0].is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        assert!(card.live_dose(&mut lanes, 0, 3.5));
        finish_any(&mut lanes, &mut card, 0);
        card.start_fixed(0, 0.0, None);
        lanes.step(&mut card, vec![ask(0, &long_c, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish_any(&mut lanes, &mut card, 0).reused_tokens, 0, "mid-decode tainted state leaked");
        card.start_fixed(1, 3.5, Some(dose_35));
        lanes.step(&mut card, vec![ask(1, &long_b, 2, true)], &[], Default::default()).unwrap();
        assert!(finish_any(&mut lanes, &mut card, 1).reused_tokens > 0, "sibling lane 1 state lost after lane 0 decode taint");
    }

    /// No request goes on from a lane with a row that is not finite, wherever that row came from: a tile of its
    /// prompt, one read behind a cancel, a step of its reply, or the row a step writes to a lane without a
    /// request, which is cleared at once. The other lane keeps its rows.
    #[test]
    fn a_lane_with_a_row_that_is_not_finite_is_offered_to_nobody() {
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let (long, other) = (ids(10_000, 1), ids(8_000, 2));
        for (drafts, when) in [0, 3].into_iter().flat_map(|d| ["never", "tile", "cancel", "reply", "idle"].map(|w| (d, w))) {
            let mut card = MockCard { kept: 3, whole: true, drafts, ..MockCard::new(3, 40_960, true) };
            let hosts = card.hosts(64 << 20);
            let mut lanes = LaneLoop::new(&card).with_host(hosts);
            lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
            finish(&mut lanes, &mut card, 1);
            lanes.step(&mut card, vec![ask(0, &long, 4, true)], &[], Default::default()).unwrap();
            while card.tiles_of[0] < 5 {
                lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            }
            match when {
                "tile" => card.spoiled = vec![0],
                "cancel" => {
                    card.spoiled = vec![0];
                    lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
                }
                "reply" => {
                    while lanes.slots[0].is_none() {
                        lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
                    }
                    card.spoiled = vec![0];
                }
                _ => {}
            }
            if when != "cancel" {
                finish(&mut lanes, &mut card, 0);
            }
            assert_eq!(card.cleared, if when == "cancel" { vec![0] } else { vec![] }, "{when}: a lane that works is not cleared");
            if when == "idle" {
                lanes.step(&mut card, vec![ask(2, &ids(900, 7), 6, true)], &[], Default::default()).unwrap();
                while lanes.slots[2].is_none() {
                    lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
                }
                card.spoiled = vec![0];
                finish(&mut lanes, &mut card, 2);
                assert_eq!(card.cleared, [0]);
            }
            // (nor does it go to host memory)
            lanes.idle(&mut card, &mut || false).unwrap();
            for lane in [2, 0] {
                lanes.step(&mut card, vec![ask(lane, &long, 2, true)], &[], Default::default()).unwrap();
                let reused = finish(&mut lanes, &mut card, lane).reused_tokens;
                // (the second one goes on from the first, which read the prompt itself)
                assert_eq!(reused > 0, when == "never" || lane == 0, "{when}, {drafts} drafts, lane {lane}");
            }
            lanes.step(&mut card, vec![ask(1, &other, 2, true)], &[], Default::default()).unwrap();
            assert!(finish(&mut lanes, &mut card, 1).reused_tokens > 0, "{when}: the other lane keeps its rows");
        }
    }

    /// Finding 4: after a host-RAM cache hit on a lane, admitting another job on that lane and
    /// tainting it before its first tile (skipping `reuse.begin`) must reset the per-request
    /// prefix and host-tier stats so `prefix_stats_of` never reports the previous request's hit.
    #[test]
    fn tainted_lane_skipping_reuse_begin_resets_per_request_prefix_and_host_stats() {
        use crate::engine::qwen3::host_tier::Tier;
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let long_a = ids(3000, 11);
        let long_b = ids(3000, 22);
        let long_c = ids(3000, 33);

        let mut card = MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(2, 8192, true) };
        let hosts = card.hosts(64 << 20);
        let mut lanes = LaneLoop::new(&card).with_host(hosts);

        // Save long_a to host memory via lane 0, evict lane 0 with long_b, then hit host memory with long_a.
        lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);
        lanes.idle(&mut card, &mut || false).unwrap();
        lanes.step(&mut card, vec![ask(0, &long_b, 2, true)], &[], Default::default()).unwrap();
        assert_eq!(finish(&mut lanes, &mut card, 0).reused_tokens, 0);
        lanes.step(&mut card, vec![ask(0, &long_a, 2, true)], &[], Default::default()).unwrap();
        let hit = finish(&mut lanes, &mut card, 0);
        assert!(hit.reused_tokens > 0, "expected host-RAM restore hit on lane 0");
        let before = lanes.prefix_stats_of(0).unwrap();
        assert!(before.last_reused_rows > 0);
        assert_eq!(before.tier().unwrap().tier, Tier::Host);

        // Admit a shorter prompt on lane 1 (so lane 1 takes the first turn) alongside long_c on
        // lane 0, then taint lane 0 BEFORE its first prompt tile runs so `LaneCard::begin` skips
        // `reuse.begin` and calls `reuse.forget(0)`.
        let short_other = ids(1500, 44);
        lanes
            .step(
                &mut card,
                vec![ask(1, &short_other, 2, true), ask(0, &long_c, 2, true)],
                &[],
                Default::default(),
            )
            .unwrap();
        lanes.steer_taint(0);
        let after_rep = finish(&mut lanes, &mut card, 0);
        assert_eq!(after_rep.reused_tokens, 0);
        let after = lanes.prefix_stats_of(0).unwrap();
        assert_eq!(after.last_reused_rows, 0, "stale last_reused_rows leaked from prior host hit");
        assert_eq!(after.last_prompt_rows, 0, "stale last_prompt_rows leaked from prior host hit");
        assert_eq!(after.last_lcp, 0, "stale last_lcp leaked from prior host hit");
        let tier = after.tier().unwrap();
        assert_eq!(tier.tier, Tier::Prefilled, "stale Host tier leaked from prior hit");
        assert_eq!(tier.restore_rows, 0);
        assert_eq!(tier.restore_bytes, 0);
    }

    /// Recheck Finding 2: if cancelling lane 0 triggers a device fault inside `lane_retired(0)`,
    /// the cancel loop must abort immediately and never submit `prompt_tile`, `prompt_stopped`,
    /// or `keep` for lane 1 in the same `step()` call.
    #[test]
    fn failed_lane_retire_aborts_cancel_loop_before_other_lanes_submit_device_work() {
        struct FaultOnRetire {
            inner: MockCard,
            fault_lane: usize,
            fault: Option<String>,
            stopped_after_fault: usize,
            keep_after_fault: usize,
            tiles_after_fault: usize,
        }
        impl LaneEngine for FaultOnRetire {
            fn lanes(&self) -> usize { self.inner.lanes() }
            fn max_ctx(&self) -> usize { self.inner.max_ctx() }
            fn eos_ids(&self) -> &[u32] { self.inner.eos_ids() }
            fn method(&self) -> &'static str { self.inner.method() }
            fn vocab(&self) -> [usize; 2] { self.inner.vocab() }
            fn tile_rows(&self) -> Option<usize> { self.inner.tile_rows() }
            fn tiled_rows(&self, len: usize) -> usize { self.inner.tiled_rows(len) }
            fn kept(&self) -> Option<Kept> { self.inner.kept() }
            fn lane_starts(&mut self, lane: usize, request: &mut ServerLane) -> Result<()> { self.inner.lane_starts(lane, request) }
            fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
                if self.fault.is_some() {
                    self.tiles_after_fault += 1;
                }
                self.inner.prompt_tile(lane, prompt, base, stride, keep)
            }
            fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
                self.inner.prompt_done(lane, rows)
            }
            fn prompt_dropped(&mut self, lane: usize) { self.inner.prompt_dropped(lane); }
            fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
                if self.fault.is_some() {
                    self.stopped_after_fault += 1;
                }
                self.inner.prompt_stopped(lane)
            }
            fn keep(&mut self, slot: usize) -> Result<()> {
                if self.fault.is_some() {
                    self.keep_after_fault += 1;
                }
                self.inner.keep(slot)
            }
            fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
                self.inner.resume(lane, from, rows, slot)
            }
            fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
                self.inner.step_parked(tok_ids, cursors, parked, need_logits)
            }
            fn argmax_batch(&mut self) -> Result<Vec<u32>> { self.inner.argmax_batch() }
            fn logit_rows(&mut self) -> Result<Vec<u8>> { self.inner.logit_rows() }
            fn tell(&mut self, event: LaneEvent<'_>) { self.inner.tell(event); }
            fn lane_admitted(&mut self, lane: usize, prompt_len: usize) { self.inner.lane_admitted(lane, prompt_len); }
            fn lane_drafted(&mut self, drafts: usize) { self.inner.lane_drafted(drafts); }
            fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) { self.inner.lane_advanced(lane, pos, elapsed); }
            fn lane_retired(&mut self, lane: usize) {
                self.inner.lane_retired(lane);
                if lane == self.fault_lane {
                    self.fault = Some("simulated H2D dose reset failure on retire".into());
                }
            }
            fn lane_fault(&self) -> Result<()> {
                if let Some(e) = &self.fault {
                    return Err(e.clone().into());
                }
                Ok(())
            }
            fn lanes_stepped(&mut self) { self.inner.lanes_stepped(); }
            fn lanes_cleared(&mut self) { self.inner.lanes_cleared(); }
        }
        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        let short_a = ids(100, 7);
        let long_b = ids(4000, 8);
        let mut card = FaultOnRetire {
            inner: MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(2, 8192, true) },
            fault_lane: 0,
            fault: None,
            stopped_after_fault: 0,
            keep_after_fault: 0,
            tiles_after_fault: 0,
        };
        let mut lanes = LaneLoop::new(&card);
        // Get lane 0 into decoding (`slots[0] = Some(...)`).
        lanes.step(&mut card, vec![ask(0, &short_a, 16, true)], &[], Default::default()).unwrap();
        while lanes.slots[0].is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        // Admit long_b on lane 1 and advance until it has completed >= 1 non-final tile (`begun=true`).
        lanes.step(&mut card, vec![ask(1, &long_b, 8, true)], &[], Default::default()).unwrap();
        while !lanes.tiles.as_ref().unwrap().pre[1].as_ref().is_some_and(|p| p.begun && p.done < p.rows) {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        // Cancel both lanes in one call: lane 0's `lane_retired(0)` faults; lane 1 must submit NO device work.
        let err = match lanes.step(&mut card, vec![], &[0, 1], Default::default()) {
            Err(e) => e,
            Ok(_) => panic!("expected step to fail after lane 0 retire faulted"),
        };
        assert!(err.to_string().contains("dose reset failure"), "{err}");
        assert_eq!(card.tiles_after_fault, 0, "lane 1 ran prompt_tile after lane 0 retire faulted");
        assert_eq!(card.stopped_after_fault, 0, "lane 1 ran prompt_stopped after lane 0 retire faulted");
        assert_eq!(card.keep_after_fault, 0, "lane 1 ran keep after lane 0 retire faulted");
    }

    /// Verifies shared 2-phase Mode::Auto in `LaneLoop`:
    /// - Case A (verdict inside prefill tile, Gemma 4 / Qwen3): armed probe drops unsteered
    ///   staging, restarts THAT lane from row 0 with a steered mark, and completes while sibling
    ///   lane decodes uninterrupted; unarmed probe finishes with 0 restarts.
    /// - Case B (verdict on last prompt token in `step_parked`, Muse Glimmer `back == 0`):
    ///   armed probe suppresses unsteered token 0, restarts THAT lane from row 0, and emits no
    ///   unsteered token while sibling lane emits normally.
    #[test]
    fn auto_steer_armed_restarts_prefill_while_sibling_decodes() {
        struct AutoCard {
            inner: MockCard,
            /// `Some((vrow, will_arm))` while lane is in Phase 1 probe.
            probe: [Option<(usize, bool)>; 2],
            armed_mark: [Option<ImageId>; 2],
            tile_calls: [usize; 2],
            verdict_calls: [usize; 2],
            tiled_all: bool,
        }
        impl LaneEngine for AutoCard {
            fn lanes(&self) -> usize { self.inner.lanes() }
            fn max_ctx(&self) -> usize { self.inner.max_ctx() }
            fn eos_ids(&self) -> &[u32] { self.inner.eos_ids() }
            fn method(&self) -> &'static str { self.inner.method() }
            fn vocab(&self) -> [usize; 2] { self.inner.vocab() }
            fn tile_rows(&self) -> Option<usize> { self.inner.tile_rows() }
            fn tiled_rows(&self, len: usize) -> usize {
                if self.tiled_all { len } else { len.saturating_sub(1) }
            }
            fn kept(&self) -> Option<Kept> { self.inner.kept() }
            fn marks(&self, lane: usize) -> Vec<ImageId> {
                self.armed_mark[lane].into_iter().collect()
            }
            fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
                self.tile_calls[lane] += 1;
                self.inner.prompt_tile(lane, prompt, base, stride, keep)
            }
            fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> { self.inner.prompt_done(lane, rows) }
            fn prompt_dropped(&mut self, lane: usize) { self.inner.prompt_dropped(lane); }
            fn keep(&mut self, slot: usize) -> Result<()> { self.inner.keep(slot) }
            fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
                self.inner.resume(lane, from, rows, slot)
            }
            fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
                self.inner.step_parked(tok_ids, cursors, parked, need_logits)
            }
            fn argmax_batch(&mut self) -> Result<Vec<u32>> { self.inner.argmax_batch() }
            fn logit_rows(&mut self) -> Result<Vec<u8>> { self.inner.logit_rows() }
            fn lane_admitted(&mut self, lane: usize, prompt_len: usize) { self.inner.lane_admitted(lane, prompt_len); }
            fn lane_starts(&mut self, lane: usize, request: &mut ServerLane) -> Result<()> { self.inner.lane_starts(lane, request) }
            fn lane_drafted(&mut self, drafts: usize) { self.inner.lane_drafted(drafts); }
            fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) { self.inner.lane_advanced(lane, pos, elapsed); }
            fn lane_retired(&mut self, lane: usize) {
                self.probe[lane] = None;
                self.armed_mark[lane] = None;
                self.inner.lane_retired(lane);
            }
            fn auto_probe_row(&self, lane: usize) -> Option<usize> {
                self.probe[lane].map(|(r, _)| r)
            }
            fn resolve_auto_verdict(&mut self, lane: usize, _from_tile: Option<(usize, usize)>) -> Result<bool> {
                let (_, will_arm) = self.probe[lane].take().unwrap();
                self.verdict_calls[lane] += 1;
                if will_arm {
                    self.armed_mark[lane] = Some(ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [99, 77] });
                }
                Ok(will_arm)
            }
            fn tell(&mut self, event: LaneEvent<'_>) { self.inner.tell(event); }
            fn lanes_stepped(&mut self) { self.inner.lanes_stepped(); }
            fn lanes_cleared(&mut self) { self.inner.lanes_cleared(); }
        }

        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        // Test BOTH Case A (tiled_all = true: Gemma 4 / Qwen3) and Case B (tiled_all = false: Muse Glimmer).
        for tiled_all in [true, false] {
            let p_arm = ids(100, 1);
            let p_unarm = ids(100, 2);
            let mut card = AutoCard {
                inner: MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(2, 4096, true) },
                probe: [Some((p_arm.len() - 1, true)), Some((p_unarm.len() - 1, false))],
                armed_mark: [None, None],
                tile_calls: [0, 0],
                verdict_calls: [0, 0],
                tiled_all,
            };
            let mut lanes = LaneLoop::new(&card);
            let mut verdicts = Vec::new();
            let mut toks = [Vec::new(), Vec::new()];
            let mut dones = [false, false];
            let r0 = lanes.step(
                &mut card,
                vec![ask(0, &p_arm, 3, true), ask(1, &p_unarm, 3, true)],
                &[],
                Default::default(),
            ).unwrap();
            verdicts.extend(r0.steer_verdicts);
            for (l, t) in r0.tokens { toks[l].push(t); }
            for (l, _) in r0.dones { dones[l] = true; }
            for _ in 0..40 {
                if dones[0] && dones[1] { break; }
                let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
                verdicts.extend(r.steer_verdicts);
                for (l, t) in r.tokens { toks[l].push(t); }
                for (l, _) in r.dones { dones[l] = true; }
            }
            assert_eq!(dones, [true, true], "tiled_all={tiled_all}");
            assert_eq!(card.verdict_calls, [1, 1], "each auto lane evaluates verdict exactly once (tiled_all={tiled_all})");
            assert_eq!(card.tile_calls[0], 2, "armed lane must re-prefill once (tiled_all={tiled_all})");
            assert_eq!(card.tile_calls[1], 1, "unarmed lane must NOT re-prefill (tiled_all={tiled_all})");
            assert_eq!(toks[0].len(), 3, "armed lane must emit exactly max_new tokens (no leaked unsteered token 0, tiled_all={tiled_all})");
            assert_eq!(toks[1].len(), 3, "unarmed lane must emit exactly max_new tokens (tiled_all={tiled_all})");
            assert!(verdicts.contains(&(0, true)) && verdicts.contains(&(1, false)), "verdicts={verdicts:?}");
        }

        // Verify back > 0 when an unsteered prefix longer than verdict_row is already cached:
        // reuse MUST be gated before bring/begin so verdict_row executes fresh (reused == 0),
        // arms, and re-prefills with the steered mark.
        let p_long = ids(1200, 7);
        let mut card = AutoCard {
            inner: MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(1, 4096, true) },
            probe: [None, None],
            armed_mark: [None, None],
            tile_calls: [0, 0],
            verdict_calls: [0, 0],
            tiled_all: true,
        };
        let mut lanes = LaneLoop::new(&card);
        // Prime lane 0 with unsteered 1200-token prompt (caches 1024 rows across 2 tiles).
        let _ = lanes.step(&mut card, vec![ask(0, &p_long, 1, true)], &[], Default::default()).unwrap();
        for _ in 0..20 {
            let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            if !r.dones.is_empty() { break; }
        }
        // Now run same prompt with auto verdict_row = 100 (back > 0, well below 1024 cached rows).
        card.probe[0] = Some((100, true));
        card.tile_calls[0] = 0;
        let mut saw_verdict = None;
        let mut report = None;
        let r0 = lanes.step(&mut card, vec![ask(0, &p_long, 1, true)], &[], Default::default()).unwrap();
        if let Some(&(_, a)) = r0.steer_verdicts.first() { saw_verdict = Some(a); }
        for _ in 0..30 {
            let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            if let Some(&(_, a)) = r.steer_verdicts.first() { saw_verdict = Some(a); }
            if let Some((_, rep)) = r.dones.into_iter().next() {
                report = Some(rep);
                break;
            }
        }
        assert_eq!(saw_verdict, Some(true), "back > 0 probe must still run fresh and arm despite cached prefix > vrow");
        assert_eq!(card.verdict_calls[0], 1);
        assert_eq!(report.unwrap().reused_tokens, 0, "armed Phase 2 must not reuse unsteered rows");
    }

    #[test]
    fn auto_steer_with_lane_taps_isolates_events_and_verdicts() {
        use crate::engine::direct_batch_worker::lane_refusal;
        use crate::steer::{Ask, Mode, Request};
        use crate::nic::insight::InsightTap;

        // Verify lane_refusal permits Mode::Auto + InsightTap together when tapped && steered.
        let mut p = GenParams { max_new: 4, ..Default::default() };
        p.steer = Some(Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None })));
        p.insight = Some(InsightTap::new());
        assert!(lane_refusal("Gemma 4", 64, 4096, &p, &[], true, true).is_none());

        struct TappedAutoCard {
            inner: MockCard,
            probe: [Option<(usize, bool)>; 2],
            armed_mark: [Option<ImageId>; 2],
            begins: [usize; 2],
            ends: [usize; 2],
            lost: [usize; 2],
            staged: [Vec<usize>; 2],
            wrote_prompt: [usize; 2],
            wrote_reply: [usize; 2],
            tiled_all: bool,
        }
        impl LaneEngine for TappedAutoCard {
            fn lanes(&self) -> usize { 2 }
            fn max_ctx(&self) -> usize { self.inner.max_ctx() }
            fn eos_ids(&self) -> &[u32] { self.inner.eos_ids() }
            fn method(&self) -> &'static str { self.inner.method() }
            fn vocab(&self) -> [usize; 2] { self.inner.vocab() }
            fn tile_rows(&self) -> Option<usize> { self.inner.tile_rows() }
            fn tiled_rows(&self, len: usize) -> usize {
                if self.tiled_all { len } else { len.saturating_sub(1) }
            }
            fn kept(&self) -> Option<Kept> { self.inner.kept() }
            fn marks(&self, lane: usize) -> Vec<ImageId> {
                self.armed_mark[lane].into_iter().collect()
            }
            fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize> {
                self.inner.prompt_tile(lane, prompt, base, stride, keep)
            }
            fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> { self.inner.prompt_done(lane, rows) }
            fn prompt_dropped(&mut self, lane: usize) { self.inner.prompt_dropped(lane); }
            fn keep(&mut self, slot: usize) -> Result<()> { self.inner.keep(slot) }
            fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
                self.inner.resume(lane, from, rows, slot)
            }
            fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
                self.inner.step_parked(tok_ids, cursors, parked, need_logits)
            }
            fn argmax_batch(&mut self) -> Result<Vec<u32>> { self.inner.argmax_batch() }
            fn logit_rows(&mut self) -> Result<Vec<u8>> { self.inner.logit_rows() }
            fn lane_admitted(&mut self, lane: usize, prompt_len: usize) { self.inner.lane_admitted(lane, prompt_len); }
            fn lane_starts(&mut self, lane: usize, request: &mut ServerLane) -> Result<()> { self.inner.lane_starts(lane, request) }
            fn lane_drafted(&mut self, drafts: usize) { self.inner.lane_drafted(drafts); }
            fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) { self.inner.lane_advanced(lane, pos, elapsed); }
            fn lane_retired(&mut self, lane: usize) {
                self.probe[lane] = None;
                self.armed_mark[lane] = None;
                self.inner.lane_retired(lane);
            }
            fn auto_probe_row(&self, lane: usize) -> Option<usize> {
                self.probe[lane].map(|(r, _)| r)
            }
            fn resolve_auto_verdict(&mut self, lane: usize, _from_tile: Option<(usize, usize)>) -> Result<bool> {
                let (_, will_arm) = self.probe[lane].take().unwrap();
                if will_arm {
                    self.armed_mark[lane] = Some(ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [42, 7] });
                }
                Ok(will_arm)
            }
            fn tell(&mut self, event: LaneEvent<'_>) {
                match event {
                    LaneEvent::Begins { lane, .. } => self.begins[lane] += 1,
                    LaneEvent::Ends { lane } => self.ends[lane] += 1,
                    LaneEvent::Lost { lane } => self.lost[lane] += 1,
                    LaneEvent::Staged { lane, rows } => self.staged[lane].push(rows),
                    LaneEvent::Wrote(items) => {
                        for s in items {
                            if s.reply {
                                self.wrote_reply[s.lane] += s.rows;
                            } else {
                                self.wrote_prompt[s.lane] += s.rows;
                            }
                        }
                    }
                    _ => {}
                }
                self.inner.tell(event);
            }
            fn lanes_stepped(&mut self) { self.inner.lanes_stepped(); }
            fn lanes_cleared(&mut self) { self.inner.lanes_cleared(); }
        }

        let ids = |len, salt| prompt_of(len, salt).into_iter().map(|t| t as i32).collect::<Vec<i32>>();
        for tiled_all in [true, false] {
            let p0 = ids(100, 11);
            let p1 = ids(100, 12);
            let mut card = TappedAutoCard {
                inner: MockCard { kept: 2, apart: 1, whole: true, ..MockCard::new(2, 4096, true) },
                probe: [Some((p0.len() - 1, true)), Some((p1.len() - 1, false))],
                armed_mark: [None, None],
                begins: [0, 0],
                ends: [0, 0],
                lost: [0, 0],
                staged: [Vec::new(), Vec::new()],
                wrote_prompt: [0, 0],
                wrote_reply: [0, 0],
                tiled_all,
            };
            let mut lanes = LaneLoop::new(&card);
            let mut a0 = ask(0, &p0, 3, true);
            a0.params.insight = Some(InsightTap::new());
            let mut a1 = ask(1, &p1, 3, true);
            a1.params.insight = Some(InsightTap::new());
            let mut dones = [false, false];
            let r0 = lanes.step(&mut card, vec![a0, a1], &[], Default::default()).unwrap();
            for (l, _) in r0.dones { dones[l] = true; }
            for _ in 0..40 {
                if dones[0] && dones[1] { break; }
                let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
                for (l, _) in r.dones { dones[l] = true; }
            }
            assert_eq!(dones, [true, true], "tiled_all={tiled_all}");
            // Armed lane 0 must emit Ends + Lost and re-begin taps cleanly for Phase 2;
            // unarmed lane 1 begins once and never emits Lost.
            assert_eq!(card.begins, [2, 1], "tiled_all={tiled_all}");
            assert_eq!(card.ends, [2, 1], "tiled_all={tiled_all}");
            assert_eq!(card.lost, [1, 0], "tiled_all={tiled_all}");
            if tiled_all {
                // Case A: armed probe tile must NOT emit Staged before restart, so only Phase 2 stages.
                assert_eq!(card.staged[0], vec![100], "armed lane 0 must stage only Phase 2");
                assert_eq!(card.staged[1], vec![100], "unarmed lane 1 stages once");
            } else {
                // Case B: armed probe step_parked row must NOT be reported in LaneEvent::Wrote.
                assert_eq!(card.wrote_prompt[0], 1, "armed lane 0 must report only Phase 2 prompt row");
                assert_eq!(card.wrote_prompt[1], 1, "unarmed lane 1 reports its 1 prompt row");
            }
            assert_eq!(card.wrote_reply, [2, 2], "both lanes report exact reply rows (max_new - 1, tiled_all={tiled_all})");
        }
    }
}
