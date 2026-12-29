//! The staging: the one set of caches a family's prompt programs read into, and what moves between it and a lane.

use super::*;

/// Largest single staging copy, and copies per program (as prefix parking runs them).
pub(in crate::engine) const STAGE_COPY: u64 = 32 << 20;
pub(in crate::engine) const STAGE_COPIES_PER_PROGRAM: usize = 32;

/// What moves between the staging and one lane, as `(staging, lane)` pairs of equal size.
#[derive(Default)]
pub(in crate::engine) struct StagePairs {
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
    pub(in crate::engine) fn pages(&self) -> Result<usize> {
        let sum = |lists: &[Vec<(Span, Span)>]| lists.iter().map(|list| copy_pages(list, self.within)).sum::<Result<usize>>();
        Ok(sum(&self.save)? + sum(&self.load)? + 2 * (sum(&self.chunks)? + copy_pages(&self.spared, self.within)?))
    }
}

/// Planned staging copies for one pair list: pitched transfers via the shared checked planner
/// when enclosing allocations are supplied (Gemma, Inkling, Qwen3, Qwen4), or the separate
/// linear fallback otherwise (Muse).
enum StagePlan<'a> {
    Pitched(Vec<direct_prefix::Transfer>),
    Linear(&'a [(Span, Span)]),
}

impl<'a> StagePlan<'a> {
    #[cfg_attr(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"), track_caller)]
    fn new(pairs: &'a [(Span, Span)], within: Option<[Span; 2]>) -> Result<Self> {
        Ok(match within {
            Some(within) => Self::Pitched(direct_prefix::transfers(pairs, within)?),
            None => Self::Linear(pairs),
        })
    }

    fn pages(&self) -> Result<usize> {
        match self {
            Self::Pitched(transfers) => Ok(transfers.len()),
            Self::Linear(pairs) => Ok(stage_pieces(pairs, true)?.len()),
        }
    }

    fn prepare(&self, session: &mut DagSession, save: bool) -> Result<Vec<PreparedDag>> {
        match self {
            Self::Pitched(transfers) => direct_prefix::programs(session, transfers, save),
            Self::Linear(pairs) => linear_stage_programs(session, pairs, save),
        }
    }

    fn prepare_both(&self, session: &mut DagSession) -> Result<[Vec<PreparedDag>; 2]> {
        direct_prefix::both_ways(session, |s, is_save| self.prepare(s, is_save))
    }
}

/// Command pages of the copies of `pairs`, one way.
#[cfg_attr(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"), track_caller)]
pub(in crate::engine) fn copy_pages(pairs: &[(Span, Span)], within: Option<[Span; 2]>) -> Result<usize> {
    StagePlan::new(pairs, within)?.pages()
}

/// Copy programs between the staging and one lane, one way: the state in each form, then one set
/// per chunk. Rows `0..r` take a form of the state, chunks `0..ceil(r / chunk rows)` and the spared
/// rows, in that order.
pub(super) struct StageCopies {
    pub(super) state: Vec<Vec<PreparedDag>>,
    pub(super) chunks: Vec<Vec<PreparedDag>>,
    pub(super) spared: Vec<PreparedDag>,
}

impl StageCopies {
    /// `form`: that of the state (`None`: the rows alone).
    pub(super) fn programs(&self, rows: usize, chunk_rows: usize, form: Option<usize>) -> impl Iterator<Item = &PreparedDag> {
        let n = rows.div_ceil(chunk_rows).min(self.chunks.len());
        form.and_then(|f| self.state.get(f)).into_iter().chain(&self.chunks[..n]).flatten().chain(&self.spared)
    }

    pub(super) fn release(self, session: &mut DagSession) {
        for d in self.state.into_iter().chain(self.chunks).flatten().chain(self.spared) {
            let _ = session.release(d);
        }
    }
}

/// `(src, dst)` pieces of at most [`STAGE_COPY`] bytes, `save`: staging to lane, else back.
// TODO(rusty-bends-overhaul): the pieces of a pair tile it exactly, in order, src and dst alike.
pub(in crate::engine) fn stage_pieces(pairs: &[(Span, Span)], save: bool) -> Result<Vec<(Span, Span)>> {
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

fn linear_stage_programs(session: &mut DagSession, pairs: &[(Span, Span)], save: bool) -> Result<Vec<PreparedDag>> {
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

/// The copies of `pairs`, one way (`save`: from the first of each to the second).
pub(in crate::engine) fn stage_programs(session: &mut DagSession, pairs: &[(Span, Span)], within: Option<[Span; 2]>, save: bool) -> Result<Vec<PreparedDag>> {
    StagePlan::new(pairs, within)?.prepare(session, save)
}

/// The `[save, load]` copies of `pairs`, planning once and reusing the planned transfers for both
/// directions.
pub(in crate::engine) fn stage_both(session: &mut DagSession, pairs: &[(Span, Span)], within: Option<[Span; 2]>) -> Result<[Vec<PreparedDag>; 2]> {
    StagePlan::new(pairs, within)?.prepare_both(session)
}

/// The staging of one engine: which lane's rows it holds, and per lane the copies out of it
/// (`save`) and into it (`load`).
pub(in crate::engine) struct LaneStage {
    pub(super) chunk_rows: usize,
    pub(super) save: Vec<StageCopies>,
    pub(super) load: Vec<StageCopies>,
    /// `[save, load]` of the staging's state and each kept position's place.
    pub(super) kept: Vec<[Vec<PreparedDag>; 2]>,
    pub(super) held: Staging,
    /// The form of the state held (see [`StagePairs`]).
    pub(super) form: usize,
}

impl LaneStage {
    /// The copies of every place, the `lanes` and then the `shelves`; `pairs`: what moves for a place. A
    /// chunk holds `chunk_rows` rows. `kept`: the staging's state (in form 0, or in the one its caller
    /// asks a slot for) and its place, of every position kept with one; the shelves' are the last, `forms`
    /// of each. Shelves whose copies the command space has no room for are left out ([`Self::places`]).
    pub(in crate::engine) fn prepare(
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
            let chunks: Vec<StagePlan<'_>> = p.chunks.iter().map(|list| StagePlan::new(list, p.within)).collect::<Result<_>>()?;
            let spared = StagePlan::new(&p.spared, p.within)?;
            for (way, state, is_save) in [(&mut save, &p.save, true), (&mut load, &p.load, false)] {
                let state = state.iter().map(|pairs| stage_programs(session, pairs, p.within, is_save)).collect::<Result<Vec<_>>>()?;
                let chunks = chunks.iter().map(|plan| plan.prepare(session, is_save)).collect::<Result<Vec<_>>>()?;
                way.push(StageCopies { state, chunks, spared: spared.prepare(session, is_save)? });
            }
        }
        let forms = if kept.is_empty() { 0 } else { forms };
        let (of_lanes, of_shelves) = kept.split_at(kept.len().checked_sub(shelves * forms).ok_or("shelves without places for a state")?);
        let mut kept = of_lanes
            .iter()
            .map(|pairs| {
                let plan = StagePlan::new(pairs, within)?;
                Ok([plan.prepare(session, true)?, plan.prepare(session, false)?])
            })
            .collect::<Result<Vec<_>>>()?;
        let (parked, full) = direct_prefix::as_many(session, shelves as u64, |session, i| {
            let p = pairs(lanes + i)?;
            let mut lists: Vec<(&[(Span, Span)], Option<[Span; 2]>)> = p.chunks.iter().map(|c| (c.as_slice(), p.within)).collect();
            lists.extend(of_shelves[i * forms..][..forms].iter().map(|s| (s.as_slice(), within)));
            // (all planned before the first program is prepared: a refused plan leaves none to give back)
            let plans: Vec<StagePlan<'_>> = lists.into_iter().map(|(list, within)| StagePlan::new(list, within)).collect::<Result<_>>()?;
            let mut done = Vec::new();
            for plan in &plans {
                match plan.prepare_both(session) {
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
    pub(in crate::engine) fn chunk_rows(&self) -> u64 {
        self.chunk_rows as u64
    }

    /// The places it has copies of: the lanes and the shelves behind them.
    pub(in crate::engine) fn places(&self) -> usize {
        self.save.len()
    }

    /// The staging takes lane `lane`'s rows `0..rows` for its next tile, and the lane whose rows it
    /// held gets them back. `form`: the one lane `lane`'s state was saved in. Whether the prompt
    /// starts here (`rows` is 0): the staging then holds what the last one left.
    pub(in crate::engine) fn stage(&mut self, session: &mut DagSession, lane: usize, rows: usize, form: usize) -> Result<bool> {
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
    pub(in crate::engine) fn resume(&mut self, session: &mut DagSession, lane: usize, from: usize, rows: usize, slot: usize, form: usize) -> Result<()> {
        let moves = self.held.stage(lane, rows)?;
        let out = moves.save.into_iter().flat_map(|(held, r)| self.save[held].programs(r, self.chunk_rows, Some(self.form)));
        let back = self.load[from].programs(rows, self.chunk_rows, None);
        let state = self.kept.get(slot).into_iter().flat_map(|k| &k[1]);
        run_all(session, out.chain(back).chain(state).collect())?;
        self.form = form;
        Ok(())
    }

    /// The form of the state held.
    pub(in crate::engine) fn form(&self) -> usize {
        self.form
    }

    /// Copies the first `rows` rows of place `from` to place `to`, which no step writes to, and the state
    /// (in form 0) between the slots `state`: through the staging, and the lane whose rows it held gets them back.
    // TODO(rusty-bends-overhaul): the rows lie inside the caches of both places, and the staging holds
    // no lane's rows afterwards.
    pub(in crate::engine) fn park(&mut self, session: &mut DagSession, from: usize, to: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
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
    pub(in crate::engine) fn keep(&self, session: &mut DagSession, slot: usize) -> Result<()> {
        run_all(session, self.kept.get(slot).into_iter().flat_map(|k| &k[0]).collect())
    }

    /// A tile read lane `lane`'s rows up to `rows` and left the state in `form`.
    pub(in crate::engine) fn read(&mut self, lane: usize, rows: usize, form: usize) -> Result<()> {
        self.held.read(lane, rows)?;
        self.form = form;
        Ok(())
    }

    /// Lane `lane`'s prompt rows `0..rows` are all read: copies them, and the state in `form`,
    /// into its own caches.
    pub(in crate::engine) fn done(&mut self, session: &mut DagSession, lane: usize, rows: usize, form: usize) -> Result<()> {
        let (lane, rows) = self.held.done(lane, rows)?;
        run_all(session, self.save[lane].programs(rows, self.chunk_rows, Some(form)).collect())
    }

    /// Lane `lane`'s prompt is read no further. The rows read so far go to its own caches if the
    /// staging holds them, and what it then still holds is the state behind them (`true`).
    pub(in crate::engine) fn stopped(&mut self, session: &mut DagSession, lane: usize) -> Result<bool> {
        let rows = self.held.0.filter(|h| h.0 == lane).map(|h| h.1);
        self.held.dropped(lane);
        if let Some(rows) = rows.filter(|&r| r > 0) {
            run_all(session, self.save[lane].programs(rows, self.chunk_rows, None).collect())?;
        }
        Ok(rows.is_some())
    }

    /// Whether the staging holds the rows of lane `lane`'s prompt.
    pub(in crate::engine) fn holds(&self, lane: usize) -> bool {
        self.held.0.is_some_and(|(held, _)| held == lane)
    }

    /// The lane whose rows the staging holds gets them back, and it holds none.
    // TODO(rusty-bends-overhaul): afterwards nothing reads the staging's rows before a stage loads them.
    pub(in crate::engine) fn leave(&mut self, session: &mut DagSession) -> Result<()> {
        let held = self.held.0.take();
        run_all(session, held.into_iter().flat_map(|(lane, rows)| self.save[lane].programs(rows, self.chunk_rows, Some(self.form))).collect())
    }

    /// Lane `lane`'s prompt is given up: the staging holds nothing of it to keep.
    pub(in crate::engine) fn dropped(&mut self, lane: usize) {
        self.held.dropped(lane);
    }

    pub(in crate::engine) fn release(self, session: &mut DagSession) {
        for c in self.save.into_iter().chain(self.load) {
            c.release(session);
        }
        for d in self.kept.into_iter().flatten().flatten() {
            let _ = session.release(d);
        }
    }
}

pub(super) fn run_all(session: &mut DagSession, programs: Vec<&PreparedDag>) -> Result<()> {
    if !programs.is_empty() {
        crate::engine::direct_trace::run_drained(session, &programs)?;
    }
    Ok(())
}

/// The lane whose prompt rows `0..rows` the staging caches hold.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(in crate::engine) struct Staging(pub(super) Option<(usize, usize)>);

/// The copies that stage a lane: lane `save.0`'s rows `0..save.1` out of the staging caches into
/// that lane's own, then lane `load.0`'s rows `0..load.1` in.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct StageMoves {
    pub(super) save: Option<(usize, usize)>,
    pub(super) load: Option<(usize, usize)>,
}

impl Staging {
    /// The staging caches are to hold lane `lane`'s rows `0..rows` for its next tile.
    // TODO(rusty-bends-overhaul): after `stage(lane, rows)` the staging caches hold exactly lane
    // `lane`'s rows 0..rows, and every lane whose held rows they lost has them in its own caches.
    pub(super) fn stage(&mut self, lane: usize, rows: usize) -> std::result::Result<StageMoves, String> {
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
    pub(super) fn read(&mut self, lane: usize, rows: usize) -> std::result::Result<(), String> {
        match self.0 {
            Some((held, r)) if held == lane && r < rows => {
                self.0 = Some((lane, rows));
                Ok(())
            }
            other => Err(format!("lane {lane} read a tile to row {rows}, staged {other:?}")),
        }
    }

    /// Lane `lane`'s prompt rows `0..rows` are all read: the copy into its own caches.
    pub(super) fn done(&mut self, lane: usize, rows: usize) -> std::result::Result<(usize, usize), String> {
        if self.0 != Some((lane, rows)) {
            return Err(format!("lane {lane} ends its prompt at row {rows}, staged {:?}", self.0));
        }
        self.0 = None;
        Ok((lane, rows))
    }

    /// Lane `lane`'s prompt was cancelled: the staging caches hold nothing to keep.
    pub(super) fn dropped(&mut self, lane: usize) {
        if self.0.is_some_and(|(held, _)| held == lane) {
            self.0 = None;
        }
    }
}

/// Tiles left of a prompt with `rows` tiled rows of which `done` are read.
pub(in crate::engine) fn tiles_left(rows: usize, done: usize, tile: usize) -> u64 {
    rows.saturating_sub(done).div_ceil(tile) as u64
}
