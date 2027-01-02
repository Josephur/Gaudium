//! The observatory of a load with several lanes.
//!
//! The reader of one lane takes a step's rows where the step left them, until the next program writes
//! over them. Several lanes step together or in turn and never pause, so here a small program of the
//! card copies the first cache line of every layer's rows to one place behind each step ([`Copies`]).
//! The NIC core reads them there, lane after lane, while the next programs run. As long as it does, the
//! lines of a further step are not copied, and the records of that step say that the reader was busy.
//!
//! Each lane has the records of its own requests ([`Records`]), numbered and timed as those of one lane.
use crate::threads::{self, JoinHandle};
use super::super::{
    lanes::{LaneEvent, Shape, StepPlanes, Stepped},
    Lanes, TapSource, View,
};
use super::{
    fw,
    gather::{
        align_copy_span, extract_lane_routes, prepare_gather, prepare_shared_routes, reduce_cells,
        run_dags, run_dags_chained, skip, FlightGuard, Owned,
    },
    wire, Did, DirectLink, Gathered, Kind, Model, Output, Reports, ResidentBuffer, Run, Sample,
    Span, Step, TIMEOUT,
};
use crate::{
    engine::{direct_prefix::one_way, direct_trace::take_reports},
    nic::cores::CoreLink,
    verified as v,
};
use g2cf_exec::{
    arena::CACHE_LINE,
    runtime::dag::{DagSession, PreparedDag},
};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::AtomicUsize,
        mpsc::{sync_channel, RecvTimeoutError, SyncSender, TrySendError},
        Arc,
    },
    time::{Duration, Instant},
};

/// The most rows of a step that are copied.
const MOST: u64 = 64;
/// How long the end of a request waits for its last records.
const END_WAIT: Duration = Duration::from_millis(20);

/// The rows of each lane that are copied of a step with `each` of every one of `lanes`.
// TODO(proof #1217): at least one row of every lane, no more than the step has of it or the
// firmware reads at once, and those of all lanes fit the place.
fn taken(each: u64, lanes: u64) -> u64 {
    each.min(u64::from(fw::OBS_ROWS)).min((MOST / lanes.max(1)).max(1))
}

/// Bytes of the place the lines of a step go to: the lines of a row, one for each layer, lie side by
/// side, and the rows as far apart as the firmware expects them.
pub(in crate::engine::insight::direct) fn place_bytes(lanes: Lanes) -> u64 {
    lanes.rows.min(MOST.max(lanes.count)) * u64::from(fw::OBS_STRIDE)
}

/// Where line `(row, layer)` of the place lies in it.
fn line_at(row: u64, layer: u64) -> u64 {
    row * u64::from(fw::OBS_STRIDE) + layer * CACHE_LINE
}

/// Splits `views` (one `(buffer, span)` per layer) into per-buffer `(buffer, [(src, dst)])` copy
/// groups for rows `rows`, keeping each layer's destination at `line_at(to, layer)` in `place`.
/// When all layers share one buffer (the unsteered case), returns a single group (zero extra DAGs).
// TODO(proof #1217): every `(row, layer)` appears once in exactly one group, inside its
// source buffer and inside `place`, so every layer lands at `line_at(to, layer)`.
fn lines_by_buffer<B: Copy + PartialEq>(
    views: &[(B, Span)],
    contains: impl Fn(B, Span) -> bool,
    stride: u64,
    rows: &[u64],
    place: Span,
) -> Result<Vec<(B, Vec<(Span, Span)>)>, String> {
    if views.is_empty() {
        return Err("the observatory watches a model without layers".into());
    }
    if views.len() as u64 * CACHE_LINE > u64::from(fw::OBS_STRIDE) {
        return Err(format!("the lines of {} layers are longer than a row of the observatory", views.len()));
    }
    for &(buf, span) in views {
        if !contains(buf, span) {
            return Err("a layer's rows lie outside their buffer".into());
        }
    }
    let of = |span: Span, at: u64| span.subspan(at, CACHE_LINE).map_err(|e| format!("a row the observatory reads: {e}"));
    let mut groups: Vec<(B, Vec<(Span, Span)>)> = Vec::new();
    for (to, row) in (0..).zip(rows) {
        for (layer, &(buf, plane)) in (0..).zip(views) {
            let pair = (of(plane, row * stride)?, of(place, line_at(to, layer))?);
            if let Some((_, moves)) = groups.iter_mut().find(|(b, _)| *b == buf) {
                moves.push(pair);
            } else {
                groups.push((buf, vec![pair]));
            }
        }
    }
    Ok(groups)
}

/// The first line of rows `rows` of every plane, `stride` bytes a row, and where each goes in `place`.
// TODO(proof #1217): the line of every layer and row comes once, to a place of its own.
#[cfg(test)]
fn lines(planes: &[Span], stride: u64, rows: &[u64], place: Span) -> Result<Vec<(Span, Span)>, String> {
    if planes.len() as u64 * CACHE_LINE > u64::from(fw::OBS_STRIDE) {
        return Err(format!("the lines of {} layers are longer than a row of the observatory", planes.len()));
    }
    let of = |span: Span, at: u64| span.subspan(at, CACHE_LINE).map_err(|e| format!("a row the observatory reads: {e}"));
    let mut out = Vec::with_capacity(planes.len() * rows.len());
    for (to, row) in (0..).zip(rows) {
        for (layer, &plane) in (0..).zip(planes) {
            out.push((of(plane, row * stride)?, of(place, line_at(to, layer))?));
        }
    }
    Ok(out)
}

/// What the firmware is told of the lines of a lane whose first row lies at `address`.
// TODO(proof #1217): every address is a line of the place, which lies inside one ARC window.
fn layer_words(address: u64, layers: u64) -> Vec<u32> {
    (0..layers).map(|layer| address + line_at(0, layer)).flat_map(|a| [a as u32, (a >> 32) as u32]).collect()
}

/// The rows of a lane in the place. They stay there as long as one of these is alive.
struct Copied {
    address: u64,
    rows: u32,
    _lease: Arc<()>,
}

/// The copies of the steps' lines, and the place they share.
struct Copies<P> {
    /// The programs of each copy, run in order.
    kinds: Vec<Vec<P>>,
    /// The copy of each kind of step a lane takes alone, by lane.
    own: BTreeMap<(StepPlanes, usize), usize>,
    /// The copy of each kind of step several lanes take together.
    sets: BTreeMap<Shape, usize>,
    /// The lanes of the load.
    lanes: usize,
    /// The address of the place.
    place: u64,
    /// Held by everyone who may still read there.
    lease: Arc<()>,
    /// Whether the place has the lines of the last program (`None`: nobody asked for them yet).
    held: Option<bool>,
}

impl<P> Copies<P> {
    /// The lines of lane `lane`'s rows of the last program, a step `of`, which `run` copies. The lanes of
    /// one program share a copy. `None`: the reader still takes what lies there.
    // TODO(proof #1217): no line is written over while the reader may still take it, and none is
    // told of before all programs of its copy ran.
    fn copied(&mut self, of: StepPlanes, lane: usize, run: impl FnMut(&P) -> Result<(), String>) -> Result<Option<Copied>, String> {
        let part = of.part(self.lanes, lane);
        let at = part.and_then(|(shape, _)| match of {
            StepPlanes::Shared(_) | StepPlanes::Set { .. } => self.sets.get(&shape),
            // (a source whose planes do not depend on the parity binds them once, under `false`)
            StepPlanes::Own { width, .. } => self.own.get(&(of, lane)).or_else(|| self.own.get(&(StepPlanes::Own { width, odd: false }, lane))),
        });
        let (Some(((n, each), place)), Some(programs)) = (part, at.and_then(|&i| self.kinds.get(i))) else {
            return Err(format!("no rows are watched of {of:?} of lane {lane}"));
        };
        let held = match self.held {
            Some(held) => held,
            None => {
                let free = Arc::get_mut(&mut self.lease).is_some();
                if free {
                    programs.iter().try_for_each(run)?;
                }
                *self.held.insert(free)
            }
        };
        let rows = taken(each.into(), n.into());
        Ok(held.then(|| Copied { address: self.place + line_at(place * rows, 0), rows: rows as u32, _lease: Arc::clone(&self.lease) }))
    }

    /// Returns this step's copy programs when the place is free and no copy has run yet for the
    /// current step, allowing `LaneObserver::told` to chain `Copies` and `LaneGather` into one
    /// streamed submission.
    fn ready_programs(&mut self, of: StepPlanes, lane: usize) -> Option<&[P]> {
        if self.held.is_some() || Arc::get_mut(&mut self.lease).is_none() {
            return None;
        }
        let (shape, _) = of.part(self.lanes, lane)?;
        let at = match of {
            StepPlanes::Shared(_) | StepPlanes::Set { .. } => self.sets.get(&shape),
            StepPlanes::Own { width, .. } => self
                .own
                .get(&(of, lane))
                .or_else(|| self.own.get(&(StepPlanes::Own { width, odd: false }, lane))),
        };
        at.and_then(|&i| self.kinds.get(i)).map(Vec::as_slice)
    }
}

impl Copies<PreparedDag> {
    /// Makes the copies of every kind of step `source` names, for `lanes` lanes of a model whose rows are
    /// `stride` bytes apart. `place`: where the lines go, and its buffer.
    fn prepare(model: &Model, source: &dyn TapSource, lanes: usize, place: View, session: &mut DagSession) -> Result<Self, String> {
        // (asked for before steps with rows at the same addresses are taken for the same)
        let mut planes = |of: &dyn Fn(u64) -> Result<View, String>| -> Result<Owned, String> {
            let views = (0..model.layers as u64).map(of).collect::<Result<Vec<_>, _>>()?;
            if views.is_empty() {
                return Err("the observatory watches a model without layers".into());
            }
            if views.iter().any(|(b, s)| !b.span().contains(*s)) {
                return Err("a layer's rows lie outside their buffer".into());
            }
            Owned::of(session, views)
        };
        // Where the rows of a copy lie, and which of them it takes.
        let (mut kinds, mut own, mut sets): (Vec<(Owned, Vec<u64>)>, _, _) = (Vec::new(), BTreeMap::new(), BTreeMap::new());
        for (lane, width) in (0..lanes).flat_map(|lane| source.widths().into_iter().map(move |width| (lane, width))) {
            for &odd in source.parities() {
                let views = planes(&|unit| source.hidden(unit, lane, width, odd))?;
                let rows: Vec<u64> = (0..taken(width.into(), 1)).collect();
                // (a narrow step writes the first rows of the widest one's planes)
                let i = kinds.iter().position(|k| k.0.begins() == views.begins()).unwrap_or(kinds.len());
                if i == kinds.len() {
                    kinds.push((views, rows));
                } else if kinds[i].1.len() < rows.len() {
                    kinds[i] = (views, rows);
                }
                own.insert((StepPlanes::Own { width, odd }, lane), i);
            }
        }
        for shape @ (n, each) in source.sets(lanes as u32) {
            let views = planes(&|unit| source.hidden_of_set(unit, shape))?;
            let took = taken(each.into(), n.into());
            let rows: Vec<u64> = (0..u64::from(n)).flat_map(|place| (0..took).map(move |row| place * u64::from(each) + row)).collect();
            // (steps of several shapes may leave their rows in the same places)
            let i = kinds.iter().position(|k| k.1 == rows && k.0.begins() == views.begins()).unwrap_or(kinds.len());
            if i == kinds.len() {
                kinds.push((views, rows));
            }
            sets.insert(shape, i);
        }
        let (held_in, place) = place;
        let mut copies = Vec::with_capacity(kinds.len());
        for (views, rows) in kinds {
            let groups = lines_by_buffer(views.planes(), |b: ResidentBuffer, s| b.span().contains(s), model.stride, &rows, place)?;
            let mut dags = Vec::new();
            for (buffer, moves) in groups {
                dags.extend(one_way(session, &moves, [buffer.span(), held_in.span()]).map_err(|e| format!("the observatory's copy of a step: {e}"))?);
            }
            copies.push(dags);
        }
        Ok(Self { kinds: copies, own, sets, lanes, place: place.address(), lease: Arc::new(()), held: None })
    }
}

enum Told {
    Step(Step, Option<Copied>, Gathered),
    Flush(SyncSender<Result<(), String>>),
    Close,
}

/// What a lane does.
struct Watched {
    /// Whether it has a request.
    busy: bool,
    run: Run,
    clock: Instant,
    reused: u64,
    /// The programs that read its prompt, the model's and the drafter's.
    read: [Reports; 2],
    /// The drafter's programs that made the drafts its next step verifies.
    drafts: Reports,
}

impl Watched {
    fn of(busy: bool, run: Run, reused: u64) -> Self {
        Self { busy, run, clock: Instant::now(), reused, read: Default::default(), drafts: Reports::default() }
    }
}

/// The records of the lanes' requests, on the way to the thread that writes them.

struct Records {
    lanes: Vec<Watched>,
    tx: threads::SyncSender<Told>,
    worker: Option<JoinHandle<Result<(), String>>>,
}

impl Records {
    fn start(lanes: usize, worker: impl FnOnce(threads::Receiver<Told>) -> Result<(), String> + Send + 'static) -> Result<Self, String> {
        let (tx, rx) = threads::sync_channel(16 * lanes);
        let worker = threads::spawn_on(std::thread::Builder::new().name("direct-observer".into()), move || worker(rx)).map_err(|e| e.to_string())?;
        Ok(Self { lanes: (0..lanes).map(|_| Watched::of(false, Run::default(), 0)).collect(), tx, worker: Some(worker) })
    }

    fn begins(&mut self, lane: usize, prompt: usize, reused: usize) {
        let lanes = self.lanes.len();
        if let Some(of) = self.lanes.get_mut(lane) {
            *of = Watched::of(true, Run::of(prompt, Some([lane, lanes])), reused as u64);
        }
    }

    /// Programs that `took` this read rows of lane `lane`'s prompt.
    fn reads(&mut self, lane: usize, took: &[Reports; 2]) {
        if let Some(of) = self.lanes.get_mut(lane) {
            of.read.iter_mut().zip(took).for_each(|(sum, took)| sum.join(took));
        }
    }

    /// Lane `lane`'s prompt is read and the first token of its reply chosen.
    fn read(&mut self, lane: usize) {
        let Some(of) = self.lanes.get_mut(lane).filter(|of| of.busy && of.run.step == 0) else { return };
        let [target, draft] = of.read;
        let did = Did { position: 0, rows: of.run.prompt as u32, committed: 1, reused: of.reused, target, draft };
        let step = of.run.next(of.clock.elapsed(), did);
        self.send(lane, step, None, Gathered::None);
    }

    /// Lane `lane` had `each` rows in a program whose reports these are, and kept `r.rows` of them.
    fn stepped(&mut self, r: Stepped, each: u32, [target, mut draft]: [Reports; 2], copy: Option<Copied>, gathered: Gathered) {
        self.read(r.lane);
        let Some(of) = self.lanes.get_mut(r.lane).filter(|of| of.busy) else { return };
        draft.join(&std::mem::take(&mut of.drafts));
        let did = Did { position: r.pos, rows: each, committed: r.rows, reused: 0, target, draft };
        let step = of.run.next(of.clock.elapsed(), did);
        self.send(r.lane, step, copy, gathered);
    }

    fn send(&mut self, lane: usize, step: Step, copy: Option<Copied>, gathered: Gathered) {
        if let Err(TrySendError::Full(Told::Step(step, _, _))) = self.tx.try_send(Told::Step(step, copy, gathered)) {
            self.lanes[lane].run.tail = Some(step);
        }
    }

    /// The request of lane `lane` is over: its last records are handed over.
    fn ends(&mut self, lane: usize) -> Result<(), String> {
        let Some(of) = self.lanes.get_mut(lane).filter(|of| of.busy) else { return Ok(()) };
        of.busy = false;
        let gone = "observer worker stopped";
        let worker = self.worker.as_ref().ok_or(gone)?;
        if let Some(step) = of.run.tail.take() {
            threads::send_to(worker, &self.tx, Told::Step(step, None, Gathered::None)).map_err(|_| gone)?;
        }
        let (tx, rx) = sync_channel(1);
        threads::send_to(worker, &self.tx, Told::Flush(tx)).map_err(|_| gone)?;
        match rx.recv_timeout(END_WAIT) {
            Ok(written) => written,
            // (the other lanes do not wait for a slow reader: these records follow later)
            Err(RecvTimeoutError::Timeout) => Ok(()),
            Err(RecvTimeoutError::Disconnected) => Err(gone.into()),
        }
    }

    fn close(&mut self) -> Result<(), String> {
        let Some(worker) = self.worker.take() else { return Ok(()) };
        let _ = threads::send_to(&worker, &self.tx, Told::Close);
        threads::wait(worker).map_err(|_| "observer worker panicked".to_string())?
    }
}

impl Drop for Records {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Tells the core which rows it reads from now on: `rows` of a lane, the first at `address`.
fn tell(core: &mut CoreLink, model: &Model, (address, rows): (u64, u32)) -> Result<(), String> {
    let ask = [fw::OBS_DENSE, model.layers as u32, rows, 0];
    core.request(fw::REQ_OBS_CONFIG, ask, &layer_words(address, model.layers as u64), TIMEOUT).map(drop)
}

/// Reads the rows of `copy`. `told`: the address and the rows the core was told of last.
// TODO(proof #1217): the core never reads other rows than those of `copy`, and one that failed
// is asked nothing more.
fn read(core: &mut CoreLink, model: &Model, told: &mut (u64, u32), copy: &Copied) -> Sample {
    let (at, start) = ((copy.address, copy.rows), Instant::now());
    if *told != at {
        if tell(core, model, at).is_err() {
            return Sample::empty("fault");
        }
        *told = at;
    }
    let Ok(ack) = core.request(fw::REQ_OBS_STEP, [copy.rows, 0, 0, 0], &[], TIMEOUT) else {
        return Sample::empty("fault");
    };
    let mut sample = Sample::checked(model, copy.rows, core.results(model.words(copy.rows)), ack.extra);
    sample.elapsed = start.elapsed();
    sample.ticks = ack.value;
    sample
}

/// Max lanes for which dense per-lane cell gathers are prepared (higher lane counts keep
/// `bf16_peaks` alone so command pages and per-step latency stay bounded).
const MAX_CELL_LANES: usize = 8;

/// Planned eDMA gather for multi-lane routed `L{l}_rid` (all lanes) or dense `cells` (<= 8 lanes).
/// Runs synchronously on the decode thread's `DagSession` right after target drain; guarded by
/// `generation` (incremented on every `LaneEvent::Runs`) and `FlightGuard`.
struct LaneGather {
    staging: ResidentBuffer,
    /// The lanes of the load.
    lanes: usize,
    kind: LaneGatherKind,
    in_flight: Arc<AtomicUsize>,
    limit: usize,
    stopped: bool,
}

enum LaneGatherKind {
    Routes {
        shared: BTreeMap<Shape, (Vec<PreparedDag>, usize)>,
        own_programs: Vec<Vec<PreparedDag>>,
        own_of: BTreeMap<(StepPlanes, usize), usize>,
        cached_shared: Option<(Shape, usize, Vec<u8>, Arc<FlightGuard>)>,
        cached_own: Option<((StepPlanes, usize), Vec<u8>, Arc<FlightGuard>)>,
        row_bytes: usize,
        own_copy: usize,
        layers: usize,
    },
    Cells {
        /// By the place a lane has in the step.
        shared: BTreeMap<(Shape, u64), Vec<PreparedDag>>,
        own: BTreeMap<(StepPlanes, usize), Vec<PreparedDag>>,
        row_bytes: usize,
        layers: usize,
    },
}

impl LaneGather {
    fn prepare(
        session: &mut DagSession,
        model: &Model,
        source: &dyn TapSource,
        lanes: usize,
        staging_limit: u64,
    ) -> Result<Option<Self>, String> {
        if model.kind == Kind::Routed {
            Self::prepare_routes(session, model, source, lanes, staging_limit)
        } else if lanes <= MAX_CELL_LANES && model.hidden > 0 {
            Self::prepare_cells(session, model, source, lanes, staging_limit)
        } else {
            Ok(None)
        }
    }

    fn prepare_routes(
        session: &mut DagSession,
        model: &Model,
        source: &dyn TapSource,
        lanes: usize,
        staging_limit: u64,
    ) -> Result<Option<Self>, String> {
        if model.top_k == 0 {
            return Ok(None);
        }
        let row_bytes = (model.top_k as u64) * 4;
        let own_copy = row_bytes.next_multiple_of(CACHE_LINE);
        let own_widths = source.widths();
        // Verify source actually exposes `L{l}_rid` tensors before allocating.
        let mut shared_views = Vec::new();
        for shape in source.sets(lanes as u32) {
            let mut layers = Vec::with_capacity(model.layers);
            for l in 0..model.layers as u64 {
                let Some(v) = source.routes_of_set(l, shape)? else {
                    return Ok(None);
                };
                layers.push(v);
            }
            shared_views.push((shape, Owned::of(session, layers)?));
        }
        let mut own_views: Vec<((StepPlanes, usize), Owned)> = Vec::new();
        for lane in 0..lanes {
            for &width in &own_widths {
                for &odd in source.parities() {
                    let mut layers = Vec::with_capacity(model.layers);
                    for l in 0..model.layers as u64 {
                        let Some(v) = source.routes(l, lane, width, odd)? else {
                            return Ok(None);
                        };
                        if v.1.bytes() < row_bytes {
                            return Err(format!("short Direct route tensor at layer {l}"));
                        }
                        layers.push(v);
                    }
                    let aligned = Owned::of(session, layers)?.cut(|(buf, span)| align_copy_span(buf, span, own_copy))?;
                    own_views.push(((StepPlanes::Own { width, odd }, lane), aligned));
                }
            }
        }
        if shared_views.is_empty() && own_views.is_empty() {
            return Ok(None);
        }
        // Deduplicate own step sources by exact span addresses (all lanes share the same own scratch).
        let mut unique_own: Vec<(Vec<u64>, Owned)> = Vec::new();
        let mut own_map: Vec<((StepPlanes, usize), usize)> = Vec::new();
        for (key, views) in own_views {
            let addrs = views.begins();
            let idx = unique_own
                .iter()
                .position(|(a, _)| *a == addrs)
                .unwrap_or_else(|| {
                    unique_own.push((addrs, views));
                    unique_own.len() - 1
                });
            own_map.push((key, idx));
        }
        let max_shared_copy = shared_views
            .iter()
            .map(|((n, each), _)| {
                u64::from(*n)
                    .checked_mul(u64::from(*each))
                    .and_then(|n| n.checked_mul(row_bytes))
                    .and_then(|n| n.checked_next_multiple_of(CACHE_LINE))
            })
            .try_fold(0u64, |acc, v| Some(acc.max(v?)))
            .ok_or("Direct lane route staging overflow")?;
        let total_shared = (model.layers as u64)
            .checked_mul(max_shared_copy)
            .ok_or("Direct lane route staging overflow")?;
        let total_own = (model.layers as u64)
            .checked_mul(own_copy)
            .ok_or("Direct lane route staging overflow")?;
        let alloc_bytes = total_shared
            .max(total_own)
            .checked_next_multiple_of(4096)
            .ok_or("Direct lane route staging page overflow")?;
        if alloc_bytes > staging_limit {
            eprintln!(
                "[gaudium] Direct lane route gather skipped: needs {alloc_bytes} B > planned {staging_limit} B"
            );
            return Ok(None);
        }
        // Upper-bound pre-check: 1 page/layer/program can be needed when layer spans are not
        // evenly spaced (Inkling 2 48L 4-lane 4 kinds measured 684 pages including Copies;
        // Qwen4 40L 4-lane 3 kinds measured 243 pages). On mid-build command-space exhaustion
        // we release all partial DAGs below and fall back to activation peaks.
        let need_pages = (shared_views.len() + unique_own.len()) * model.layers.min(4) + 64;
        if session.free_command_pages() < need_pages {
            eprintln!(
                "[gaudium] Direct lane route gather skipped: {} command pages free (need >= {need_pages})",
                session.free_command_pages()
            );
            return Ok(None);
        }
        let staging = session.alloc_hbm(alloc_bytes).map_err(|e| e.to_string())?;
        let mut shared = BTreeMap::new();
        for (shape @ (n, each), layers) in shared_views {
            match prepare_shared_routes(session, &layers, n as usize, each, row_bytes, staging) {
                Ok(built) => {
                    shared.insert(shape, built);
                }
                Err(why) => {
                    skip(session, "Direct lane route gather", why, shared.into_values().flat_map(|(p, _)| p))?;
                    return Ok(None);
                }
            }
        }
        let mut own_programs = Vec::with_capacity(unique_own.len());
        for (_, views) in unique_own {
            match prepare_gather(session, &views, staging, 0, own_copy) {
                Ok(progs) => own_programs.push(progs),
                Err(why) => {
                    let made = shared.into_values().flat_map(|(p, _)| p).chain(own_programs.into_iter().flatten());
                    skip(session, "Direct lane route gather", why, made)?;
                    return Ok(None);
                }
            }
        }
        let own_of: BTreeMap<(StepPlanes, usize), usize> = own_map.into_iter().collect();
        Ok(Some(Self {
            staging,
            lanes,
            kind: LaneGatherKind::Routes {
                shared,
                own_programs,
                own_of,
                cached_shared: None,
                cached_own: None,
                row_bytes: row_bytes as usize,
                own_copy: own_copy as usize,
                layers: model.layers,
            },
            in_flight: Arc::new(AtomicUsize::new(0)),
            // Shared steps take one step-level FlightGuard shared by all lanes of the step.
            limit: 4,
            stopped: false,
        }))
    }

    fn prepare_cells(
        session: &mut DagSession,
        model: &Model,
        source: &dyn TapSource,
        lanes: usize,
        staging_limit: u64,
    ) -> Result<Option<Self>, String> {
        let row_bytes = ((model.hidden as u64) * 2).next_multiple_of(CACHE_LINE);
        if row_bytes > model.stride {
            return Ok(None);
        }
        let total = (model.layers as u64)
            .checked_mul(row_bytes)
            .ok_or("Direct lane cell staging overflow")?;
        let alloc_bytes = total
            .checked_next_multiple_of(4096)
            .ok_or("Direct lane cell staging page overflow")?;
        if alloc_bytes > staging_limit {
            return Ok(None);
        }
        let shapes = source.sets(lanes as u32);
        let own_widths = source.widths();
        let parities = source.parities();
        let need_pages = (shapes.iter().map(|s| s.0 as usize).sum::<usize>() + own_widths.len() * parities.len()) * 4 + 64;
        if session.free_command_pages() < need_pages {
            eprintln!(
                "[gaudium] Direct lane cell gather skipped: {} command pages free (need ~{need_pages})",
                session.free_command_pages()
            );
            return Ok(None);
        }
        // (every plane is asked for before the first program is prepared)
        let mut planes = |of: &dyn Fn(u64) -> Result<View, String>| -> Result<Owned, String> {
            Owned::of(session, (0..model.layers as u64).map(of).collect::<Result<_, _>>()?)
        };
        let part = |views: &Owned, off: u64| views.cut(|(_, span)| span.subspan(off, row_bytes).map_err(|e| e.to_string()));
        let shared_views = shapes.into_iter().map(|shape| Ok((shape, planes(&|u| source.hidden_of_set(u, shape))?))).collect::<Result<Vec<_>, String>>()?;
        let mut own_views = BTreeMap::new();
        for lane in 0..lanes {
            for &width in &own_widths {
                for &odd in parities {
                    let rows = planes(&|u| source.hidden(u, lane, width, odd))?;
                    own_views.insert((StepPlanes::Own { width, odd }, lane), part(&rows, 0)?);
                }
            }
        }
        let staging = session.alloc_hbm(alloc_bytes).map_err(|e| e.to_string())?;
        let mut shared = BTreeMap::new();
        for (shape @ (n, each), layer_views) in shared_views {
            for place in 0..u64::from(n) {
                let srcs = part(&layer_views, place * u64::from(each) * model.stride)?;
                match prepare_gather(session, &srcs, staging, 0, row_bytes) {
                    Ok(programs) => {
                        shared.insert((shape, place), programs);
                    }
                    Err(why) => {
                        skip(session, "Direct lane cell gather", why, shared.into_values().flatten())?;
                        return Ok(None);
                    }
                }
            }
        }
        let mut own = BTreeMap::new();
        for lane in 0..lanes {
            for &width in &own_widths {
                for &odd in parities {
                    // Only prepare if command pages remain ample; on shortage skip own cells cleanly.
                    if session.free_command_pages() < 32 {
                        break;
                    }
                    let key = (StepPlanes::Own { width, odd }, lane);
                    match prepare_gather(session, &own_views[&key], staging, 0, row_bytes) {
                        Ok(programs) => {
                            own.insert(key, programs);
                        }
                        Err(why) => {
                            skip(session, "Direct lane own cell gather", why, [])?;
                            break;
                        }
                    }
                }
            }
        }
        Ok(Some(Self {
            staging,
            lanes,
            kind: LaneGatherKind::Cells {
                shared,
                own,
                row_bytes: row_bytes as usize,
                layers: model.layers,
            },
            in_flight: Arc::new(AtomicUsize::new(0)),
            limit: lanes.min(MAX_CELL_LANES),
            stopped: false,
        }))
    }

    fn reset_step(&mut self) {
        if let LaneGatherKind::Routes { cached_shared, cached_own, .. } = &mut self.kind {
            *cached_shared = None;
            *cached_own = None;
        }
    }

    /// Chains `Copies` (`prefix`) and this step's route gather into a single streamed submission
    /// (`run_sequence_streamed`), caching the downloaded routes for `capture`. Returns `Ok(true)`
    /// when `prefix` ran (so the caller marks `copies.held = Some(true)`).
    fn run_prefixed(
        &mut self,
        session: &mut DagSession,
        prefix: &[PreparedDag],
        of: StepPlanes,
        lane: usize,
        generation: &u64,
    ) -> Result<bool, String> {
        if self.stopped {
            return Ok(false);
        }
        let gen_before = *generation;
        let LaneGatherKind::Routes {
            shared,
            own_programs,
            own_of,
            cached_shared,
            cached_own,
            own_copy,
            layers,
            ..
        } = &mut self.kind
        else {
            return Ok(false);
        };
        match of {
            StepPlanes::Shared(_) | StepPlanes::Set { .. } => {
                let Some((shape, _)) = of.part(self.lanes, lane) else {
                    return Ok(false);
                };
                if cached_shared.as_ref().is_some_and(|(s, ..)| *s == shape) {
                    return Ok(false);
                }
                let Some((programs, layer_stride)) = shared.get(&shape) else {
                    return Ok(false);
                };
                let Some(guard) = FlightGuard::try_acquire(&self.in_flight, self.limit) else {
                    return Ok(false);
                };
                if let Err(why) = run_dags_chained(session, prefix, programs) {
                    self.stopped = true;
                    eprintln!("[gaudium] Direct lane route gather stopped: {why}");
                    return Err(why);
                }
                let bytes = (*layers * *layer_stride) as u64;
                let all = match session.download_range(self.staging, 0, bytes) {
                    Ok(b) => b,
                    Err(why) => {
                        self.stopped = true;
                        eprintln!("[gaudium] Direct lane route download stopped: {why}");
                        return Ok(true);
                    }
                };
                if *generation == gen_before {
                    *cached_shared = Some((shape, *layer_stride, all, Arc::new(guard)));
                }
                Ok(true)
            }
            StepPlanes::Own { width, odd } => {
                let key = (StepPlanes::Own { width, odd }, lane);
                if cached_own.as_ref().is_some_and(|(k, ..)| *k == key) {
                    return Ok(false);
                }
                let fallback = (StepPlanes::Own { width, odd: false }, lane);
                let Some(&idx) = own_of.get(&key).or_else(|| own_of.get(&fallback)) else {
                    return Ok(false);
                };
                let Some(guard) = FlightGuard::try_acquire(&self.in_flight, self.limit) else {
                    return Ok(false);
                };
                if let Err(why) = run_dags_chained(session, prefix, &own_programs[idx]) {
                    self.stopped = true;
                    eprintln!("[gaudium] Direct lane route gather stopped: {why}");
                    return Err(why);
                }
                let bytes = (*layers * *own_copy) as u64;
                let data = match session.download_range(self.staging, 0, bytes) {
                    Ok(b) => b,
                    Err(why) => {
                        self.stopped = true;
                        eprintln!("[gaudium] Direct lane route download stopped: {why}");
                        return Ok(true);
                    }
                };
                if *generation == gen_before {
                    *cached_own = Some((key, data, Arc::new(guard)));
                }
                Ok(true)
            }
        }
    }

    // TODO(proof #1217): `gen_before == gen_after` ensures no new step overwrote the
    // gathered rows; every returned buffer is a private host copy of one step.
    fn capture(
        &mut self,
        session: &mut DagSession,
        of: StepPlanes,
        lane: usize,
        generation: &u64,
    ) -> Gathered {
        if self.stopped {
            return Gathered::Missing("fault");
        }
        let Some((shape, place)) = of.part(self.lanes, lane) else {
            return Gathered::Missing("invalid");
        };
        let gen_before = *generation;
        match &mut self.kind {
            LaneGatherKind::Routes {
                shared,
                own_programs,
                own_of,
                cached_shared,
                cached_own,
                row_bytes,
                own_copy,
                layers,
            } => {
                let (slice, stride, guard) = match of {
                    StepPlanes::Shared(_) | StepPlanes::Set { .. } => {
                        if cached_shared.as_ref().is_none_or(|(s, ..)| *s != shape) {
                            let Some(guard) = FlightGuard::try_acquire(&self.in_flight, self.limit) else {
                                return Gathered::Missing("busy");
                            };
                            let Some((programs, layer_stride)) = shared.get(&shape) else {
                                return Gathered::Missing("busy");
                            };
                            if let Err(why) = run_dags(session, programs) {
                                self.stopped = true;
                                eprintln!("[gaudium] Direct lane route gather stopped: {why}");
                                return Gathered::Missing("fault");
                            }
                            let bytes = (*layers * *layer_stride) as u64;
                            let all = match session.download_range(self.staging, 0, bytes) {
                                Ok(b) => b,
                                Err(why) => {
                                    self.stopped = true;
                                    eprintln!("[gaudium] Direct lane route download stopped: {why}");
                                    return Gathered::Missing("fault");
                                }
                            };
                            *cached_shared = Some((shape, *layer_stride, all, Arc::new(guard)));
                        }
                        let Some((_, layer_stride, all, guard)) = cached_shared.as_ref() else {
                            return Gathered::Missing("busy");
                        };
                        (
                            extract_lane_routes(all, *layers, shape.0 as usize, shape.1, place as usize, *row_bytes, *layer_stride),
                            *row_bytes,
                            Arc::clone(guard),
                        )
                    }
                    StepPlanes::Own { width, odd } => {
                        let key = (StepPlanes::Own { width, odd }, lane);
                        if let Some((_, data, guard)) = cached_own.take().filter(|(k, ..)| *k == key) {
                            (Some(data), *own_copy, guard)
                        } else {
                            let Some(guard) = FlightGuard::try_acquire(&self.in_flight, self.limit) else {
                                return Gathered::Missing("busy");
                            };
                            let fallback = (StepPlanes::Own { width, odd: false }, lane);
                            let Some(&idx) = own_of.get(&key).or_else(|| own_of.get(&fallback)) else {
                                return Gathered::Missing("busy");
                            };
                            if let Err(why) = run_dags(session, &own_programs[idx]) {
                                self.stopped = true;
                                eprintln!("[gaudium] Direct lane route gather stopped: {why}");
                                return Gathered::Missing("fault");
                            }
                            let bytes = (*layers * *own_copy) as u64;
                            let data = match session.download_range(self.staging, 0, bytes) {
                                Ok(b) => Some(b),
                                Err(why) => {
                                    self.stopped = true;
                                    eprintln!("[gaudium] Direct lane route download stopped: {why}");
                                    return Gathered::Missing("fault");
                                }
                            };
                            (data, *own_copy, Arc::new(guard))
                        }
                    }
                };
                if *generation != gen_before {
                    return Gathered::Missing("late");
                }
                match slice {
                    Some(bytes) => Gathered::Bytes {
                        bytes,
                        row_bytes: stride,
                        _guard: guard,
                    },
                    None => Gathered::Missing("invalid"),
                }
            }
            LaneGatherKind::Cells { shared, own, row_bytes, layers } => {
                let Some(guard) = FlightGuard::try_acquire(&self.in_flight, self.limit) else {
                    return Gathered::Missing("busy");
                };
                let programs = match of {
                    StepPlanes::Shared(_) | StepPlanes::Set { .. } => shared.get(&(shape, place)),
                    StepPlanes::Own { width, odd } => own
                        .get(&(StepPlanes::Own { width, odd }, lane))
                        .or_else(|| own.get(&(StepPlanes::Own { width, odd: false }, lane))),
                };
                let Some(programs) = programs else {
                    return Gathered::Missing("busy");
                };
                if let Err(why) = run_dags(session, programs) {
                    self.stopped = true;
                    eprintln!("[gaudium] Direct lane cell gather stopped: {why}");
                    return Gathered::Missing("fault");
                }
                let bytes = (*layers * *row_bytes) as u64;
                let data = match session.download_range(self.staging, 0, bytes) {
                    Ok(b) => b,
                    Err(why) => {
                        self.stopped = true;
                        eprintln!("[gaudium] Direct lane cell download stopped: {why}");
                        return Gathered::Missing("fault");
                    }
                };
                if *generation != gen_before {
                    return Gathered::Missing("late");
                }
                Gathered::Bytes {
                    bytes: data,
                    row_bytes: *row_bytes,
                    _guard: Arc::new(guard),
                }
            }
        }
    }
}

fn work(rx: threads::Receiver<Told>, model: &Model, mut link: DirectLink, mut told: (u64, u32), mut output: Output) -> Result<(), String> {
    for message in rx {
        match message {
            Told::Step(step, copy, gathered) => {
                let mut sample = match copy {
                    // (the place is free again behind this)
                    Some(copy) => read(&mut link.0, model, &mut told, &copy),
                    None => Sample::empty(if step.step == 0 {
                        "prefill"
                    } else if matches!(gathered, Gathered::Missing("idle")) {
                        "idle"
                    } else {
                        "busy"
                    }),
                };
                if step.step != 0 {
                    if model.kind == Kind::Routed && model.has_peaks {
                        sample = match gathered {
                            Gathered::Bytes { bytes, row_bytes, .. } => {
                                Sample::from_gathered_routes(model, sample, Some(&bytes), row_bytes, "busy")
                            }
                            Gathered::Missing(st) => Sample::from_gathered_routes(model, sample, None, 0, st),
                            Gathered::None => Sample::from_gathered_routes(model, sample, None, 0, "busy"),
                        };
                    } else if model.kind == Kind::Dense && sample.status == "ok" {
                        if let Gathered::Bytes { bytes, row_bytes, .. } = gathered {
                            sample.cells = reduce_cells(&bytes, model.layers, model.hidden, row_bytes, 0);
                        }
                    }
                }
                output.put(step.json(model, sample));
            }
            Told::Flush(done) => {
                let _ = done.send(output.result.clone());
            }
            Told::Close => break,
        }
    }
    output.closed(link.close())
}

/// One outstanding reply at most. A timeout retires both ends so a late
/// reply can never release a later wait.
type CopyReply = (SyncSender<Result<(), String>>, std::sync::mpsc::Receiver<Result<(), String>>);

pub(crate) struct LaneObserver<P = PreparedDag> {
    records: Records,
    buffered_reply: Option<CopyReply>,
    copies: Copies<P>,
    gather: Option<LaneGather>,
    generation: u64,
    /// What the last step took, once a lane of it was told of.
    took: Option<[Reports; 2]>,
    /// The lanes that had rows there: what the drafter runs behind it is for their next step.
    wrote: Vec<usize>,
}

impl LaneObserver {
    /// Starts to watch the `lanes` lanes of `model`, whose steps leave every layer's rows where `source`
    /// says. `place`: [`place_bytes`] inside one ARC window, and the buffer that holds them.
    pub(in crate::engine::insight::direct) fn start(
        model: Model,
        source: &dyn TapSource,
        lanes: usize,
        place: View,
        staging_limit: u64,
        session: &mut DagSession,
        fd: i32,
    ) -> Result<Self, String> {
        let (_, span) = place;
        let fits = model.has_peaks
            && (1..=fw::OBS_LAYERS as usize).contains(&model.layers)
            && model.words(fw::OBS_ROWS) <= fw::RESULT_WORDS as usize
            && 2 * model.layers <= fw::PARAM_WORDS as usize
            && model.stride >= CACHE_LINE
            && model.stride.is_multiple_of(CACHE_LINE)
            && place.0.span().contains(span)
            && wire::in_device_range(span.address(), span.bytes())
            && v::nc_in_window(span.address(), span.bytes(), fw::WIN_SPAN);
        if !fits {
            return Err(format!("the observatory cannot watch {} layers of {} bytes a row on {lanes} lanes", model.layers, model.stride));
        }
        let mut model = model.with_sram_peak(session);
        let before = session.free_command_pages();
        let copies = Copies::prepare(&model, source, lanes, place, session)?;
        let gather = LaneGather::prepare(session, &model, source, lanes, staging_limit)?;
        if model.kind == Kind::Routed && gather.is_none() {
            // Never fail a load when route gathering could not fit command pages; fall back cleanly.
            eprintln!("[gaudium] Direct lane observatory falling back to activation peaks only for {}", model.name);
            model.fallback_to_peaks();
        }
        let mut link = DirectLink::open(fd, fw::ARC_OBSERVER, fw::ROLE_OBSERVER)?;
        // (a core that refuses the place ends the start)
        let told = (copies.place, 1);
        tell(&mut link.0, &model, told)?;
        let output = Output::open()?;
        eprintln!(
            "[gaudium] Direct observatory on NIC ARC {} ({} {}, {:?}, {lanes} lanes, {} layers, {} kinds of steps in {} command pages{})",
            fw::ARC_OBSERVER,
            model.name,
            model.precision,
            model.kind,
            model.layers,
            copies.kinds.len(),
            before - session.free_command_pages(),
            if gather.is_some() {
                if model.kind == Kind::Routed { ", routes+peaks" } else { ", cells" }
            } else {
                ""
            },
        );
        let records = Records::start(lanes, move |rx| work(rx, &model, link, told, output))?;
        Ok(Self { records, buffered_reply: None, copies, gather, generation: 0, took: None, wrote: vec![] })
    }

    /// What the lane loop says. `of`: where the last program left its rows ([`LaneEvent::Wrote`]).
    pub(crate) fn told(&mut self, session: &mut DagSession, event: LaneEvent<'_>, of: StepPlanes) -> Result<(), String> {
        let watched = crate::observatory::is_watched();
        if watched {
            if let LaneEvent::Wrote(rows) = event {
                if let Some(first) = rows.iter().find(|r| r.rows > 0 && r.reply) {
                    if let (Some(copy_dags), Some(g)) =
                        (self.copies.ready_programs(of, first.lane), self.gather.as_mut())
                    {
                        if g.run_prefixed(session, copy_dags, of, first.lane, &self.generation)? {
                            self.copies.held = Some(true);
                        }
                    }
                }
            }
        }
        let mut gather_session = Some(session);
        self.hears_with_watch(event, of, watched, &mut gather_session, |session, program| {
            session.as_mut().unwrap().run_streamed(program).map(drop).map_err(|e| e.to_string())
        })
    }

    /// Ends the reader. Its core has let go of the device's memory when this returns.
    pub(crate) fn close(mut self) -> Result<(), String> {
        self.records.close()
    }
}

impl<P> LaneObserver<P> {
    /// Some callers publish several already-computed rows consecutively.
    /// There is no compute gap for the reader between them. Allow one short
    /// handoff, only when the previous watched row still owns the copy.
    /// A full queue or timeout leaves the lease intact. The next sample
    /// reports busy if the reader is still using the buffer.
    pub(crate) fn before_buffered_row(&mut self) {
        if Arc::get_mut(&mut self.copies.lease).is_some() {
            return;
        }
        // A prior timeout can leave an older row leased even after an
        // intervening busy step. Only Copies::copied can authorize a write.
        let (tx, rx) = self.buffered_reply.get_or_insert_with(|| sync_channel(1));
        if self.records.tx.try_send(Told::Flush(tx.clone())).is_ok()
            && rx.recv_timeout(Duration::from_millis(4)).is_err()
        {
            self.buffered_reply = None;
        }
    }

    /// What the counted programs took since the last call. Behind a step the drafter made the drafts of
    /// the next one: they are kept for the lanes that had rows there.
    // TODO(proof #1217): drafts made behind a step count once, in the next step of each lane that
    // had rows in it and still has its request.
    fn reports(&mut self) -> [Reports; 2] {
        let mut took = take_reports();
        if !self.wrote.is_empty() {
            let drafts = std::mem::take(&mut took[1]);
            for lane in self.wrote.drain(..) {
                self.records.lanes[lane].drafts = drafts;
            }
        }
        took
    }

    /// [`Self::told`], with what copies the rows of a step (defaulting `watched = true` for tests).
    #[cfg(test)]
    fn hears(
        &mut self,
        event: LaneEvent<'_>,
        of: StepPlanes,
        session: &mut Option<&mut DagSession>,
        copy: impl FnMut(&mut Option<&mut DagSession>, &P) -> Result<(), String>,
    ) -> Result<(), String> {
        self.hears_with_watch(event, of, true, session, copy)
    }

    /// [`Self::told`], gating both `Copies::copied` and `LaneGather::capture` on `watched` BEFORE
    /// any copy starts so an unwatched server pays zero copy/gather/NIC work per step.
    // TODO(proof #1217): a counted program that read rows of a prompt or ran a step is in the
    // record of the lanes it did that for, and in no other's; when `!watched` no copy program runs
    // and no uncopied line is handed to the reader.
    fn hears_with_watch(
        &mut self,
        event: LaneEvent<'_>,
        of: StepPlanes,
        watched: bool,
        session: &mut Option<&mut DagSession>,
        mut copy: impl FnMut(&mut Option<&mut DagSession>, &P) -> Result<(), String>,
    ) -> Result<(), String> {
        match event {
            LaneEvent::Begins { lane, prompt, reused, tap, .. } => {
                self.records.begins(lane, prompt, reused);
                if let Some(record) = self.records.lanes.get_mut(lane) {
                    record.run.job = tap.and_then(|t| t.job());
                }
            }
            LaneEvent::Runs => {
                self.generation = self.generation.wrapping_add(1);
                if let Some(g) = &mut self.gather {
                    g.reset_step();
                }
                (self.took, self.copies.held) = (None, None);
                self.reports();
            }
            // (what ran before is no part of what the staging takes)
            LaneEvent::Stages { .. } => drop(self.reports()),
            LaneEvent::Staged { lane, .. } | LaneEvent::Read { lane, .. } => {
                let took = self.reports();
                self.records.reads(lane, &took);
            }
            LaneEvent::First { lane } => self.records.read(lane),
            LaneEvent::Wrote(rows) => {
                let took = *self.took.get_or_insert_with(take_reports);
                for &r in rows.iter().filter(|r| r.rows > 0) {
                    if r.lane >= self.records.lanes.len() {
                        return Err(format!("rows of no lane: {r:?}"));
                    }
                    if r.reply {
                        let (lines, gathered) = if watched {
                            let lines = self.copies.copied(of, r.lane, |p| copy(session, p))?;
                            let gathered = match (session.as_deref_mut(), self.gather.as_mut()) {
                                (Some(s), Some(g)) => g.capture(s, of, r.lane, &self.generation),
                                _ => Gathered::None,
                            };
                            (lines, gathered)
                        } else {
                            (None, Gathered::Missing("idle"))
                        };
                        let (StepPlanes::Own { width: each, .. } | StepPlanes::Shared(each) | StepPlanes::Set { each, .. }) = of;
                        self.records.stepped(r, each, took, lines, gathered);
                    } else {
                        // (this step read the end of a prompt)
                        self.records.reads(r.lane, &took);
                    }
                    self.wrote.push(r.lane);
                }
            }
            LaneEvent::Ends { lane } => {
                self.wrote.retain(|&l| l != lane);
                self.records.ends(lane)?;
            }
            LaneEvent::Lost { .. } => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{engine::direct_trace, nic::cores::played};
    use g2cf_exec::{arena::Arena, runtime::dag::RunReport};
    use std::{collections::BTreeSet, sync::mpsc::Receiver};

    const HBM: u64 = 0x1001_6000_8000_0000;
    const STRIDE: u64 = fw::OBS_STRIDE as u64;

    #[test]
    fn the_lines_of_every_lane_are_where_the_firmware_looks_for_them() {
        // (steps of one row and of several, up to more than are read at once, and rows of other widths
        // than the firmware's own)
        for (count, each, layers, stride) in [(2, 1, 4, 7680), (4, 1, 64, STRIDE), (4, 8, 36, 8192), (4, 20, 48, 7680), (8, 5, 52, 13312), (16, 3, 26, 3072), (64, 1, 2, 4096)] {
            let lanes = Lanes { count, rows: count * each };
            let n = taken(each, count);
            assert!(n >= 1 && n <= each && n <= u64::from(fw::OBS_ROWS));
            let slab = Arena::hbm(HBM, 1 << 30).unwrap().backing();
            let place = slab.subspan(STRIDE, place_bytes(lanes)).unwrap();
            let plane = |layer: u64| slab.subspan((1 << 20) + layer * (count * each * stride + 512), count * each * stride).unwrap();
            let planes: Vec<Span> = (0..layers).map(plane).collect();
            let rows: Vec<u64> = (0..count).flat_map(|lane| (0..n).map(move |row| lane * each + row)).collect();
            let moves = lines(&planes, stride, &rows, place).unwrap();
            assert_eq!(moves.len() as u64, layers * count * n);
            assert!(moves.iter().all(|(from, to)| place.contains(*to) && from.bytes() == CACHE_LINE && to.bytes() == CACHE_LINE));
            assert_eq!(moves.iter().map(|m| m.1.address()).collect::<BTreeSet<_>>().len(), moves.len(), "two lines in one place");
            let from: BTreeMap<u64, u64> = moves.iter().map(|(from, to)| (to.address(), from.address())).collect();
            for lane in 0..count {
                let words = layer_words(place.address() + line_at(lane * n, 0), layers);
                assert_eq!(words.len() as u64, 2 * layers);
                for (layer, a) in (0..).zip(words.chunks(2)) {
                    let base = u64::from(a[0]) | u64::from(a[1]) << 32;
                    // (row `r` of a layer is read `r` strides behind its first one)
                    for r in 0..n {
                        assert_eq!(from[&(base + r * STRIDE)], plane(layer).address() + (lane * each + r) * stride, "lane {lane} layer {layer} row {r}");
                    }
                }
            }
        }
        // a step one lane takes alone fits the same place
        for (count, width) in [(4, 5), (4, 1), (2, 16), (16, 20)] {
            assert!(taken(width, 1) * STRIDE <= place_bytes(Lanes { count, rows: count * width }));
        }
        let slab = Arena::hbm(HBM, 1 << 20).unwrap().backing();
        assert!(lines(&[slab; 81], 4096, &[0], slab).is_err(), "more layers than a row of the place has lines");
        assert!(lines(&[slab.subspan(0, 4096).unwrap()], 4096, &[1], slab).is_err(), "a row behind the plane");
    }

    #[test]
    fn a_step_is_copied_once_and_not_while_the_reader_has_the_last() {
        let own = |width, odd| StepPlanes::Own { width, odd };
        let mut copies = Copies {
            // (the lines of the wide step are more than one program copies)
            kinds: vec![vec!['a'], vec!['b', 'c'], vec!['d']],
            own: BTreeMap::from([((own(5, false), 2), 1), ((own(1, false), 2), 1)]),
            sets: BTreeMap::from([((4, 1), 0), ((4, 5), 1), ((2, 5), 2)]),
            lanes: 4,
            place: HBM,
            lease: Arc::new(()),
            held: None,
        };
        let mut ran = Vec::new();
        let mut step = |copies: &mut Copies<char>, of, lane| copies.copied(of, lane, |&p| Ok(ran.push(p))).map(|c| c.map(|c| (c.address - HBM, c.rows, c)));
        // the lanes of one program share a copy, and each has its rows there
        let first = step(&mut copies, StepPlanes::Shared(5), 0).unwrap().unwrap();
        let last = step(&mut copies, StepPlanes::Shared(5), 3).unwrap().unwrap();
        assert_eq!([(first.0, first.1), (last.0, last.1)], [(0, 5), (15 * STRIDE, 5)]);
        drop(first);
        // the reader still has a lane's rows: the next program's are not copied, for none of its lanes
        copies.held = None;
        assert!(step(&mut copies, StepPlanes::Shared(1), 0).unwrap().is_none());
        drop(last);
        assert!(step(&mut copies, StepPlanes::Shared(1), 1).unwrap().is_none(), "half a step");
        copies.held = None;
        let one = step(&mut copies, StepPlanes::Shared(1), 1).unwrap().unwrap();
        assert_eq!((one.0, one.1), (STRIDE, 1));
        drop(one);
        // a step of its own: at the front, whatever its parity, and no more rows than it has
        for (of, rows) in [(own(5, true), 5), (own(1, false), 1), (own(1, true), 1)] {
            copies.held = None;
            let alone = step(&mut copies, of, 2).unwrap().unwrap();
            assert_eq!((alone.0, alone.1), (0, rows));
        }
        copies.held = None;
        assert!(step(&mut copies, own(5, false), 1).is_err(), "a lane whose steps are not watched");
        // a step of two of the lanes: theirs are the places from the front on, and no other lane has one
        let two = StepPlanes::Set { each: 5, lanes: 0b1010 };
        for (lane, at) in [(3, 5 * STRIDE), (1, 0)] {
            let part = step(&mut copies, two, lane).unwrap().unwrap();
            assert_eq!((part.0, part.1), (at, 5));
        }
        assert!(step(&mut copies, two, 2).is_err(), "a lane that had no part in the step");
        assert!(step(&mut copies, StepPlanes::Set { each: 1, lanes: 0b11 }, 0).is_err(), "a shape that is not watched");
        assert_eq!(ran, ['b', 'c', 'a', 'b', 'c', 'b', 'c', 'b', 'c', 'd']);
        copies.held = None;
        // (a copy that failed is not held, nor one that stopped half way)
        for bad in ['b', 'c'] {
            let run = |&p: &char| if p == bad { Err("no card".into()) } else { Ok(()) };
            assert!(copies.copied(StepPlanes::Shared(5), 0, run).is_err() && copies.held.is_none());
        }
    }

    #[test]
    fn the_core_is_told_of_a_lane_s_rows_before_it_reads_them() {
        const LAYERS: usize = 3;
        let model = Model::dense("somewhere/a-model", "BF16", LAYERS, 4096);
        let asked = std::sync::Mutex::new(Vec::new());
        // (a core that takes four rows at most, and reads the number of the layer and of the row)
        let core = |kind: u32, a: [u32; 4], params: &[u32]| {
            let first = u64::from(params[0]) | u64::from(params[1]) << 32;
            asked.lock().unwrap().push(if kind == fw::REQ_OBS_CONFIG { ('t', first - HBM, a[2]) } else { ('r', 0, a[0]) });
            let rows = if kind == fw::REQ_OBS_CONFIG { a[2] } else { a[0] } as u16;
            let peaks: Vec<u16> = (0..LAYERS as u16).flat_map(|layer| (0..rows).map(move |row| 0x3f80 + 16 * layer + row)).collect();
            let words = peaks.chunks(2).map(|p| u32::from(p[0]) | u32::from(*p.get(1).unwrap_or(&0)) << 16).collect();
            (if rows > 4 { fw::REFUSED_ARG } else { fw::OK }, words)
        };
        played(fw::ROLE_OBSERVER, core, |core| {
            let mut told = (HBM, 1);
            tell(core, &model, told).unwrap();
            let mut at = |row: u64, rows| read(core, &model, &mut told, &Copied { address: HBM + line_at(row, 0), rows, _lease: Arc::new(()) });
            // lanes in turn, a lane twice, and one that has more rows now
            for (row, rows) in [(0, 1), (1, 1), (1, 1), (0, 1), (0, 4)] {
                let sample = at(row, rows);
                assert_eq!(sample.status, "ok");
                let (sampled, peaks) = sample.peaks.unwrap();
                assert_eq!((peaks.len(), sampled), (LAYERS * rows as usize, rows));
            }
            // a refusal ends the core's work: it is asked nothing more
            assert_eq!([at(0, 5).status, at(0, 4).status, at(1, 1).status], ["fault"; 3]);
        });
        let (t, r) = (|row: u64, rows| ('t', row * STRIDE, rows), |rows| ('r', 0, rows));
        assert_eq!(asked.into_inner().unwrap(), [t(0, 1), r(1), t(1, 1), r(1), r(1), t(0, 1), r(1), t(0, 4), r(4), t(0, 5)]);
    }

    /// The records that come out: run, lane, step, position, rows, committed, dropped.
    type Seen = Vec<(Arc<str>, [usize; 2], u64, usize, u32, usize, u64)>;

    fn records(lanes: usize, open: bool) -> (Records, SyncSender<()>, Receiver<Seen>) {
        let ((gate, block), (tx, rx)) = (sync_channel(1), sync_channel(1));
        if open {
            gate.send(()).unwrap();
        }
        let worker = move |told: threads::Receiver<Told>| {
            block.recv().unwrap();
            let mut seen = Seen::new();
            for message in told {
                match message {
                    Told::Step(s, _, _) => seen.push((s.run, s.lane.unwrap(), s.step, s.position, s.rows, s.committed, s.dropped)),
                    // (the asker waits for a moment only)
                    Told::Flush(done) => drop(done.send(Ok(()))),
                    Told::Close => break,
                }
            }
            tx.send(seen).unwrap();
            Ok(())
        };
        (Records::start(lanes, worker).unwrap(), gate, rx)
    }

    #[test]
    fn every_lane_has_the_records_of_its_own_requests() {
        let (mut r, _gate, seen) = records(3, true);
        let stepped = |lane, pos, rows| Stepped { lane, pos, rows, reply: true };
        r.begins(0, 9, 4);
        r.begins(2, 5, 0);
        r.read(0);
        r.stepped(stepped(0, 9, 1), 1, <[Reports; 2]>::default(), None, Gathered::None);
        // (nobody said that the prompt of lane 2 was read: its first step does)
        r.stepped(stepped(2, 5, 2), 5, <[Reports; 2]>::default(), None, Gathered::None);
        r.stepped(stepped(0, 10, 3), 5, <[Reports; 2]>::default(), None, Gathered::None);
        r.read(0);
        r.ends(0).unwrap();
        // rows of a lane without a request, or of no lane at all
        r.stepped(stepped(0, 13, 1), 1, <[Reports; 2]>::default(), None, Gathered::None);
        r.stepped(stepped(1, 1, 1), 1, <[Reports; 2]>::default(), None, Gathered::None);
        r.stepped(stepped(3, 1, 1), 1, <[Reports; 2]>::default(), None, Gathered::None);
        r.begins(0, 2, 0);
        r.read(0);
        r.ends(0).unwrap();
        r.ends(0).unwrap();
        r.ends(2).unwrap();
        r.close().unwrap();
        let seen = seen.recv().unwrap();
        let of = |lane: usize| seen.iter().filter(move |s| s.1 == [lane, 3]).map(|s| (s.2, s.3, s.4, s.5)).collect::<Vec<_>>();
        assert_eq!(of(0), [(0, 0, 9, 1), (1, 9, 1, 1), (2, 10, 5, 3), (0, 0, 2, 1)]);
        assert_eq!(of(2), [(0, 0, 5, 1), (1, 5, 5, 2)]);
        assert_eq!(seen.len(), 6);
        assert_eq!(seen.iter().map(|s| &s.0).collect::<BTreeSet<_>>().len(), 3, "a run for each request");
    }

    const EACH: u32 = 5;

    /// An observer of `lanes` lanes that step together, and what comes out of it: the lane and the number of
    /// each record, and the counts of the model's programs and of the drafter's in it.
    fn listener(lanes: usize) -> (LaneObserver<char>, Receiver<Vec<(usize, u64, [u64; 2])>>) {
        let (tx, rx) = sync_channel(1);
        let worker = move |told: threads::Receiver<Told>| {
            let mut seen = Vec::new();
            for message in told {
                match message {
                    Told::Step(s, _, _) => seen.push((s.lane.unwrap()[0], s.step, [s.target, s.draft].map(|r| r.increments))),
                    // (the asker waits for a moment only)
                    Told::Flush(done) => drop(done.send(Ok(()))),
                    Told::Close => break,
                }
            }
            tx.send(seen).unwrap();
            Ok(())
        };
        let copies = Copies {
            kinds: vec![vec!['a']],
            own: BTreeMap::new(),
            sets: BTreeMap::from([((lanes as u32, EACH), 0)]),
            lanes,
            place: HBM,
            lease: Arc::new(()),
            held: None,
        };
        (LaneObserver { records: Records::start(lanes, worker).unwrap(), buffered_reply: None, copies, gather: None, generation: 0, took: None, wrote: vec![] }, rx)
    }

    /// A program of the model or of its drafter ran. Its count, a digit of its own, tells it in a sum.
    fn ran(draft: bool, count: u32) {
        let none = Duration::ZERO;
        let report = RunReport { sobs: [0; 8], compute_increments: count, doorbell: none, submit_to_drain: none, mme_patched: 0, mme_skipped: 0, mme_passthrough: 0 };
        direct_trace::count(&[report], usize::from(draft));
    }

    /// The loop's calls as it makes them, with the programs that run between them: drafts behind a round
    /// (for all its lanes at once), in a round of single steps, in the step itself, and in a prompt's tiles.
    #[test]
    fn a_program_counts_in_the_records_of_the_lanes_it_ran_for() {
        let (mut o, seen) = listener(3);
        take_reports();
        let mut say = |event: LaneEvent<'_>| o.hears(event, StepPlanes::Shared(EACH), &mut None, |_, _| Ok(()));
        let begins = |lane| LaneEvent::Begins { lane, tap: None, kept: 0, prompt: 9, reused: 0 };
        let wrote = |lane, rows| Stepped { lane, pos: 9, rows, reply: true };
        // a prompt: its pictures, a tile that ends with the drafter's own pass, and the last row's readout
        let prompt = |say: &mut dyn FnMut(LaneEvent<'_>) -> Result<(), String>, lane, count| {
            ran(false, 9_000_000);
            say(LaneEvent::Runs).unwrap();
            say(LaneEvent::Stages { lane: Some(lane) }).unwrap();
            ran(false, count);
            ran(true, count);
            say(LaneEvent::Staged { lane, rows: 8 }).unwrap();
            ran(false, 10 * count);
            say(LaneEvent::Read { lane, rows: 8 }).unwrap();
            say(LaneEvent::First { lane }).unwrap();
        };
        for lane in 0..2 {
            say(begins(lane)).unwrap();
            prompt(&mut say, lane, 1 + lane as u32);
        }
        // a round of two lanes, and the drafts for their next one
        say(LaneEvent::Runs).unwrap();
        ran(false, 100);
        say(LaneEvent::Wrote(&[wrote(0, 1)])).unwrap();
        say(LaneEvent::Wrote(&[wrote(1, 1)])).unwrap();
        ran(true, 1_000);
        // the prompt of the third lane comes in between
        say(begins(2)).unwrap();
        prompt(&mut say, 2, 3);
        say(LaneEvent::Runs).unwrap();
        ran(false, 200);
        for lane in 0..3 {
            say(LaneEvent::Wrote(&[wrote(lane, 2)])).unwrap();
        }
        // lane 1 ends, and the drafts are for the others. Its next request goes on behind kept rows
        say(LaneEvent::Ends { lane: 1 }).unwrap();
        ran(true, 2_000);
        say(begins(1)).unwrap();
        say(LaneEvent::Stages { lane: Some(1) }).unwrap();
        ran(false, 40);
        say(LaneEvent::Staged { lane: 1, rows: 6 }).unwrap();
        say(LaneEvent::First { lane: 1 }).unwrap();
        // a round of single steps, each with its drafts behind it
        for (lane, count) in [(0, 300), (1, 400), (2, 500)] {
            say(LaneEvent::Runs).unwrap();
            ran(false, count);
            say(LaneEvent::Wrote(&[wrote(lane, 1)])).unwrap();
            ran(true, 10_000 * (1 + lane as u32));
        }
        // drafts in the step itself, and a lane that reads the end of its prompt in it
        say(LaneEvent::Ends { lane: 2 }).unwrap();
        say(begins(2)).unwrap();
        say(LaneEvent::Runs).unwrap();
        ran(true, 5);
        ran(false, 600);
        say(LaneEvent::Wrote(&[wrote(0, 1), wrote(1, 0), Stepped { lane: 2, pos: 8, rows: 1, reply: false }])).unwrap();
        say(LaneEvent::First { lane: 2 }).unwrap();
        say(LaneEvent::Runs).unwrap();
        ran(false, 700);
        say(LaneEvent::Wrote(&[wrote(1, 1)])).unwrap();
        assert!(say(LaneEvent::Wrote(&[wrote(3, 1)])).is_err(), "rows of no lane");
        drop(o);
        let seen = seen.recv().unwrap();
        let of = |lane: usize| seen.iter().filter(move |s| s.0 == lane).map(|s| (s.1, s.2)).collect::<Vec<_>>();
        assert_eq!(of(0), [(0, [11, 1]), (1, [100, 0]), (2, [200, 1_000]), (3, [300, 2_000]), (4, [600, 10_005])]);
        // (the drafts of its single step wait for its next one, the round after)
        assert_eq!(of(1), [(0, [22, 2]), (1, [100, 0]), (2, [200, 1_000]), (0, [40, 0]), (1, [400, 0]), (2, [700, 20_000])]);
        assert_eq!(of(2), [(0, [33, 3]), (1, [200, 0]), (2, [500, 2_000]), (0, [600, 5])]);
    }

    #[test]
    fn the_records_of_an_ended_request_follow_when_nobody_read_them_in_time() {
        let (mut r, gate, seen) = records(1, false);
        r.begins(0, 3, 0);
        r.read(0);
        r.stepped(Stepped { lane: 0, pos: 3, rows: 1, reply: true }, 1, <[Reports; 2]>::default(), None, Gathered::None);
        r.ends(0).unwrap();
        gate.send(()).unwrap();
        r.close().unwrap();
        assert_eq!(seen.recv().unwrap().iter().map(|s| (s.2, s.6)).collect::<Vec<_>>(), [(0, 0), (1, 0)]);
    }

    #[test]
    fn no_lane_waits_for_a_slow_reader_and_the_lost_records_are_counted() {
        let (mut r, gate, seen) = records(2, false);
        for lane in 0..2 {
            r.begins(lane, 3, 0);
        }
        // (the line holds 32 records, and nobody takes one)
        let step = |r: &mut Records, lane, i: usize| r.stepped(Stepped { lane, pos: 3 + i, rows: 1, reply: true }, 1, <[Reports; 2]>::default(), None, Gathered::None);
        for i in 0..20 {
            step(&mut r, 0, i);
            step(&mut r, 1, i);
        }
        gate.send(()).unwrap();
        r.ends(1).unwrap();
        r.ends(0).unwrap();
        r.close().unwrap();
        let seen = seen.recv().unwrap();
        for lane in 0..2 {
            let of: Vec<_> = seen.iter().filter(|s| s.1[0] == lane).collect();
            let last = of.last().unwrap();
            assert_eq!((last.2, last.3), (20, 22), "the last step of lane {lane}");
            assert_eq!(last.6, 21 - of.len() as u64, "of 21 records of lane {lane}");
            assert!(last.6 > 0);
        }
    }

    #[test]
    fn a_late_completion_cannot_acknowledge_the_next_buffered_row() {
        let (mut o, recorded) = listener(2);
        o.before_buffered_row();
        assert!(o.buffered_reply.is_none());
        let held = Arc::clone(&o.copies.lease);
        for last in [Some(true), Some(false)] {
            // Hold the message until the wait has timed out. Restoring the
            // worker first also closes this queue if nothing was sent.
            let (tx, rx) = threads::sync_channel(1);
            let original = std::mem::replace(&mut o.records.tx, tx);
            o.copies.held = last;
            o.before_buffered_row();
            o.records.tx = original;
            let Told::Flush(done) = rx.recv().unwrap() else {
                panic!("expected copy wait");
            };
            assert!(done.send(Ok(())).is_err());
            assert!(o.buffered_reply.is_none());
            assert!(Arc::get_mut(&mut o.copies.lease).is_none());
        }
        drop(held);
        o.before_buffered_row();
        drop(o);
        assert!(recorded.recv().unwrap().is_empty());
    }

    #[test]
    fn unwatched_steps_skip_copies_and_mid_reply_toggle_recovers_cleanly() {
        let (tx, rx) = sync_channel(1);
        let (step_tx, step_rx) = sync_channel(16);
        let worker = move |told: threads::Receiver<Told>| {
            let mut seen = Vec::new();
            for message in told {
                match message {
                    Told::Step(s, copy, gathered) => {
                        let idle = matches!(gathered, Gathered::Missing("idle"));
                        let has_copy = copy.is_some();
                        drop(copy);
                        seen.push((s.step, has_copy, idle));
                        let _ = step_tx.send(s.step);
                    }
                    Told::Flush(done) => drop(done.send(Ok(()))),
                    Told::Close => break,
                }
            }
            tx.send(seen).unwrap();
            Ok(())
        };
        let copies = Copies {
            kinds: vec![vec!['a']],
            own: BTreeMap::new(),
            sets: BTreeMap::from([((1, EACH), 0)]),
            lanes: 1,
            place: HBM,
            lease: Arc::new(()),
            held: None,
        };
        let mut o = LaneObserver {
            records: Records::start(1, worker).unwrap(),
            buffered_reply: None,
            copies,
            gather: None,
            generation: 0,
            took: None,
            wrote: vec![],
        };
        let mut copy_runs = 0usize;
        let begins = LaneEvent::Begins { lane: 0, tap: None, kept: 0, prompt: 4, reused: 0 };
        o.hears_with_watch(begins, StepPlanes::Shared(EACH), false, &mut None, |_, _| { copy_runs += 1; Ok(()) }).unwrap();
        o.hears_with_watch(LaneEvent::First { lane: 0 }, StepPlanes::Shared(EACH), false, &mut None, |_, _| { copy_runs += 1; Ok(()) }).unwrap();
        assert_eq!(step_rx.recv_timeout(Duration::from_secs(5)).unwrap(), 0);
        // Toggle unwatched -> watched -> unwatched mid-reply.
        for (i, watched) in [false, false, true, true, false].into_iter().enumerate() {
            o.hears_with_watch(LaneEvent::Runs, StepPlanes::Shared(EACH), watched, &mut None, |_, _| { copy_runs += 1; Ok(()) }).unwrap();
            let row = [Stepped { lane: 0, pos: 4 + i, rows: 1, reply: true }];
            o.hears_with_watch(LaneEvent::Wrote(&row), StepPlanes::Shared(EACH), watched, &mut None, |_, _| { copy_runs += 1; Ok(()) }).unwrap();
            o.before_buffered_row();
            // Wait deterministically for the worker to process this step and drop its Copied lease.
            assert_eq!(step_rx.recv_timeout(Duration::from_secs(5)).unwrap(), (i + 1) as u64);
        }
        o.hears_with_watch(LaneEvent::Ends { lane: 0 }, StepPlanes::Shared(EACH), false, &mut None, |_, _| Ok(())).unwrap();
        drop(o);
        let seen = rx.recv().unwrap();
        assert_eq!(copy_runs, 2, "copies must run ONLY on the 2 watched steps");
        assert_eq!(seen, vec![
            (0, false, false), // prefill
            (1, false, true),  // unwatched
            (2, false, true),  // unwatched
            (3, true, false),  // watched
            (4, true, false),  // watched
            (5, false, true),  // unwatched again
        ]);
    }

    #[test]
    fn observatory_lines_support_steered_layer_in_separate_buffer() {
        use g2cf_exec::arena::Arena;
        let mut a = Arena::hbm(HBM, 64 << 20).unwrap();
        let scratch = a.persistent(16 << 20, CACHE_LINE).unwrap();
        let steer_buf = a.persistent(4 << 20, CACHE_LINE).unwrap();
        let place = a.persistent(place_bytes(Lanes { count: 2, rows: 4 }), CACHE_LINE).unwrap();
        let stride = 16_384u64;
        let rows = [0u64, 1, 2, 3];
        // Unsteered: all 4 layers in one buffer -> 1 group, identical to `lines`.
        let plain: Vec<(Span, Span)> = (0..4)
            .map(|l| (scratch, scratch.subspan(l * 4 * stride, 4 * stride).unwrap()))
            .collect();
        let g1 = lines_by_buffer(&plain, |b, s| b.contains(s), stride, &rows, place).unwrap();
        assert_eq!(g1.len(), 1);
        assert_eq!(g1[0].1, lines(&plain.iter().map(|v| v.1).collect::<Vec<_>>(), stride, &rows, place).unwrap());

        // Steered: layer 2 lives in `steer_buf` (unsteered `steer_in`) -> 2 groups covering exact
        // same destination lines as `lines`, with every pair inside its own source buffer.
        let mut mixed = plain.clone();
        mixed[2] = (steer_buf, steer_buf.subspan(0, 4 * stride).unwrap());
        let g2 = lines_by_buffer(&mixed, |b, s| b.contains(s), stride, &rows, place).unwrap();
        assert_eq!(g2.len(), 2);
        assert_eq!((g2[0].0, g2[0].1.len()), (scratch, 3 * rows.len()));
        assert_eq!((g2[1].0, g2[1].1.len()), (steer_buf, rows.len()));
        let mut got: Vec<_> = g2.iter().flat_map(|(_, m)| m.iter().copied()).collect();
        let mut want = lines(&mixed.iter().map(|v| v.1).collect::<Vec<_>>(), stride, &rows, place).unwrap();
        got.sort_by_key(|(_, dst)| dst.address());
        want.sort_by_key(|(_, dst)| dst.address());
        assert_eq!(got, want);
        // Out-of-buffer span fails closed.
        let mut bad = mixed;
        bad[1] = (steer_buf, scratch.subspan(0, 4 * stride).unwrap());
        assert!(lines_by_buffer(&bad, |b, s| b.contains(s), stride, &rows, place).is_err());
    }

    /// Where a load of [`LANES`] lanes leaves the rows and routes of its steps. The steps have their rows at the same
    /// addresses, as in the engines that keep one scratch for all: whatever compares addresses finds nothing.
    struct Steps {
        /// The rows of each layer (the last one in SRAM), then the routes of all.
        live: [ResidentBuffer; LAYERS + 1],
        /// What a session that is gone left of them.
        stale: [ResidentBuffer; LAYERS + 1],
        /// Which of the planes that are asked for has a stale handle, and how many were.
        bad: Option<usize>,
        asked: std::cell::Cell<usize>,
    }

    const LANES: usize = 4;
    const LAYERS: usize = 3;
    /// Rows a lane has at most in a step, and the bytes of one.
    const WIDTHS: [u32; 2] = [1, 2];
    const ROW: u64 = 4096;

    impl Steps {
        fn view(&self, of: usize, offset: u64, bytes: u64) -> Result<View, String> {
            let n = self.asked.replace(self.asked.get() + 1);
            let handle = if self.bad == Some(n) { self.stale[of] } else { self.live[of] };
            handle.span().subspan(offset, bytes).map(|s| (handle, s)).map_err(|e| e.to_string())
        }
    }

    impl TapSource for Steps {
        fn widths(&self) -> Vec<u32> {
            WIDTHS.to_vec()
        }
        fn parities(&self) -> &'static [bool] {
            &[false, true]
        }
        fn hidden(&self, unit: u64, _: usize, width: u32, _: bool) -> Result<View, String> {
            self.view(unit as usize, 0, u64::from(width) * ROW)
        }
        fn query(&self, _: u64, _: usize, _: u32, _: bool) -> Result<View, String> {
            Err("no queries here".into())
        }
        fn keys(&self, _: u64, _: usize) -> Result<View, String> {
            Err("no keys here".into())
        }
        fn attention_blocks(&self, _: u64) -> Result<[super::super::super::Blocks; 2], String> {
            Err("no keys here".into())
        }
        fn sets(&self, lanes: u32) -> Vec<Shape> {
            vec![(lanes, 1), (lanes, 2), (2, 1)]
        }
        fn hidden_of_set(&self, unit: u64, (n, each): Shape) -> Result<View, String> {
            self.view(unit as usize, 0, u64::from(n * each) * ROW)
        }
        fn routes(&self, unit: u64, _: usize, width: u32, _: bool) -> Result<Option<View>, String> {
            self.view(LAYERS, unit * ROW, u64::from(width) * 32).map(Some)
        }
        fn routes_of_set(&self, unit: u64, (n, each): Shape) -> Result<Option<View>, String> {
            self.view(LAYERS, unit * ROW, u64::from(n * each) * 32).map(Some)
        }
    }

    /// On the card: a session that is gone leaves handles with the bytes of the next one's. That one refuses each of
    /// them, in every step one lane takes alone and in every step several take together, before it prepares a program:
    /// the lines, the rows behind the cells, and the routes. Its own it takes, and the programs run.
    #[test]
    #[ignore = "needs the card"]
    fn the_session_on_the_card_refuses_the_rows_and_routes_of_the_one_before() {
        use crate::engine::{direct_owner, direct_prefix::release};
        use crate::live_report::LiveReporter;
        const BYTES: u64 = 64 << 10;
        type Made = Result<Vec<PreparedDag>, String>;
        let _grant = direct_owner::acquire(None).unwrap();
        let live = LiveReporter::for_active_device(std::path::Path::new("observatory-owner"));
        live.set_phase("loading", "observatory owner test");
        let open = || DagSession::open_stock_sram(direct_owner::stock_config(64 << 20).unwrap()).unwrap();
        let buffers = |s: &mut DagSession| [false, false, true, false].map(|sram| if sram { s.alloc_sram(BYTES) } else { s.alloc_hbm(BYTES) }.unwrap());
        let mut first = open();
        let stale = buffers(&mut first);
        first.close().unwrap();

        let mut session = open();
        let live = buffers(&mut session);
        assert_eq!(live.map(ResidentBuffer::span), stale.map(ResidentBuffer::span), "the card gave the second session other bytes, so this shows nothing");
        assert!(live.iter().zip(&stale).all(|(a, b)| a != b));
        let room = session.alloc_hbm(place_bytes(Lanes { count: LANES as u64, rows: 2 * LANES as u64 })).unwrap();

        let dense = Model::dense("a-model", "BF16", LAYERS, ROW);
        let routed = Model::routed_with_peaks("a-model", "BF16", LAYERS, 256, 8, ROW);
        let lines = |s: &mut DagSession, of: &Steps| -> Made { Ok(Copies::prepare(&dense, of, LANES, (room, room.span()), s)?.kinds.into_iter().flatten().collect()) };
        let gather = |model: &Model, s: &mut DagSession, of: &Steps| -> Made {
            Ok(match LaneGather::prepare(s, model, of, LANES, 1 << 20)?.ok_or("the gather was left out")?.kind {
                LaneGatherKind::Routes { shared, own_programs, .. } => shared.into_values().flat_map(|(p, _)| p).chain(own_programs.into_iter().flatten()).collect(),
                LaneGatherKind::Cells { shared, own, .. } => shared.into_values().chain(own.into_values()).flatten().collect(),
            })
        };
        let cells = |s: &mut DagSession, of: &Steps| gather(&dense, s, of);
        let routes = |s: &mut DagSession, of: &Steps| gather(&routed, s, of);
        let kinds: [(&str, &dyn Fn(&mut DagSession, &Steps) -> Made); 3] = [("lines", &lines), ("cells", &cells), ("routes", &routes)];
        for (what, prepare) in kinds {
            let steps = |bad| Steps { live, stale, bad, asked: 0.into() };
            let own = steps(None);
            let programs = prepare(&mut session, &own).unwrap();
            assert!(!programs.is_empty());
            programs.iter().for_each(|p| run_dags(&mut session, std::slice::from_ref(p)).unwrap());
            release(&mut session, programs).unwrap();
            // each layer of each lane's own steps of two widths and two parities, and of the three kinds they share
            let planes = own.asked.get();
            assert_eq!(planes, LAYERS * (LANES * WIDTHS.len() * 2 + 3));
            for bad in 0..planes {
                let (pages, before) = (session.free_command_pages(), session.completions());
                let why = prepare(&mut session, &steps(Some(bad))).map(|p| p.len()).unwrap_err();
                assert!(why.contains(&format!("tapped plane {} is not memory of this session", bad % LAYERS)), "{what} {bad}: {why}");
                assert_eq!(session.free_command_pages(), pages, "{what} {bad}: a program was prepared");
                assert_eq!(session.completions()[..2], before[..2], "{what} {bad}");
                assert!(!session.is_tainted());
            }
            println!("{what}: {planes} stale planes refused before a program was prepared");
        }

        // the reader of one lane, whose rows and routes lie in one allocation
        let source = |allocation: ResidentBuffer| super::super::Source {
            model: routed.clone(),
            allocation,
            planes: (0..LAYERS as u64).map(|l| allocation.span().subspan(l * ROW, ROW).unwrap()).collect(),
            max_rows: 1,
            route_planes: Some((0..LAYERS as u64).map(|l| allocation.span().subspan(32768 + l * ROW, 32).unwrap()).collect()),
        };
        let (rows, routes) = source(live[0]).owned(&mut session).unwrap();
        assert_eq!((rows.planes().len(), routes.unwrap().planes().len()), (LAYERS, LAYERS));
        let before = session.completions();
        assert!(source(stale[0]).owned(&mut session).err().unwrap().contains("tapped plane 0 is not memory of this session"));
        assert_eq!(session.completions(), before);
        session.close().unwrap();
        println!("one lane: a stale allocation refused before a transfer");
    }
}
