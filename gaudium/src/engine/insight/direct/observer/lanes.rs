//! The observatory of a load with several lanes.
//!
//! The reader of one lane takes a step's rows where the step left them, until the next program writes
//! over them. Several lanes step together or in turn and never pause, so here a small program of the
//! card copies the first cache line of every layer's rows to one place behind each step ([`Copies`]).
//! The NIC core reads them there, lane after lane, while the next programs run. As long as it does, the
//! lines of a further step are not copied, and the records of that step say that the reader was busy.
//!
//! Each lane has the records of its own requests ([`Records`]), numbered and timed as those of one lane.
use super::super::{
    lanes::{LaneEvent, StepPlanes, Stepped},
    Lanes, TapSource, View,
};
use super::{fw, wire, Did, DirectLink, Kind, Model, Output, Reports, ResidentBuffer, Run, Sample, Span, Step, TIMEOUT};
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
        mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TrySendError},
        Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// The most rows of a step that are copied.
const MOST: u64 = 64;
/// How long the end of a request waits for its last records.
const END_WAIT: Duration = Duration::from_millis(20);

/// The rows of each lane that are copied of a step with `each` of every one of `lanes`.
// TODO(rusty-bends-overhaul): at least one row of every lane, no more than the step has of it or the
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

/// The first line of rows `rows` of every plane, `stride` bytes a row, and where each goes in `place`.
// TODO(rusty-bends-overhaul): the line of every layer and row comes once, to a place of its own.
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
// TODO(rusty-bends-overhaul): every address is a line of the place, which lies inside one ARC window.
fn layer_words(address: u64, layers: u64) -> Vec<u32> {
    (0..layers).map(|layer| address + line_at(0, layer)).flat_map(|a| [a as u32, (a >> 32) as u32]).collect()
}

/// The rows of a lane in the place. They stay there as long as one of these is alive.
struct Copied {
    address: u64,
    rows: u32,
    _lease: Arc<()>,
}

/// The programs that copy the rows of a step, run in order, and how many rows they take of a lane.
struct Copy<P> {
    programs: Vec<P>,
    each: u64,
}

/// The copies of the steps' lines, and the place they share.
struct Copies<P> {
    kinds: Vec<Copy<P>>,
    /// The copy of each kind of step (of a step one lane takes alone, by lane).
    of: BTreeMap<(StepPlanes, usize), usize>,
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
    // TODO(rusty-bends-overhaul): no line is written over while the reader may still take it, and none is
    // told of before all programs of its copy ran.
    fn copied(&mut self, of: StepPlanes, lane: usize, run: impl FnMut(&P) -> Result<(), String>) -> Result<Option<Copied>, String> {
        let (at, first, width) = match of {
            StepPlanes::Shared(each) => (self.of.get(&(of, 0)), lane as u64, each),
            // (a source whose planes do not depend on the parity binds them once, under `false`)
            StepPlanes::Own { width, .. } => (self.of.get(&(of, lane)).or_else(|| self.of.get(&(StepPlanes::Own { width, odd: false }, lane))), 0, width),
        };
        let copy = at.and_then(|&i| self.kinds.get(i)).ok_or_else(|| format!("no rows are watched of {of:?} of lane {lane}"))?;
        let held = match self.held {
            Some(held) => held,
            None => {
                let free = Arc::get_mut(&mut self.lease).is_some();
                if free {
                    copy.programs.iter().try_for_each(run)?;
                }
                *self.held.insert(free)
            }
        };
        Ok(held.then(|| Copied {
            address: self.place + line_at(first * copy.each, 0),
            rows: copy.each.min(u64::from(width)) as u32,
            _lease: Arc::clone(&self.lease),
        }))
    }
}

impl Copies<PreparedDag> {
    /// Makes the copies of every kind of step `source` names, for `lanes` lanes of a model whose rows are
    /// `stride` bytes apart. `place`: where the lines go, and its buffer.
    fn prepare(model: &Model, source: &dyn TapSource, lanes: usize, place: View, session: &mut DagSession) -> Result<Self, String> {
        let planes = |of: &dyn Fn(u64) -> Result<View, String>| -> Result<(ResidentBuffer, Vec<Span>), String> {
            let views = (0..model.layers as u64).map(of).collect::<Result<Vec<_>, _>>()?;
            let (buffer, _) = *views.first().ok_or("the observatory watches a model without layers")?;
            if views.iter().any(|(b, s)| *b != buffer || !b.span().contains(*s)) {
                return Err("the layers' rows of a step lie in several buffers".into());
            }
            Ok((buffer, views.into_iter().map(|v| v.1).collect()))
        };
        let (mut kinds, mut of): (Vec<(ResidentBuffer, Vec<Span>, u64, Vec<u64>)>, _) = (Vec::new(), BTreeMap::new());
        let begins = |spans: &[Span]| spans.iter().map(|s| s.address()).collect::<Vec<_>>();
        for (lane, width) in (0..lanes).flat_map(|lane| source.widths().into_iter().map(move |width| (lane, width))) {
            for &odd in source.parities() {
                let (buffer, spans) = planes(&|unit| source.hidden(unit, lane, width, odd))?;
                let rows: Vec<u64> = (0..taken(width.into(), 1)).collect();
                // (a narrow step writes the first rows of the widest one's planes)
                let i = kinds.iter().position(|k| begins(&k.1) == begins(&spans)).unwrap_or(kinds.len());
                if i == kinds.len() {
                    kinds.push((buffer, spans, rows.len() as u64, rows));
                } else if kinds[i].3.len() < rows.len() {
                    kinds[i] = (buffer, spans, rows.len() as u64, rows);
                }
                of.insert((StepPlanes::Own { width, odd }, lane), i);
            }
        }
        for each in source.shared() {
            let (buffer, spans) = planes(&|unit| source.hidden_of_all(unit, each))?;
            let n = taken(each.into(), lanes as u64);
            let rows = (0..lanes as u64).flat_map(|lane| (0..n).map(move |row| lane * u64::from(each) + row)).collect();
            of.insert((StepPlanes::Shared(each), 0), kinds.len());
            kinds.push((buffer, spans, n, rows));
        }
        let (held_in, place) = place;
        let mut copies = Vec::with_capacity(kinds.len());
        for (buffer, spans, each, rows) in kinds {
            let moves = lines(&spans, model.stride, &rows, place)?;
            let programs = one_way(session, &moves, [buffer.span(), held_in.span()]).map_err(|e| format!("the observatory's copy of a step: {e}"))?;
            copies.push(Copy { programs, each });
        }
        Ok(Self { kinds: copies, of, place: place.address(), lease: Arc::new(()), held: None })
    }
}

enum Told {
    Step(Step, Option<Copied>),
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
    tx: SyncSender<Told>,
    worker: Option<JoinHandle<Result<(), String>>>,
}

impl Records {
    fn start(lanes: usize, worker: impl FnOnce(Receiver<Told>) -> Result<(), String> + Send + 'static) -> Result<Self, String> {
        let (tx, rx) = sync_channel(16 * lanes);
        let worker = thread::Builder::new().name("direct-observer".into()).spawn(move || worker(rx)).map_err(|e| e.to_string())?;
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
        self.send(lane, step, None);
    }

    /// Lane `lane` had `each` rows in a program whose reports these are, and kept `r.rows` of them.
    fn stepped(&mut self, r: Stepped, each: u32, [target, mut draft]: [Reports; 2], copy: Option<Copied>) {
        self.read(r.lane);
        let Some(of) = self.lanes.get_mut(r.lane).filter(|of| of.busy) else { return };
        draft.join(&std::mem::take(&mut of.drafts));
        let did = Did { position: r.pos, rows: each, committed: r.rows, reused: 0, target, draft };
        let step = of.run.next(of.clock.elapsed(), did);
        self.send(r.lane, step, copy);
    }

    fn send(&mut self, lane: usize, step: Step, copy: Option<Copied>) {
        if let Err(TrySendError::Full(Told::Step(step, _))) = self.tx.try_send(Told::Step(step, copy)) {
            self.lanes[lane].run.tail = Some(step);
        }
    }

    /// The request of lane `lane` is over: its last records are handed over.
    fn ends(&mut self, lane: usize) -> Result<(), String> {
        let Some(of) = self.lanes.get_mut(lane).filter(|of| of.busy) else { return Ok(()) };
        of.busy = false;
        let gone = "observer worker stopped";
        if let Some(step) = of.run.tail.take() {
            self.tx.send(Told::Step(step, None)).map_err(|_| gone)?;
        }
        let (tx, rx) = sync_channel(1);
        self.tx.send(Told::Flush(tx)).map_err(|_| gone)?;
        match rx.recv_timeout(END_WAIT) {
            Ok(written) => written,
            // (the other lanes do not wait for a slow reader: these records follow later)
            Err(RecvTimeoutError::Timeout) => Ok(()),
            Err(RecvTimeoutError::Disconnected) => Err(gone.into()),
        }
    }

    fn close(&mut self) -> Result<(), String> {
        let Some(worker) = self.worker.take() else { return Ok(()) };
        let _ = self.tx.send(Told::Close);
        worker.join().map_err(|_| "observer worker panicked".to_string())?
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
// TODO(rusty-bends-overhaul): the core never reads other rows than those of `copy`, and one that failed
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

fn work(rx: Receiver<Told>, model: &Model, mut link: DirectLink, mut told: (u64, u32), mut output: Output) -> Result<(), String> {
    for message in rx {
        match message {
            Told::Step(step, copy) => {
                let sample = match copy {
                    // (the place is free again behind this)
                    Some(copy) => read(&mut link.0, model, &mut told, &copy),
                    None => Sample::empty(if step.step == 0 { "prefill" } else { "busy" }),
                };
                output.put(step.json(model, sample));
            }
            Told::Flush(done) => {
                let _ = done.send(output.result.clone());
            }
            Told::Close => break,
        }
    }
    link.close()?;
    output.result
}

pub(crate) struct LaneObserver<P = PreparedDag> {
    records: Records,
    copies: Copies<P>,
    /// What the last step took, once a lane of it was told of.
    took: Option<[Reports; 2]>,
    /// The lanes that had rows there: what the drafter runs behind it is for their next step.
    wrote: Vec<usize>,
}

impl LaneObserver {
    /// Starts to watch the `lanes` lanes of `model`, whose steps leave every layer's rows where `source`
    /// says. `place`: [`place_bytes`] inside one ARC window, and the buffer that holds them.
    pub(in crate::engine::insight::direct) fn start(model: Model, source: &dyn TapSource, lanes: usize, place: View, session: &mut DagSession, fd: i32) -> Result<Self, String> {
        let (_, span) = place;
        let fits = model.kind == Kind::Dense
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
        let before = session.free_command_pages();
        let copies = Copies::prepare(&model, source, lanes, place, session)?;
        let mut link = DirectLink::open(fd, fw::ARC_OBSERVER, fw::ROLE_OBSERVER)?;
        // (a core that refuses the place ends the start)
        let told = (copies.place, 1);
        tell(&mut link.0, &model, told)?;
        let output = Output::open()?;
        eprintln!(
            "[gaudium] Direct observatory on NIC ARC {} ({} {}, {lanes} lanes, {} layers, {} kinds of steps in {} command pages)",
            fw::ARC_OBSERVER,
            model.name,
            model.precision,
            model.layers,
            copies.kinds.len(),
            before - session.free_command_pages(),
        );
        let records = Records::start(lanes, move |rx| work(rx, &model, link, told, output))?;
        Ok(Self { records, copies, took: None, wrote: vec![] })
    }

    /// What the lane loop says. `of`: where the last program left its rows ([`LaneEvent::Wrote`]).
    pub(crate) fn told(&mut self, session: &mut DagSession, event: LaneEvent<'_>, of: StepPlanes) -> Result<(), String> {
        self.hears(event, of, |program| session.run_streamed(program).map(drop).map_err(|e| e.to_string()))
    }

    /// Ends the reader. Its core has let go of the device's memory when this returns.
    pub(crate) fn close(mut self) -> Result<(), String> {
        self.records.close()
    }
}

impl<P> LaneObserver<P> {
    /// What the counted programs took since the last call. Behind a step the drafter made the drafts of
    /// the next one: they are kept for the lanes that had rows there.
    // TODO(rusty-bends-overhaul): drafts made behind a step count once, in the next step of each lane that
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

    /// [`Self::told`], with what copies the rows of a step.
    // TODO(rusty-bends-overhaul): a counted program that read rows of a prompt or ran a step is in the
    // record of the lanes it did that for, and in no other's.
    fn hears(&mut self, event: LaneEvent<'_>, of: StepPlanes, mut copy: impl FnMut(&P) -> Result<(), String>) -> Result<(), String> {
        match event {
            LaneEvent::Begins { lane, prompt, reused, .. } => self.records.begins(lane, prompt, reused),
            LaneEvent::Runs => {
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
                        let lines = self.copies.copied(of, r.lane, &mut copy)?;
                        let (StepPlanes::Own { width: each, .. } | StepPlanes::Shared(each)) = of;
                        self.records.stepped(r, each, took, lines);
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
    use std::collections::BTreeSet;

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
            kinds: vec![Copy { programs: vec!['a'], each: 1 }, Copy { programs: vec!['b', 'c'], each: 5 }],
            of: BTreeMap::from([((StepPlanes::Shared(1), 0), 0), ((StepPlanes::Shared(5), 0), 1), ((own(5, false), 2), 1), ((own(1, false), 2), 1)]),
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
        assert_eq!(ran, ['b', 'c', 'a', 'b', 'c', 'b', 'c', 'b', 'c']);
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
                assert_eq!((sample.words.len(), sample.rows), (model.words(rows), rows));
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
        let worker = move |told: Receiver<Told>| {
            block.recv().unwrap();
            let mut seen = Seen::new();
            for message in told {
                match message {
                    Told::Step(s, _) => seen.push((s.run, s.lane.unwrap(), s.step, s.position, s.rows, s.committed, s.dropped)),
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
        r.stepped(stepped(0, 9, 1), 1, <[Reports; 2]>::default(), None);
        // (nobody said that the prompt of lane 2 was read: its first step does)
        r.stepped(stepped(2, 5, 2), 5, <[Reports; 2]>::default(), None);
        r.stepped(stepped(0, 10, 3), 5, <[Reports; 2]>::default(), None);
        r.read(0);
        r.ends(0).unwrap();
        // rows of a lane without a request, or of no lane at all
        r.stepped(stepped(0, 13, 1), 1, <[Reports; 2]>::default(), None);
        r.stepped(stepped(1, 1, 1), 1, <[Reports; 2]>::default(), None);
        r.stepped(stepped(3, 1, 1), 1, <[Reports; 2]>::default(), None);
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
        let worker = move |told: Receiver<Told>| {
            let mut seen = Vec::new();
            for message in told {
                match message {
                    Told::Step(s, _) => seen.push((s.lane.unwrap()[0], s.step, [s.target, s.draft].map(|r| r.increments))),
                    // (the asker waits for a moment only)
                    Told::Flush(done) => drop(done.send(Ok(()))),
                    Told::Close => break,
                }
            }
            tx.send(seen).unwrap();
            Ok(())
        };
        let copies = Copies {
            kinds: vec![Copy { programs: vec!['a'], each: EACH.into() }],
            of: BTreeMap::from([((StepPlanes::Shared(EACH), 0), 0)]),
            place: HBM,
            lease: Arc::new(()),
            held: None,
        };
        (LaneObserver { records: Records::start(lanes, worker).unwrap(), copies, took: None, wrote: vec![] }, rx)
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
        let mut say = |event: LaneEvent<'_>| o.hears(event, StepPlanes::Shared(EACH), |_| Ok(()));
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
        r.stepped(Stepped { lane: 0, pos: 3, rows: 1, reply: true }, 1, <[Reports; 2]>::default(), None);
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
        let step = |r: &mut Records, lane, i: usize| r.stepped(Stepped { lane, pos: 3 + i, rows: 1, reply: true }, 1, <[Reports; 2]>::default(), None);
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
}
