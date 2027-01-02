//! Opt-in time breakdown of Direct-SCAL programs, shared by the Direct model families.
//!
//! A capture replays one resident program with queue markers (50 MHz device clock) and
//! reports how long each engine class had work in its queues, how long both had, and how
//! long neither had. Queue time includes waiting inside an engine's own list, so these are
//! upper bounds of busy time and lower bounds of idle time.
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::{
        coresight::CoreSightConfig,
        dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer, RunReport, SequenceProfile},
    },
    trace::{activity::coresight::live::SourceSpec, Engine, Interval},
};
use crate::engine::{direct_close::{located, Failed}, insight::direct::observer::Reports};
use crate::live_profile::{self, Phase};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;

type Error = Box<dyn std::error::Error>;

const TICKS_PER_US: f64 = 50.0;

/// One scheduler dispatch: its engine class, input nodes and post-fence window in ticks
/// from the start of the program.
#[derive(Clone, Debug)]
pub(crate) struct Step {
    pub(crate) engine: &'static str,
    pub(crate) nodes: Vec<usize>,
    pub(crate) start: u64,
    pub(crate) end: u64,
}

/// Queue coverage of one or more programs, in 50 MHz ticks.
#[derive(Clone, Debug, Default)]
pub(crate) struct Split {
    pub(crate) programs: u64,
    pub(crate) span: u64,
    pub(crate) mme: u64,
    pub(crate) tpc: u64,
    pub(crate) both: u64,
    pub(crate) idle: u64,
}

impl Split {
    fn of(span: u64, ticks: &[u64; 16]) -> Self {
        let (m, t) = (Engine::Mme.mask(), Engine::Tpc.mask());
        let sum = |keep: &dyn Fn(usize) -> bool| -> u64 {
            ticks.iter().enumerate().filter(|(i, _)| keep(*i)).map(|(_, t)| t).sum()
        };
        Self {
            programs: 1,
            span,
            mme: sum(&|i| i & m != 0),
            tpc: sum(&|i| i & t != 0),
            both: sum(&|i| i & m != 0 && i & t != 0),
            idle: sum(&|i| i & (m | t) == 0),
        }
    }

    pub(crate) fn add(&mut self, other: &Self, times: u64) {
        self.programs += other.programs * times;
        self.span += other.span * times;
        self.mme += other.mme * times;
        self.tpc += other.tpc * times;
        self.both += other.both * times;
        self.idle += other.idle * times;
    }
}

impl std::fmt::Display for Split {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let us = |t: u64| t as f64 / TICKS_PER_US;
        write!(
            f,
            "n={} device={:.1}us mme={:.1} tpc={:.1} both={:.1} neither={:.1}",
            self.programs,
            us(self.span),
            us(self.mme),
            us(self.tpc),
            us(self.both),
            us(self.idle)
        )
    }
}

/// Run `dag` once with queue markers. The program really executes, so its inputs must be
/// valid memory (their contents do not matter for the timing). A program the per-fence trace
/// does not take (one with pipelined dispatches) is traced by whole lists: each step's window
/// then starts when its list is fetched, before its own fences, so only the ends compare.
pub(crate) fn capture(s: &mut DagSession, dag: &PreparedDag) -> Result<(Split, Vec<Step>), Error> {
    Ok(try_capture(s, dag)?)
}

/// [`capture`], whose error says whether the program may have been sent.
pub(crate) fn try_capture(s: &mut DagSession, dag: &PreparedDag) -> Result<(Split, Vec<Step>), Untraced> {
    captured(s, dag).map(|(split, steps, _)| (split, steps))
}

/// Why a program has no trace.
#[derive(Debug)]
pub(crate) enum Untraced {
    /// Its marked image was refused before anything was submitted.
    Refused(Error),
    /// Anything else: it may have run.
    Failed(Error),
}

impl From<Untraced> for Error {
    fn from(e: Untraced) -> Self {
        match e {
            Untraced::Refused(e) | Untraced::Failed(e) => e,
        }
    }
}

/// How the SDK says, while it looks for the pages of a trace, that there are none. Nothing else says it,
/// and the card was not asked for anything then.
const NO_TRACE_PAGES: [&str; 3] =
    ["trace exceeds command pool", "insufficient trailing free command pages for trace", "insufficient trailing pages for resident queue trace"];

/// The error `e` of a call that builds the image of a trace, and may run it. That call asks the driver for
/// the card's time and uploads, too, so an error it does not name as one of its plan is no refusal.
// TODO(proof #1217): an error counts as refused only if the SDK makes it ahead of the first request to the driver.
fn untraced(e: Error) -> Untraced {
    if NO_TRACE_PAGES.contains(&e.to_string().as_str()) { Untraced::Refused(e) } else { Untraced::Failed(e) }
}

/// [`capture`], with the report an ordinary run gives, and an error as [`try_capture`].
pub(crate) fn captured(s: &mut DagSession, dag: &PreparedDag) -> Result<(Split, Vec<Step>, RunReport), Untraced> {
    let report = |p: &SequenceProfile| p.runs.first().map(|r| r.report).ok_or_else(|| Untraced::Failed("a marked run without its report".into()));
    if dag.split_queue_trace_pages().is_err() {
        let q = s.run_sequence_queues(&[dag]).map_err(untraced)?;
        let windows = q.workers.iter().map(|w| (w.dispatch, w.interval));
        return Ok((Split::of(q.coverage.span_ticks, &q.coverage.ticks), steps_of(dag, q.coverage.origin, windows), report(&q.profile)?));
    }
    let mut plan = s.prepare_split_queue_trace(&[dag]).map_err(untraced)?;
    let shot = s.run_prepared_split_queues(&mut plan);
    let released = s.release_split_queue_trace(plan);
    // (a run that failed says why itself: a session it broke refuses the release too)
    let q = shot.map_err(Untraced::Failed)?.queues;
    released.map_err(Untraced::Failed)?;
    let cover = &q.post_fence_coverage;
    let windows = q.workers.iter().map(|w| (w.dispatch, w.post_fence_interval));
    Ok((Split::of(cover.span_ticks, &cover.ticks), steps_of(dag, cover.origin, windows), report(&q.profile)?))
}

/// One step per dispatch: the union of its workers' windows, from `origin`.
fn steps_of(dag: &PreparedDag, origin: u64, windows: impl Iterator<Item = (usize, Interval)>) -> Vec<Step> {
    let mut steps: BTreeMap<usize, Step> = BTreeMap::new();
    for (dispatch, w) in windows {
        let start = w.start.wrapping_sub(origin);
        let end = w.end.wrapping_sub(origin);
        let engine = match w.engine {
            Engine::Mme => "mme",
            Engine::Tpc => "tpc",
            Engine::Edma => "edma",
            Engine::Pdma => "pdma",
        };
        steps
            .entry(dispatch)
            .and_modify(|p| {
                p.start = p.start.min(start);
                p.end = p.end.max(end);
            })
            .or_insert_with(|| Step {
                engine,
                nodes: dag.dispatch_nodes(dispatch).map(<[usize]>::to_vec).unwrap_or_default(),
                start,
                end,
            });
    }
    steps.into_values().collect()
}

/// `GAUDIUM_DIRECT_SOB_AUDIT=N`: after each program the host reads only the
/// sync counters that program signals, and reads all eight every `N` programs
/// (default 64) and on [`DagSession::audit_sobs`] before any result readback.
/// `0` restores the full read after every program.
pub(crate) fn sob_audit_interval() -> Option<std::num::NonZeroU32> {
    parse_sob_audit(std::env::var("GAUDIUM_DIRECT_SOB_AUDIT").ok().as_deref())
}

fn parse_sob_audit(value: Option<&str>) -> Option<std::num::NonZeroU32> {
    match value {
        Some(v) => v.trim().parse().ok().and_then(std::num::NonZeroU32::new),
        None => std::num::NonZeroU32::new(64),
    }
}

/// Apply the shared Direct-SCAL sync-counter audit cadence to `s`.
/// Callers must call [`DagSession::audit_sobs`] before relying on host
/// readbacks of device outputs when an interval is active.
pub(crate) fn configure_sob_audit(s: &mut DagSession) -> Result<(), Error> {
    if let Some(n) = sob_audit_interval() {
        s.set_sob_audit_interval(Some(n))?;
    }
    Ok(())
}

/// Bases listed in a profile variable (`"7680,32256"`); an unlisted form such as `1` or an
/// empty value selects base 0.
pub(crate) fn bases(value: &str) -> Vec<u32> {
    let v: Vec<u32> = value.split(',').filter_map(|p| p.trim().parse().ok()).collect();
    if v.is_empty() { vec![0] } else { v }
}

/// `first,count` of `GAUDIUM_DIRECT_STEP_PROF`, or several joined by `;`: which marked
/// submissions report.
fn step_windows(value: &str) -> Vec<(u64, u64)> {
    let one = |w: &str| -> Option<(u64, u64)> {
        let (first, count) = w.split_once(',')?;
        Some((first.trim().parse().ok()?, count.trim().parse().ok()?))
    };
    value.split(';').filter_map(one).collect()
}

static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn windows() -> &'static [(u64, u64)] {
    static WINDOWS: OnceLock<Vec<(u64, u64)>> = OnceLock::new();
    WINDOWS.get_or_init(|| step_windows(&std::env::var("GAUDIUM_DIRECT_STEP_PROF").unwrap_or_default()))
}

/// Submission `call` of the process is inside a window of `GAUDIUM_DIRECT_STEP_PROF`.
fn reports(call: u64) -> bool {
    windows().iter().any(|&(first, count)| call >= first && call - first < count)
}

/// Command pages a load leaves free for the marks of its steps: none unless
/// `GAUDIUM_DIRECT_STEP_PROF` asks for some.
pub(crate) fn mark_pages() -> usize {
    if windows().is_empty() { 0 } else { 1024 }
}

/// The engine-class breakdown of one step that runs as many programs, for an engine that submits
/// them one by one: each is captured in turn, and the sums are printed by kind of program.
pub(crate) struct Marked {
    call: u64,
    since: std::time::Instant,
    total: Split,
    kinds: BTreeMap<String, Split>,
    ops: BTreeMap<String, OpTime>,
    /// Programs of a step for the core trace that gave queue times: too short for it, or not timed before.
    short: usize,
}

/// The dispatches of one kind of operation, in ticks: how many, how long their windows are, and how
/// far their ends moved the end of the program, which adds up to its span.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct OpTime {
    count: u64,
    window: u64,
    moved: u64,
}

/// The times of `steps` by kind of the operation that starts each, `names` in node order.
fn op_times(steps: &[Step], names: &[String]) -> BTreeMap<String, OpTime> {
    let mut steps: Vec<_> = steps.iter().collect();
    steps.sort_by_key(|s| s.end);
    let (mut out, mut at) = (BTreeMap::<_, OpTime>::new(), 0);
    for s in steps {
        let name = s.nodes.first().and_then(|&i| names.get(i)).map_or("?", |n| n);
        let kind = out.entry(format!("{} {}", s.engine, kind_of(name))).or_default();
        kind.count += 1;
        kind.window += s.end.saturating_sub(s.start);
        kind.moved += s.end.saturating_sub(at);
        at = at.max(s.end);
    }
    out
}

/// Whether `GAUDIUM_DIRECT_STEP_PROF` is set, so that a load keeps the names of its operations.
pub(crate) fn step_prof() -> bool {
    std::env::var_os("GAUDIUM_DIRECT_STEP_PROF").is_some()
}

/// Counts one step, and returns its breakdown to fill when `GAUDIUM_DIRECT_STEP_PROF` asks for it.
pub(crate) fn mark_step() -> Option<Marked> {
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    reports(call).then(|| Marked::new(call))
}

/// A program's name without its layer or tile numbers.
fn kind_of(name: &str) -> String {
    let mut kind = String::with_capacity(name.len());
    for c in name.chars() {
        if !c.is_ascii_digit() {
            kind.push(c);
        } else if !kind.ends_with('#') {
            kind.push('#');
        }
    }
    kind
}

/// `GAUDIUM_DIRECT_ENGINE_TRACE=<file>`: of the steps `GAUDIUM_DIRECT_STEP_PROF` marks, every other
/// one runs its programs as they are while the card notes when its vector cores start and stop. The
/// times go to `<file>.<process id>`, a line of JSON a program, and so do the queue times of the
/// steps between. (A file a process: the workers of several cards write at the same time.)
///
/// The first line names the process and its card. In the others, `call` is the step as this process
/// counts it, `host` the wall clock around the program in nanoseconds (the same clock in every process
/// of the machine; it includes what the trace itself costs), `run` the microseconds from its submission
/// to its end, `span` and all other times ticks of 20 ns from its start on the card, and `ops` the names
/// of its operations in node order, where the engine gives them:
/// - `engines`: `units` has the spells of work of each vector core, 1 to 24, and `bracket` the clock
///   check of the capture: the card's ticks and the host's nanoseconds between its two clock reads.
/// - `queues`: `steps` has engine class, start, end and operations of each dispatch.
///   A copy program without a TPC signal uses this record even on an odd call, and so does a program
///   whose queues no marked step timed before, or that took the card less than [`WATCHED`].
pub(crate) const ENGINES: &str = crate::live_report::DIRECT_ENGINE_TRACE_ENV;

/// The units whose work is noted, numbered from 1: the vector cores of a kernel, quarter by quarter.
/// (The matrix engines have such signals too, but give none for the products of our programs.)
fn noted() -> Result<Vec<SourceSpec>, Error> {
    let cores = (0..4).flat_map(|quarter| (0..6).map(move |core| (quarter, core)));
    cores.zip(1..).map(|((quarter, core), id)| Ok(SourceSpec::tpc(quarter, core, id)?)).collect()
}

/// The spells of work of each unit in `events`, in ticks from `origin`.
fn spells(events: impl Iterator<Item = (u8, bool, u64)>, origin: u64) -> BTreeMap<u8, Vec<[u64; 2]>> {
    let (mut out, mut open) = (BTreeMap::<u8, Vec<[u64; 2]>>::new(), BTreeMap::new());
    for (unit, start, tick) in events {
        let tick = tick.wrapping_sub(origin);
        if start {
            open.entry(unit).or_insert(tick);
        } else if let Some(since) = open.remove(&unit) {
            out.entry(unit).or_default().push([since, tick]);
        }
    }
    out
}

/// The shortest program that the core trace takes, in ticks of the card: 500 us. The SDK reads the card's clock
/// and the host's once before and once after the program, and refuses a capture whose two intervals differ by
/// more than 2.5 %. The host's clock is read after the card's answer has crossed the bus, so each end has an error
/// that does not shrink with the program: the refused captures of issue #1208 were 7 to 9.5 us off in brackets of
/// 86 to 190 us, which allow 2 to 5 us. This length allows 12.5 us.
const WATCHED: u64 = 25_000;

thread_local! {
    /// The shortest time on the card of each program of this load in a queue trace, in ticks, by [`program_key`].
    static SPANS: RefCell<BTreeMap<u64, u64>> = const { RefCell::new(BTreeMap::new()) };
}

/// What tells one program of a load from another: its name, its operations and its signals.
fn program_key(name: &str, ops: &[String], signals: [[u32; 2]; 2]) -> u64 {
    let mut key = std::hash::DefaultHasher::new();
    (name, ops, signals).hash(&mut key);
    key.finish()
}

/// The shortest time program `key` took on the card in a queue trace so far, in ticks, if it had one.
fn span_before(key: u64) -> Option<u64> {
    SPANS.with_borrow(|spans| spans.get(&key).copied())
}

/// Notes the time of program `key` on the card, from its queue trace. The host's time from submission to drain
/// is no measure here: it holds the host's own delays, and a short program behind one would look long.
fn note_span(key: u64, queues: &Split) {
    SPANS.with_borrow_mut(|spans| {
        let shortest = spans.entry(key).or_insert(queues.span);
        *shortest = queues.span.min(*shortest);
    });
}

/// Room for the card's notes of one program.
const NOTES: u64 = 4 << 20;

/// The card memory a load adds to its plan for the engine trace: none unless it is asked for. (A session of
/// `direct_owner::stock_config` has room beside its plan.) A new load starts with new notes and times.
// TODO(proof #1217): the room of the notes belongs to the session that runs the program.
pub(crate) fn notes_room() -> u64 {
    ROOM.set(None);
    SPANS.with_borrow_mut(BTreeMap::clear);
    notes_bytes()
}

pub(crate) fn notes_bytes() -> u64 {
    if traced() { NOTES + 4096 } else { 0 }
}

/// Whether the engine trace is asked for.
pub(crate) fn traced() -> bool {
    std::env::var_os(ENGINES).is_some()
}

thread_local! {
    static ROOM: Cell<Option<ResidentBuffer>> = const { Cell::new(None) };
}

/// The file of this process.
fn trace_file(named: &std::ffi::OsStr, process: u32) -> std::path::PathBuf {
    let mut name = named.to_os_string();
    name.push(format!(".{process}"));
    name.into()
}

/// Adds a line to the file, behind one that names the process and its card. (Lists of numbers and plain names
/// print as JSON.)
fn note(line: String) -> Result<(), Error> {
    use std::io::Write;
    static FILE: std::sync::Mutex<Option<std::fs::File>> = std::sync::Mutex::new(None);
    let mut open = FILE.lock().unwrap_or_else(|e| e.into_inner());
    if open.is_none() {
        let (path, process) = (std::env::var_os(ENGINES).ok_or("no file for the engine trace")?, std::process::id());
        let path = trace_file(&path, process);
        let mut file = std::fs::File::create(&path).map_err(|e| format!("the engine trace {}: {e}", path.display()))?;
        writeln!(file, "{{\"kind\":\"process\",\"process\":{process},\"card\":{:?}}}", crate::card_meter::this_card().unwrap_or_default())?;
        *open = Some(file);
    }
    Ok(writeln!(open.as_mut().ok_or("no engine trace")?, "{line}")?)
}

/// The wall clock in nanoseconds.
fn clock() -> u128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |t| t.as_nanos())
}

/// What the lines of both kinds begin with.
fn heading(call: u64, name: &str, kind: &str, since: u128, report: &RunReport, span: u64) -> String {
    format!("{{\"call\":{call},\"program\":{name:?},\"kind\":{kind:?},\"host\":[{since},{}],\"run\":{:.1},\"span\":{span}", clock(), report.submit_to_drain.as_secs_f64() * 1e6)
}

/// What the core trace asks of the SDK. Its check of the two clocks stays as the SDK sets it.
fn watch_config() -> Result<CoreSightConfig, Error> {
    Ok(CoreSightConfig { sources: noted()?, ..CoreSightConfig::compute_mme_tpc_edma()? })
}

/// Runs `dag` as it is, and notes when its engines worked.
fn watched(s: &mut DagSession, call: u64, name: &str, ops: &[String], dag: &PreparedDag) -> Result<(Split, RunReport), Error> {
    let room = match ROOM.get() {
        Some(room) => room,
        None => s.alloc_hbm_aligned(NOTES, 4096)?,
    };
    ROOM.set(Some(room));
    let config = watch_config()?;
    let since = clock();
    let run = s.run_sequence_coresight(&[dag], room, &config)?;
    let report = run.profile.runs.first().map(|r| r.report).ok_or("a watched run without its report")?;
    let origin = run.report.coverage.origin;
    let units = spells(run.report.events.iter().map(|e| (e.trace_id, e.is_open, e.common_tick)), origin);
    let units: Vec<_> = units.iter().map(|(unit, spells)| format!("\"{unit}\":{spells:?}")).collect();
    let bracket = [run.capture.after_ticks.wrapping_sub(run.capture.before_ticks).into(), run.capture.elapsed.as_nanos()];
    note(format!(
        "{},\"bracket\":{bracket:?},\"ops\":{ops:?},\"units\":{{{}}}}}",
        heading(call, name, "engines", since, &report, run.report.coverage.span_ticks),
        units.join(",")
    ))?;
    Ok((Split::of(run.report.coverage.span_ticks, &run.report.coverage.ticks), report))
}

impl Marked {
    fn new(call: u64) -> Self {
        Self { call, since: std::time::Instant::now(), total: Split::default(), kinds: BTreeMap::new(), ops: BTreeMap::new(), short: 0 }
    }

    /// Whether this step is for the core trace and the program has signals for it.
    /// Copy-only programs give no events from the sources in `noted`. A zero TPC
    /// signal alone is inconclusive (a final kernel need not signal a consumer).
    /// For copies without a TPC signal, use queue timing even on a mixed list.
    fn watches(&self, copies: u32, [_, tpc]: [u32; 2]) -> bool {
        self.call % 2 == 1 && (copies == 0 || tpc != 0)
    }

    /// Chooses the trace of a program before it is submitted, from the ticks the card took in its earlier
    /// queue traces: the core trace for one that is long enough for the clock check, else the times of its queues.
    fn chooses_cores(&mut self, copies: u32, signals: [u32; 2], before: Option<u64>) -> bool {
        let wanted = self.watches(copies, signals);
        let long = before.is_some_and(|ticks| ticks >= WATCHED);
        self.short += usize::from(wanted && !long);
        wanted && long
    }

    /// One drained submission with the ordinary completion checks, timed by queue markers.
    pub(crate) fn run_checked(&mut self, s: &mut DagSession, name: &str, dag: &PreparedDag) -> Result<(), Error> {
        let report = self.run_ops(s, name, &[], dag)?;
        Ok(Whole::of(dag).check(0, &report)?)
    }

    /// Runs `dag`, which leaves the same results as an ordinary run, and adds its times.
    pub(crate) fn run(&mut self, s: &mut DagSession, name: &str, dag: &PreparedDag) -> Result<(), Error> {
        self.run_ops(s, name, &[], dag).map(drop)
    }

    /// [`Self::run`] of a program whose operations are `ops`: [`Self::finish`] prints their times too.
    /// The report is the caller's to check, as that of an ordinary run.
    pub(crate) fn run_ops(&mut self, s: &mut DagSession, name: &str, ops: &[String], dag: &PreparedDag) -> Result<RunReport, Error> {
        // Select the trace before submitting. A failed capture may already have executed the program.
        let key = traced().then(|| program_key(name, ops, [dag.counters(), dag.edma_counters()]));
        if key.is_some_and(|key| self.chooses_cores(dag.edma_workers(), dag.counters(), span_before(key))) {
            let (split, report) = watched(s, self.call, name, ops, dag).map_err(|e| located(format!("watched {name}"), e))?;
            self.add(name, &split);
            return Ok(report);
        }
        let since = clock();
        let (split, steps, report) = captured(s, dag).map_err(|e| located(format!("marked {name}"), e.into()))?;
        self.add(name, &split);
        if let Some(key) = key {
            note_span(key, &split);
            let label = |i: &usize| ops.get(*i).cloned().unwrap_or_default();
            let steps: Vec<_> = steps.iter().map(|s| format!("[{:?},{},{},{:?}]", s.engine, s.start, s.end, s.nodes.iter().map(label).collect::<Vec<_>>())).collect();
            note(format!("{},\"steps\":[{}]}}", heading(self.call, name, "queues", since, &report, split.span), steps.join(",")))?;
        }
        for (kind, t) in op_times(&steps, ops) {
            let sum = self.ops.entry(kind).or_default();
            (sum.count, sum.window, sum.moved) = (sum.count + t.count, sum.window + t.window, sum.moved + t.moved);
        }
        Ok(report)
    }

    fn add(&mut self, name: &str, split: &Split) {
        self.total.add(split, 1);
        self.kinds.entry(kind_of(name)).or_default().add(split, 1);
    }

    pub(crate) fn finish(self, what: &str) {
        let Self { call, since, total, kinds, ops, short } = self;
        eprintln!("[direct-step] call={call} {what}: {total} (host and trace {:.3} ms)", since.elapsed().as_secs_f64() * 1e3);
        for (kind, split) in kinds {
            eprintln!("[direct-step] call={call}   {kind}: {split}");
        }
        if short > 0 {
            eprintln!("[direct-step] call={call}   {short} programs gave queue times: not timed before, or under {} us on the card", WATCHED as f64 / TICKS_PER_US);
        }
        let mut ops: Vec<_> = ops.into_iter().collect();
        ops.sort_by_key(|(_, t)| std::cmp::Reverse(t.moved));
        for (kind, t) in ops {
            let us = |t: u64| t as f64 / TICKS_PER_US;
            eprintln!("[direct-step] call={call}   {kind}: n={} device={:.1}us windows={:.1}us", t.count, us(t.moved), us(t.window));
        }
    }
}

/// Host work between marked submissions (transfers, picking): inside the window of
/// `GAUDIUM_DIRECT_STEP_PROF`, print the time since `since` and return the time now, so
/// that successive parts chain.
pub(crate) fn host_part(what: &str, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    let call = CALLS.load(std::sync::atomic::Ordering::Relaxed);
    if reports(call) {
        eprintln!("[direct-step] before call={call} host {what}: ms={:.3}", (now - since).as_secs_f64() * 1e3);
    }
    now
}

thread_local! {
    /// What the programs of this thread took since [`take_reports`]: the model's, and its drafter's.
    static TOOK: Cell<[Reports; 2]> = Cell::default();
}

/// Adds the reports of programs of which the first `drafts` are the drafter's.
// TODO(proof #1217): every program counts once, on the thread that ran it.
pub(crate) fn count(reports: &[RunReport], drafts: usize) {
    let mut sums = TOOK.get();
    for (i, report) in reports.iter().enumerate() {
        sums[usize::from(i < drafts)].add(report);
    }
    TOOK.set(sums);
}

/// Counts what a program took where its reader looks: in `own`, the sums an engine keeps for the reader of
/// its one request, or else in those of the thread ([`take_reports`]), which the reader of several lanes
/// takes.
// TODO(proof #1217): a program counts once, for one of the two.
pub(crate) fn tally(own: &mut Option<[Reports; 2]>, report: &RunReport, draft: bool) {
    match own {
        Some(stats) => stats[usize::from(draft)].add(report),
        None => count(std::slice::from_ref(report), usize::from(draft)),
    }
}

/// What the programs of this thread took since the last call: the model's, and its drafter's.
pub(crate) fn take_reports() -> [Reports; 2] {
    TOOK.take()
}

/// What the report of a finished run of a program has to say.
#[derive(Clone, Copy, Debug)]
struct Whole {
    /// The signals of its matrix, vector and copy work.
    signals: [u32; 4],
    credits: u32,
    /// Some of its matrix products take their inputs by a word that an earlier one wrote.
    routed: bool,
}

impl Whole {
    fn of(p: &PreparedDag) -> Self {
        let ([mme, tpc], [copies, more]) = (p.counters(), p.edma_counters());
        Self { signals: [mme, tpc, copies, more], credits: p.increments(), routed: p.uses_compact_mme() }
    }

    /// A step that ran other descriptors than it has ends its requests, and the model loads again. Missing
    /// signals do not say that the card is at rest, so behind them it stays closed. (A cursor reset adds a
    /// credit. An engine with experts compares their words itself.)
    // TODO(proof #1217): no result of a step is used unless every part of each of its programs
    // signalled, and none ran a routed product it does not have.
    fn check(&self, i: usize, r: &RunReport) -> Result<(), Failed> {
        let (signals, others) = r.sobs.split_at(4);
        if signals != self.signals || others != [0; 4] || r.compute_increments < self.credits {
            return Err(format!("program {i} of a step signalled {:?} with {} credits, not {:?} with {}", r.sobs, r.compute_increments, self.signals, self.credits).into());
        }
        if !self.routed && (r.mme_patched, r.mme_skipped) != (0, 0) {
            return Err(Failed::step_refused(format!("program {i} of a step has no routed products and ran {}, {} of them skipped", r.mme_patched + r.mme_skipped, r.mme_skipped)));
        }
        Ok(())
    }
}

/// Checks the report of every program of a step.
fn finished(step: impl ExactSizeIterator<Item = Whole>, reports: &[RunReport]) -> Result<(), Failed> {
    if step.len() != reports.len() {
        return Err(format!("{} reports of {} programs", reports.len(), step.len()).into());
    }
    step.zip(reports).enumerate().try_for_each(|(i, (p, r))| p.check(i, r))
}

/// Checks the reports of `step`, and counts them.
fn settle(step: &[&PreparedDag], reports: &[RunReport], drafts: usize) -> Result<(), Error> {
    finished(step.iter().map(|p| Whole::of(p)), reports)?;
    count(reports, drafts);
    Ok(())
}

/// Runs the programs of a transfer or a readout, each drained before the next. Nothing counts their time.
pub(crate) fn run_drained(s: &mut DagSession, programs: &[&PreparedDag]) -> Result<(), Error> {
    let reports = s.run_sequence(programs)?;
    finished(programs.iter().map(|p| Whole::of(p)), &reports)?;
    #[cfg(feature = "rapid-family")]
    super::rapid_family::submitted_kernels(programs);
    Ok(())
}

/// Runs one program of a step, for an engine that runs them one by one ([`take_reports`]).
pub(crate) fn run_one(s: &mut DagSession, program: &PreparedDag) -> Result<(), Error> {
    let report = s.run_streamed(program)?.report;
    settle(&[program], &[report], 0)?;
    #[cfg(feature = "rapid-family")]
    super::rapid_family::submitted_kernels(&[program]);
    Ok(())
}

/// Runs the programs of a prompt tile, one streamed behind the other ([`take_reports`]).
pub(crate) fn run_tile(s: &mut DagSession, programs: &[&PreparedDag]) -> Result<(), Error> {
    let reports: Vec<_> = s.run_sequence_streamed(programs)?.runs.into_iter().map(|r| r.report).collect();
    settle(programs, &reports, 0)?;
    #[cfg(feature = "rapid-family")]
    super::rapid_family::submitted_kernels(programs);
    Ok(())
}

/// Run `seq` as the engine otherwise would (`streamed`: one streamed program, else a drained
/// sequence). With `GAUDIUM_DIRECT_STEP_PROF=first,count`, submissions `first..first + count`
/// of the process (counted over every call of this function) run with device markers
/// instead and print one line: programs, wall time, the device spans of the programs, the
/// gaps between them and the host's own share.
pub(crate) fn run_marked(s: &mut DagSession, seq: &[&PreparedDag], streamed: bool, what: &str) -> Result<(), Error> {
    run_reported(s, seq, streamed, what).map(drop)
}

/// [`run_marked`] for a step whose first `drafts` programs are the drafter's: the live profile
/// shows their time apart.
pub(crate) fn run_marked_step(s: &mut DagSession, seq: &[&PreparedDag], drafts: usize, streamed: bool, what: &str) -> Result<(), Error> {
    let reports = run_counted(s, seq, drafts, streamed, what)?;
    if drafts > 0 {
        // each program is drained before the next is published
        live_profile::split(Phase::Verify, Phase::Draft, reports.iter().take(drafts).map(|r| r.submit_to_drain).sum());
    }
    Ok(())
}

/// [`run_marked`] for the programs of a drafter that runs apart from the model's.
pub(crate) fn run_drafter(s: &mut DagSession, seq: &[&PreparedDag], what: &str) -> Result<(), Error> {
    run_counted(s, seq, seq.len(), true, what).map(drop)
}

/// [`run_marked`], with the report of every program.
pub(crate) fn run_reported(s: &mut DagSession, seq: &[&PreparedDag], streamed: bool, what: &str) -> Result<Vec<RunReport>, Error> {
    run_counted(s, seq, 0, streamed, what)
}

fn run_counted(s: &mut DagSession, seq: &[&PreparedDag], drafts: usize, streamed: bool, what: &str) -> Result<Vec<RunReport>, Error> {
    let reports = run_timed(s, seq, streamed, what)?;
    settle(seq, &reports, drafts)?;
    #[cfg(feature = "rapid-family")]
    super::rapid_family::submitted_kernels(seq);
    Ok(reports)
}

fn run_timed(s: &mut DagSession, seq: &[&PreparedDag], streamed: bool, what: &str) -> Result<Vec<RunReport>, Error> {
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !reports(call) {
        return Ok(match (streamed, seq) {
            (true, [one]) => vec![s.run_streamed(one)?.report],
            (true, _) => s.run_sequence_streamed(seq)?.runs.into_iter().map(|r| r.report).collect(),
            _ => s.run_sequence(seq)?,
        });
    }
    if traced() {
        // (one after another: a family that runs its steps here has no names for its operations)
        let mut marked = Marked::new(call);
        let reports = seq.iter().enumerate().map(|(i, dag)| marked.run_ops(s, &format!("{what} {i}"), &[], dag)).collect();
        marked.finish(what);
        return reports;
    }
    let t = std::time::Instant::now();
    let profile = s.run_sequence_traced(seq).map_err(|e| located(format!("marked {what}"), e))?;
    let outer = t.elapsed();
    let (mut span, mut gap, mut host) = (0u64, 0u64, [("", std::time::Duration::ZERO); 10]);
    let mut each = String::new();
    for run in &profile.runs {
        if let Some(m) = run.device {
            span += m.span_ticks;
            gap += m.gap_ticks.unwrap_or(0);
            each += &format!(" {:.0}", m.span_ticks as f64 / TICKS_PER_US);
        }
        let h = &run.host;
        let phases = [
            ("validation", h.validation), ("mme_setup", h.mme_setup), ("mme_apply", h.mme_apply), ("mme_reset", h.mme_reset), ("encoding", h.encoding),
            ("submission", h.submission), ("counters", h.counters), ("clear_readback", h.clear_readback), ("mme_check", h.mme_check), ("mme_readback", h.mme_readback),
        ];
        host.iter_mut().zip(phases).for_each(|(sum, (name, took))| *sum = (name, sum.1 + took));
    }
    eprintln!(
        "[direct-step] call={call} {what}: programs={} wall_ms={:.3} with_trace_ms={:.3} device_ms={:.3} gap_ms={:.3} host_ms={:.3}",
        seq.len(),
        profile.wall.as_secs_f64() * 1e3,
        outer.as_secs_f64() * 1e3,
        span as f64 / TICKS_PER_US / 1e3,
        gap as f64 / TICKS_PER_US / 1e3,
        host.iter().map(|h| h.1).sum::<std::time::Duration>().as_secs_f64() * 1e3,
    );
    let told: String = host.iter().map(|(name, took)| format!(" {name} {:.0}", took.as_secs_f64() * 1e6)).collect();
    eprintln!("[direct-step] call={call} host microseconds:{told}");
    if seq.len() > 1 {
        eprintln!("[direct-step] call={call} device microseconds of each program:{each}");
    }
    Ok(profile.runs.into_iter().map(|r| r.report).collect())
}

/// An engine class left out of Direct programs for a timing run (`GAUDIUM_DIRECT_SKIP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    /// Every operation of a matrix engine.
    Mme,
    /// Every kernel launch.
    Tpc,
}

impl Skip {
    fn parse(value: &str) -> Result<Option<Self>, String> {
        match value.trim() {
            "" => Ok(None),
            "mme" => Ok(Some(Self::Mme)),
            "tpc" => Ok(Some(Self::Tpc)),
            other => Err(format!("GAUDIUM_DIRECT_SKIP is mme or tpc, not {other:?}")),
        }
    }

    fn drops(self, op: &Operation) -> bool {
        matches!(op, Operation::Tpc(_)) == (self == Self::Tpc)
    }
}

/// The class named in `GAUDIUM_DIRECT_SKIP`, if any. A load that skips a class computes
/// nothing meaningful: it exists to time what the other class costs alone.
pub(crate) fn skip() -> Result<Option<Skip>, Error> {
    static SKIP: OnceLock<Result<Option<Skip>, String>> = OnceLock::new();
    let parsed = SKIP.get_or_init(|| {
        let skip = Skip::parse(&std::env::var("GAUDIUM_DIRECT_SKIP").unwrap_or_default())?;
        if let Some(s) = skip {
            eprintln!("[direct] GAUDIUM_DIRECT_SKIP: programs run without {s:?} operations; the output is meaningless");
        }
        Ok(skip)
    });
    Ok(parsed.clone()?)
}

/// Whether `GAUDIUM_DIRECT_OP_PROF` asks for [`solo`] times.
pub(crate) fn op_prof() -> bool {
    std::env::var_os("GAUDIUM_DIRECT_OP_PROF").is_some()
}

/// What `run` makes of a program the session `built`. The inner error: the session refused to build it, nothing
/// ran, and another program may be tried. The outer one: it failed while it ran or was released, and the session
/// is of no use any more.
// TODO(proof #1217): an error after a program was built is never reported as a refusal.
fn ran<D, T>(built: Result<D, Error>, run: impl FnOnce(D) -> Result<T, Error>) -> Result<Result<T, Error>, Error> {
    match built {
        Ok(program) => run(program).map(Ok),
        Err(refused) => Ok(Err(refused)),
    }
}

/// What every operation of `nodes` costs: each launch after the first, and the first with what a program
/// costs around it, beside the time `est` gives the operation in the schedule of its program and the
/// operations it waits for. `buffers` are the buffers `nodes` work in. The copies of an operation write
/// the same bytes again and again, so the contents mean nothing afterwards.
pub(crate) fn solo(session: &mut DagSession, what: &str, nodes: &[Node], est: &[u32], buffers: &[Span]) -> Result<(), Error> {
    for (i, node) in nodes.iter().enumerate() {
        let class = match &node.op {
            Operation::Tpc(_) => "tpc",
            Operation::Edma(_) => "edma",
            _ => "mme",
        };
        let line = each(session, [4, 20], buffers, |_, n| {
            Ok((0..n).map(|k| Node { op: node.op.clone(), after: k.checked_sub(1).into_iter().collect() }).collect())
        })?;
        let planned = f64::from(est.get(i).copied().unwrap_or(0)) / 10.0;
        eprintln!("[op-prof] {what} {i} {class} {line} (planned {planned:.1}) after {:?}", node.after);
    }
    Ok(())
}

/// What the operations of `nodes`, whose edges count from the first of them, cost together: a program repeats them, each time
/// behind the time before. The sum of [`solo`] less this is what runs side by side.
pub(crate) fn group(session: &mut DagSession, what: &str, nodes: Vec<Node>, buffers: &[Span]) -> Result<(), Error> {
    let count = nodes.len();
    let line = each(session, [2, 10], buffers, |b, n| Ok(repeated(&edges(b, nodes.clone(), buffers, &[], what)?, n)))?;
    eprintln!("[op-prof] {what}, {count} operations together: {line}");
    Ok(())
}

/// `n` copies of a program: the operations of a copy that wait for nothing wait for the last ones of the copy before it.
fn repeated(one: &[Node], n: usize) -> Vec<Node> {
    let last: Vec<usize> = (0..one.len()).filter(|i| !one.iter().any(|x| x.after.contains(i))).collect();
    let copy = |k: usize| {
        let (first, last) = (k * one.len(), &last);
        one.iter().map(move |x| Node {
            op: x.op.clone(),
            after: match &x.after[..] {
                [] if k > 0 => last.iter().map(|l| first - one.len() + l).collect(),
                after => after.iter().map(|a| first + a).collect(),
            },
        })
    };
    (0..n).flat_map(copy).collect()
}

/// The time of one more copy in the program `copies` makes of so many, from the two counts `counts`, or that the
/// session refused such a program.
fn each(
    session: &mut DagSession,
    counts: [usize; 2],
    buffers: &[Span],
    copies: impl Fn(&DagBinder<'_>, usize) -> Result<Vec<Node>, Error>,
) -> Result<String, Error> {
    let mut wall = |n: usize| {
        let built = session.prepare_tiled_windows_reusing(buffers, |b| copies(b, n));
        ran(built, |dag| {
            let mut us = f64::INFINITY;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                session.run_streamed(&dag)?;
                us = us.min(t.elapsed().as_secs_f64() * 1e6);
            }
            session.release(dag)?;
            Ok(us)
        })
    };
    let [few, many] = counts;
    let cost = match wall(few)? {
        Ok(a) => wall(many)?.map(|b| (a, (b - a) / (many - few) as f64)),
        Err(e) => Err(e),
    };
    Ok(match cost {
        Ok((a, each)) => format!("{each:.1} us, the first {:.1}", a - each * (few - 1) as f64),
        Err(e) => format!("refused: {e}"),
    })
}

/// The rows one prompt program may take from position `pos` on, as `GAUDIUM_DIRECT_PROMPT_ROWS`
/// (`<rows>[@<position>]`) limits them: a test reads one prompt in programs of several sizes and
/// compares the bits.
pub(crate) fn prompt_rows(pos: usize) -> Result<usize, Error> {
    static LIMIT: OnceLock<Result<Option<(usize, usize)>, String>> = OnceLock::new();
    let limit = LIMIT.get_or_init(|| {
        let limit = parse_rows(&std::env::var("GAUDIUM_DIRECT_PROMPT_ROWS").unwrap_or_default())?;
        if let Some((rows, from)) = limit {
            eprintln!("[direct] GAUDIUM_DIRECT_PROMPT_ROWS: at most {rows} prompt rows a program from row {from} on");
        }
        Ok(limit)
    });
    Ok(match limit.clone()? {
        Some((rows, from)) if pos >= from => rows,
        _ => usize::MAX,
    })
}

fn parse_rows(s: &str) -> Result<Option<(usize, usize)>, String> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(None);
    }
    let (rows, from) = s.split_once('@').unwrap_or((s, "0"));
    match (rows.parse::<usize>(), from.parse::<usize>()) {
        (Ok(rows), Ok(from)) if rows > 0 => Ok(Some((rows, from))),
        _ => Err(format!("GAUDIUM_DIRECT_PROMPT_ROWS: {s:?} is not <rows> or <rows>@<position>")),
    }
}

/// `nodes` without the operations of `skip`. A kept node still waits for every kept node
/// that a dropped predecessor waited for, so the order the program imposed stays. A program
/// made of the skipped class alone is returned whole.
pub(crate) fn thin(nodes: Vec<Node>, skip: Option<Skip>) -> Vec<Node> {
    let Some(skip) = skip else { return nodes };
    let all = nodes.clone();
    // For every old node: the kept nodes (new numbering) that stand for it as a predecessor.
    let mut stands: Vec<Vec<usize>> = Vec::with_capacity(nodes.len());
    let mut kept = Vec::new();
    for (i, node) in nodes.into_iter().enumerate() {
        let mut after: Vec<usize> = node.after.iter().filter(|&&a| a < i).flat_map(|&a| stands[a].iter().copied()).collect();
        after.sort_unstable();
        after.dedup();
        if skip.drops(&node.op) {
            stands.push(after);
        } else {
            stands.push(vec![kept.len()]);
            kept.push(Node { op: node.op, after });
        }
    }
    // A program of the skipped class alone cannot be empty: it runs whole.
    if kept.is_empty() {
        return all;
    }
    kept
}

/// Infers the data edges of a program, as `DagBinder::with_tiled_reuse` does. When the graph is
/// refused, the error names the first operation whose addition breaks it: its position, its engine
/// class, and the nearest `marks` entry (position of a section's first operation and its name) at or
/// before it. A refused graph is otherwise one opaque error for several hundred operations.
pub(crate) fn edges(b: &DagBinder<'_>, nodes: Vec<Node>, reuse: &[Span], marks: &[(usize, String)], what: &str) -> Result<Vec<Node>, Error> {
    edges_by(|n| b.with_tiled_reuse(n, reuse).map_err(|e| e.to_string()), nodes, marks, what)
}

/// [`edges`] with the inference `infer` (a session's, or the SDK's own over stand-in buffers).
pub(crate) fn edges_by(infer: impl Fn(Vec<Node>) -> Result<Vec<Node>, String>, nodes: Vec<Node>, marks: &[(usize, String)], what: &str) -> Result<Vec<Node>, Error> {
    let kept = nodes.clone();
    let error = match infer(nodes) {
        #[cfg(feature = "rapid-family")]
        Ok(nodes) => return Ok(super::rapid_family::trace_edges(nodes, what)?),
        #[cfg(not(feature = "rapid-family"))]
        Ok(nodes) => return Ok(nodes),
        Err(e) => e,
    };
    // Adding an operation never repairs a graph, so the shortest refused prefix is found by halving.
    let (mut good, mut bad) = (0usize, kept.len());
    while bad - good > 1 {
        let mid = good + (bad - good) / 2;
        if infer(kept[..mid].to_vec()).is_ok() { good = mid } else { bad = mid }
    }
    Err(format!("{what} edges: {error}: {}", culprit(&kept, good, marks)).into())
}

/// Names operation `at` of a program for [`edges`].
fn culprit(nodes: &[Node], at: usize, marks: &[(usize, String)]) -> String {
    let class = match nodes.get(at).map(|n| &n.op) {
        Some(Operation::Tpc(_)) => "kernel launch",
        Some(Operation::Edma(_)) => "copy",
        Some(_) => "matrix product",
        None => "no operation",
    };
    match marks.iter().rev().find(|(first, _)| *first <= at) {
        Some((first, name)) => format!("operation {at} of {} ({class}), {} after the start of {name}", nodes.len(), at - first),
        None => format!("operation {at} of {} ({class})", nodes.len()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::trace::activity::coresight::live::check_reference_bracket;
    use std::time::Duration;

    /// A program's time reaches one reader: the observer of the one request, or that of the lanes.
    /// Behind any other error of a trace the program may have run, or the driver failed: the clock read
    /// ahead of the image's upload leaves a session that says it still works.
    #[test]
    fn only_a_trace_without_pages_was_never_submitted() {
        for e in NO_TRACE_PAGES {
            assert!(matches!(untraced(e.into()), Untraced::Refused(_)), "{e}");
        }
        for e in ["DAG session tainted by previous hardware or transfer error", "queue trace clock mismatch", "a run: trace exceeds command pool", "hlthunk_get_time_sync_info returned -5", "split queue trace staging mismatch"] {
            assert!(matches!(untraced(e.into()), Untraced::Failed(_)), "{e}");
        }
    }

    #[test]
    fn a_program_s_report_counts_for_one_reader() {
        let report = RunReport {
            sobs: [0; 8],
            compute_increments: 3,
            doorbell: Duration::from_nanos(200),
            submit_to_drain: Duration::from_micros(870),
            mme_patched: 1,
            mme_skipped: 0,
            mme_passthrough: 2,
        };
        let shown = |sums: [Reports; 2]| sums.map(|r| format!("{r:?}"));
        let mut counted = [Reports::default(); 2];
        counted[0].add(&report);
        let nothing = shown(Default::default());
        for draft in [false, true] {
            if draft {
                counted.swap(0, 1);
            }
            assert_ne!(shown(counted), nothing);
            for one in [true, false] {
                take_reports();
                let mut own = one.then(Default::default);
                tally(&mut own, &report, draft);
                let lanes = shown(take_reports());
                let (own, there) = (own.map(shown), shown(counted));
                assert_eq!((own, lanes), if one { (Some(there), nothing.clone()) } else { (None, there) });
            }
        }
    }

    #[test]
    fn a_step_counts_only_when_every_part_of_it_finished() {
        let none = Duration::ZERO;
        let of = |sobs: [u32; 4], credits| {
            let mut all = [0; 8];
            all[..4].copy_from_slice(&sobs);
            RunReport { sobs: all, compute_increments: credits, doorbell: none, submit_to_drain: none, mme_patched: 0, mme_skipped: 0, mme_passthrough: 9 }
        };
        let step = [Whole { signals: [4, 24, 0, 0], credits: 3, routed: false }, Whole { signals: [4, 0, 8, 0], credits: 1, routed: true }];
        let whole = [of([4, 24, 0, 0], 4), RunReport { mme_patched: 3, mme_skipped: 1, ..of([4, 0, 8, 0], 1) }];
        let ran = |reports: &[RunReport]| finished(step.into_iter(), reports);
        assert!(ran(&whole).is_ok());
        assert!(ran(&whole[..1]).is_err(), "a program without its report");
        let stray = RunReport { sobs: [4, 24, 0, 0, 0, 1, 0, 0], ..whole[0] };
        for first in [of([3, 24, 0, 0], 3), of([4, 23, 0, 0], 3), of([4, 24, 0, 0], 2), stray] {
            // (the card may still be at work: it stays closed)
            assert!(ran(&[first, whole[1]]).unwrap_err().closed_as_usual().is_err(), "{first:?}");
        }
        for (mme_patched, mme_skipped) in [(1, 0), (0, 1)] {
            let refused = ran(&[RunReport { mme_patched, mme_skipped, ..whole[0] }, whole[1]]).unwrap_err();
            assert!(refused.closed_as_usual().is_ok(), "the step is over: the model loads again");
        }
    }

    #[test]
    fn only_a_program_that_was_never_built_is_refused() {
        let e = |s: &str| -> Error { s.into() };
        assert_eq!(ran(Ok(2), |n| Ok(n * 3)).unwrap().unwrap(), 6);
        let refused = ran(Err::<i32, _>(e("no window")), |_| -> Result<i32, Error> { unreachable!("a refused program ran") });
        assert_eq!(refused.unwrap().unwrap_err().to_string(), "no window");
        assert_eq!(ran(Ok(()), |()| Err::<i32, _>(e("wait timed out"))).unwrap_err().to_string(), "wait timed out");
    }

    #[test]
    fn prompt_row_limits_name_rows_and_a_position() {
        assert_eq!(parse_rows(""), Ok(None));
        assert_eq!(parse_rows("1"), Ok(Some((1, 0))));
        assert_eq!(parse_rows(" 16@131072 "), Ok(Some((16, 131_072))));
        assert!(["0", "a", "1@", "-1", "1@x"].iter().all(|s| parse_rows(s).is_err()));
    }

    #[test]
    fn step_windows_are_first_and_count() {
        assert_eq!(step_windows("40, 3"), [(40, 3)]);
        assert_eq!(step_windows("4,1; 40,3"), [(4, 1), (40, 3)]);
        assert!(step_windows("").is_empty() && step_windows("40").is_empty());
    }

    #[test]
    fn the_times_of_the_operations_add_up_to_the_program() {
        let step = |engine, node, start, end| Step { engine, nodes: vec![node], start, end };
        let names = ["L0_s0_dot", "L0_s1_dot", "L0_post"].map(String::from);
        // (the second product runs beside the first, and the kernel ends before it)
        let t = op_times(&[step("tpc", 2, 5, 18), step("mme", 0, 0, 10), step("mme", 1, 2, 20)], &names);
        assert_eq!(t["mme L#_s#_dot"], OpTime { count: 2, window: 28, moved: 12 });
        assert_eq!(t["tpc L#_post"], OpTime { count: 1, window: 13, moved: 8 });
    }

    #[test]
    fn a_spell_of_a_core_is_from_its_start_to_its_next_stop() {
        let events = [(1, true, 110), (2, false, 111), (2, true, 112), (1, false, 130), (1, true, 140), (2, false, 150), (1, true, 145), (1, false, 160), (2, true, 170)];
        let spells = spells(events.into_iter(), 100);
        assert_eq!(spells, BTreeMap::from([(1, vec![[10, 30], [40, 60]]), (2, vec![[12, 50]])]));
    }

    #[test]
    fn copy_programs_without_a_vector_signal_keep_queue_timing() {
        let odd = Marked::new(1);
        assert!(!odd.watches(5, [0, 0]));
        assert!(!odd.watches(5, [2, 0]));
        assert!(odd.watches(5, [2, 24]));
        assert!(odd.watches(0, [0, 0]));
        assert!(!Marked::new(2).watches(0, [2, 24]));
    }

    fn on_card(span: u64) -> Split {
        Split { programs: 1, span, ..Split::default() }
    }

    #[test]
    fn a_short_or_unknown_program_never_gets_the_core_trace() {
        assert_eq!(WATCHED as f64, 500.0 * TICKS_PER_US);
        let mut odd = Marked::new(1);
        for before in [None, Some(500), Some(3_000), Some(WATCHED - 1)] {
            assert!(!odd.chooses_cores(0, [2, 24], before), "{before:?}");
        }
        assert_eq!(odd.short, 4);
        assert!(odd.chooses_cores(0, [2, 24], Some(WATCHED)));
        // (a copy program or an even step is not for the core trace, however long it is)
        assert!(!odd.chooses_cores(5, [0, 0], Some(10 * WATCHED)));
        assert_eq!(odd.short, 4);
        let mut even = Marked::new(2);
        assert!(!even.chooses_cores(0, [2, 24], Some(10 * WATCHED)) && !even.chooses_cores(0, [2, 24], None));
        assert_eq!(even.short, 0);
    }

    /// A queue trace of 4,705 ticks, 94.1 us, whose host stalled for 550 us: the host saw 644 us, but the core
    /// trace of the next run, behind no stall, is the refused capture of issue #1208.
    #[test]
    fn a_stalled_host_does_not_make_a_short_program_long() {
        notes_room();
        let key = program_key("reduce T512 C1", &[], [[0, 24], [0, 0]]);
        let (queues, host) = (on_card(4_705), Duration::from_nanos(94_100 + 550_000));
        assert!(host.as_secs_f64() * 1e6 * TICKS_PER_US >= WATCHED as f64, "the host's time alone would pass");
        note_span(key, &queues);
        assert_eq!(span_before(key), Some(4_705));
        assert!(!Marked::new(1).chooses_cores(0, [0, 24], span_before(key)));
        let config = watch_config().unwrap();
        assert!(check_reference_bracket(317_901_025, 317_905_730, Duration::from_nanos(85_742), config.expected_hz, config.tolerance_ppm).is_err());
        notes_room();
    }

    #[test]
    fn the_shortest_queue_trace_of_a_program_counts_until_the_next_load() {
        let ops = ["dot", "post"].map(String::from);
        let key = program_key("verify step", &ops, [[2, 24], [0, 0]]);
        assert_eq!(key, program_key("verify step", &ops, [[2, 24], [0, 0]]));
        for other in [
            program_key("verify step 2", &ops, [[2, 24], [0, 0]]),
            program_key("verify step", &ops[..1], [[2, 24], [0, 0]]),
            program_key("verify step", &ops, [[2, 24], [5, 0]]),
        ] {
            assert_ne!(key, other);
        }
        notes_room();
        assert_eq!(span_before(key), None);
        for span in [45_000, 24_000, 35_000] {
            note_span(key, &on_card(span));
        }
        assert_eq!(span_before(key), Some(24_000));
        assert_eq!(span_before(!key), None);
        notes_room();
        assert_eq!(span_before(key), None);
    }

    /// Refused captures behind issue #1208: ticks of the card, nanoseconds of the host.
    #[test]
    fn the_clock_check_is_the_sdk_s_and_the_shortest_watched_program_passes_it() {
        let config = watch_config().unwrap();
        assert_eq!((config.expected_hz, config.tolerance_ppm), (50_000_000, 25_000));
        let check = |ticks: u64, ns: u64| check_reference_bracket(1_000, 1_000 + ticks, Duration::from_nanos(ns), config.expected_hz, config.tolerance_ppm);
        let shortest = WATCHED * 20;
        for (ticks, ns) in [(4_705, 85_742), (9_248, 175_642), (9_197, 176_887), (9_050, 190_440)] {
            assert!(check(ticks, ns).is_err(), "{ticks} ticks in {ns} ns");
            // The same error at the ends of the shortest bracket that is chosen.
            assert!(check((shortest + ticks * 20 - ns) / 20, shortest).is_ok(), "{ticks} ticks in {ns} ns");
        }
        // A clock that really runs 3 % fast is refused at every length.
        for ns in [shortest, 10 * shortest, 100 * shortest] {
            assert!(check(ns / 20 * 103 / 100, ns).is_err());
        }
    }

    #[test]
    fn every_process_has_a_trace_of_its_own() {
        let of = |process| trace_file("/x/step.trace".as_ref(), process);
        assert_eq!(of(41), std::path::Path::new("/x/step.trace.41"));
        assert_ne!(of(41), of(42));
    }

    #[test]
    fn a_marked_step_sums_its_programs_by_kind() {
        let one = Split { programs: 1, span: 10, mme: 4, tpc: 5, both: 1, idle: 2 };
        let mut m = Marked::new(0);
        for name in ["layer3.moe", "layer27.moe", "gather"] {
            m.add(name, &one);
        }
        assert_eq!((m.total.programs, m.total.span, m.total.idle), (3, 30, 6));
        assert_eq!(m.kinds.keys().collect::<Vec<_>>(), ["gather", "layer#.moe"]);
        assert_eq!((m.kinds["layer#.moe"].programs, m.kinds["layer#.moe"].mme), (2, 8));
    }

    #[test]
    fn skip_names_one_class_or_none() {
        assert_eq!(Skip::parse(""), Ok(None));
        assert_eq!(Skip::parse("mme"), Ok(Some(Skip::Mme)));
        assert_eq!(Skip::parse(" tpc "), Ok(Some(Skip::Tpc)));
        assert!(Skip::parse("both").is_err());
    }

    #[test]
    fn split_counts_each_mask_once() {
        let mut t = [0u64; 16];
        t[0] = 5; // nothing queued
        t[Engine::Mme.mask()] = 7;
        t[Engine::Tpc.mask()] = 11;
        t[Engine::Mme.mask() | Engine::Tpc.mask()] = 13;
        t[Engine::Edma.mask()] = 17;
        let s = Split::of(53, &t);
        assert_eq!((s.mme, s.tpc, s.both, s.idle), (20, 24, 13, 22));
        assert_eq!(s.mme + s.tpc - s.both + s.idle, s.span);
        let mut sum = Split::default();
        sum.add(&s, 3);
        assert_eq!((sum.programs, sum.span), (3, 159));
    }

    #[test]
    fn bases_parse() {
        assert_eq!(bases("7680, 32256"), [7680, 32256]);
        assert_eq!(bases("yes"), [0]);
    }

    #[test]
    fn sob_audit_defaults_to_64_and_disables_on_zero() {
        assert_eq!(parse_sob_audit(None).map(std::num::NonZeroU32::get), Some(64));
        assert_eq!(parse_sob_audit(Some("0")), None);
        assert_eq!(parse_sob_audit(Some(" 32 ")).map(std::num::NonZeroU32::get), Some(32));
        assert_eq!(parse_sob_audit(Some("bad")), None);
    }
}
