//! Opt-in time breakdown of Direct-SCAL programs, shared by the Direct model families.
//!
//! A capture replays one resident program with queue markers (50 MHz device clock) and
//! reports how long each engine class had work in its queues, how long both had, and how
//! long neither had. Queue time includes waiting inside an engine's own list, so these are
//! upper bounds of busy time and lower bounds of idle time.
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag},
    trace::Engine,
};
use std::collections::BTreeMap;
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
/// valid memory (their contents do not matter for the timing).
pub(crate) fn capture(s: &mut DagSession, dag: &PreparedDag) -> Result<(Split, Vec<Step>), Error> {
    let mut plan = s.prepare_split_queue_trace(&[dag])?;
    let shot = s.run_prepared_split_queues(&mut plan);
    s.release_split_queue_trace(plan)?;
    let q = shot?.queues;
    let cover = &q.post_fence_coverage;
    let mut steps: BTreeMap<usize, Step> = BTreeMap::new();
    for w in &q.workers {
        let start = w.post_fence_interval.start.wrapping_sub(cover.origin);
        let end = w.post_fence_interval.end.wrapping_sub(cover.origin);
        let engine = match w.envelope.engine {
            Engine::Mme => "mme",
            Engine::Tpc => "tpc",
            Engine::Edma => "edma",
            Engine::Pdma => "pdma",
        };
        steps
            .entry(w.dispatch)
            .and_modify(|p| {
                p.start = p.start.min(start);
                p.end = p.end.max(end);
            })
            .or_insert_with(|| Step {
                engine,
                nodes: dag.dispatch_nodes(w.dispatch).map(<[usize]>::to_vec).unwrap_or_default(),
                start,
                end,
            });
    }
    Ok((Split::of(cover.span_ticks, &cover.ticks), steps.into_values().collect()))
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

/// `first,count` of `GAUDIUM_DIRECT_STEP_PROF`: which marked submissions report.
fn step_window(value: &str) -> Option<(u64, u64)> {
    let (first, count) = value.split_once(',')?;
    Some((first.trim().parse().ok()?, count.trim().parse().ok()?))
}

static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Submission `call` of the process is inside the window of `GAUDIUM_DIRECT_STEP_PROF`.
fn reports(call: u64) -> bool {
    static WINDOW: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    let window = *WINDOW.get_or_init(|| step_window(&std::env::var("GAUDIUM_DIRECT_STEP_PROF").unwrap_or_default()));
    window.is_some_and(|(first, count)| call >= first && call - first < count)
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

/// Run `seq` as the engine otherwise would (`streamed`: one streamed program, else a drained
/// sequence). With `GAUDIUM_DIRECT_STEP_PROF=first,count`, submissions `first..first + count`
/// of the process (counted over every call of this function) run with device markers
/// instead and print one line: programs, wall time, the device spans of the programs, the
/// gaps between them and the host's own share.
pub(crate) fn run_marked(s: &mut DagSession, seq: &[&PreparedDag], streamed: bool, what: &str) -> Result<(), Error> {
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !reports(call) {
        match (streamed, seq) {
            (true, [one]) => drop(s.run_streamed(one)?),
            (true, _) => drop(s.run_sequence_streamed(seq)?),
            _ => drop(s.run_sequence(seq)?),
        }
        return Ok(());
    }
    let t = std::time::Instant::now();
    let profile = s.run_sequence_traced(seq).map_err(|e| format!("marked {what}: {e}"))?;
    let outer = t.elapsed();
    let (mut span, mut gap, mut host) = (0u64, 0u64, std::time::Duration::ZERO);
    let mut each = String::new();
    for run in &profile.runs {
        if let Some(m) = run.device {
            span += m.span_ticks;
            gap += m.gap_ticks.unwrap_or(0);
            each += &format!(" {:.0}", m.span_ticks as f64 / TICKS_PER_US);
        }
        let h = &run.host;
        host += h.validation + h.mme_setup + h.mme_apply + h.mme_reset + h.encoding + h.submission
            + h.counters + h.clear_readback + h.mme_check + h.mme_readback;
    }
    eprintln!(
        "[direct-step] call={call} {what}: programs={} wall_ms={:.3} with_trace_ms={:.3} device_ms={:.3} gap_ms={:.3} host_ms={:.3}",
        seq.len(),
        profile.wall.as_secs_f64() * 1e3,
        outer.as_secs_f64() * 1e3,
        span as f64 / TICKS_PER_US / 1e3,
        gap as f64 / TICKS_PER_US / 1e3,
        host.as_secs_f64() * 1e3,
    );
    if seq.len() > 1 {
        eprintln!("[direct-step] call={call} device microseconds of each program:{each}");
    }
    Ok(())
}

/// Time split of one prompt tile whose programs are submitted one at a time, by kind of program
/// (layer numbers removed). Tiles count as submissions of `GAUDIUM_DIRECT_STEP_PROF`: the tiles
/// inside its window run every program with queue markers, and the tile on either side of the
/// window runs as always and reports its wall time alone, to compare with.
pub(crate) struct TileProfile {
    call: u64,
    start: std::time::Instant,
    traced: bool,
    kinds: BTreeMap<String, Split>,
    refused: BTreeMap<String, u64>,
}

impl TileProfile {
    /// Counts a prompt tile, or a pair submitted as one; `None` for one that reports nothing.
    pub(crate) fn begin() -> Option<Self> {
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let traced = reports(call);
        (traced || reports(call + 1) || (call > 0 && reports(call - 1))).then(|| Self {
            call,
            start: std::time::Instant::now(),
            traced,
            kinds: BTreeMap::new(),
            refused: BTreeMap::new(),
        })
    }

    /// Runs `dag` with queue markers. `false`: this tile is not traced, or the program cannot
    /// be; nothing ran and the caller submits it as always.
    pub(crate) fn run(&mut self, s: &mut DagSession, dag: &PreparedDag, name: &str) -> Result<bool, Error> {
        if !self.traced {
            return Ok(false);
        }
        let kind = kind_of(name);
        let mut plan = match s.prepare_split_queue_trace(&[dag]) {
            Ok(plan) => plan,
            Err(_) => {
                *self.refused.entry(kind).or_default() += 1;
                return Ok(false);
            }
        };
        let shot = s.run_prepared_split_queues(&mut plan);
        s.release_split_queue_trace(plan)?;
        let cover = shot?.queues.post_fence_coverage;
        self.kinds.entry(kind).or_default().add(&Split::of(cover.span_ticks, &cover.ticks), 1);
        Ok(true)
    }

    pub(crate) fn finish(self, what: &str) {
        let wall = self.start.elapsed().as_secs_f64() * 1e3;
        eprintln!("[direct-tile] call={} {what}: wall_ms={wall:.3}{}", self.call, if self.traced { " (traced)" } else { "" });
        let mut all = Split::default();
        for (kind, split) in &self.kinds {
            all.add(split, 1);
            eprintln!("[direct-tile] call={} {kind}: {split}", self.call);
        }
        if self.traced {
            eprintln!("[direct-tile] call={} total: {all}", self.call);
        }
        for (kind, n) in &self.refused {
            eprintln!("[direct-tile] call={} {kind}: {n} programs cannot be traced", self.call);
        }
    }
}

/// A program's name without its layer numbers (`L12_core+L13_h` is `L_core+L_h`).
fn kind_of(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if !(c.is_ascii_digit() && out.ends_with('L')) {
            out.push(c);
        }
    }
    out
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
    let kept = nodes.clone();
    let error = match b.with_tiled_reuse(nodes, reuse) {
        Ok(nodes) => return Ok(nodes),
        Err(e) => e,
    };
    // Adding an operation never repairs a graph, so the shortest refused prefix is found by halving.
    let (mut good, mut bad) = (0usize, kept.len());
    while bad - good > 1 {
        let mid = good + (bad - good) / 2;
        if b.with_tiled_reuse(kept[..mid].to_vec(), reuse).is_ok() { good = mid } else { bad = mid }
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

    #[test]
    fn program_kinds_drop_the_layer_number() {
        assert_eq!(kind_of("L12_core+L3_h"), "L_core+L_h");
        assert_eq!(kind_of("ctx_concat"), "ctx_concat");
        assert_eq!(kind_of("L0_mlp_512"), "L_mlp_512");
    }

    #[test]
    fn step_window_is_first_and_count() {
        assert_eq!(step_window("40, 3"), Some((40, 3)));
        assert_eq!(step_window(""), None);
        assert_eq!(step_window("40"), None);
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
