//! Single-device Direct experiments. Only compiled in the experimental runner.
#[allow(dead_code)]
#[path = "rapid/group.rs"]
mod group;
#[path = "rapid/overlay.rs"]
mod overlay;
// (the runner that `tools/rapid` adds to a build of NemoChonk uses the rest)
#[allow(dead_code)]
#[path = "rapid/plan.rs"]
mod plan;
use super::direct_schedule::{self, priority};
use g2cf_exec::packets::dag::Node;
use std::path::PathBuf;
pub(crate) struct Config {
    session: Session,
    closing: std::sync::atomic::AtomicBool,
    start: Instant,
    parent: u32,
    pub model: PathBuf,
    pub kernels: PathBuf,
    pub h6: PathBuf,
    pub context: u32,
    pub pci: String,
    pub family: String,
    pub live: crate::live_report::LiveReporter,
    pub usable: u64,
    pub tokens: Vec<i32>,
    pub budget: Budget,
}
#[derive(Default, Clone, Copy)]
pub(crate) struct Budget {
    pub blocks: usize,
    pub usable: u64,
    pub arena: u64,
    pub weights: u64,
    pub overhead: u64,
}
pub(crate) trait Resident {
    // A failed drain, release or page check always ends the load.
    fn retire(&mut self) -> Result<(), String>;
    // Prepare only. No trial may have launched when this returns an error.
    fn rebind(&mut self, prefix: usize, rows: usize) -> Result<(), RebindError>;
    fn ready(&mut self, _c: &Config) -> Result<(), String> {
        Ok(())
    }
    fn check_sample(&self) -> Result<(), String> {
        Ok(())
    }
    fn control_pages(&self) -> Option<usize> {
        None
    }
    // "serving", or what the control runs instead of the program a load serves by default.
    fn control_is(&self) -> String {
        "serving".into()
    }
    // Reset request to position zero and rebuild prefix on every repetition.
    fn reset(&mut self, prefix: &[i32]) -> Result<(), String>;
    // The greedy serving step includes its own prediction. Only Rapid reads the extra score row.
    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<(), String>;
    fn scores(&mut self) -> Result<Vec<f32>, String>;
    fn end_sample(&self, _status: &str) {}

    // Token replay: the context is filled in blocks of 4,096 positions from position zero. Most
    // of a block is read with one `extend`, always from a multiple of 4,096. The decode step
    // then generates the last tokens of the block, each from the token before it
    // (`forward(&[token], pos, true)`). The engine's own choice after the last row read and after
    // every generated token is compared with the control's.

    // Read `ids` as the next rows of the request, cut as serving cuts a prompt that ends behind
    // them: whole tiles first, the readout behind the last row. `pos` is the position of the
    // first of them. The state of the request is kept, so the next call continues at
    // `pos + ids.len()`.
    // TODO(rusty-bends-overhaul): a replay never reads a row at or past the context of the load.
    fn extend(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
        if pos == 0 && ids.len() <= plan::MAX_ROWS {
            self.forward(ids, 0, false)
        } else {
            Err("this model cannot continue a prompt in a replay yet".into())
        }
    }
    // The engine's greedy token after the last row read by `extend` or `forward`.
    fn pick(&mut self) -> Result<i32, String> {
        Ok(greedy(&self.scores()?))
    }
    // Keep the state of the request at its current position under `slot`, one of
    // `plan::MAX_MARKS`. The control does so while it fills the context, at the start of each
    // window. `rewind(slot)` continues from there: the request stands at the kept position with
    // the kept state, and the next call is `extend` at that position. The rows in front of it
    // stay as they are on the card, so a rewind never clears or rebuilds rows, and it may go to
    // a deeper position than the last row read. What is kept outlives `retire` and `rebind`, so
    // another program can continue from it, and `reset` drops it. `false`: this engine cannot.
    fn mark(&mut self, _slot: usize) -> Result<bool, String> {
        Ok(false)
    }
    fn rewind(&mut self, _slot: usize) -> Result<(), String> {
        Err(group::NO_MARK.into())
    }
}

#[derive(Debug)]
pub(crate) enum RebindError {
    Refused(Box<dyn std::error::Error>),
    Fatal(Box<dyn std::error::Error>),
}

impl RebindError {
    fn cause(self) -> Box<dyn std::error::Error> {
        match self {
            Self::Refused(e) | Self::Fatal(e) => e,
        }
    }
}

impl std::fmt::Display for RebindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(e) | Self::Fatal(e) => std::fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for RebindError {}

/// The greedy token of one row of scores: the first position of the largest score.
// TODO(rusty-bends-overhaul): the result indexes the row, or is -1 for a row without a comparable score.
pub(crate) fn greedy(scores: &[f32]) -> i32 {
    let mut best = (-1i32, f32::NEG_INFINITY);
    for (i, &v) in scores.iter().enumerate() {
        if v > best.1 || (best.0 < 0 && !v.is_nan()) {
            best = (i as i32, v);
        }
    }
    best.0
}

#[test]
fn the_greedy_token_is_the_first_largest_score() {
    assert_eq!(greedy(&[0.5, 2.0, 2.0, -1.0]), 1);
    assert_eq!(greedy(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
    assert_eq!(greedy(&[f32::NAN, -3.0, f32::NAN]), 1);
    assert_eq!(greedy(&[f32::NAN]), -1);
    assert_eq!(greedy(&[]), -1);
}

impl Config {
    pub(crate) fn engine_config(&self) -> Result<super::EngineConfig, String> {
        let mut cfg = super::EngineConfig::new(self.model.clone(), self.kernels.clone());
        // Single-device Rapid workers validate their own `GAUDI_CARD_PCI` grant (and host
        // `check` uses `direct_hbm::assume`), so never inherit an unrelated `GAUDIUM_CARDS` list.
        cfg.cards = None;
        cfg.max_ctx = u64::from(self.context);
        cfg.precision = super::fp8_graph::WeightPrecision::Bf16;
        Ok(cfg)
    }
}
use g2cf_exec::packets::dag::Operation;
use plan::{Phase, Trial};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{ErrorKind, Write},
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
fn hash(data: &[u8]) -> String {
    g2cf_proto::crypto::sha384(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
#[derive(Default)]
struct Binding {
    rows: usize,
    // A token replay: prompt programs at every position and the decode step run in one request.
    replay: bool,
    muse: bool,
    prefix: usize,
    weights: plan::Weights,
    orders: plan::Orders,
    issued: Vec<Graph>,
    pending: BTreeMap<u64, (usize, Graph)>,
    next_slot: usize,
    selected: BTreeSet<usize>,
    used: BTreeSet<usize>,
}
struct Graph {
    key: String,
    shape: String,
    order: Vec<usize>,
}

type Catalog = BTreeMap<String, (usize, String)>;

/// Reconstructs the work described by the control's graph catalog.
fn read_shape(shape: &str) -> CardResult<Vec<plan::Work>> {
    shape
        .split(';')
        .map(|node| {
            let mut parts = node.split(',');
            let (kind, bytes) = parts.next().unwrap_or_default().split_at_checked(1)
                .ok_or("missing recorded Rapid operation")?;
            let matrix = match kind {
                "M" => true,
                "V" => false,
                _ => return Err("invalid recorded Rapid operation".into()),
            };
            Ok(plan::Work {
                matrix,
                bytes: bytes.parse()?,
                after: parts.map(str::parse).collect::<Result<_, _>>()?,
            })
        })
        .collect()
}

#[derive(Default)]
struct Evidence {
    hits: BTreeSet<String>,
    catalog: Catalog,
    encoded: Vec<u8>,
    nodes: usize,
    moved: usize,
    graphs: usize,
}

impl Binding {
    fn submit(&mut self, address: u64) {
        if let Some((slot, graph)) = self.pending.remove(&address) {
            self.used.insert(slot);
            self.issued.push(graph);
        }
    }
    fn evidence(&mut self) -> Evidence {
        self.pending.clear();
        let mut e = Evidence::default();
        for Graph { key, shape, order } in self.issued.drain(..) {
            e.encoded.extend(key.bytes());
            if self.orders.contains_key(&key) {
                e.hits.insert(key.clone());
            }
            e.catalog.entry(key).or_insert((0, shape)).0 += 1;
            e.graphs += 1;
            e.nodes += order.len();
            for (i, j) in order.into_iter().enumerate() {
                e.encoded.extend(j.to_le_bytes());
                e.moved += usize::from(i != j);
            }
        }
        e
    }
}
thread_local! {static ACTIVE:RefCell<Option<Binding>>=const{RefCell::new(None)};}
#[cfg(test)]
pub(crate) fn control<T>(rows: usize, prefix: usize, build: impl FnOnce() -> T) -> T {
    let (out, moved) = candidate(rows, prefix, Default::default(), build);
    assert_eq!(moved, 0);
    out
}
/// What `build` makes under a candidate of these priorities, and how many operations that moved.
#[cfg(test)]
pub(crate) fn candidate<T>(
    rows: usize,
    prefix: usize,
    weights: priority::Weights,
    build: impl FnOnce() -> T,
) -> (T, usize) {
    assert!(ACTIVE.take().is_none());
    ACTIVE.set(Some(Binding {
        rows,
        prefix,
        weights,
        ..Default::default()
    }));
    let out = build();
    let mut b = ACTIVE.take().unwrap();
    (out, b.evidence().moved)
}

pub(crate) fn rows() -> usize {
    ACTIVE.with_borrow(|v| v.as_ref().map_or(0, |b| b.rows))
}
// Whether the bound programs serve a token replay. `rows()` is then the tile of the wide read when
// the candidates change the prompt programs, and 1 when they change the decode step.
pub(crate) fn replaying() -> bool {
    ACTIVE.with_borrow(|v| v.as_ref().is_some_and(|b| b.replay))
}

// What the adapters of a token replay share.

// Whether a call runs the programs the bound candidates change. A timed round runs one kind. In a
// token replay one request reads its rows wide and makes reply steps, and the binding names the
// kind the candidates change: prompt programs for more than one row, the step for one.
// TODO(rusty-bends-overhaul): in a replay a candidate's order reaches the programs of one kind only.
pub(crate) fn measures(replaying: bool, rows: usize, decode: bool) -> bool {
    !replaying || (rows == 1) == decode
}
// Runs `f` with the candidate's programs in place of the control's, or with the load's own.
pub(crate) fn bound<T>(candidate: bool, f: impl FnOnce() -> T) -> T {
    if candidate {
        measured(f)
    } else {
        f()
    }
}
// The slot of a mark, where it is one a replay has.
// TODO(rusty-bends-overhaul): no mark is kept or looked for outside the slots of a replay.
pub(crate) fn mark_slot(slot: usize) -> Result<usize, String> {
    if slot < plan::MAX_MARKS {
        Ok(slot)
    } else {
        Err(format!(
            "Rapid replay has {} marks, not a slot {slot}",
            plan::MAX_MARKS
        ))
    }
}
// TODO(rusty-bends-overhaul): unsubmitted shapes contribute no matches, moves or signature bytes.
pub(crate) fn issue_if(
    nodes: Vec<Node>,
    visible: impl FnOnce(usize, usize) -> bool,
) -> Result<Vec<Node>, String> {
    if ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|b| visible(b.rows, b.prefix))) {
        issue(nodes)
    } else {
        Ok(nodes)
    }
}

pub(crate) fn trace_edges(nodes: Vec<Node>, what: &str) -> Result<Vec<Node>, String> {
    let muse = ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|b| b.muse));
    issue_if(nodes, |rows, prefix| {
        muse && super::muse_glimmer::rapid::visible(what, rows, prefix)
    })
}

// TODO(rusty-bends-overhaul): an unsuccessful prepare attempt cannot change order coverage or signature.
pub(crate) fn checkpoint() -> usize {
    ACTIVE.with_borrow(|a| a.as_ref().map_or(0, |b| b.issued.len()))
}
pub(crate) fn rollback(mark: usize) {
    ACTIVE.with_borrow_mut(|a| {
        if let Some(b) = a {
            b.issued.truncate(mark);
        }
    });
}

// Eager binders can prepare more shapes than the replay will use. The live command
// span identifies each program until its release. A second submission counts once.
pub(crate) fn eager(nodes: Vec<Node>, step: bool) -> Result<Vec<Node>, String> {
    let selected = ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return false };
        b.next_slot += 1;
        b.selected.is_empty() || b.selected.contains(&b.next_slot)
    });
    issue_if(nodes, |rows, _| selected && (rows > 1 || step))
}
pub(crate) fn prepared(mark: usize, address: Option<u64>) {
    ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return };
        let graph = (b.issued.len() > mark).then(|| b.issued.pop().unwrap());
        if let Some(addr) = address {
            // A released spare may have occupied this very span earlier in the build.
            b.pending.remove(&addr);
            if let Some(graph) = graph {
                b.pending.insert(addr, (b.next_slot, graph));
            }
        }
    });
}

// A load that makes spare programs while command pages are left makes, under a candidate, the spare
// programs of the control's build ([`OTHER_PROGRAMS`]): an order can change the pages a program takes.
// Whether the bound build follows a control's of this round.
pub(crate) fn follows() -> bool {
    ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|b| !b.selected.is_empty()))
}
// The number of the program an eager binder emitted last.
pub(crate) fn emitted() -> usize {
    ACTIVE.with_borrow(|a| a.as_ref().map_or(0, |b| b.next_slot))
}
// A program the control's build emitted and found no room for keeps its number in a build that
// follows it and does not emit it.
// TODO(rusty-bends-overhaul): a build that follows the control's numbers each program as the control's did.
pub(crate) fn pass() {
    ACTIVE.with_borrow_mut(|a| {
        if let Some(b) = a {
            b.next_slot += 1;
        }
    });
}
pub(crate) fn note(key: &str, value: &str) {
    event(&format!("note\t{key}\t{value}"));
}

pub(crate) fn submitted(seq: &[&g2cf_exec::runtime::dag::PreparedDag]) {
    ACTIVE.with_borrow_mut(|a| {
        let Some(b) = a else { return };
        if b.pending.is_empty() {
            return;
        }
        for dag in seq {
            b.submit(dag.command_span().address());
        }
    });
}

pub(crate) fn native<T>(f: impl FnOnce() -> T) -> T {
    let binding = ACTIVE.take();
    let result = f();
    ACTIVE.set(binding);
    result
}

// TODO(rusty-bends-overhaul): every issued operation keeps its original predecessors and occurs exactly once.
pub(crate) fn issue(nodes: Vec<Node>) -> Result<Vec<Node>, String> {
    issue_with_fixed(nodes, &BTreeSet::new()).map_err(|e| e.cause().to_string())
}

// Fixed positions constrain both priority scheduling and imported permutations.
fn issue_with_fixed(
    nodes: Vec<Node>,
    fixed: &BTreeSet<usize>,
) -> Result<Vec<Node>, RebindError> {
    ACTIVE.with_borrow_mut(|active| {
        let Some(b) = active else { return Ok(nodes) };
        let work = direct_schedule::seen(&nodes, fixed);
        if work.is_empty() {
            return Ok(nodes);
        }
        let shape = plan::describe(&work);
        let key = hash(shape.as_bytes());
        let captured = b.orders.get(&key);
        let order = if let Some(v) = captured {
            v.clone()
        } else if b.weights == plan::Weights::default() {
            (0..nodes.len()).collect()
        } else {
            plan::issue(&work, b.weights).map_err(|e| RebindError::Fatal(e.into()))?
        };
        // A bad captured order is rejected here, before any SDK preparation.
        plan::mapping(&order, &work).map_err(|e| {
            if captured.is_some() {
                RebindError::Refused(e.into())
            } else {
                RebindError::Fatal(e.into())
            }
        })?;
        // TODO(rusty-bends-overhaul): an identity schedule preserves the serving builder's exact nodes, edges and layout.
        if order.len() == nodes.len() && order.iter().copied().eq(0..nodes.len()) {
            b.issued.push(Graph { key, shape, order });
            return Ok(nodes);
        }
        let ordered = direct_schedule::reissue(nodes, &order)
            .map_err(|e| RebindError::Fatal(e.into()))?;
        b.issued.push(Graph { key, shape, order });
        Ok(ordered)
    })
}
// Qwen's serving planners settle alternative views against the actual command budget.
// Retain final, bound SDK nodes, including reuse and paired GEMMs. A candidate is
// an overlay on just the programs the native warmup submitted, never on its prefix.
use g2cf_exec::{
    arena::Span,
    packets::{PacketError, dag::ParallelGemm},
    runtime::dag::{DagSession, PreparedDag, RunReport},
};
type CardResult<T> = Result<T, Box<dyn std::error::Error>>;

pub(crate) enum Mode {
    Tiled,
    Reusing(Vec<Span>),
    Parallel(Vec<ParallelGemm>),
}
struct Recipe {
    nodes: Vec<Node>,
    mode: Mode,
}

#[derive(Default)]
struct Programs {
    next: Option<Recipe>,
    recipes: BTreeMap<u64, Recipe>,
    replacements: overlay::Overlay<PreparedDag>,
    // In a replay: the candidate's order of each program it changes, for one that left the card.
    orders: BTreeMap<u64, Vec<Node>>,
    measuring: bool,
}
thread_local! {static PROGRAMS: RefCell<Option<Programs>> = const { RefCell::new(None) };}

pub(crate) fn recording<T>(load: impl FnOnce() -> T) -> T {
    PROGRAMS.set(Some(Programs::default()));
    let result = load();
    PROGRAMS.take();
    result
}
pub(crate) fn record(nodes: Vec<Node>, mode: impl FnOnce() -> Mode) -> Vec<Node> {
    PROGRAMS.with_borrow_mut(|p| {
        if let Some(p) = p {
            p.next = Some(Recipe {
                nodes: nodes.clone(),
                mode: mode(),
            });
        }
    });
    nodes
}
impl Programs {
    // TODO(rusty-bends-overhaul): a newly prepared program owns its span even when an earlier attempt released it.
    fn replace(&mut self, key: u64, tracked: bool) {
        self.recipes.remove(&key);
        if let Some(recipe) = self.next.take().filter(|_| tracked) {
            self.recipes.insert(key, recipe);
        }
    }
}
pub(crate) fn untracked(dag: &PreparedDag) {
    PROGRAMS.with_borrow_mut(|p| {
        if let Some(p) = p {
            p.replace(dag.command_span().address(), false);
        }
    });
}
pub(crate) fn remember(dag: &PreparedDag) {
    PROGRAMS.with_borrow_mut(|p| {
        if let Some(p) = p {
            p.replace(dag.command_span().address(), true);
        }
    });
}

// TODO(rusty-bends-overhaul): never move a companion away from its primary or change any routed descriptor slot.
fn ordered(recipe: &Recipe) -> Result<Vec<Node>, RebindError> {
    let mut fixed = BTreeSet::new();
    if let Mode::Parallel(pairs) = &recipe.mode {
        fixed.extend(pairs.iter().map(|p| p.node));
    }
    for (i, n) in recipe.nodes.iter().enumerate() {
        if matches!(n.op, Operation::CompactMme(_)) {
            fixed.insert(i);
            fixed.extend(n.after.iter().copied());
        }
    }
    issue_with_fixed(recipe.nodes.clone(), &fixed)
}

// TODO(rusty-bends-overhaul): replacements keep the native route kind and every completion window fits the counter.
fn valid_completion(windows: &[u32], increments: u32, routed: bool, expected: bool) -> bool {
    routed == expected
        && !windows.is_empty()
        && windows.iter().all(|w| (1..128).contains(w))
        && windows.iter().copied().try_fold(0u32, u32::checked_add) == Some(increments)
}

// A candidate's program on the card beside the load's own: prepared from the candidate's order, its
// image read back and its completion windows checked. With `paging`, programs of the candidate that
// were used longest ago leave the card while this one finds no room ([`overlay::Overlay`]).
// TODO(rusty-bends-overhaul): no candidate's program runs before its image and its windows were checked.
fn place(
    s: &mut DagSession,
    held: &mut overlay::Overlay<PreparedDag>,
    key: u64,
    recipe: &Recipe,
    nodes: &[Node],
    paging: bool,
) -> Result<(), RebindError> {
    let dag = held.place(
        key,
        paging,
        s,
        |s| {
            let prepared = match &recipe.mode {
                Mode::Tiled => s.prepare_tiled_mixed_pipeline(|_| Ok(nodes.to_vec())),
                Mode::Reusing(reuse) => {
                    s.prepare_tiled_windows_reusing(reuse, |_| Ok(nodes.to_vec()))
                }
                Mode::Parallel(pairs) => {
                    s.prepare_parallel_gemms(|_| Ok((nodes.to_vec(), pairs.clone())))
                }
            };
            prepared.map_err(prepare_error)
        },
        |e| matches!(e, RebindError::Refused(_)),
        |s, dag| leave(s, dag).map_err(RebindError::Fatal),
    );
    // Only with nothing of the candidate left on the card: this one program finds no room.
    let dag = dag.map_err(|e| match e {
        RebindError::Refused(e) if paging => RebindError::Refused(format!(
            "{e}: one program of the candidate ({} operations) finds no run of command pages beside the load's own programs, with no other of the candidate's on the card",
            nodes.len()
        ).into()),
        e => e,
    })?;
    s.verify_program(dag).map_err(RebindError::Fatal)?;
    let routed = recipe
        .nodes
        .iter()
        .any(|n| matches!(n.op, Operation::CompactMme(_)));
    if !valid_completion(
        &dag.window_increments(),
        dag.increments(),
        dag.uses_compact_mme(),
        routed,
    ) {
        return Err(RebindError::Fatal(
            "invalid Rapid replacement routing or completion windows".into(),
        ));
    }
    Ok(())
}
// TODO(rusty-bends-overhaul): only SDK planning errors that leave pages and device images untouched permit a capacity refusal.
pub(super) fn prepare_error(e: Box<dyn std::error::Error>) -> RebindError {
    let e = match e.downcast::<RebindError>() {
        Ok(e) => return *e,
        Err(e) => e,
    };
    let mut source = Some(e.as_ref());
    while let Some(cause) = source {
        if matches!(
            cause.downcast_ref::<PacketError>(),
            Some(PacketError::CommandSpace | PacketError::CompactTableSpace)
        ) {
            return RebindError::Refused(e);
        }
        source = cause.source();
    }
    RebindError::Fatal(e)
}
// A candidate's program leaves the card: its image is still the one that ran.
fn leave(s: &mut DagSession, dag: PreparedDag) -> CardResult<()> {
    s.verify_program(&dag)?;
    Ok(s.release(dag)?)
}

// A timed round has every program of a candidate on the card before its clock starts, and refuses
// a candidate that does not fit beside the load. A token replay is not timed and meets the
// programs of every tile width: there each is prepared and checked once here, and those that do
// not fit together take turns on the card ([`submit`]).
// TODO(rusty-bends-overhaul): cover only native submissions, preserve the owner's native programs, and account for every replacement on error.
pub(crate) fn bind_selected(
    s: &mut DagSession,
    before: impl Fn() -> CardResult<()>,
) -> Result<(), RebindError> {
    let paging = replaying();
    PROGRAMS.with_borrow_mut(|p| {
        let p = p
            .as_mut()
            .ok_or_else(|| RebindError::Fatal("missing serving programs".into()))?;
        let selected = ACTIVE.with_borrow(|v| v.as_ref().unwrap().selected.clone());
        for slot in selected {
            let key = slot as u64;
            let recipe = p
                .recipes
                .get(&key)
                .ok_or_else(|| RebindError::Fatal("missing serving recipe".into()))?;
            before().map_err(RebindError::Fatal)?;
            let nodes = ordered(recipe)?;
            let changed = ACTIVE.with_borrow_mut(|v| {
                let b = v.as_mut().unwrap();
                let graph = b
                    .issued
                    .pop()
                    .ok_or_else(|| RebindError::Fatal("empty serving program".into()))?;
                let changed = graph.order.iter().enumerate().any(|(i, &j)| i != j);
                b.pending.insert(key, (slot, graph));
                Ok(changed)
            })?;
            if !changed {
                continue;
            }
            place(s, &mut p.replacements, key, recipe, &nodes, paging)?;
            if paging {
                p.orders.insert(key, nodes);
            }
        }
        Ok(())
    })
}
pub(crate) fn retire_selected(s: &mut DagSession, free: &mut Option<usize>) -> CardResult<()> {
    s.audit_sobs()?;
    PROGRAMS.with_borrow_mut(|p| -> CardResult<()> {
        let p = p.as_mut().ok_or("missing serving programs")?;
        p.orders.clear();
        let returned = p.replacements.returned();
        if returned > 0 {
            eprintln!("[gaudium] Rapid replay: {returned} times a program of the candidate came back to the card, for want of command pages beside the load's own");
            // The candidate's time then includes preparing programs again: the report prints no speed for it.
            event(&format!("note\ttook-turns\t{returned}"));
        }
        for dag in std::mem::take(&mut p.replacements).drain() {
            leave(s, dag)?;
        }
        Ok(())
    })?;
    Ok(check_pages(free, s.free_command_pages())?)
}

pub(crate) fn measured<T>(f: impl FnOnce() -> T) -> T {
    PROGRAMS.with_borrow_mut(|p| p.as_mut().unwrap().measuring = true);
    let result = f();
    PROGRAMS.with_borrow_mut(|p| p.as_mut().unwrap().measuring = false);
    result
}
pub(crate) fn submit(s: &mut DagSession, dag: &PreparedDag) -> CardResult<RunReport> {
    PROGRAMS.with_borrow_mut(|p| {
        let Some(p) = p.as_mut().filter(|p| p.measuring) else {
            return s.run(dag);
        };
        let key = dag.command_span().address();
        if let Some(recipe) = p.recipes.get(&key) {
            let first = ACTIVE.with_borrow_mut(|v| {
                let b = v.as_mut().unwrap();
                b.submit(key);
                b.selected.is_empty() && b.used.insert(key as usize)
            });
            if first {
                ordered(recipe).map_err(RebindError::cause)?;
            }
            // In a replay the candidate's program may have left the card for another of its own.
            if p.replacements.left(key) {
                let nodes = p.orders.get(&key).ok_or("a Rapid program left the card without its order")?;
                place(s, &mut p.replacements, key, recipe, nodes, true)
                    .map_err(RebindError::cause)?;
            }
        }
        s.run(p.replacements.held(key).unwrap_or(dag))
    })
}

struct Session {
    root: PathBuf,
    rounds: usize,
    samples: usize,
    wait: u64,
    queue: PathBuf,
    end: u64,
}
fn read(path: &Path, limit: u64) -> Result<String, String> {
    if path.metadata().map_err(|e| e.to_string())?.len() > limit {
        return Err("oversized Rapid input".into());
    }
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}
impl Session {
    fn dir(&self, n: usize) -> PathBuf {
        group::slot(&self.root, n)
    }
    fn available(&self) -> Result<(), String> {
        if crate::signals::term_requested()
            || self.root.join("STOP").exists()
            || SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|e| e.to_string())?
                .as_secs()
                >= self.end
        {
            return Err("stop or deadline, draining".into());
        }
        Ok(())
    }
    fn gate(&self, op: &str) -> Result<(), String> {
        if !gaudium_base::process::Command::new(&self.queue)
            .arg(op)
            .status()
            .map_err(|e| e.to_string())?
            .success()
        {
            return Err(format!("queue refused {op}, draining"));
        }
        Ok(())
    }
    fn attempt<T>(&self, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        self.available()?;
        self.gate("begin")?;
        combine(f(), self.gate("end"))
    }
    // TODO(rusty-bends-overhaul): a directory that wins the slot is run unless a stop or queue error intervenes.
    fn wait_for(&self, n: usize) -> Result<Option<&'static str>, String> {
        if self.wait == 0 {
            return Ok(group::retire(&self.dir(n))?.then_some("done"));
        }
        let start = Instant::now();
        let mut announced = false;
        loop {
            if let Err(e) = self.available().and_then(|_| self.gate("check")) {
                return combine(Err(e), group::retire(&self.dir(n)).map(drop));
            }
            let path = self.dir(n);
            match path.symlink_metadata() {
                Ok(meta) if meta.is_dir() => return Ok(None),
                Ok(_) => return Err(format!("{} is not a round directory", path.display())),
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return combine(Err(e.to_string()), group::retire(&path).map(drop)),
            }
            let finish = self.root.join("DONE").exists();
            if finish || start.elapsed().as_secs() >= self.wait {
                return Ok(group::retire(&path)?.then_some(if finish { "finish" } else { "idle" }));
            }
            if !announced {
                event(&format!("waiting\t{n}\t{}", self.wait));
                announced = true;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    }
    // TODO(rusty-bends-overhaul): a round inherits the session count or supplies exactly one bounded count.
    fn samples_for(&self, n: usize) -> Result<usize, String> {
        let path = self.dir(n).join("samples");
        match path.symlink_metadata() {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(self.samples),
            Ok(m) if m.is_file() && m.len() <= 16 => {}
            _ => {
                return Err(format!(
                    "round {n} samples must be a file containing an integer 2..20"
                ))
            }
        }
        plan::samples(&read(&path, 16)?).map_err(|e| format!("round {n}: {e}"))
    }
    fn orders(&self, n: usize, t: &Trial) -> Result<plan::Orders, String> {
        let Some(pin) = &t.orders else {
            return Ok(Default::default());
        };
        let data = read(&self.dir(n).join(format!("{pin}.order")), 4 << 20)?;
        if hash(data.as_bytes()) != *pin {
            return Err("wrong order pin".into());
        }
        plan::orders(&data)
    }
}
impl Config {
    fn batch(&self, n: usize) -> Result<(String, Vec<Trial>, usize), String> {
        let samples = self.session.samples_for(n)?;
        let raw = read(&self.session.dir(n).join("plan"), 262144)?;
        let trials = plan::batch(&raw)?;
        for t in &trials {
            t.check_input(self.tokens.len(), u64::from(self.context))?;
            if t.time
                || t.chain
                || t.merge
                || t.pipeline.is_some_and(|v| v != 1)
                || t.tile != t.rows.min(1024)
                || !t.kernels.is_empty()
                || (t.replay.is_none()
                    && ((t.phase == Phase::Decode && (t.rows != 1 || t.prefix == 0))
                        || (t.phase == Phase::Prefill && t.prefix != 0)))
            {
                return Err("use priority or captured orders, prefill from zero, a single decode row after a prefix, or a replay".into());
            }
            self.session.orders(n, t)?;
        }
        Ok((hash(raw.as_bytes()), trials, samples))
    }
}
fn event(line: &str) {
    println!("RAPID\t{line}");
    let _ = std::io::stdout().flush();
}

pub(crate) fn combine<T>(
    work: Result<T, String>,
    cleanup: Result<(), String>,
) -> Result<T, String> {
    match (work, cleanup) {
        (Err(e), Err(other)) => Err(format!("{e} (also failed: {other})")),
        (result, Ok(())) => result,
        (Ok(_), Err(e)) => Err(e),
    }
}

// TODO(rusty-bends-overhaul): drained requires successful teardown, even after a failed replay.
pub(crate) fn drained(failed: bool, closed: bool) {
    if failed && closed {
        event("drained");
    }
}

pub(crate) fn finish(work: Result<(), String>, close: Result<(), String>) -> Result<(), String> {
    drained(work.is_err(), close.is_ok());
    combine(work, close)
}

// TODO(rusty-bends-overhaul): every prompt token must index an embedding before acquiring the card.
pub(crate) fn check_tokens(ids: &[i32], vocab: u64) -> Result<(), String> {
    if ids.iter().any(|&id| id < 0 || id as u64 >= vocab) {
        return Err("Rapid prompt token outside the vocabulary".into());
    }
    Ok(())
}

const MAX_ROUNDS: usize = group::MAX_REFERENCES;
use group::References;

// TODO(rusty-bends-overhaul): the session anchor must be finite and have at least two different scores.
fn reference(refs: &mut References, n: usize, t: &Trial, bits: &[u32]) -> Result<(), String> {
    if !bits.iter().all(|&v| f32::from_bits(v).is_finite())
        || !bits
            .windows(2)
            .any(|v| f32::from_bits(v[0]) != f32::from_bits(v[1]))
    {
        return Err("missing, nonfinite or constant control logits".into());
    }
    refs.check(n, t, &[], bits)
}

struct Round<'a> {
    references: &'a mut References,
    samples: usize,
    n: usize,
    seq: u64,
    reference: Option<Vec<u32>>,
    control: Option<String>,
    graphs: Catalog,
    // The control's free command pages, by what it ran: [0] a timed round or the whole fill of a
    // replay, [1] its short walks (the windows or the first blocks). A load that makes its
    // programs as a request needs them holds more of them after the whole fill.
    pages: [Option<usize>; 2],
    seen: BTreeMap<String, String>,
    selected: BTreeSet<usize>,
    // The control's replay of the whole stream, and the programs of its short repeats.
    record: Option<group::Walk>,
    anchor: Option<String>,
    // With windows: what the control's own pass through them submitted and met.
    twin: Option<Twin>,
}

/// What the control shows in the windows when it replays them as a candidate does. The whole
/// fill cannot tell: it submits the programs of every depth, in another order.
struct Twin {
    used: BTreeSet<usize>,
    graphs: Catalog,
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Record,
    /// With windows: the control replays them once the way a candidate does, deepest first.
    Twin,
    Candidate,
    Anchor,
}

/// The loaded model as a replay sees it.
struct Lane<'a, A> {
    c: &'a Config,
    a: &'a mut A,
    label: String,
}

impl<A: Resident> group::Stream for Lane<'_, A> {
    fn turn(&mut self, block: usize, pos: usize, total: usize) -> Result<(), String> {
        let s = &self.c.session;
        // The queue may want the card for a short job between two parts of a long replay.
        if group::queue_turn(block) {
            s.gate("end")?;
            s.available()?;
            s.gate("begin")?;
        } else {
            s.available()?;
        }
        self.c
            .live
            .set_phase("prefill", format!("Rapid replay {pos}/{total}"));
        Ok(())
    }
    fn start(&mut self) -> Result<(), String> {
        self.a.reset(&[])
    }
    fn read(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
        self.a.extend(ids, pos)
    }
    fn step(&mut self, token: i32, pos: usize) -> Result<(), String> {
        self.a.forward(&[token], pos, true)
    }
    // A choice after every row would cost a readout per row. The scores after the last row
    // already depend on every row of the block, and they are compared bit for bit.
    fn pick(&mut self) -> Result<i32, String> {
        self.a.pick()
    }
    fn scores(&mut self) -> Result<Vec<f32>, String> {
        self.a.scores()
    }
    fn settled(&mut self) -> Result<(), String> {
        self.a.check_sample()
    }
    fn mark(&mut self, slot: usize, _pos: usize) -> Result<(), String> {
        if self.a.mark(slot)? {
            Ok(())
        } else {
            Err(group::NO_MARK.into())
        }
    }
    fn rewind(&mut self, slot: usize, _pos: usize) -> Result<(), String> {
        self.a.rewind(slot)
    }
    fn reached(&mut self, done: usize, all: usize) {
        event(&format!("progress\t{}\t{done}\t{all}", self.label));
    }
}

impl Round<'_> {
    // One replay of the stream: by the control as the record, by a candidate, or by the control
    // again over the first tiles after a candidate.
    fn replay(
        &mut self,
        c: &Config,
        a: &mut impl Resident,
        t: &Trial,
        part: Part,
    ) -> Result<(String, usize, Option<usize>), String> {
        let n = self.n;
        let id = &t.id;
        let replay = t.replay.ok_or("not a replay")?;
        let blocks = t.rows / plan::BLOCK_ROWS;
        // With windows the control keeps the request at the start of each while it fills the
        // context. A candidate replays them deepest first, so each still finds the control's
        // rows in front of it. The control then repeats them from the first, which also puts
        // its own rows back.
        let windows = if replay.window == 0 {
            Vec::new()
        } else {
            replay.windows(blocks)
        };
        let spans = match part {
            Part::Record => vec![(0, blocks)],
            Part::Candidate | Part::Twin => replay.windows(blocks).into_iter().rev().collect(),
            Part::Anchor => replay.repeats(blocks),
        };
        // The control's fill shows its state wherever a later repeat of it ends.
        let ends: Vec<usize> = match part {
            Part::Record => replay.repeats(blocks).iter().map(|s| s.1).collect(),
            _ => Vec::new(),
        };
        let route = group::Route {
            spans: &spans,
            windows: &windows,
            keep: part == Part::Record && !windows.is_empty(),
            ends: &ends,
        };
        let control = part != Part::Candidate;
        c.live.set_phase("prefill", format!("Rapid replay {id}"));
        let orders = c.session.orders(n, t)?;
        if !self.rebound(id, control, self.check_orders(&orders))? {
            return Ok(("refused".into(), 0, None));
        }
        let start = Instant::now();
        a.retire()?;
        ACTIVE.set(Some(Binding {
            rows: if t.phase == Phase::Decode {
                1
            } else {
                plan::MAX_ROWS
            },
            replay: true,
            muse: c.family == "muse",
            selected: self.selected.clone(),
            weights: t.weights,
            orders,
            ..Default::default()
        }));
        let bound = rows();
        if !self.rebound(id, control, a.rebind(0, bound))? {
            return Ok(("refused".into(), 0, None));
        }
        let warm = start.elapsed().as_micros();
        let positions = spans.iter().map(|s| (s.1 - s.0) * plan::BLOCK_ROWS).sum::<usize>();
        c.live.begin_request(positions as u64, "Rapid", id);
        let mut lane = Lane {
            c,
            a: &mut *a,
            label: format!("{n}\t{id}"),
        };
        let done = group::walk(&mut lane, &c.tokens, replay, route, self.record.as_ref());
        let outcome = if done.is_ok() { "done" } else { "error" };
        c.live.end_request_with(outcome);
        a.end_sample(outcome);
        let w = match done {
            Ok(w) => w,
            Err(e) => {
                // No later call may run under this replay's programs.
                ACTIVE.take();
                return Err(e);
            }
        };
        let mut evidence = ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().evidence());
        let binding = ACTIVE.take().unwrap();
        let sig = hash(&evidence.encoded);
        let mut status = "ok".to_string();
        let (mut wrong, mut first) = (0, None);
        if !w.finite {
            if control {
                return Err("missing or nonfinite control logits".into());
            }
            status = "nonfinite".into();
        } else if let Some(record) = &self.record {
            let (verdict, count, at) = group::against(record, &w, replay)?;
            (status, wrong, first) = (verdict.into(), count, at);
        }
        // A replay of the windows submits the programs of the windows only, so there the
        // control's own pass through them is the measure.
        let wanted = self.twin.as_ref().map_or(&self.selected, |t| &t.used);
        let same = *wanted == binding.used;
        if part == Part::Record {
            self.references
                .check(n, t, &w.picks, &group::mark_bits(&w))?;
            self.selected = binding.used.clone();
        } else if part == Part::Candidate && !same {
            // Nothing of it is compared, and the control's repeat behind it puts the control's rows back.
            println!("{}", self.rejected(id, "refused", OTHER_PROGRAMS));
            return Ok(("refused".into(), 0, None));
        } else if !binding.used.is_subset(&self.selected) {
            return Err("the control's repeat submitted a program its replay did not".into());
        }
        if evidence.graphs == 0 {
            return Err("no reorderable program was bound".into());
        }
        // An order for a graph the windows never meet cannot be used in a replay of the windows.
        let aimed = binding
            .orders
            .keys()
            .filter(|graph| self.twin.as_ref().map_or(true, |t| t.graphs.contains_key(*graph)))
            .count();
        if control {
            if let Some(free) = a.control_pages() {
                // TODO(rusty-bends-overhaul): the control's free pages are compared only between walks over the same stretches.
                check_pages(&mut self.pages[usize::from(part != Part::Record)], free)?;
            }
            if part == Part::Twin {
                if status != "ok" || self.twin.is_some() {
                    return Err("control changed after replay".into());
                }
                // A candidate with these programs is the control.
                self.seen.insert(sig.clone(), id.clone());
                self.twin = Some(Twin {
                    used: binding.used.clone(),
                    graphs: std::mem::take(&mut evidence.catalog),
                });
            } else {
                let known = if part == Part::Record {
                    &mut self.control
                } else {
                    &mut self.anchor
                };
                if status != "ok" || known.as_ref().is_some_and(|old| *old != sig) {
                    return Err("control changed after replay".into());
                }
                *known = Some(sig.clone());
            }
        } else if status == "ok" {
            if aimed != evidence.hits.len() || (t.orders.is_some() && aimed == 0) {
                status = "unused-graph".into();
            } else if let Some(old) = self.seen.get(&sig) {
                status = format!("duplicate-{old}");
            } else {
                self.seen.insert(sig.clone(), id.clone());
            }
        }
        if part == Part::Record {
            self.seen.insert(sig.clone(), id.clone());
            let data: String = evidence
                .catalog
                .iter()
                .map(|(k, (count, shape))| format!("{k}\t{count}\t{shape}\n"))
                .collect();
            fs::write(c.session.root.join(format!("graphs-{n:03}.tsv")), data)
                .map_err(|e| e.to_string())?;
            fs::write(
                c.session.root.join(format!("replay-{n:03}.record")),
                group::record_bytes(&w, replay),
            )
            .map_err(|e| e.to_string())?;
            self.graphs = evidence.catalog;
        }
        self.seq += 1;
        let (g, nodes, m) = (evidence.graphs, evidence.nodes, evidence.moved);
        println!(
            "RAPID\tworker\t{n}\t{id}\t0\t{}\t{}\t{sig}\t{g}\t{nodes}\t{m}\t0\t-",
            std::process::id(),
            self.seq
        );
        if let Some(pin) = &t.orders {
            // An order for no graph of the windows is shown against all it names.
            let total = if aimed == 0 { binding.orders.len() } else { aimed };
            println!(
                "RAPID\torder\t{n}\t{id}\t{}\t{total}\t{pin}",
                evidence.hits.len()
            )
        }
        let found = (wrong, first);
        for line in group::walk_lines((n, id), replay, &w, self.record.as_ref(), found, hash) {
            println!("RAPID\t{line}");
        }
        println!(
            "RAPID\tarm\t{n}\t{id}\t{status}\t{warm}\t{g}\t{nodes}\t{m}\t0\t{}\t{}",
            (w.wide_ns + w.step_ns).max(1),
            hash(sig.as_bytes())
        );
        let found = (status, wrong, first.map(|(block, k)| replay.predicted(block, k)));
        if part == Part::Record {
            self.record = Some(w);
        }
        Ok(found)
    }
}
// TODO(rusty-bends-overhaul): a candidate is compared only when it submitted the programs the control submitted.
const OTHER_PROGRAMS: &str = "with this candidate the load ran other programs than with the control, so nothing of it is compared";
impl Round<'_> {
    // TODO(rusty-bends-overhaul): a captured order that violates a control graph's dependencies is refused before any candidate work.
    fn check_orders(&self, orders: &plan::Orders) -> Result<(), RebindError> {
        let graphs = self.twin.as_ref().map_or(&self.graphs, |twin| &twin.graphs);
        for (key, order) in orders {
            if let Some((_, shape)) = graphs.get(key) {
                let work = read_shape(shape).map_err(RebindError::Fatal)?;
                plan::mapping(order, &work)
                    .map_err(|e| RebindError::Refused(format!("captured order for {key}: {e}").into()))?;
            }
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): a failed rebind clears the active binding, and only a candidate refusal reaches another arm.
    fn rebound(
        &mut self,
        id: &str,
        control: bool,
        result: Result<(), RebindError>,
    ) -> Result<bool, String> {
        let Err(error) = result else {
            return Ok(true);
        };
        ACTIVE.take();
        match error {
            RebindError::Refused(cause) if !control => {
                println!("{}", self.rejected(id, "refused", &cause.to_string()));
                Ok(false)
            }
            error => Err(format!(
                "Rapid round {} {id} rebind: {}",
                self.n,
                error.cause()
            )),
        }
    }

    // TODO(rusty-bends-overhaul): a refused arm advances sequence once and contributes no timings or bindings.
    fn rejected(&mut self, id: &str, status: &str, why: &str) -> String {
        self.seq += 1;
        let n = self.n;
        let reason: String = why
            .chars()
            .take(400)
            .map(|c| {
                if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') {
                    ' '
                } else {
                    c
                }
            })
            .collect();
        let sig = hash(&[]);
        format!("RAPID\treason\t{n}\t{id}\t{reason}\nRAPID\tworker\t{n}\t{id}\t0\t{}\t{}\t{sig}\t0\t0\t0\t0\t-\nRAPID\treadout\t{n}\t{id}\t-\nRAPID\tarm\t{n}\t{id}\t{status}\t0\t0\t0\t0\t0\t-\t{}",
            std::process::id(), self.seq, hash(sig.as_bytes()))
    }

    fn arm(
        &mut self,
        c: &Config,
        a: &mut impl Resident,
        t: &Trial,
        control: bool,
    ) -> Result<(), String> {
        let n = self.n;
        let id = &t.id;
        let decode = t.phase == Phase::Decode;
        let phase = if decode { "decode" } else { "prefill" };
        c.live.set_phase(phase, format!("Rapid {id}"));
        let orders = c.session.orders(n, t)?;
        if !self.rebound(id, control, self.check_orders(&orders))? {
            return Ok(());
        }
        let start = Instant::now();
        a.retire()?;
        ACTIVE.set(Some(Binding {
            rows: t.rows,
            prefix: t.prefix,
            muse: c.family == "muse",
            selected: self.selected.clone(),
            weights: t.weights,
            orders,
            ..Default::default()
        }));
        if !self.rebound(id, control, a.rebind(t.prefix, t.rows))? {
            return Ok(());
        }
        let mut samples = Vec::new();
        let mut readouts = Vec::new();
        let mut status = "ok".to_string();
        let mut warm = 0;
        let mut sig = String::new();
        let mut evidence = Evidence::default();
        for i in 0..=self.samples {
            c.session.available()?;
            c.live
                .begin_request((t.prefix + t.rows) as u64, "Rapid", id);
            let sample = (|| -> Result<_, String> {
                a.reset(&c.tokens[..t.prefix])?;
                c.live.set_phase(phase, format!("Rapid {id}"));
                let begin = Instant::now();
                // TODO(rusty-bends-overhaul): every measured step has one untimed exactness read, even on a wrong result.
                a.forward(&c.tokens[t.prefix..t.prefix + t.rows], t.prefix, decode)?;
                let elapsed = begin.elapsed().as_nanos();
                let begin = Instant::now();
                let logits = a.scores()?;
                let readout = begin.elapsed().as_nanos();
                a.check_sample()?;
                Ok((logits, elapsed, readout))
            })();
            let outcome = if sample.is_ok() { "done" } else { "error" };
            c.live.end_request_with(outcome);
            a.end_sample(outcome);
            let (logits, elapsed, readout) = sample?;
            if i == 0 {
                warm = start.elapsed().as_micros()
            } else {
                samples.push(elapsed);
                readouts.push(readout)
            }
            if logits.is_empty() || !logits.iter().all(|x| x.is_finite()) {
                if control {
                    return Err("missing or nonfinite control logits".into());
                }
                ACTIVE.take();
                println!(
                    "{}",
                    self.rejected(id, "nonfinite", "missing or nonfinite logits")
                );
                return Ok(());
            }
            let bits: Vec<_> = logits.into_iter().map(f32::to_bits).collect();
            if let Some(expected) = &self.reference {
                if *expected != bits {
                    status = "wrong-logits".into()
                }
            } else {
                reference(self.references, n, t, &bits)?;
                self.reference = Some(bits)
            }
            if i == 0 {
                evidence = ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().evidence());
                sig = hash(&evidence.encoded);
                let matches =
                    ACTIVE.with_borrow(|a| a.as_ref().unwrap().orders.len() == evidence.hits.len());
                if !matches && status == "ok" {
                    status = "unused-graph".into()
                }
                if !control && status == "ok" {
                    if let Some(old) = self.seen.get(&sig) {
                        status = format!("duplicate-{old}")
                    }
                }
            } else if checkpoint() != 0 {
                return Err("unexpected program rebuild during timed replay".into());
            }
            if status != "ok" {
                break;
            }
        }
        let binding = ACTIVE.take().unwrap();
        if self.control.is_none() {
            self.selected = binding.used;
        } else if self.selected != binding.used {
            if control {
                return Err("submitted Rapid programs changed since the first control".into());
            }
            println!("{}", self.rejected(id, "refused", OTHER_PROGRAMS));
            return Ok(());
        }
        let orders = binding.orders.len();
        let b = evidence;
        if b.graphs == 0 {
            return Err("no reorderable program was bound".into());
        }
        if control {
            if let Some(free) = a.control_pages() {
                check_pages(&mut self.pages[0], free)?;
            }
            if status != "ok" || self.control.as_ref().is_some_and(|old| *old != sig) {
                return Err("control changed after replay".into());
            }
            if self.control.is_none() {
                self.control = Some(sig.clone());
                let data: String = b
                    .catalog
                    .iter()
                    .map(|(k, (count, shape))| format!("{k}\t{count}\t{shape}\n"))
                    .collect();
                fs::write(c.session.root.join(format!("graphs-{n:03}.tsv")), data)
                    .map_err(|e| e.to_string())?;
                self.graphs = b.catalog;
            }
        }
        if status == "ok" {
            self.seen.insert(sig.clone(), id.clone());
        }
        self.seq += 1;
        let times = group::durations(&samples);
        let (g, nodes, m) = (b.graphs, b.nodes, b.moved);
        println!(
            "RAPID\tworker\t{n}\t{id}\t0\t{}\t{}\t{sig}\t{g}\t{nodes}\t{m}\t0\t-",
            std::process::id(),
            self.seq
        );
        if let Some(pin) = &t.orders {
            println!(
                "RAPID\torder\t{n}\t{id}\t{}\t{}\t{pin}",
                b.hits.len(),
                orders
            )
        }
        let reads = group::durations(&readouts);
        println!("RAPID\treadout\t{n}\t{id}\t{reads}");
        println!(
            "RAPID\tarm\t{n}\t{id}\t{status}\t{warm}\t{g}\t{nodes}\t{m}\t0\t{times}\t{}",
            hash(sig.as_bytes())
        );
        Ok(())
    }
}
pub(crate) fn screen(c: &Config, a: &mut impl Resident) -> Result<(), String> {
    let result = rounds(c, a);
    ACTIVE.take();
    c.closing(result.as_ref().copied().unwrap_or("error"));
    result.map(drop)
}

impl Config {
    pub(crate) fn available(&self) -> Result<(), String> {
        self.session.available()
    }
    pub(crate) fn closing(&self, why: &str) {
        if !self
            .closing
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            let why = if why == "error" && self.available().is_err() {
                "stop"
            } else {
                why
            };
            event(&format!("closing\t{why}"));
        }
    }
}

fn rounds(c: &Config, a: &mut impl Resident) -> Result<&'static str, String> {
    let b = c.budget;
    println!(
        "RAPID\tstage\t0\t{}\t{}\t0\t{}\t{}\t{}",
        std::process::id(),
        c.pci,
        b.blocks,
        b.weights,
        b.arena
    );
    println!(
        "RAPID\tloaded\t{}\t{}\t{}",
        c.parent,
        b.weights,
        c.start.elapsed().as_micros()
    );
    a.ready(c)?;
    event(&format!("note\tcontrol\t{}", a.control_is()));
    event("note\ttimer\tserving-step");
    if c.family == "qwen4" {
        event("note\tqwen4-table\tram");
    }
    c.live.set_phase("ready", "weights resident");
    let planned = (1..=c.session.rounds)
        .map(|n| c.batch(n))
        .collect::<Result<_, _>>()?;
    let mut rounds = Loaded {
        c,
        a,
        seq: 0,
        references: References::default(),
    };
    group::session(&mut rounds, &c.session.root, planned)
}

struct Loaded<'a, A> {
    c: &'a Config,
    a: &'a mut A,
    seq: u64,
    references: References,
}
impl<A: Resident> group::Rounds for Loaded<'_, A> {
    type Batch = (String, Vec<Trial>, usize);
    fn read(&mut self, n: usize) -> Result<Self::Batch, String> {
        self.c.batch(n)
    }
    fn idle(&mut self, n: usize) -> Result<Option<&'static str>, String> {
        self.c.session.wait_for(n)
    }
    fn run(&mut self, n: usize, (pin, ts, samples): &Self::Batch) -> Result<bool, String> {
        let c = self.c;
        let s = &c.session;
        let a = &mut *self.a;
        let base = ts[0].control();
        let round = Instant::now();
        let mut r = Round {
            references: &mut self.references,
            samples: *samples,
            n,
            seq: self.seq,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: [None; 2],
            seen: BTreeMap::new(),
            selected: BTreeSet::new(),
            record: None,
            anchor: None,
            twin: None,
        };
        if let Some(replay) = base.replay {
            // One replay per arm. The control's is the record every candidate is compared with.
            let blocks = base.rows / plan::BLOCK_ROWS;
            println!(
                "RAPID\tround\t{n}\tReplay{:?}\t0\t{}\t{}\t{pin}\t1",
                base.phase,
                base.rows,
                ts.len()
            );
            let (own, again) = (replay.windows(blocks), replay.repeats(blocks));
            event(&format!(
                "walk\t{n}\t{blocks}\t{}\t{}\t{}\t{}\t{}",
                plan::BLOCK_ROWS,
                replay.generate,
                replay.window,
                group::stretches(&own),
                group::stretches(&again)
            ));
            let arm = Instant::now();
            s.attempt(|| r.replay(c, a, &base, Part::Record).map(drop))?;
            let walk_us = arm.elapsed().as_micros();
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|e| e.to_string())?
                .as_secs();
            let left = group::seconds_left(s.end, now);
            let each = own.iter().chain(&again).map(|s| s.1 - s.0).sum();
            let cold = replay.window != 0;
            if let Err((need, left)) = plan::replay_fits(walk_us, blocks, each, cold, ts.len(), left) {
                event(&format!("skipped\t{n}\t{need}\t{left}"));
                return Ok(false);
            }
            if cold {
                s.attempt(|| r.replay(c, a, &base, Part::Twin).map(drop))?;
            }
            for t in ts {
                s.attempt(|| {
                    r.replay(c, a, t, Part::Candidate)?;
                    r.replay(c, a, &base, Part::Anchor).map(drop)
                })?
            }
            self.seq = r.seq;
            event(&format!("complete\t{n}\t{}", round.elapsed().as_micros()));
            return Ok(true);
        }
        println!(
            "RAPID\tround\t{n}\t{:?}\t{}\t{}\t{}\t{pin}\t{samples}",
            base.phase,
            base.prefix,
            base.rows,
            ts.len()
        );
        let arm = Instant::now();
        s.attempt(|| r.arm(c, a, &base, true))?;
        let arm_us = arm.elapsed().as_micros();
        // TODO(rusty-bends-overhaul): admit a whole bracketed round before the queue's last attempt, or retire all free slots.
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_secs();
        let left = group::seconds_left(s.end, now);
        if let Err((need, left)) = plan::round_fits(arm_us, ts.len(), left) {
            event(&format!("skipped\t{n}\t{need}\t{left}"));
            return Ok(false);
        }
        for t in ts {
            s.attempt(|| {
                r.arm(c, a, t, false)?;
                r.arm(c, a, &base, true)
            })?
        }
        self.seq = r.seq;
        event(&format!("complete\t{n}\t{}", round.elapsed().as_micros()));
        Ok(true)
    }
}

type Check = fn(&Config) -> Result<Budget, String>;
type Run = fn(&Config) -> Result<(), String>;
fn adapter(family: &str) -> Result<(Check, Run), String> {
    use super::{gemma4, inkling2, muse_glimmer, qwen3, qwen4};
    match family {
        "muse" => Ok((muse_glimmer::rapid::check, muse_glimmer::rapid::run)),
        "gemma4" => Ok((gemma4::rapid::check, gemma4::rapid::run)),
        "inkling2" => Ok((inkling2::rapid::check, inkling2::rapid::run)),
        "qwen3" => Ok((qwen3::rapid::check, qwen3::rapid::run)),
        "qwen4" => Ok((qwen4::rapid::check, qwen4::rapid::run)),
        _ => Err("unsupported Direct family".into()),
    }
}
// TODO(rusty-bends-overhaul): one single-device plan must fit before any weight upload.
fn budget(b: Budget) -> Result<u64, String> {
    let total = b.arena.checked_add(b.overhead).ok_or("memory overflow")?;
    if b.blocks == 0 || b.weights == 0 || b.weights > b.arena || total > b.usable {
        return Err("invalid Direct memory budget".into());
    }
    Ok(total)
}
pub fn command() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, dir, model, kernels, prompt, rest @ ..] = args.as_slice() else {
        return Err("use tools/rapid".into());
    };
    if mode == "run" {
        if rest.len() != 4 {
            return Err("missing grant".into());
        }
        let status =
            gaudium_base::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?)
                .arg("--rapid-direct-worker")
                .args(&args[1..])
                .arg(std::process::id().to_string())
                .status()
                .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("Direct worker exited {status}"));
        }
        println!("RAPID\tclosed");
        return Ok(());
    }
    let root = PathBuf::from(dir);
    let family = read(Path::new("files/family"), 64)?.trim().to_string();
    let (check, run) = adapter(&family)?;
    let settings = read(&root.join("session"), 256)?;
    let fields: Vec<_> = settings.split_whitespace().collect();
    let ["rapid2", rounds, samples, wait, "0", ctx, "bf16", "1"] = fields.as_slice() else {
        return Err("expected single-card BF16 family plan with no extra reserve".into());
    };
    let mut s = Session {
        root,
        rounds: rounds.parse().map_err(|_| "invalid rounds")?,
        samples: samples.parse().map_err(|_| "invalid samples")?,
        wait: wait.parse().map_err(|_| "invalid idle limit")?,
        queue: PathBuf::new(),
        end: 0,
    };
    let context: u32 = ctx.parse().map_err(|_| "invalid context")?;
    if !(1..=MAX_ROUNDS).contains(&s.rounds)
        || !(2..=20).contains(&s.samples)
        || s.wait > 120
        || !(1024..=plan::MAX_CONTEXT as u32).contains(&context)
        || context % 1024 != 0
    {
        return Err("invalid Direct session limits".into());
    }
    let model = PathBuf::from(model);
    let tokenizer =
        crate::tokenizer::Tokenizer::from_model_dir(&model).map_err(|e| e.to_string())?;
    // A replay reads a stream as long as the context: allow the text of a million tokens.
    let tokens = tokenizer.encode(&read(Path::new(prompt), 16 << 20)?, false);
    if tokens.is_empty() || tokens.iter().any(|x| *x < 0) {
        return Err("invalid token input".into());
    }
    let bytes: Vec<_> = tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
    println!(
        "RAPID\tinput\t{}\t{}\t{}\t{}\t{context}",
        tokens.len(),
        hash(&bytes),
        s.samples,
        s.rounds
    );
    println!("RAPID\tscope\tdirect-logits");
    let mut parent = 0;
    let mut pci = String::new();
    let mut h6 = PathBuf::new();
    match (mode.as_str(), rest) {
        ("check", []) => {}
        ("--rapid-direct-worker", [device, end, queue, coeff, pid]) => {
            if std::env::var("GAUDI_CARD_OWNER")
                .unwrap_or_default()
                .is_empty()
                || std::env::var("GAUDI_CARD_PCI").as_ref() != Ok(device)
            {
                return Err("missing or mismatched PCI grant".into());
            }
            pci = device.clone();
            h6 = coeff.into();
            parent = pid.parse().map_err(|_| "invalid parent")?;
            s.end = end.parse().map_err(|_| "invalid deadline")?;
            s.queue = queue.into();
            s.available()?;
            s.gate("check")?;
        }
        _ => return Err("invalid command".into()),
    }
    let mut c = Config {
        family,
        model,
        kernels: kernels.into(),
        tokens,
        context,
        session: s,
        closing: Default::default(),
        usable: 95 << 30,
        live: crate::live_report::LiveReporter::disabled(),
        budget: Budget::default(),
        pci,
        h6,
        parent,
        start: Instant::now(),
    };
    let count =
        (1..=c.session.rounds).try_fold(0, |sum, i| c.batch(i).map(|(_, v, _)| sum + v.len()))?;
    // TODO(rusty-bends-overhaul): only a host check may substitute the advertised capacity for the owner's actual card limit.
    if mode == "check" {
        super::direct_hbm::assume(c.usable + super::direct_hbm::SCAL_OVERHEAD);
    }
    let b = check(&c)?;
    let total = budget(b)?;
    c.budget = b;
    println!("RAPID\tgroup\t1\t{}", b.blocks);
    // (the plan line admits BF16 only, and `config` loads the weights in BF16)
    println!("RAPID\tformats\tweights=bf16\tkv=bf16");
    println!(
        "RAPID\tbudget\t0\t{}\t{total}\t0\t{}\t{}\t0\t0\t{}\t{}",
        b.usable,
        b.usable - total,
        b.weights,
        b.overhead,
        b.arena
    );
    if mode == "check" {
        println!("RAPID\tchecked\t{count}");
        return Ok(());
    }
    if matches!(c.family.as_str(), "muse" | "qwen3" | "qwen4") {
        c.live = crate::live_report::LiveReporter::for_active_device(&c.model);
        c.live.set_phase("loading", "Rapid Direct");
    }
    let result = run(&c);
    if result.is_err() {
        c.closing("error");
    }
    c.live.set_phase("closing", "Rapid Direct");
    result
}

// TODO(rusty-bends-overhaul): dropping a program returns all command pages before rebind.
pub(crate) fn check_pages(previous: &mut Option<usize>, free: usize) -> Result<(), String> {
    if *previous.get_or_insert(free) != free {
        return Err("command page count changed after program release".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_typed_capacity_errors_from_prepare_are_refusals() {
        for error in [PacketError::CommandSpace, PacketError::CompactTableSpace] {
            assert!(matches!(
                prepare_error(error.into()),
                RebindError::Refused(cause) if cause.downcast_ref() == Some(&error)
            ));
        }
        assert!(matches!(
            prepare_error(PacketError::Length.into()),
            RebindError::Fatal(cause) if cause.downcast_ref() == Some(&PacketError::Length)
        ));
        for error in [
            PacketError::CommandSpace.to_string(),
            "(3 pages available): invalid packet length or count".to_owned(),
            "DAG command page readback mismatch".to_owned(),
        ] {
            assert!(matches!(
                prepare_error(error.clone().into()),
                RebindError::Fatal(cause) if cause.to_string() == error
            ));
        }
    }

    #[test]
    fn preparation_rollback_failure_keeps_both_causes_and_stops() {
        let error = super::super::direct_prefix::each(
            &mut (),
            [false, true],
            |_, full| {
                if full { Err(PacketError::CommandSpace.into()) } else { Ok(()) }
            },
            |_, ()| Err("program release failed".into()),
        ).unwrap_err();
        assert!(matches!(
            prepare_error(error),
            RebindError::Fatal(cause) if cause.to_string().contains(&PacketError::CommandSpace.to_string())
                && cause.to_string().contains("program release failed")
        ));
    }

    #[test]
    fn replacement_preserves_routing_and_bounded_completion_windows() {
        assert!(valid_completion(&[127, 1], 128, true, true));
        assert!(!valid_completion(&[127, 1], 128, false, true));
        assert!(!valid_completion(&[128], 128, false, false));
        assert!(!valid_completion(&[1, 0], 1, false, false));
        assert!(!valid_completion(&[1, 1], 1, false, false));
        assert!(!valid_completion(&[], 0, false, false));
    }

    #[test]
    fn control_keeps_the_serving_nodes_in_place_and_only_records_the_measured_phase() {
        use g2cf_exec::{arena::Arena, packets::dag::EdmaTransfer, tpc::Element};
        let slab = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let copy = EdmaTransfer::linear(
            slab.subspan(0, 128).unwrap(),
            slab.subspan(128, 128).unwrap(),
            128,
            Element::Bf16,
        )
        .unwrap();
        let nodes = vec![Node {
            op: Operation::Edma(copy),
            after: vec![],
        }];
        control(1, 32, || {
            let ptr = nodes.as_ptr();
            let nodes = issue(nodes).unwrap();
            assert_eq!(nodes.as_ptr(), ptr);
            assert_eq!(checkpoint(), 1);
            recording(|| {
                let nodes = record(nodes, || Mode::Tiled);
                assert_eq!(nodes.as_ptr(), ptr);
                PROGRAMS.with_borrow_mut(|p| {
                    let p = p.as_mut().unwrap();
                    p.replace(42, true);
                    assert_eq!(p.recipes[&42].nodes.len(), 1);
                    p.replace(42, false);
                    assert!(p.recipes.is_empty());
                });
                assert!(!PROGRAMS.with_borrow(|p| p.as_ref().unwrap().measuring));
                measured(|| assert!(PROGRAMS.with_borrow(|p| p.as_ref().unwrap().measuring)));
                assert!(!PROGRAMS.with_borrow(|p| p.as_ref().unwrap().measuring));
            });
        });
    }

    #[test]
    fn a_capture_that_moves_a_predecessor_behind_its_consumer_is_refused() {
        use g2cf_exec::{arena::Arena, packets::dag::EdmaTransfer, tpc::Element};
        let slab = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let copy = |from, to, after| Node {
            op: Operation::Edma(
                EdmaTransfer::linear(
                    slab.subspan(from, 128).unwrap(),
                    slab.subspan(to, 128).unwrap(),
                    128,
                    Element::Bf16,
                )
                .unwrap(),
            ),
            after,
        };
        let nodes = vec![copy(0, 128, vec![]), copy(128, 256, vec![0])];
        let fixed = BTreeSet::new();
        let shape = plan::describe(&direct_schedule::seen(&nodes, &fixed));
        ACTIVE.set(Some(Binding {
            orders: [(hash(shape.as_bytes()), vec![1, 0])].into(),
            ..Default::default()
        }));
        let result = issue_with_fixed(nodes, &fixed);
        assert!(ACTIVE.take().unwrap().issued.is_empty());
        assert!(matches!(
            result,
            Err(RebindError::Refused(cause)) if cause.to_string() == "invalid issue at 0, source 1"
        ));
    }

    fn trial() -> Trial {
        plan::batch("test\tprefill\t0\t32\t32\t0\t0\t0\t0,0,0,0,0,0\t-\t-")
            .unwrap()
            .remove(0)
    }

    fn session() -> Session {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("rapid-family-{}-{unique}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Session {
            root,
            rounds: 1,
            samples: 3,
            wait: 1,
            queue: "/bin/true".into(),
            end: u64::MAX,
        }
    }

    #[test]
    fn exclusive_stop_slot_or_arrived_batch() {
        let mut s = session();
        fs::write(s.root.join("DONE"), "").unwrap();
        fs::create_dir(s.dir(2)).unwrap();
        assert!(!group::retire(&s.dir(2)).unwrap());
        assert_eq!(s.wait_for(2), Ok(None));
        assert_eq!(s.wait_for(3), Ok(Some("finish")));
        assert!(s.dir(3).is_file());
        assert!(fs::rename(s.dir(2), s.dir(3)).is_err());
        assert!(s.wait_for(3).is_err());
        s.queue = "/bin/false".into();
        assert!(s.wait_for(4).is_err());
        assert!(s.dir(4).is_file());
        fs::write(s.root.join("STOP"), "").unwrap();
        assert!(s.wait_for(2).is_err());
        assert!(s.dir(2).is_dir());
        assert!(s.wait_for(5).is_err());
        assert!(s.dir(5).is_file());
        fs::remove_dir_all(s.root).unwrap();
    }

    #[test]
    fn a_refusal_and_nonfinite_row_still_run_closing_controls_but_execution_errors_stop() {
        struct Replay {
            calls: Vec<usize>,
            fail: bool,
        }
        impl Resident for Replay {
            fn retire(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn rebind(&mut self, _: usize, _: usize) -> Result<(), RebindError> {
                self.calls.push(0);
                ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().issued.push(graph("ready")));
                if self.calls.len() == 2 {
                    return Err(RebindError::Refused("refused".into()));
                }
                Ok(())
            }
            fn reset(&mut self, _: &[i32]) -> Result<(), String> {
                Ok(())
            }
            fn forward(&mut self, _: &[i32], _: usize, _: bool) -> Result<(), String> {
                *self.calls.last_mut().unwrap() += 1;
                if self.calls.len() == 4 && self.fail {
                    return Err("launch failed".into());
                }
                Ok(())
            }
            fn scores(&mut self) -> Result<Vec<f32>, String> {
                match self.calls.len() {
                    4 => Ok(vec![f32::NAN]),
                    _ => Ok(vec![1., 2.]),
                }
            }
        }
        let mut s = session();
        s.wait = 0;
        fs::create_dir(s.dir(1)).unwrap();
        fs::write(s.dir(1).join("plan"), "a\tprefill\t0\t32\t32\t0\t0\t0\t0,0,0,0,0,0\t-\t-\nb\tprefill\t0\t32\t32\t0\t0\t0\t0,0,0,0,0,0\t-\t-").unwrap();
        fs::write(s.dir(1).join("samples"), "2").unwrap();
        let mut c = Config {
            session: s,
            closing: Default::default(),
            start: Instant::now(),
            parent: 1,
            model: Default::default(),
            kernels: Default::default(),
            h6: Default::default(),
            context: 1024,
            pci: String::new(),
            family: "test".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 0,
            tokens: vec![1; 32],
            budget: Budget::default(),
        };
        let mut replay = Replay {
            calls: vec![],
            fail: false,
        };
        screen(&c, &mut replay).unwrap();
        assert_eq!(replay.calls, [3, 0, 3, 1, 3]);
        assert!(c.session.dir(2).is_file());
        fs::remove_file(c.session.dir(2)).unwrap();
        fs::create_dir(c.session.dir(2)).unwrap();
        fs::copy(c.session.dir(1).join("plan"), c.session.dir(2).join("plan")).unwrap();
        assert_eq!(rounds(&c, &mut replay), Ok("done"));
        assert_eq!(replay.calls.len(), 15);
        assert!(c.session.dir(3).is_file());
        c.session.end = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 60;
        assert_eq!(rounds(&c, &mut replay), Ok("lease"));
        assert_eq!(replay.calls.len(), 16);
        assert!(c.session.dir(2).is_dir());
        assert!((3..=MAX_ROUNDS).all(|n| c.session.dir(n).is_file()));
        c.session.end = u64::MAX;
        let mut fail = Replay {
            calls: vec![],
            fail: true,
        };
        assert_eq!(screen(&c, &mut fail).unwrap_err(), "launch failed");
        assert_eq!(fail.calls, [3, 0, 3, 1]);
        assert!(ACTIVE.take().is_none());
        fs::remove_dir_all(c.session.root).unwrap();
    }

    // A model whose answer after a row depends on every token read so far. The first priority
    // weight of the bound candidate selects a fault.
    struct Toy {
        state: u64,
        pos: usize,
        last: Vec<i32>,
        mode: i32,
        broken: bool,
        walks: usize,
        kept: Vec<Option<(u64, usize)>>,
        // A load that makes one program per block as a request reaches it, and holds them until
        // its programs are released. `lost` pages never come back.
        lazy: bool,
        made: usize,
        lost: usize,
    }
    const WRONG: usize = 8191;
    // A generated position that no window of a twelve-block replay covers.
    const UNSEEN: usize = 5 * 4096 + 4095;
    impl Toy {
        fn new() -> Self {
            Toy {
                state: 0,
                pos: 0,
                last: vec![],
                mode: 0,
                broken: false,
                walks: 0,
                kept: vec![],
                lazy: false,
                made: 0,
                lost: 0,
            }
        }
        fn eat(&mut self, id: i32) -> i32 {
            self.state = self
                .state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(id as u64 + 1);
            self.pos += 1;
            let pick = ((self.state >> 33) % 50) as i32;
            // One wrong token: the one generated for position WRONG, or with mode 4 for UNSEEN.
            pick + i32::from((self.mode == 1 || self.broken) && self.pos == WRONG)
                + i32::from(self.mode == 4 && self.pos == UNSEEN)
        }
    }
    impl Resident for Toy {
        fn retire(&mut self) -> Result<(), String> {
            self.made = 0;
            Ok(())
        }
        fn control_pages(&self) -> Option<usize> {
            self.lazy.then(|| 1000 - self.made - self.lost)
        }
        fn rebind(&mut self, prefix: usize, rows: usize) -> Result<(), RebindError> {
            assert!(replaying() && prefix == 0 && rows == plan::MAX_ROWS);
            self.mode = ACTIVE.with_borrow(|a| a.as_ref().unwrap().weights.0[0]);
            let key = format!("toy-{}", self.mode);
            ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().issued.push(graph(&key)));
            // A candidate that damages the load: every later program answers wrongly.
            self.broken |= self.mode == 5;
            // A candidate under which the load runs a program the control did not.
            if self.mode == 6 {
                ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().used.insert(1));
            }
            if self.mode == 9 {
                return Err(RebindError::Refused("no such program".into()));
            }
            Ok(())
        }
        fn reset(&mut self, prefix: &[i32]) -> Result<(), String> {
            assert!(prefix.is_empty());
            (self.state, self.pos, self.walks) = (0, 0, self.walks + 1);
            self.kept.clear();
            Ok(())
        }
        fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<(), String> {
            assert!(decode && ids.len() == 1 && pos == self.pos);
            self.last = vec![self.eat(ids[0])];
            Ok(())
        }
        fn extend(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
            // Every block starts on the grid and reads all rows that are not generated.
            assert!(pos == self.pos && pos % plan::BLOCK_ROWS == 0 && ids.len() == 4094);
            self.made = self.made.max(pos / plan::BLOCK_ROWS + 1);
            self.last = ids.iter().map(|&id| self.eat(id)).collect();
            Ok(())
        }
        fn mark(&mut self, slot: usize) -> Result<bool, String> {
            assert!(slot < plan::MAX_MARKS && self.pos % plan::BLOCK_ROWS == 0);
            self.kept.resize(self.kept.len().max(slot + 1), None);
            self.kept[slot] = Some((self.state, self.pos));
            Ok(true)
        }
        fn rewind(&mut self, slot: usize) -> Result<(), String> {
            (self.state, self.pos) = self.kept[slot].ok_or("nothing kept")?;
            Ok(())
        }
        fn pick(&mut self) -> Result<i32, String> {
            Ok(*self.last.last().unwrap())
        }
        fn scores(&mut self) -> Result<Vec<f32>, String> {
            // Mode 2 changes a score late in the stream and leaves every token as it was.
            let late = self.mode == 2 && self.pos > 6000;
            Ok(vec![(self.state >> 40) as f32, f32::from(u8::from(late))])
        }
    }

    fn replay_config(lines: &[&str]) -> Config {
        let mut s = session();
        s.wait = 0;
        fs::create_dir(s.dir(1)).unwrap();
        fs::write(s.dir(1).join("plan"), lines.join("\n")).unwrap();
        Config {
            session: s,
            closing: Default::default(),
            start: Instant::now(),
            parent: 1,
            model: Default::default(),
            kernels: Default::default(),
            h6: Default::default(),
            context: 12 * 4096,
            pci: String::new(),
            family: "test".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 0,
            tokens: (0..12 * 4096).map(|i| i * 7 % 50).collect(),
            budget: Budget::default(),
        }
    }

    fn replay_line(id: &str, mode: i32) -> String {
        format!("{id}\treplay-prefill\t0\t12288\t1024\t0\t0\t0\t{mode},0,0,0,0,0\t-\t-\t-\t2:0")
    }

    #[test]
    fn rebind_failure_reports_and_drain() {
        // Capture the actual runner protocol lines from a host-only Resident.
        const CASE: &str = "RUST_TEST_RAPID_REBIND_CASE";
        const CHECK: &str = "DAG command image changed after execution";
        const SHAPE: &str = "M0;M0,0";
        if let Ok(case) = std::env::var(CASE) {
            struct Probe {
                error: Option<(i32, RebindError)>,
                binds: Vec<i32>,
                resets: usize,
            }

            impl Resident for Probe {
                fn retire(&mut self) -> Result<(), String> {
                    assert!(ACTIVE.with_borrow(Option::is_none));
                    Ok(())
                }
                fn rebind(&mut self, _: usize, _: usize) -> Result<(), RebindError> {
                    let mode = ACTIVE.with_borrow_mut(|a| {
                        let a = a.as_mut().unwrap();
                        assert!(a.orders.is_empty(), "invalid order reached rebind");
                        a.issued.push(Graph {
                            key: hash(SHAPE.as_bytes()),
                            shape: SHAPE.into(),
                            order: vec![0, 1],
                        });
                        a.weights.0[0]
                    });
                    self.binds.push(mode);
                    if self.error.as_ref().is_some_and(|(at, _)| mode == *at) {
                        return Err(self.error.take().unwrap().1);
                    }
                    Ok(())
                }
                fn reset(&mut self, _: &[i32]) -> Result<(), String> {
                    assert_ne!(self.binds.last(), Some(&1));
                    self.resets += 1;
                    Ok(())
                }
                fn forward(&mut self, _: &[i32], _: usize, _: bool) -> Result<(), String> {
                    Ok(())
                }
                fn extend(&mut self, _: &[i32], _: usize) -> Result<(), String> {
                    Ok(())
                }
                fn scores(&mut self) -> Result<Vec<f32>, String> {
                    Ok(vec![1., 2.])
                }
            }

            let (path, outcome) = case.split_once('/').unwrap();
            let replay = path == "replay";
            let line = |id, mode| {
                if replay {
                    replay_line(id, mode)
                } else {
                    format!("{id}\tprefill\t0\t32\t32\t0\t0\t0\t{mode},0,0,0,0,0\t-\t-")
                }
            };
            let refused = outcome == "refused";
            let captured = outcome == "captured";
            let control_refused = outcome == "control-refused";
            let mut blocked = line("blocked", i32::from(!captured));
            let order_file = format!("{}\t1,0\n", hash(SHAPE.as_bytes()));
            let pin = hash(order_file.as_bytes());
            if captured {
                if replay {
                    blocked = blocked.replace("-\t2:0", &format!("{pin}\t2:0"));
                } else {
                    blocked.push_str(&format!("\t{pin}"));
                }
            }
            let c = replay_config(&[&blocked, &line("next", 2)]);
            if captured {
                fs::write(c.session.dir(1).join(format!("{pin}.order")), order_file).unwrap();
            }
            use super::super::direct_prefix::preparation_context;
            let error = if refused || control_refused {
                PacketError::CommandSpace.into()
            } else {
                CHECK.into()
            };
            let mut probe = Probe {
                error: Some((
                    i32::from(!control_refused),
                    prepare_error(preparation_context(error, |e| format!("prepare fixture: {e}"))),
                )),
                binds: vec![],
                resets: 0,
            };
            let work = screen(&c, &mut probe);
            assert!(ACTIVE.with_borrow(Option::is_none));
            let samples = if replay { 1 } else { c.session.samples + 1 };
            if refused || captured {
                let expected: &[i32] = if captured { &[0, 0, 2, 0] } else { &[0, 1, 0, 2, 0] };
                assert_eq!(probe.binds, expected);
                // A timed candidate equivalent to the control stops after its duplicate warmup.
                assert_eq!(probe.resets, 3 * samples + 1);
                assert_eq!(finish(work, Ok(())), Ok(()));
            } else {
                if control_refused {
                    assert_eq!(probe.binds, [0]);
                    assert_eq!(probe.resets, 0);
                } else {
                    assert_eq!(probe.binds, [0, 1]);
                    assert_eq!(probe.resets, samples);
                }
                let close = match outcome {
                    "close-fails" => Err("close failed".into()),
                    "release-fails" => {
                        use super::super::direct_close::release_and_close;

                        let calls = std::cell::RefCell::new(Vec::new());
                        let closed = release_and_close(
                            [Ok(()), Ok(())],
                            &calls,
                            ["first program", "last program"],
                            |calls, program| {
                                calls.borrow_mut().push(program);
                                if program == "first program" {
                                    Err("resident program release failed")
                                } else {
                                    Ok(())
                                }
                            },
                            |calls| {
                                calls.borrow_mut().push("SDK close");
                                Ok::<_, &str>(())
                            },
                        );
                        assert_eq!(*calls.borrow(), ["first program", "last program", "SDK close"]);
                        closed.map_err(|e| format!("Gemma 4 close: {e}"))
                    }
                    _ => Ok(()),
                };
                let reason = finish(work, close).unwrap_err();
                let diagnostic = if control_refused {
                    format!("Rapid round 1 control rebind: prepare fixture: {}", PacketError::CommandSpace)
                } else {
                    format!("Rapid round 1 blocked rebind: prepare fixture: {CHECK}")
                };
                assert!(reason.starts_with(&diagnostic));
                assert_eq!(reason.contains("close failed"), outcome == "close-fails");
                assert_eq!(
                    reason.contains("Gemma 4 close: resident program release failed"),
                    outcome == "release-fails"
                );
                eprintln!("{reason}");
            }
            fs::remove_dir_all(c.session.root).unwrap();
            return;
        }

        let (_, module) = module_path!().split_once("::").unwrap();
        let test = format!("{module}::rebind_failure_reports_and_drain");
        for path in ["timed", "replay"] {
            for outcome in ["refused", "captured", "control-refused", "verified-failure", "close-fails", "release-fails"] {
                let case = format!("{path}/{outcome}");
                let run = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", &test, "--nocapture"])
                    .env(CASE, &case)
                    .output()
                    .unwrap();
                let out = String::from_utf8(run.stdout).unwrap();
                let err = String::from_utf8(run.stderr).unwrap();
                assert!(run.status.success(), "{case}: {out}\n{err}");
                assert!(out.contains("test result: ok. 1 passed"), "{case}: {out}");
                let refused = matches!(outcome, "refused" | "captured");
                assert_eq!(
                    out.contains("RAPID\tarm\t1\tblocked\trefused\t0\t0\t0\t0\t0\t-\t"),
                    refused
                );
                assert_eq!(out.contains("RAPID\tarm\t1\tnext\t"), refused);
                assert_eq!(out.contains("RAPID\tcomplete\t1\t"), refused);
                if refused {
                    assert!(out.contains("RAPID\treason\t1\tblocked\t"));
                    if outcome == "captured" {
                        assert!(out.contains("invalid issue at 0, source 1"));
                    } else {
                        assert!(out.contains(&PacketError::CommandSpace.to_string()));
                    }
                    assert!(out.contains("RAPID\tclosing\tdone\n"));
                    assert!(!out.contains("RAPID\tdrained\n"));
                } else {
                    assert!(!out.contains("RAPID\tarm\t1\tblocked\t"));
                    if outcome == "control-refused" {
                        assert!(!out.contains("RAPID\tarm\t1\tcontrol\t"));
                        assert!(err.contains(&PacketError::CommandSpace.to_string()));
                    } else {
                        assert!(err.contains(CHECK));
                    }
                    let (_, after_closing) = out.split_once("RAPID\tclosing\terror\n").unwrap();
                    assert_eq!(
                        after_closing.contains("RAPID\tdrained\n"),
                        !matches!(outcome, "close-fails" | "release-fails")
                    );
                }
            }
        }
    }

    // Twelve blocks with windows: the first three, two around 32,768 and the last two.
    fn window_line(id: &str, mode: i32) -> String {
        replay_line(id, mode)
            .replace("12288", "49152")
            .replace("2:0", "2:2")
    }

    #[test]
    fn a_replay_measures_the_kind_of_program_its_candidates_change() {
        // a timed round measures what it runs, whatever the binding says
        for rows in [0, 1, 512, 1024, 4096] {
            assert!(measures(false, rows, true) && measures(false, rows, false));
        }
        // a replay of prompt candidates reads wide with their programs and steps with the load's own
        assert!(measures(true, plan::MAX_ROWS, false) && !measures(true, plan::MAX_ROWS, true));
        assert!(measures(true, 1, true) && !measures(true, 1, false));
        assert!(bound(false, || 7) == 7);
    }

    #[test]
    fn a_mark_has_one_of_the_slots_of_a_replay() {
        for slot in 0..plan::MAX_MARKS {
            assert_eq!(mark_slot(slot).unwrap(), slot);
        }
        assert!(mark_slot(plan::MAX_MARKS).is_err() && mark_slot(usize::MAX).is_err());
    }

    #[test]
    fn a_replay_compares_every_checked_position_with_the_controls_record() {
        {
            let lines: Vec<_> =
                [("exact", 3), ("wrong", 1), ("scores", 2), ("none", 9), ("other", 6)]
                    .map(|(id, mode)| replay_line(id, mode))
                    .into();
            let c = replay_config(&lines.iter().map(String::as_str).collect::<Vec<_>>());
            let (_, ts, _) = c.batch(1).unwrap();
            let base = ts[0].control();
            let mut references = References::default();
            let mut r = Round {
                references: &mut references,
                samples: 1,
                n: 1,
                seq: 0,
                reference: None,
                control: None,
                graphs: Default::default(),
                pages: [None; 2],
                selected: Default::default(),
                seen: Default::default(),
                record: None,
                anchor: None,
                twin: None,
            };
            let mut toy = Toy::new();
            let ok = |v: (&str, usize, Option<usize>)| Ok((v.0.to_string(), v.1, v.2));
            let found = r.replay(&c, &mut toy, &base, Part::Record);
            assert_eq!(found, ok(("ok", 0, None)));
            // Three blocks, the last two tokens of each generated: 12,288 positions, each filled once.
            assert_eq!(toy.pos, 12288);
            let record = r.record.as_ref().unwrap();
            // One choice after the rows read in a block and one after each generated token.
            assert_eq!(record.picks.len(), 9);
            assert_eq!(record.marks.len(), 9);
            assert_eq!((record.steps, record.depths.len()), (6, 2));
            assert_eq!((record.depths[0].1, record.depths[1].1), (2, 3));
            let kept = fs::read(c.session.root.join("replay-001.record")).unwrap();
            assert_eq!(kept.len(), 28 + 9 * (20 + 8 * group::NEAR));
            assert!(c.session.root.join("graphs-001.tsv").is_file());
            let mut results = vec![];
            for t in &ts {
                results.push(r.replay(&c, &mut toy, t, Part::Candidate).unwrap());
                // The control answers the first blocks as before, whatever the candidate did.
                let anchor = r.replay(&c, &mut toy, &base, Part::Anchor);
                assert_eq!(anchor, ok(("ok", 0, None)));
                assert_eq!(toy.pos, 8192);
            }
            let status: Vec<_> = results.iter().map(|x| x.0.as_str()).collect();
            // One that ran other programs than the control is refused alone, and the round goes on.
            assert_eq!(status, ["ok", "wrong-tokens", "same-tokens", "refused", "refused"]);
            assert_eq!(results[4], ("refused".into(), 0, None));
            assert_eq!(results[1], ("wrong-tokens".into(), 1, Some(WRONG)));
            // A second control replay is the same program with the same answer.
            let again = replay_line("again", 0);
            let again = &plan::batch(&again).unwrap()[0];
            let found = r.replay(&c, &mut toy, again, Part::Candidate).unwrap();
            assert_eq!(found.0, "duplicate-control");
            // A candidate that damaged the load is caught by the control that follows it.
            let harm = replay_line("harm", 5);
            let harm = &plan::batch(&harm).unwrap()[0];
            assert_eq!(
                r.replay(&c, &mut toy, harm, Part::Candidate).unwrap().0,
                "wrong-tokens"
            );
            let after = r.replay(&c, &mut toy, &base, Part::Anchor);
            assert_eq!(after.unwrap_err(), "control changed after replay");
            assert!(ACTIVE.take().is_none());
            fs::remove_dir_all(c.session.root).unwrap();
        }
    }

    #[test]
    fn the_controls_pages_are_compared_between_walks_over_the_same_stretches() {
        let line = replay_line("exact", 3);
        let c = replay_config(&[&line]);
        let (_, ts, _) = c.batch(1).unwrap();
        let base = ts[0].control();
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 1,
            n: 1,
            seq: 0,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: [None; 2],
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        let mut toy = Toy::new();
        toy.lazy = true;
        let ok = |v: (&str, usize, Option<usize>)| Ok((v.0.to_string(), v.1, v.2));
        // The whole fill makes the programs of three blocks, the repeat behind a candidate those
        // of two: fewer programs on the card, and no page lost.
        assert_eq!(r.replay(&c, &mut toy, &base, Part::Record), ok(("ok", 0, None)));
        assert_eq!(toy.control_pages(), Some(997));
        assert_eq!(r.replay(&c, &mut toy, &ts[0], Part::Candidate).unwrap().0, "ok");
        for _ in 0..2 {
            assert_eq!(r.replay(&c, &mut toy, &base, Part::Anchor), ok(("ok", 0, None)));
            assert_eq!(toy.control_pages(), Some(998));
        }
        assert_eq!(r.pages, [Some(997), Some(998)]);
        // A page that does not come back shows between two repeats of the same blocks.
        toy.lost = 1;
        let after = r.replay(&c, &mut toy, &base, Part::Anchor);
        assert_eq!(after.unwrap_err(), "command page count changed after program release");
        ACTIVE.take();
        fs::remove_dir_all(c.session.root).unwrap();
    }

    #[test]
    fn a_replay_round_runs_the_record_then_every_candidate_and_its_control() {
        let lines = [replay_line("exact", 3), replay_line("wrong", 1)];
        let c = replay_config(&lines.iter().map(String::as_str).collect::<Vec<_>>());
        let mut toy = Toy::new();
        assert_eq!(rounds(&c, &mut toy), Ok("done"));
        // The record, then two candidates, each followed by the control's short repeat.
        assert_eq!(toy.walks, 5);
        assert!(ACTIVE.take().is_none());
        // The lease must hold every candidate and its control before the first one starts.
        let mut late = replay_config(&lines.iter().map(String::as_str).collect::<Vec<_>>());
        late.session.end = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 60;
        toy.walks = 0;
        assert_eq!(rounds(&late, &mut toy), Ok("lease"));
        assert_eq!(toy.walks, 1);
        for c in [c, late] {
            fs::remove_dir_all(c.session.root).unwrap();
        }
    }

    #[test]
    fn a_replay_with_windows_fills_the_context_once_and_checks_the_candidates_in_the_windows() {
        let lines = [
            window_line("exact", 3),
            window_line("wrong", 1),
            window_line("unseen", 4),
        ];
        let c = replay_config(&lines.iter().map(String::as_str).collect::<Vec<_>>());
        let (_, ts, _) = c.batch(1).unwrap();
        let base = ts[0].control();
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 1,
            n: 1,
            seq: 0,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: [None; 2],
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        let mut toy = Toy::new();
        let found = r.replay(&c, &mut toy, &base, Part::Record).unwrap();
        assert_eq!((found.0.as_str(), toy.pos, toy.walks), ("ok", 49152, 1));
        // The control kept the request at the start of every window.
        let starts: Vec<_> = toy.kept.iter().map(|k| k.unwrap().1 / 4096).collect();
        assert_eq!(starts, [0, 7, 10]);
        // Before the candidates the control replays the windows once in their order. A candidate
        // with the programs of that pass is the control. The whole fill cannot show it: it
        // submits its programs in another order.
        let twin = r.replay(&c, &mut toy, &base, Part::Twin).unwrap();
        assert_eq!((twin.0.as_str(), toy.pos, toy.walks), ("ok", 3 * 4096, 1));
        let same = Trial {
            id: "same".into(),
            ..base.clone()
        };
        let found = r.replay(&c, &mut toy, &same, Part::Candidate).unwrap();
        assert_eq!(found, ("duplicate-control".into(), 0, None));
        let anchor = r.replay(&c, &mut toy, &base, Part::Anchor).unwrap();
        assert_eq!((anchor.0.as_str(), toy.pos), ("ok", 49152));
        let mut status = vec![];
        for t in &ts {
            let got = r.replay(&c, &mut toy, t, Part::Candidate).unwrap();
            // A candidate ends in the first window, the control's repeat in the last.
            assert_eq!(toy.pos, 3 * 4096);
            status.push((got.0, got.2));
            let anchor = r.replay(&c, &mut toy, &base, Part::Anchor).unwrap();
            assert_eq!((anchor.0.as_str(), toy.pos), ("ok", 49152));
        }
        // No candidate filled the context again. A wrong token inside a window is found. One
        // that no window covers is not: only a replay of the whole context shows it.
        assert_eq!(toy.walks, 1);
        assert_eq!(
            status,
            [
                ("ok".to_string(), None),
                ("wrong-tokens".to_string(), Some(WRONG)),
                ("ok".to_string(), None)
            ]
        );
        assert!(ACTIVE.take().is_none());
        fs::remove_dir_all(c.session.root).unwrap();
        let whole = window_line("unseen", 4).replace("2:2", "2:0");
        let c = replay_config(&[whole.as_str()]);
        let (_, ts, _) = c.batch(1).unwrap();
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 1,
            n: 1,
            seq: 0,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: [None; 2],
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        let mut toy = Toy::new();
        r.replay(&c, &mut toy, &ts[0].control(), Part::Record).unwrap();
        let got = r.replay(&c, &mut toy, &ts[0], Part::Candidate).unwrap();
        assert_eq!(got, ("wrong-tokens".into(), 1, Some(UNSEEN)));
        assert!(ACTIVE.take().is_none());
        fs::remove_dir_all(c.session.root).unwrap();
    }

    #[test]
    fn samples_are_local_to_the_round() {
        let s = session();
        fs::create_dir(s.dir(1)).unwrap();
        let path = s.dir(1).join("samples");
        assert_eq!(s.samples_for(1), Ok(3));
        fs::write(&path, "20\n").unwrap();
        assert_eq!(s.samples_for(1), Ok(20));
        assert_eq!(s.samples_for(2), Ok(3));
        for bad in [
            "",
            "21",
            "2\n\n",
            "-4",
            "2 2",
            "   3",
            "000000000000000000003",
        ] {
            fs::write(&path, bad).unwrap();
            assert!(s.samples_for(1).is_err());
        }
        fs::remove_dir_all(s.root).unwrap();
    }

    #[test]
    fn refused_and_nonfinite_rows_have_no_measurements() {
        let mut references = References::default();
        let mut r = Round {
            references: &mut references,
            samples: 2,
            n: 3,
            seq: 7,
            reference: None,
            control: None,
            graphs: Default::default(),
            pages: [None; 2],
            selected: Default::default(),
            seen: Default::default(),
            record: None,
            anchor: None,
            twin: None,
        };
        for (seq, status) in [(8, "refused"), (9, "nonfinite")] {
            let row = r.rejected("arm", status, &"bad\té\r\n".repeat(100));
            let lines: Vec<_> = row
                .lines()
                .map(|l| l.split('\t').collect::<Vec<_>>())
                .collect();
            assert_eq!(lines.len(), 4);
            assert_eq!(lines[0].len(), 5);
            assert_eq!(lines[0][4].chars().count(), 400);
            assert!(lines[0][4].starts_with("bad é  "));
            let w = &lines[1];
            assert_eq!(w.len(), 13);
            assert_eq!(w[6], seq.to_string());
            assert_eq!(&w[8..], ["0", "0", "0", "0", "-"]);
            assert_eq!(lines[2], ["RAPID", "readout", "3", "arm", "-"]);
            let a = &lines[3];
            assert_eq!(a.len(), 12);
            assert_eq!(a[4], status);
            assert_eq!(&a[5..11], ["0", "0", "0", "0", "0", "-"]);
            assert_eq!(a[11], hash(w[7].as_bytes()));
            assert!(r.seen.is_empty());
        }
    }

    #[test]
    fn references_are_exact_bounded_and_per_workload() {
        let mut refs = References::default();
        let mut t = trial();
        for bad in [
            &[][..],
            &[0, 0],
            &[0, (-0.0f32).to_bits()],
            &[0, f32::INFINITY.to_bits()],
        ] {
            assert!(reference(&mut refs, 1, &t, bad).is_err());
        }
        reference(&mut refs, 2, &t, &[0, 1]).unwrap();
        reference(&mut refs, 4, &t, &[0, 1]).unwrap();
        assert!(reference(&mut refs, 5, &t, &[0, 2])
            .unwrap_err()
            .contains("round 4"));
        t.phase = Phase::Decode;
        t.rows = 1;
        for n in 1..MAX_ROUNDS {
            t.prefix = n * 32;
            reference(&mut refs, n, &t, &[1, 2]).unwrap();
        }
        t.prefix += 32;
        assert!(reference(&mut refs, 17, &t, &[1, 2]).is_err());
    }

    fn graph(key: &str) -> Graph {
        Graph {
            key: key.into(),
            shape: "shape".into(),
            order: vec![1, 0],
        }
    }

    #[test]
    fn only_submitted_programs_count_and_retries_roll_back() {
        ACTIVE.set(Some(Binding {
            orders: [("unused".into(), vec![1, 0])].into(),
            ..Default::default()
        }));
        for (slot, key, addr) in [(1, "unused", 11), (2, "used", 12)] {
            let mark = checkpoint();
            ACTIVE.with_borrow_mut(|a| {
                let b = a.as_mut().unwrap();
                b.next_slot = slot;
                b.issued.push(graph(key));
            });
            prepared(mark, Some(addr));
        }
        ACTIVE.with_borrow_mut(|a| {
            let b = a.as_mut().unwrap();
            b.submit(12);
            b.submit(12);
            b.issued.push(graph("failed"));
        });
        rollback(1);
        let mut b = ACTIVE.take().unwrap();
        let e = b.evidence();
        assert_eq!(b.used, [2].into());
        assert_eq!((e.graphs, e.nodes, e.moved), (1, 2, 2));
        assert!(e.hits.is_empty());
        assert_eq!(e.catalog.keys().collect::<Vec<_>>(), ["used"]);
        let mut expected = Binding::default();
        expected.issued.push(graph("used"));
        assert_eq!(e.encoded, expected.evidence().encoded);
    }

    #[test]
    fn tokens_and_dual_failures() {
        assert!(check_tokens(&[0, 2], 3).is_ok());
        assert!(check_tokens(&[3], 3).is_err());
        assert!(check_tokens(&[-1], 3).is_err());
        assert_eq!(
            combine::<()>(Err("work".into()), Err("close".into())).unwrap_err(),
            "work (also failed: close)"
        );
    }

    #[test]
    fn budget_counts_overhead_and_rejects_overflow() {
        let ok = Budget {
            blocks: 1,
            usable: 100,
            weights: 70,
            arena: 90,
            overhead: 10,
        };
        assert_eq!(budget(ok), Ok(100));
        for invalid in [
            Budget { arena: 91, ..ok },
            Budget { weights: 91, ..ok },
            Budget {
                overhead: u64::MAX,
                ..ok
            },
            Budget { blocks: 0, ..ok },
        ] {
            assert!(budget(invalid).is_err());
        }
    }

    #[test]
    fn page_counts_must_recover_at_each_rebind() {
        let mut free = None;
        check_pages(&mut free, 42).unwrap();
        check_pages(&mut free, 42).unwrap();
        assert!(check_pages(&mut free, 41).is_err());
        assert!(check_pages(&mut free, 43).is_err());
    }

    #[test]
    fn engine_config_clears_inherited_gaudium_cards() {
        use super::super::direct_hbm::{limit_for, limit_of, with_test_probes, TestFixture, TEST_CARD_BYTES};

        if std::env::var_os("TEST_RAPID_CONFIG_ALONE").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .env("TEST_RAPID_CONFIG_ALONE", "1")
                .env("GAUDIUM_CARDS", "02:00.0")
                .args(["--exact", std::thread::current().name().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                "{out:?}"
            );
            return;
        }

        // Confirm the environment actually carries an unrelated GAUDIUM_CARDS list.
        let inherited = super::super::EngineConfig::new(PathBuf::from("m"), PathBuf::from("k"));
        assert_eq!(inherited.cards.as_deref(), Some("02:00.0"));

        let c = Config {
            session: Session {
                root: PathBuf::new(),
                rounds: 0,
                samples: 0,
                wait: 0,
                queue: PathBuf::new(),
                end: 0,
            },
            closing: Default::default(),
            start: Instant::now(),
            parent: 0,
            model: PathBuf::from("m"),
            kernels: PathBuf::from("k"),
            h6: PathBuf::new(),
            context: 4096,
            pci: String::new(),
            family: "qwen4".into(),
            live: crate::live_report::LiveReporter::disabled(),
            usable: 95 << 30,
            tokens: Vec::new(),
            budget: Budget::default(),
        };
        let cfg = c.engine_config().unwrap();
        assert_eq!(cfg.cards, None, "single-device Rapid config must drop inherited GAUDIUM_CARDS");

        // With default card = 48 GiB and inherited GAUDIUM_CARDS card = 96 GiB (or missing),
        // `direct_hbm::limit_for(&cfg)` (used by Qwen4 Rapid's verifier budget) resolves the
        // worker's own granted default card rather than the unrelated GAUDIUM_CARDS entry.
        const G: u64 = 1 << 30;
        let unequal = TestFixture::from_cards(
            &[("01:00.0", 0, Some(48 * G)), ("02:00.0", 1, Some(TEST_CARD_BYTES))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(unequal, || {
            assert_eq!(limit_for(&cfg), Ok(limit_of(48 * G)));
        });

        let missing_inherited = TestFixture::from_cards(
            &[("01:00.0", 0, Some(48 * G))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(missing_inherited, || {
            assert_eq!(limit_for(&cfg), Ok(limit_of(48 * G)));
        });
    }
}
