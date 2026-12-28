//! Single-device Direct experiments. Only compiled in the experimental runner.
#[allow(dead_code)]
#[path = "rapid/group.rs"]
mod group;
#[path = "rapid/plan.rs"]
mod plan;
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
    // Prepare only. No replay may have launched when this returns an error.
    fn rebind(&mut self, prefix: usize, rows: usize) -> Result<(), String>;
    fn ready(&mut self, _c: &Config) -> Result<(), String> {
        Ok(())
    }
    fn check_sample(&self) -> Result<(), String> {
        Ok(())
    }
    fn control_pages(&self) -> Option<usize> {
        None
    }
    // Reset request to position zero and rebuild prefix on every repetition.
    fn reset(&mut self, prefix: &[i32]) -> Result<(), String>;
    // The greedy serving step includes its own prediction. Only Rapid reads the extra score row.
    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<(), String>;
    fn scores(&mut self) -> Result<Vec<f32>, String>;
    fn end_sample(&self, _status: &str) {}
}
impl Config {
    pub(crate) fn engine_config(&self) -> Result<super::EngineConfig, String> {
        let mut cfg = super::EngineConfig::new(self.model.clone(), self.kernels.clone());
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

#[derive(Default)]
struct Evidence {
    hits: BTreeSet<String>,
    catalog: BTreeMap<String, (usize, String)>,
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
    assert!(ACTIVE.take().is_none());
    ACTIVE.set(Some(Binding {
        rows,
        prefix,
        ..Default::default()
    }));
    let out = build();
    let mut b = ACTIVE.take().unwrap();
    assert_eq!(b.evidence().moved, 0);
    out
}

pub(crate) fn rows() -> usize {
    ACTIVE.with_borrow(|v| v.as_ref().map_or(0, |b| b.rows))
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
    issue_with_fixed(nodes, &BTreeSet::new())
}

// Fixed positions constrain both priority scheduling and imported permutations.
pub(crate) fn issue_with_fixed(
    nodes: Vec<Node>,
    fixed: &BTreeSet<usize>,
) -> Result<Vec<Node>, String> {
    ACTIVE.with_borrow_mut(|active| {
        let Some(b) = active else { return Ok(nodes) };
        let mut work = Vec::new();
        let mut barrier = None;
        for (i, node) in nodes.iter().enumerate() {
            let mut after = node.after.clone();
            if let Some(last) = barrier {
                if !after.contains(&last) {
                    after.push(last)
                }
            }
            let (matrix, bytes, movable) = match &node.op {
                Operation::Gemm(g) => (true, g.matrix_spans()[1].1, true),
                Operation::Fp32(g) => (true, g.matrix_spans()[1].1, true),
                Operation::DenseF32(g) => (true, g.matrix_spans()[1].1, true),
                Operation::Tpc(_) => (false, 0, true),
                _ => (true, 0, false),
            };
            if !movable || fixed.contains(&i) {
                // Constrain the planner without adding device waits.
                after.extend(barrier.map_or(0, |v| v + 1)..i);
                after.sort_unstable();
                after.dedup();
                barrier = Some(i);
            }
            work.push(plan::Work {
                matrix,
                bytes,
                after,
            });
        }
        if work.is_empty() {
            return Ok(nodes);
        }
        let shape = plan::describe(&work);
        let key = hash(shape.as_bytes());
        let order = if let Some(v) = b.orders.get(&key) {
            v.clone()
        } else if b.weights == plan::Weights::default() {
            (0..nodes.len()).collect()
        } else {
            plan::issue(&work, b.weights)?
        };
        let mapping = plan::mapping(&order, &work)?;
        // TODO(rusty-bends-overhaul): an identity schedule preserves the serving builder's exact nodes, edges and layout.
        if order.len() == nodes.len() && order.iter().copied().eq(0..nodes.len()) {
            b.issued.push(Graph { key, shape, order });
            return Ok(nodes);
        }
        let mut slots: Vec<_> = nodes.into_iter().map(Some).collect();
        let ordered = order
            .iter()
            .copied()
            .map(|j| {
                let mut node = slots[j].take().ok_or("duplicate operation")?;
                for edge in &mut node.after {
                    *edge = mapping[*edge];
                }
                Ok(node)
            })
            .collect::<Result<_, String>>()?;
        b.issued.push(Graph { key, shape, order });
        Ok(ordered)
    })
}
// Qwen's serving planners settle alternative views against the actual command budget.
// Retain final, bound SDK nodes, including reuse and paired GEMMs. A candidate is
// an overlay on just the programs the native warmup submitted, never on its prefix.
use g2cf_exec::{
    arena::Span,
    packets::dag::ParallelGemm,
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
    replacements: BTreeMap<u64, PreparedDag>,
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
fn ordered(recipe: &Recipe) -> Result<Vec<Node>, String> {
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

// TODO(rusty-bends-overhaul): cover only native submissions, preserve the owner's native programs, and account for every replacement on error.
pub(crate) fn bind_selected(
    s: &mut DagSession,
    before: impl Fn() -> CardResult<()>,
) -> CardResult<()> {
    PROGRAMS.with_borrow_mut(|p| {
        let p = p.as_mut().ok_or("missing serving programs")?;
        let selected = ACTIVE.with_borrow(|v| v.as_ref().unwrap().selected.clone());
        for slot in selected {
            let key = slot as u64;
            let recipe = p.recipes.get(&key).ok_or("missing serving recipe")?;
            before()?;
            let nodes = ordered(recipe)?;
            let changed = ACTIVE.with_borrow_mut(|v| {
                let b = v.as_mut().unwrap();
                let graph = b.issued.pop().ok_or("empty serving program")?;
                let changed = graph.order.iter().enumerate().any(|(i, &j)| i != j);
                b.pending.insert(key, (slot, graph));
                Ok::<_, String>(changed)
            })?;
            if !changed {
                continue;
            }
            let dag = match &recipe.mode {
                Mode::Tiled => s.prepare_tiled_mixed_pipeline(|_| Ok(nodes))?,
                Mode::Reusing(reuse) => s.prepare_tiled_windows_reusing(reuse, |_| Ok(nodes))?,
                Mode::Parallel(pairs) => {
                    s.prepare_parallel_gemms(|_| Ok((nodes, pairs.clone())))?
                }
            };
            p.replacements.insert(key, dag);
            let dag = &p.replacements[&key];
            s.verify_program(dag)?;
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
                return Err("invalid Rapid replacement routing or completion windows".into());
            }
        }
        Ok(())
    })
}
pub(crate) fn retire_selected(s: &mut DagSession, free: &mut Option<usize>) -> CardResult<()> {
    s.audit_sobs()?;
    PROGRAMS.with_borrow_mut(|p| -> CardResult<()> {
        let p = p.as_mut().ok_or("missing serving programs")?;
        for (_, dag) in std::mem::take(&mut p.replacements) {
            s.verify_program(&dag)?;
            s.release(dag)?;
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
    PROGRAMS.with_borrow(|p| {
        let Some(p) = p.as_ref().filter(|p| p.measuring) else {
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
                ordered(recipe)?;
            }
        }
        s.run(p.replacements.get(&key).unwrap_or(dag))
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
        if !std::process::Command::new(&self.queue)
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
                || (t.phase == Phase::Decode && (t.rows != 1 || t.prefix == 0))
                || (t.phase == Phase::Prefill && t.prefix != 0)
            {
                return Err("use priority or captured orders, prefill from zero or a single decode row after a prefix".into());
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
    pages: Option<usize>,
    seen: BTreeMap<String, String>,
    selected: BTreeSet<usize>,
}
impl Round<'_> {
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
        if let Err(e) = a.rebind(t.prefix, t.rows) {
            ACTIVE.take();
            if control {
                return Err(e);
            }
            println!("{}", self.rejected(id, "refused", &e));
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
            return Err("submitted Rapid programs changed since the first control".into());
        }
        let orders = binding.orders.len();
        let b = evidence;
        if b.graphs == 0 {
            return Err("no reorderable program was bound".into());
        }
        if control {
            if let Some(free) = a.control_pages() {
                check_pages(&mut self.pages, free)?;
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
    event("note\tcontrol\tserving");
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
        println!(
            "RAPID\tround\t{n}\t{:?}\t{}\t{}\t{}\t{pin}\t{samples}",
            base.phase,
            base.prefix,
            base.rows,
            ts.len()
        );
        let mut r = Round {
            references: &mut self.references,
            samples: *samples,
            n,
            seq: self.seq,
            reference: None,
            control: None,
            pages: None,
            seen: BTreeMap::new(),
            selected: BTreeSet::new(),
        };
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
            std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?)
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
        || !(1024..=8192).contains(&context)
        || context % 1024 != 0
    {
        return Err("invalid Direct session limits".into());
    }
    let model = PathBuf::from(model);
    let tokenizer =
        crate::tokenizer::Tokenizer::from_model_dir(&model).map_err(|e| e.to_string())?;
    let tokens = tokenizer.encode(&read(Path::new(prompt), 2 << 20)?, false);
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
        super::direct_hbm::assume(c.usable + super::direct_hbm::SCAL_POOLS);
    }
    let b = check(&c)?;
    let total = budget(b)?;
    c.budget = b;
    println!("RAPID\tgroup\t1\t{}", b.blocks);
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
            fn rebind(&mut self, _: usize, _: usize) -> Result<(), String> {
                self.calls.push(0);
                ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().issued.push(graph("ready")));
                if self.calls.len() == 2 {
                    return Err("refused".into());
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
            pages: None,
            selected: Default::default(),
            seen: Default::default(),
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
}
